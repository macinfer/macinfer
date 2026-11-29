// A Metal 4 command queue with a timeline (design doc: Expert streaming, "Synchronization";
// Profiling, "Counters in the engine").
//
// Timeline. Every submit signals one MTLSharedEvent with the next value of a counter, so
// a number names each piece of GPU work: "the timeline reached 42" means that the 42nd
// submit and all submits before it are done. The expert cache depends on this: a slot
// that command buffer 42 reads can be evicted as soon as the timeline reaches 42.
//
// Allocators. In Metal 4 a command buffer does not own the memory of its commands. A
// command allocator does, and an allocator can be reset only after the GPU has finished
// every command buffer that used it. The queue keeps a ring of max_in_flight slots, each
// with one allocator and one command buffer. begin() takes the next slot and waits when
// the GPU still runs the work that used it last time.
//
// Profiling. The commit feedback handler reports when the GPU started and ended each
// submit. The queue keeps the totals and a log with one entry per submit. The gap between
// the end of one submit and the start of the next is GPU idle time: in decode, it is the
// cost of each hand-off to the CPU, SSD wait included (design doc: Profiling, "Counters in
// the engine"). The engine tags each submit, for example with its segment number, and
// reads the log after each token with drain_timings().
#pragma once

#include <Metal/Metal.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "metal/device.hpp"
#include "metal/residency.hpp"

namespace macinfer::metal {

// What the GPU reported for one submit. All times are host time in seconds, the clock of
// host_time_seconds() in foundation.hpp.
struct GpuTiming {
    std::uint64_t value = 0;    // timeline value of the submit
    std::int64_t tag = -1;      // the tag given to begin()
    double cpu_commit_s = 0;    // when the CPU committed the work
    double gpu_start_s = 0;     // when the GPU started it
    double gpu_end_s = 0;       // when the GPU finished it
    double idle_before_s = 0;   // GPU idle since the previous submit ended; drain_timings() only
    std::optional<Error> error; // set when the GPU reported an error

    double gpu_seconds() const { return gpu_end_s - gpu_start_s; }
};

using CompletionHandler = std::function<void(const GpuTiming&)>;

struct QueueStats {
    std::uint64_t submits = 0;
    std::uint64_t completed = 0;
    std::uint64_t errors = 0;
    double gpu_busy_s = 0; // sum of (end - start) over completed submits
    double gpu_idle_s = 0; // sum of the gaps between consecutive submits, in timeline order
    std::uint64_t timings_dropped = 0; // log entries lost because nobody drained the log
};

class CommandQueue;

// One command buffer while it records. Get it from CommandQueue::begin() and hand it
// back with CommandQueue::submit().
class CommandList {
public:
    MTL4::CommandBuffer* buffer() const { return buffer_; }

    // The compute encoder, created on first use. Metal 4 compute encoders also do copies.
    MTL4::ComputeCommandEncoder* compute();

private:
    friend class CommandQueue;
    CommandList(MTL4::CommandBuffer* buffer, std::size_t slot, std::int64_t tag)
        : buffer_(buffer), slot_(slot), tag_(tag) {}

    MTL4::CommandBuffer* buffer_ = nullptr;
    MTL4::ComputeCommandEncoder* encoder_ = nullptr;
    std::size_t slot_ = 0;
    std::int64_t tag_ = -1;
};

class CommandQueue {
public:
    static Result<CommandQueue> create(const Device& device, std::string_view label,
                                       std::size_t max_in_flight = 3);

    CommandQueue(CommandQueue&&) noexcept;
    CommandQueue& operator=(CommandQueue&&) noexcept;
    ~CommandQueue();

    // Starts a command buffer. Waits when the next ring slot is still in use by the GPU.
    // The tag comes back in the timing log, so a profile can tell the submits apart.
    Result<CommandList> begin(std::string_view label, std::int64_t tag = -1);

    // Ends the encoder and the command buffer, commits it, and signals the timeline.
    // Returns the timeline value of this work. on_complete runs on a Metal thread after
    // the GPU finishes.
    std::uint64_t submit(CommandList& list, CompletionHandler on_complete = {});

    // The same, but the GPU starts the work only once `gate` reaches `value`. The CPU can
    // submit the work early, before its inputs are ready, and release it later with
    // gate->setSignaledValue(value): the GPU then starts it without the launch delay of a
    // new commit (milestone 4).
    std::uint64_t submit_gated(CommandList& list, MTL::SharedEvent* gate, std::uint64_t value,
                               CompletionHandler on_complete = {});

    // Blocks until the timeline reaches value. Returns false on timeout.
    bool wait(std::uint64_t value,
              std::chrono::milliseconds timeout = std::chrono::seconds(10)) const;

    // The same, but the CPU first reads the timeline in a loop for up to `spin`, and only
    // then sleeps in wait(). A sleeping thread wakes up about 0.1 ms after the GPU signals
    // (measured on the M5 Pro, milestone 4); a polling one sees the new value at once. It
    // keeps one CPU core busy while it polls, so use it only for short waits on the
    // critical path, such as a decode segment.
    bool wait_polling(std::uint64_t value, std::chrono::microseconds spin,
                      std::chrono::milliseconds timeout = std::chrono::seconds(10)) const;

    // The highest value that the GPU has signaled so far.
    std::uint64_t completed_value() const;
    // The value of the most recent submit.
    std::uint64_t last_submitted_value() const { return submitted_; }

    // After this, every command buffer of the queue can use the allocations of the set.
    void add_residency_set(const ResidencySet& set) { queue_->addResidencySet(set.get()); }

    QueueStats stats() const;

    // The timings of completed submits since the last call, in timeline order. A submit
    // appears only once every submit before it has completed, so that its idle_before_s
    // is known. The log keeps at most kMaxLoggedTimings entries between two calls.
    std::vector<GpuTiming> drain_timings();
    // drain_timings() once the log holds every submit up to `value`, or once `timeout`
    // passes. Metal calls the feedback handler on its own thread a little after the
    // timeline signals, so right after wait(value) the last timings can still be missing.
    std::vector<GpuTiming>
    drain_timings_through(std::uint64_t value,
                          std::chrono::milliseconds timeout = std::chrono::seconds(1));
    static constexpr std::size_t kMaxLoggedTimings = std::size_t{1} << 16;
    MTL4::CommandQueue* get() const { return queue_.get(); }
    MTL::SharedEvent* timeline() const { return timeline_.get(); }

private:
    struct Slot {
        NS::SharedPtr<MTL4::CommandAllocator> allocator;
        NS::SharedPtr<MTL4::CommandBuffer> buffer;
        std::uint64_t last_value = 0;
    };
    struct SharedStats; // written by the feedback handlers on Metal threads

    CommandQueue() = default;

    NS::SharedPtr<MTL4::CommandQueue> queue_;
    NS::SharedPtr<MTL::SharedEvent> timeline_;
    std::vector<Slot> slots_;
    std::size_t next_slot_ = 0;
    std::uint64_t submitted_ = 0;
    std::shared_ptr<SharedStats> stats_;
};

} // namespace macinfer::metal
