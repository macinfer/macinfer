#include "metal/command_queue.hpp"

#include <condition_variable>
#include <map>
#include <mutex>
#include <utility>

#include "metal/foundation.hpp"

namespace macinfer::metal {

// The feedback handlers run on Metal threads, possibly out of order. They write here
// under a lock. shared_ptr keeps the data alive if a handler runs after the queue dies.
struct CommandQueue::SharedStats {
    std::mutex mutex;
    QueueStats totals;
    // Timings that arrived before their predecessor, keyed by timeline value. The idle
    // gap of a submit needs the end time of the previous one.
    std::map<std::uint64_t, GpuTiming> pending;
    std::uint64_t next_in_order = 1;
    double previous_end_s = 0;
    std::vector<GpuTiming> log;     // in timeline order, until drain_timings()
    std::condition_variable logged; // record() moved next_in_order forward

    void record(const GpuTiming& timing) {
        const std::scoped_lock lock(mutex);
        totals.completed += 1;
        if (timing.error) {
            totals.errors += 1;
        }
        totals.gpu_busy_s += timing.gpu_seconds();
        pending.emplace(timing.value, timing);
        // Walk forward through every submit whose predecessor is now known.
        for (auto it = pending.find(next_in_order); it != pending.end();
             it = pending.find(next_in_order)) {
            GpuTiming& done = it->second;
            if (next_in_order > 1 && done.gpu_start_s > previous_end_s) {
                done.idle_before_s = done.gpu_start_s - previous_end_s;
                totals.gpu_idle_s += done.idle_before_s;
            }
            previous_end_s = done.gpu_end_s;
            if (log.size() < kMaxLoggedTimings) {
                log.push_back(std::move(done));
            } else {
                totals.timings_dropped += 1;
            }
            pending.erase(it);
            next_in_order += 1;
        }
        logged.notify_all();
    }
};

MTL4::ComputeCommandEncoder* CommandList::compute() {
    if (encoder_ == nullptr) {
        // The command buffer owns the encoder until endEncoding.
        encoder_ = buffer_->computeCommandEncoder();
    }
    return encoder_;
}

Result<CommandQueue> CommandQueue::create(const Device& device, std::string_view label,
                                          std::size_t max_in_flight) {
    if (max_in_flight == 0) {
        return fail(ErrorCode::InvalidArgument, "max_in_flight must be at least 1");
    }
    const ScopedPool pool;
    CommandQueue queue;
    // A Metal 4 queue takes its label through the descriptor.
    auto descriptor = NS::TransferPtr(MTL4::CommandQueueDescriptor::alloc()->init());
    descriptor->setLabel(to_ns_string(label).get());
    NS::Error* error = nullptr;
    queue.queue_ = NS::TransferPtr(device.get()->newMTL4CommandQueue(descriptor.get(), &error));
    if (!queue.queue_) {
        return fail(ErrorCode::Metal, "cannot create the Metal 4 queue {}: {}", label,
                    error_text(error));
    }
    queue.timeline_ = NS::TransferPtr(device.get()->newSharedEvent());
    if (!queue.timeline_) {
        return fail(ErrorCode::Metal, "cannot create the timeline event of {}", label);
    }
    queue.timeline_->setSignaledValue(0);
    for (std::size_t i = 0; i < max_in_flight; ++i) {
        Slot slot;
        slot.allocator = NS::TransferPtr(device.get()->newCommandAllocator());
        slot.buffer = NS::TransferPtr(device.get()->newCommandBuffer());
        if (!slot.allocator || !slot.buffer) {
            return fail(ErrorCode::Metal, "cannot create a command allocator or buffer");
        }
        queue.slots_.push_back(std::move(slot));
    }
    queue.stats_ = std::make_shared<SharedStats>();
    return queue;
}

CommandQueue::CommandQueue(CommandQueue&&) noexcept = default;
CommandQueue& CommandQueue::operator=(CommandQueue&&) noexcept = default;

CommandQueue::~CommandQueue() {
    // Command buffers must not outlive their allocator while the GPU runs them. Wait for
    // all submitted work before the slots are released.
    if (timeline_ && submitted_ > 0) {
        timeline_->waitUntilSignaledValue(submitted_, 10'000);
    }
}

Result<CommandList> CommandQueue::begin(std::string_view label, std::int64_t tag) {
    const std::size_t index = next_slot_;
    Slot& slot = slots_[index];
    if (slot.last_value > 0 && !wait(slot.last_value)) {
        return fail(ErrorCode::Timeout, "the GPU did not finish submit {} in time",
                    slot.last_value);
    }
    next_slot_ = (next_slot_ + 1) % slots_.size();

    const ScopedPool pool;
    slot.allocator->reset();
    slot.buffer->beginCommandBuffer(slot.allocator.get());
    slot.buffer->setLabel(to_ns_string(label).get());
    return CommandList(slot.buffer.get(), index, tag);
}

std::uint64_t CommandQueue::submit(CommandList& list, CompletionHandler on_complete) {
    return submit_gated(list, nullptr, 0, std::move(on_complete));
}

std::uint64_t CommandQueue::submit_gated(CommandList& list, MTL::SharedEvent* gate,
                                         std::uint64_t gate_value, CompletionHandler on_complete) {
    const ScopedPool pool;
    if (list.encoder_ != nullptr) {
        list.encoder_->endEncoding();
        list.encoder_ = nullptr;
    }
    list.buffer_->endCommandBuffer();

    const std::uint64_t value = ++submitted_;
    slots_[list.slot_].last_value = value;
    {
        const std::scoped_lock lock(stats_->mutex);
        stats_->totals.submits += 1;
    }

    auto options = NS::TransferPtr(MTL4::CommitOptions::alloc()->init());
    // Copies of shared_ptr and std::function: the handler may run after this call returns.
    const std::int64_t tag = list.tag_;
    const double commit_s = host_time_seconds();
    options->addFeedbackHandler(
        [stats = stats_, value, tag, commit_s,
         on_complete = std::move(on_complete)](MTL4::CommitFeedback* feedback) {
            GpuTiming timing;
            timing.value = value;
            timing.tag = tag;
            timing.cpu_commit_s = commit_s;
            timing.gpu_start_s = feedback->GPUStartTime();
            timing.gpu_end_s = feedback->GPUEndTime();
            if (feedback->error() != nullptr) {
                timing.error = Error{ErrorCode::Metal, error_text(feedback->error())};
            }
            stats->record(timing);
            if (on_complete) {
                on_complete(timing);
            }
        });

    const MTL4::CommandBuffer* buffers[] = {list.buffer_};
    if (gate != nullptr) {
        // A queue-level wait holds back every command buffer committed after it.
        queue_->wait(gate, gate_value);
    }
    queue_->commit(buffers, 1, options.get());
    // The queue signals the event after all work committed before this point is done.
    queue_->signalEvent(timeline_.get(), value);
    list.buffer_ = nullptr;
    return value;
}

bool CommandQueue::wait(std::uint64_t value, std::chrono::milliseconds timeout) const {
    if (timeline_->signaledValue() >= value) {
        return true;
    }
    return timeline_->waitUntilSignaledValue(value, static_cast<std::uint64_t>(timeout.count()));
}

bool CommandQueue::wait_polling(std::uint64_t value, std::chrono::microseconds spin,
                                std::chrono::milliseconds timeout) const {
    if (timeline_->signaledValue() >= value) {
        return true;
    }
    if (spin.count() <= 0) {
        return wait(value, timeout);
    }
    const auto until = std::chrono::steady_clock::now() + spin;
    // Check the clock once per batch so the polling loop does not hammer mach_continuous_time.
    constexpr int kPollsPerClockCheck = 64;
    while (true) {
        for (int i = 0; i < kPollsPerClockCheck; ++i) {
            if (timeline_->signaledValue() >= value) {
                return true;
            }
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        if (std::chrono::steady_clock::now() >= until) {
            return wait(value, timeout);
        }
    }
}

std::uint64_t CommandQueue::completed_value() const {
    return timeline_->signaledValue();
}

std::vector<GpuTiming> CommandQueue::drain_timings() {
    const std::scoped_lock lock(stats_->mutex);
    return std::exchange(stats_->log, {});
}

std::vector<GpuTiming> CommandQueue::drain_timings_through(std::uint64_t value,
                                                           std::chrono::milliseconds timeout) {
    std::unique_lock lock(stats_->mutex);
    stats_->logged.wait_for(lock, timeout, [&] { return stats_->next_in_order > value; });
    return std::exchange(stats_->log, {});
}

QueueStats CommandQueue::stats() const {
    const std::scoped_lock lock(stats_->mutex);
    return stats_->totals;
}

} // namespace macinfer::metal
