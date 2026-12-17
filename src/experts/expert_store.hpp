// The expert store (design doc: Expert streaming; milestones 5 and 6).
//
// It joins the expert table, the cache policy, the slot pool and the reader, and answers one
// question for the forward pass: "in which slots are experts {3, 17, 22, 30} of layer 12?"
//
//   acquire()   Marks the hits, picks slots for the misses (evicting where the policy says),
//               starts their reads, and waits until every read is done. Then the slots hold
//               exactly the bytes of the experts' records.
//   begin_acquire() and wait_any()
//               The same in two halves (ADR-013): begin_acquire() returns at once with the
//               slots and which experts still load, and wait_any() blocks until at least one
//               more is ready. A step can work on the experts it has while the rest load.
//               Between the two, the caller makes no other acquire call. It can call
//               prefetch(): the experts of the step are in use from begin_acquire() on,
//               so a guess never evicts one of them.
//   prefetch()  Starts reads for likely experts and returns at once. A later acquire() of
//               those experts finds them loaded, or waits only for the rest of the read.
//               When acquire() learns the layer's real experts, it cancels the guesses
//               whose reads have not started (ADR-008).
//
// GPU safety. acquire() takes use_until, the timeline value of the command buffer that will
// read the slots. An expert stays unevictable until the timeline passes that value, so a
// read never overwrites a slot that the GPU still reads. The mark starts at once, also for
// an expert whose read still runs, and the end of the read does not clear it.
//
// Threads. acquire(), prefetch() and end_token() run on the engine thread. The read
// callbacks run on reader threads; they only flip state under the store's lock.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "experts/cache_policy.hpp"
#include "experts/expert_file.hpp"
#include "experts/expert_table.hpp"
#include "experts/reader.hpp"
#include "experts/slot_pool.hpp"
#include "metal/device.hpp"

namespace macinfer::experts {

struct StoreConfig {
    std::uint64_t pool_bytes = 0; // RAM for expert slots; the slot count is pool_bytes / slot size
    // Slots that prefetch() always leaves free or evictable, so that its guesses can never
    // take the slots that the next acquire() needs. Set it to the experts of one step.
    int prefetch_reserve = 0;
    std::uint64_t max_buffer_bytes = 0; // passed to SlotPool::create
    // Passed to SlotPool::create: the size of the blocks that shrink() gives back (ADR-056).
    // 0: buffers as large as max_buffer_bytes allows.
    std::uint64_t block_bytes = 0;
    ReaderConfig reader;
    CachePolicyConfig policy;
};

struct StoreStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t prefetches = 0;         // reads started by prefetch()
    std::uint64_t prefetch_hits = 0;      // acquire() found an expert that a prefetch loaded
    std::uint64_t prefetch_waste = 0;     // prefetched experts evicted before any use
    std::uint64_t promotions = 0;         // queued prefetches that acquire() moved to the front
    std::uint64_t prefetch_cancelled = 0; // wrong guesses dropped before their reads ran
    std::uint64_t evictions = 0;
    std::uint64_t shrinks = 0; // buffers given back to macOS
    double wait_seconds = 0;   // time acquire() waited for reads
    ReaderStats reader;
};

// Slots that the store lends out of its cache, next to each other in one buffer of the pool:
// a prompt pass keeps its work buffers there while it runs (ADR-054).
struct SlotLoan {
    int first = -1;
    std::size_t count = 0;
    std::byte* data = nullptr;     // the first slot's bytes, for the CPU
    std::uint64_t gpu_address = 0; // the same bytes for the GPU
};

// The experts of one step after begin_acquire(): each one's slot, and which still load.
struct Acquisition {
    int layer = -1;
    std::vector<int> experts{};
    std::vector<int> slots{};
    std::vector<bool> loading{}; // not ready yet: wait_any() clears them
    std::uint64_t use_until = 0;
    bool done() const { return std::ranges::find(loading, true) == loading.end(); }
};

// What one acquire() call did, for the profile file (design doc: Profiling, "SSD bytes and
// wait" and "Hits and misses", per layer).
struct AcquireInfo {
    int hits = 0;                 // experts already resident, or already loading
    int misses = 0;               // reads that this call started
    int prefetch_hits = 0;        // hits that a prefetch loaded
    double wait_seconds = 0;      // time waiting for reads: this call's and running prefetches
    std::uint64_t read_bytes = 0; // bytes of the reads that this call started
};

class ExpertStore {
public:
    // dir holds experts.json and experts.bin, as the repack tool writes them.
    static Result<std::unique_ptr<ExpertStore>>
    open(const metal::Device& device, const std::filesystem::path& dir, StoreConfig config);
    ~ExpertStore();

    // Returns the slot of each expert, in the same order as experts. With info, also says
    // what this call did.
    Result<std::vector<int>> acquire(int layer, std::span<const int> experts,
                                     std::uint64_t use_until, std::uint64_t completed_value,
                                     AcquireInfo* info = nullptr);

    // acquire() in two halves. begin_acquire() fills info except wait_seconds; wait_any()
    // returns the positions in acquisition.experts that became ready, at least one, and
    // nothing when all are ready already. It fails when a read failed. With cancel_guesses
    // false, it keeps the layer's other guesses: a prompt pass acquires a layer's experts in
    // chunks, and its guesses for the later chunks are not wrong (ADR-053).
    Result<Acquisition> begin_acquire(int layer, std::span<const int> experts,
                                      std::uint64_t use_until, std::uint64_t completed_value,
                                      AcquireInfo* info = nullptr, bool cancel_guesses = true);
    Result<std::vector<std::size_t>> wait_any(Acquisition& acquisition,
                                              double* waited_seconds = nullptr);

    // Starts reads for experts that are not resident. Skips an expert when no slot can be
    // freed without evicting an expert in use. It can run while an acquisition is open: the
    // GPU runner guesses the next layer while the reads of this layer still run.
    void prefetch(int layer, std::span<const int> experts, std::uint64_t completed_value);

    // Takes `count` slots that lie next to each other in one buffer of the pool out of the
    // cache, and evicts their experts (ADR-054). Only slots that no read fills and no command
    // buffer reads any more (completed_value) qualify. Of the runs that qualify, it takes the
    // one whose experts have the lowest scores. Returns nothing when no run qualifies or an
    // acquisition is open. While lent, the slots hold no expert: acquire() and prefetch()
    // never pick them.
    std::optional<SlotLoan> lend(std::size_t count, std::uint64_t completed_value);
    // Gives the slots back to the cache, empty. The GPU must be done with them.
    void take_back(const SlotLoan& loan);
    std::size_t lent_count() const;

    // Gives one buffer of the pool back to macOS, so that other apps get its memory
    // (ADR-056). Its experts leave the cache and its slots are gone for good. Only a buffer
    // whose slots no read fills, no command buffer reads any more (completed_value) and no
    // loan holds qualifies. Of those, it takes the one whose experts have the lowest scores
    // per slot. Returns the bytes freed, or nothing when no buffer qualifies, an acquisition
    // is open, or the pool would keep fewer than min_slots live slots.
    std::optional<std::uint64_t> shrink(std::uint64_t completed_value, std::size_t min_slots);

    // Call once per generated token, after its last layer.
    void end_token();

    // Loads the experts with the highest saved scores, as far as the quotas allow.
    Status warm_start(const std::filesystem::path& scores_path, std::uint64_t completed_value);
    Status save_scores(const std::filesystem::path& scores_path) const;

    const SlotPool& pool() const { return pool_; }
    SlotPool& pool() { return pool_; }
    const ExpertIndex& index() const { return index_; }
    // The reader, for tests and benchmarks: its statistics, and resume() after a paused start.
    Reader& reader() { return *reader_; }
    const CachePolicy& policy() const { return policy_; }
    StoreStats stats() const;
    // True while a read fills the slot of the expert. For tests: a read can end before
    // wait_any() takes the expert.
    bool is_loading(ExpertId id) const;
    // For each expert of the layer: true when it is in a slot, loaded or loading. Cache-aware
    // routing gives these experts a bonus (ADR-057).
    std::vector<bool> cached(int layer) const;

private:
    ExpertStore(ExpertIndex index, SlotPool pool, std::unique_ptr<Reader> reader,
                StoreConfig config);

    // Places one missing expert into a slot and starts its read. Needs mutex_ held.
    Status start_load(ExpertId id, bool is_prefetch, std::uint64_t completed_value);
    // True when a read into some slot still runs. Needs mutex_ held.
    bool any_loading() const;

    ExpertIndex index_;
    SlotPool pool_;
    ExpertTable table_;
    CachePolicy policy_;
    std::unique_ptr<Reader> reader_;

    mutable std::mutex mutex_;
    std::condition_variable loaded_;
    std::vector<Status> slot_errors_;           // the read error of each slot, if any
    std::vector<Reader::RequestId> slot_reads_; // the read that fills each slot
    StoreStats stats_;
    int prefetch_reserve_ = 0;
    std::size_t loading_count_ = 0; // slots with an active read in flight
    bool open_ = false;             // between begin_acquire() and the wait_any() that ends it
};

} // namespace macinfer::experts
