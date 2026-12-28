#include "experts/expert_store.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>

#include "core/trace.hpp"

namespace macinfer::experts {

Result<std::unique_ptr<ExpertStore>> ExpertStore::open(const metal::Device& device,
                                                       const std::filesystem::path& dir,
                                                       StoreConfig config) {
    auto index = read_expert_index(dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    const std::uint64_t slot_size = index->slot_size();
    const std::size_t num_slots = SlotPool::slots_for_budget(config.pool_bytes, slot_size);
    if (num_slots < index->layers.size()) {
        return fail(ErrorCode::OutOfMemory,
                    "a pool of {} bytes holds {} slots of {} bytes; {} layers need at least one "
                    "slot each",
                    config.pool_bytes, num_slots, slot_size, index->layers.size());
    }
    auto pool =
        SlotPool::create(device, slot_size, num_slots, config.max_buffer_bytes, config.block_bytes);
    if (!pool) {
        return forward_error(pool);
    }
    constexpr std::size_t kDefaultChunkBytes = std::size_t{4} * 1024 * 1024;
    constexpr std::size_t kMinAdaptiveChunk = std::size_t{256} * 1024;
    constexpr std::size_t kPageAlign = 16384;
    if (config.reader.chunk_bytes == kDefaultChunkBytes && config.reader.threads > 1 &&
        slot_size > kMinAdaptiveChunk) {
        const auto threads = static_cast<std::size_t>(config.reader.threads);
        const std::size_t target = (static_cast<std::size_t>(slot_size) + threads - 1) / threads;
        const std::size_t aligned = (target + kPageAlign - 1) / kPageAlign * kPageAlign;
        config.reader.chunk_bytes = std::clamp(aligned, kMinAdaptiveChunk, kDefaultChunkBytes);
    }
    auto reader = Reader::open(dir / index->data_file, config.reader);
    if (!reader) {
        return forward_error(reader);
    }
    return std::unique_ptr<ExpertStore>(
        new ExpertStore(std::move(*index), std::move(*pool), std::move(*reader), config));
}

ExpertStore::ExpertStore(ExpertIndex index, SlotPool pool, std::unique_ptr<Reader> reader,
                         StoreConfig config)
    : index_(std::move(index)), pool_(std::move(pool)), table_(index_, pool_.num_slots()),
      policy_(static_cast<int>(index_.layers.size()), pool_.num_slots(), config.policy),
      reader_(std::move(reader)), slot_errors_(pool_.num_slots()), slot_reads_(pool_.num_slots()),
      prefetch_reserve_(config.prefetch_reserve) {}

ExpertStore::~ExpertStore() {
    // Stop the reader first: its callbacks touch the table and the lock of this object.
    reader_.reset();
}

Status ExpertStore::start_load(ExpertId id, bool is_prefetch, std::uint64_t completed_value) {
    const auto choice = policy_.choose_slot(table_, id.layer, completed_value);
    if (!choice) {
        return fail(ErrorCode::OutOfMemory,
                    "no slot for layer {} expert {}: every candidate is loading or in use. "
                    "The pool is too small for the experts one step needs.",
                    id.layer, id.expert);
    }
    if (choice->victim) {
        if (table_.at(*choice->victim).prefetched) {
            stats_.prefetch_waste += 1;
        }
        stats_.evictions += 1;
        table_.release(choice->slot);
    }
    table_.assign(choice->slot, id);
    ExpertEntry& entry = table_.at(id);
    // The loading flag keeps the slot safe while the read runs. A step that needs the expert
    // marks it in use in begin_acquire(), and the mark outlives the read.
    entry.loading = true;
    entry.prefetched = is_prefetch;
    entry.in_use_until = 0;
    loading_count_ += 1;
    slot_errors_[static_cast<std::size_t>(choice->slot)] = Status{};

    const int slot = choice->slot;
    const std::span<std::byte> target(pool_.data(slot), entry.size_bytes);
    // A guess waits behind every read that a step needs (reader.hpp, "Two priorities").
    slot_reads_[static_cast<std::size_t>(slot)] = reader_->submit(
        entry.file_offset, target,
        [this, id, slot](const Status& status) {
            {
                const std::scoped_lock lock(mutex_);
                ExpertEntry& done = table_.at(id);
                assert(done.loading && loading_count_ > 0);
                done.loading = false;
                loading_count_ -= 1;
                slot_errors_[static_cast<std::size_t>(slot)] = status;
            }
            loaded_.notify_all();
        },
        is_prefetch ? ReadPriority::Prefetch : ReadPriority::Demand);
    return {};
}

Result<std::vector<int>> ExpertStore::acquire(int layer, std::span<const int> experts,
                                              std::uint64_t use_until,
                                              std::uint64_t completed_value, AcquireInfo* info) {
    auto acquisition = begin_acquire(layer, experts, use_until, completed_value, info);
    if (!acquisition) {
        return forward_error(acquisition);
    }
    double waited = 0;
    while (!acquisition->done()) {
        double seconds = 0;
        if (auto ready = wait_any(*acquisition, &seconds); !ready) {
            return forward_error(ready);
        }
        waited += seconds;
    }
    if (info != nullptr) {
        info->wait_seconds = waited;
    }
    return acquisition->slots;
}

Result<Acquisition> ExpertStore::begin_acquire(int layer, std::span<const int> experts,
                                               std::uint64_t use_until,
                                               std::uint64_t completed_value, AcquireInfo* info,
                                               bool cancel_guesses) {
    if (layer < 0 || layer >= table_.num_layers()) {
        return fail(ErrorCode::InvalidArgument, "layer {} does not exist", layer);
    }
    std::unique_lock lock(mutex_);
    if (open_) {
        return fail(ErrorCode::InvalidArgument,
                    "layer {}: the previous acquisition still has experts loading", layer);
    }
    AcquireInfo call;
    {
        const trace::Interval policy(trace::Phase::CachePolicy);
        // Pass 1: mark the hits in use first, the ones still loading too. Then neither a miss
        // of this step nor a guess during its reads can evict an expert that the step needs.
        // The mark holds until the timeline passes use_until.
        for (const int expert : experts) {
            if (expert < 0 || expert >= table_.num_experts(layer)) {
                return fail(ErrorCode::InvalidArgument, "layer {} has no expert {}", layer, expert);
            }
            ExpertEntry& entry = table_.at({layer, expert});
            const bool hit = entry.slot >= 0;
            policy_.record_lookup(table_, {layer, expert}, hit);
            if (hit) {
                stats_.hits += 1;
                call.hits += 1;
                if (entry.prefetched) {
                    stats_.prefetch_hits += 1;
                    call.prefetch_hits += 1;
                    // A guess that this step needs must not wait behind other guesses.
                    if (entry.loading &&
                        reader_->promote(slot_reads_[static_cast<std::size_t>(entry.slot)])) {
                        stats_.promotions += 1;
                    }
                    entry.prefetched = false;
                }
                entry.in_use_until = std::max(entry.in_use_until, use_until);
            }
        }
        // Pass 2: the layer's guesses that pass 1 did not take are wrong for this step.
        // Cancel those whose reads have not started, so that the SSD time goes to reads
        // that steps need, and give their slots back for the misses below (ADR-008).
        // A guess whose read is running stays: the read writes into its slot.
        // Walk backwards over the layer's resident list because release() swaps with back.
        if (cancel_guesses && loading_count_ > 0) {
            for (std::size_t i = table_.resident_experts(layer).size(); i-- > 0;) {
                const int expert = table_.resident_experts(layer)[i];
                const ExpertEntry& entry = table_.at({layer, expert});
                if (entry.prefetched && entry.loading &&
                    reader_->cancel(slot_reads_[static_cast<std::size_t>(entry.slot)])) {
                    assert(loading_count_ > 0);
                    loading_count_ -= 1;
                    table_.release(entry.slot);
                    stats_.prefetch_cancelled += 1;
                }
            }
        }
        // Pass 3: start the reads of the misses. When no slot is free or evictable but some
        // reads still run, a miss waits for one of them to end and tries again: a guess that
        // nothing uses can leave once its read is done. A prompt pass needs this, because the
        // guesses for its later chunks can fill the cache (ADR-054). Only slots that command
        // buffers still read make the miss fail.
        for (const int expert : experts) {
            if (table_.at({layer, expert}).slot < 0) {
                stats_.misses += 1;
                call.misses += 1;
                call.read_bytes += table_.at({layer, expert}).size_bytes;
                auto started = start_load({layer, expert}, false, completed_value);
                while (!started && any_loading()) {
                    loaded_.wait(lock);
                    started = start_load({layer, expert}, false, completed_value);
                }
                if (!started) {
                    return forward_error(started);
                }
                table_.at({layer, expert}).in_use_until = use_until;
            }
        }
    }

    Acquisition acquisition{.layer = layer,
                            .experts = {experts.begin(), experts.end()},
                            .slots = {},
                            .loading = {},
                            .use_until = use_until};
    acquisition.slots.reserve(experts.size());
    acquisition.loading.reserve(experts.size());
    for (const int expert : experts) {
        const ExpertEntry& entry = table_.at({layer, expert});
        if (!entry.loading) {
            // A resident expert can hold a failed read: a guess whose read failed.
            if (auto& error = slot_errors_[static_cast<std::size_t>(entry.slot)]; !error) {
                const Error failure = error.error();
                table_.release(entry.slot);
                return std::unexpected(failure);
            }
        }
        acquisition.slots.push_back(entry.slot);
        acquisition.loading.push_back(entry.loading);
    }
    open_ = !acquisition.done();
    if (info != nullptr) {
        *info = call;
    }
    return acquisition;
}

Result<std::vector<std::size_t>> ExpertStore::wait_any(Acquisition& acquisition,
                                                       double* waited_seconds) {
    std::unique_lock lock(mutex_);
    std::vector<std::size_t> ready;
    if (acquisition.done()) {
        return ready;
    }
    const auto is_ready = [&](std::size_t p) {
        return acquisition.loading[p] &&
               !table_.at({acquisition.layer, acquisition.experts[p]}).loading;
    };
    const auto wait_start = std::chrono::steady_clock::now();
    {
        const trace::Interval waiting(trace::Phase::ExpertWait);
        loaded_.wait(lock, [&] {
            ready.reserve(acquisition.loading.size());
            for (std::size_t p = 0; p < acquisition.loading.size(); ++p) {
                if (is_ready(p)) {
                    return true;
                }
            }
            return false;
        });
    }
    const std::chrono::duration<double> waited = std::chrono::steady_clock::now() - wait_start;
    stats_.wait_seconds += waited.count();
    if (waited_seconds != nullptr) {
        *waited_seconds = waited.count();
    }
    ready.reserve(acquisition.loading.size());
    for (std::size_t p = 0; p < acquisition.loading.size(); ++p) {
        if (!is_ready(p)) {
            continue;
        }
        ExpertEntry& entry = table_.at({acquisition.layer, acquisition.experts[p]});
        const auto slot = entry.slot;
        if (auto& error = slot_errors_[static_cast<std::size_t>(slot)]; !error) {
            const Error failure = error.error();
            table_.release(slot);
            open_ = false;
            return std::unexpected(failure);
        }
        entry.prefetched = false;
        acquisition.loading[p] = false;
        ready.push_back(p);
    }
    open_ = !acquisition.done();
    return ready;
}

void ExpertStore::prefetch(int layer, std::span<const int> experts, std::uint64_t completed_value) {
    if (layer < 0 || layer >= table_.num_layers()) {
        return;
    }
    const std::scoped_lock lock(mutex_);
    // Slots that a read could take now: free, or holding an expert that no command buffer
    // still reads. A loading slot is neither until its read ends. The experts of an open
    // acquisition are in use, so a guess can run while they load and never evicts them.
    // Stop as soon as enough slots are available to cover the reserve plus every guess.
    std::size_t available = table_.free_count();
    const std::size_t needed = static_cast<std::size_t>(prefetch_reserve_) + experts.size();
    for (std::size_t slot = 0; available < needed && slot < table_.num_slots(); ++slot) {
        const auto owner = table_.owner(static_cast<int>(slot));
        if (owner && CachePolicy::evictable(table_.at(*owner), completed_value)) {
            ++available;
        }
    }
    for (const int expert : experts) {
        if (expert < 0 || expert >= table_.num_experts(layer) ||
            table_.at({layer, expert}).slot >= 0) {
            continue;
        }
        // A prefetch is a guess. It never takes the reserve that the next acquire() needs,
        // and when no slot is free to take, it skips the expert.
        if (available <= static_cast<std::size_t>(prefetch_reserve_)) {
            break;
        }
        if (start_load({layer, expert}, true, completed_value)) {
            stats_.prefetches += 1;
            --available;
        }
    }
}

bool ExpertStore::any_loading() const {
    return loading_count_ > 0;
}

std::optional<SlotLoan> ExpertStore::lend(std::size_t count, std::uint64_t completed_value) {
    const std::scoped_lock lock(mutex_);
    if (open_ || count == 0 || count > table_.num_slots()) {
        return std::nullopt;
    }
    // Per buffer of the pool, a window of `count` slots slides over it. A slot qualifies when
    // it is free, or holds an expert that can leave now. The window's cost is the sum of its
    // experts' scores, so the run that evicts the least used experts wins.
    const auto qualifies = [&](int slot) {
        if (table_.lent(slot) || table_.retired(slot)) {
            return false;
        }
        const auto owner = table_.owner(slot);
        return !owner || CachePolicy::evictable(table_.at(*owner), completed_value);
    };
    const auto cost = [&](int slot) {
        const auto owner = table_.owner(slot);
        return owner ? static_cast<double>(table_.at(*owner).score) + 1.0 : 0.0;
    };
    const std::size_t per_buffer = pool_.slots_per_buffer();
    std::optional<int> best;
    double best_cost = 0.0;
    for (std::size_t base = 0; base < table_.num_slots(); base += per_buffer) {
        const std::size_t end = std::min(table_.num_slots(), base + per_buffer);
        std::size_t run = 0; // qualifying slots that end at the current one
        double window = 0.0;
        for (std::size_t slot = base; slot < end; ++slot) {
            const int s = static_cast<int>(slot);
            if (!qualifies(s)) {
                run = 0;
                window = 0.0;
                continue;
            }
            run += 1;
            window += cost(s);
            if (run > count) {
                window -= cost(static_cast<int>(slot - count));
                run = count;
            }
            if (run == count && (!best || window < best_cost)) {
                best = static_cast<int>(slot + 1 - count);
                best_cost = window;
            }
        }
    }
    if (!best) {
        return std::nullopt;
    }
    for (int slot = *best; slot < *best + static_cast<int>(count); ++slot) {
        if (const auto owner = table_.owner(slot)) {
            if (table_.at(*owner).prefetched) {
                stats_.prefetch_waste += 1;
            }
            stats_.evictions += 1;
            table_.release(slot);
        }
        table_.lend(slot);
    }
    return SlotLoan{.first = *best,
                    .count = count,
                    .data = pool_.data(*best),
                    .gpu_address = pool_.gpu_address(*best)};
}

void ExpertStore::take_back(const SlotLoan& loan) {
    const std::scoped_lock lock(mutex_);
    for (int slot = loan.first; slot < loan.first + static_cast<int>(loan.count); ++slot) {
        table_.take_back(slot);
    }
}

std::optional<std::uint64_t> ExpertStore::shrink(std::uint64_t completed_value,
                                                 std::size_t min_slots) {
    const std::scoped_lock lock(mutex_);
    if (open_) {
        return std::nullopt;
    }
    // A buffer qualifies when each of its slots is free or holds an expert that can leave
    // now. Its cost is the mean score of its experts, so a smaller last buffer competes on
    // equal terms.
    std::optional<std::size_t> best;
    double best_cost = 0.0;
    for (std::size_t buffer = 0; buffer < pool_.buffer_count(); ++buffer) {
        if (!pool_.live(buffer) || pool_.live_slots() < min_slots + pool_.slots_in(buffer)) {
            continue;
        }
        const auto first = static_cast<int>(pool_.first_slot(buffer));
        const int end = first + static_cast<int>(pool_.slots_in(buffer));
        bool qualifies = true;
        double cost = 0.0;
        for (int slot = first; slot < end && qualifies; ++slot) {
            if (table_.lent(slot)) {
                qualifies = false;
            } else if (const auto owner = table_.owner(slot)) {
                const ExpertEntry& entry = table_.at(*owner);
                qualifies = CachePolicy::evictable(entry, completed_value);
                cost += static_cast<double>(entry.score) + 1.0;
            }
        }
        cost /= static_cast<double>(end - first);
        if (qualifies && (!best || cost < best_cost)) {
            best = buffer;
            best_cost = cost;
        }
    }
    if (!best) {
        return std::nullopt;
    }
    const auto first = static_cast<int>(pool_.first_slot(*best));
    const int end = first + static_cast<int>(pool_.slots_in(*best));
    for (int slot = first; slot < end; ++slot) {
        if (const auto owner = table_.owner(slot)) {
            if (table_.at(*owner).prefetched) {
                stats_.prefetch_waste += 1;
            }
            stats_.evictions += 1;
            table_.release(slot);
        }
        table_.retire(slot);
    }
    const std::uint64_t bytes = pool_.slots_in(*best) * pool_.slot_size();
    pool_.give_back(*best);
    stats_.shrinks += 1;
    return bytes;
}

std::size_t ExpertStore::lent_count() const {
    const std::scoped_lock lock(mutex_);
    return table_.lent_count();
}

void ExpertStore::end_token() {
    const std::scoped_lock lock(mutex_);
    policy_.end_token(table_);
}

Status ExpertStore::warm_start(const std::filesystem::path& scores_path,
                               std::uint64_t completed_value) {
    const std::scoped_lock lock(mutex_);
    if (auto loaded = policy_.load_scores(table_, scores_path); !loaded) {
        return forward_error(loaded);
    }
    for (const ExpertId id : policy_.warm_start_order(table_)) {
        if (table_.at(id).slot < 0 && table_.free_count() > 0) {
            if (start_load(id, true, completed_value)) {
                stats_.prefetches += 1;
            }
        }
    }
    return {};
}

Status ExpertStore::save_scores(const std::filesystem::path& scores_path) const {
    const std::scoped_lock lock(mutex_);
    return policy_.save_scores(table_, scores_path);
}

std::vector<bool> ExpertStore::cached(int layer) const {
    const std::scoped_lock lock(mutex_);
    std::vector<bool> out(static_cast<std::size_t>(table_.num_experts(layer)), false);
    for (const int e : table_.resident_experts(layer)) {
        out[static_cast<std::size_t>(e)] = true;
    }
    return out;
}

bool ExpertStore::is_loading(ExpertId id) const {
    const std::scoped_lock lock(mutex_);
    return table_.at(id).loading;
}

StoreStats ExpertStore::stats() const {
    const std::scoped_lock lock(mutex_);
    StoreStats stats = stats_;
    stats.reader = reader_->stats();
    return stats;
}

} // namespace macinfer::experts
