#include "generate/prefix_state.hpp"

#include <algorithm>
#include <utility>

namespace macinfer::generate {
namespace {

std::size_t chunk_count(std::size_t positions, std::size_t chunk) {
    return (positions + chunk - 1) / chunk;
}

std::uint64_t checkpoint_bytes(std::span<const Checkpoint> checkpoints) {
    std::uint64_t bytes = 0;
    for (const Checkpoint& point : checkpoints) {
        bytes += point.rolling.size() + point.logits.size() * sizeof(float);
    }
    return bytes;
}

} // namespace

PrefixState::PrefixState(ModelStep decode, ModelState state, std::function<void()> reset,
                         Options options)
    : decode_(std::move(decode)), state_(std::move(state)), reset_(std::move(reset)),
      options_(options) {
    options_.read_chunk = std::max<std::size_t>(options_.read_chunk, 1);
    options_.chunk = std::max<std::size_t>(options_.chunk, 1);
}

std::vector<StateSlots::Mark> PrefixState::marks(const std::vector<Checkpoint>& checkpoints) {
    std::vector<StateSlots::Mark> out;
    out.reserve(checkpoints.size());
    for (const Checkpoint& point : checkpoints) {
        out.push_back({.position = point.position, .logits = !point.logits.empty()});
    }
    return out;
}

PrefixState::Plan PrefixState::plan(std::span<const std::int32_t> held,
                                    std::span<const StateSlots::Mark> marks,
                                    std::span<const std::int32_t> prompt) {
    const auto [held_end, prompt_end] = std::ranges::mismatch(held, prompt);
    const auto common = static_cast<std::size_t>(prompt_end - prompt.begin());
    if (held_end == held.end() && common < prompt.size()) {
        return {.reused = common, .extends = true};
    }
    // The conversation holds tokens that the prompt does not have, or the prompt ends inside
    // them. The best case is a checkpoint at the prompt's end that has the last logits: a retry.
    if (common == prompt.size()) {
        for (std::size_t i = 0; i < marks.size(); ++i) {
            if (marks[i].position == prompt.size() && marks[i].logits) {
                return {.reused = prompt.size(), .checkpoint = i, .retry = true};
            }
        }
    }
    // Else the last checkpoint inside the common part, before the prompt's last token: the
    // model must read that token again to get its logits.
    const std::size_t limit = std::min(common, prompt.size() - 1);
    for (std::size_t i = marks.size(); i-- > 0;) {
        if (marks[i].position <= limit) {
            return {.reused = marks[i].position, .checkpoint = i};
        }
    }
    return {};
}

Result<PrefixState::Start> PrefixState::start(std::span<const std::int32_t> prompt) {
    if (prompt.empty()) {
        return fail(ErrorCode::InvalidArgument, "the prompt is empty");
    }
    const Plan live = plan(tokens_, marks(checkpoints_), prompt);
    const Plan parked =
        parked_ ? plan(parked_->tokens, marks(parked_->checkpoints), prompt) : Plan{};
    std::optional<std::uint64_t> best_slot;
    Plan slot_plan;
    if (options_.slots != nullptr && can_set_aside()) {
        // Among equal slots, the most recently used one.
        std::uint64_t best_used = 0;
        for (const StateSlots::Slot& slot : options_.slots->slots()) {
            if (!options_.slots->fits(slot)) {
                continue;
            }
            const Plan candidate = plan(slot.tokens, slot.checkpoints, prompt);
            if (candidate.reused > slot_plan.reused ||
                (best_slot && candidate.reused == slot_plan.reused && slot.used > best_used)) {
                best_slot = slot.id;
                best_used = slot.used;
                slot_plan = candidate;
            }
        }
    }

    if (best_slot && slot_plan.reused > std::max(live.reused, parked.reused)) {
        return load(*best_slot, slot_plan, prompt);
    }
    if (parked_ && parked.reused > live.reused) {
        if (auto back = swap(); !back) {
            return forward_error(back);
        }
        auto out = follow(parked, prompt);
        if (out) {
            out->swapped = true;
        }
        return out;
    }
    // A prompt that keeps less than half of the live conversation most likely belongs to
    // another one, for example a title request next to an agent's conversation.
    bool set_aside_now = false;
    if (can_set_aside() && live.reused * 2 < tokens_.size()) {
        set_aside(live);
        set_aside_now = true;
    }
    auto out = follow(live, prompt);
    if (out) {
        out->parked = set_aside_now && parked_.has_value();
    }
    return out;
}

Result<PrefixState::Start> PrefixState::follow(const Plan& plan,
                                               std::span<const std::int32_t> prompt) {
    if (plan.extends) {
        return Start{.reused = tokens_.size()};
    }
    if (plan.checkpoint) {
        if (auto back = go_back(*plan.checkpoint); !back) {
            return forward_error(back);
        }
        if (plan.retry) {
            return Start{.reused = prompt.size(), .logits = checkpoints_.back().logits};
        }
        return Start{.reused = tokens_.size()};
    }
    restart();
    return Start{};
}

Result<std::span<const float>> PrefixState::read_prompt(std::span<const std::int32_t> prompt,
                                                        std::size_t base,
                                                        const std::function<bool()>& cancelled) {
    if (tokens_.size() >= prompt.size() ||
        !std::ranges::equal(tokens_, prompt.first(tokens_.size()))) {
        return fail(ErrorCode::InvalidArgument,
                    "read_prompt() continues a prompt that start() took the model to");
    }
    std::span<const float> logits;
    while (tokens_.size() < prompt.size()) {
        if (cancelled && cancelled()) {
            return std::span<const float>{};
        }
        const std::size_t at = tokens_.size();
        const std::size_t end = std::min(at + options_.read_chunk, prompt.size());
        auto read_piece = read(prompt.subspan(at, end - at));
        if (!read_piece) {
            return forward_error(read_piece);
        }
        logits = *read_piece;
        // The last piece end at or before `base`: the next piece goes past it.
        if (end < prompt.size() && end <= base && base < end + options_.read_chunk) {
            checkpoint();
        }
    }
    checkpoint(logits);
    return logits;
}

Result<std::span<const float>> PrefixState::decode(std::int32_t token) {
    if (auto kept = keep_parked(tokens_.size(), tokens_.size() + 1); !kept) {
        reset();
        return forward_error(kept);
    }
    const std::int32_t one[] = {token};
    auto logits = decode_(one);
    if (!logits) {
        reset();
        return forward_error(logits);
    }
    tokens_.push_back(token);
    return logits;
}

void PrefixState::checkpoint(std::span<const float> logits) {
    if (options_.max_checkpoints == 0 || tokens_.empty() || !state_.save_rolling) {
        return;
    }
    const std::size_t position = tokens_.size();
    if (!checkpoints_.empty() && checkpoints_.back().position == position) {
        if (checkpoints_.back().logits.empty()) {
            checkpoints_.back().logits.assign(logits.begin(), logits.end());
        }
        return;
    }
    if (checkpoints_.size() == options_.max_checkpoints) {
        // The second oldest goes: the oldest is usually the base, which a client that rewrites
        // its history still shares. With room for one, the newest stays.
        const std::size_t drop = checkpoints_.size() >= 2 ? 1 : 0;
        checkpoints_.erase(checkpoints_.begin() + static_cast<std::ptrdiff_t>(drop));
    }
    checkpoints_.push_back({.position = position,
                            .rolling = state_.save_rolling(),
                            .logits = {logits.begin(), logits.end()}});
}

void PrefixState::reset() {
    restart();
    parked_.reset();
}

void PrefixState::save_all() {
    if (!can_set_aside() || options_.slots == nullptr) {
        return;
    }
    if (parked_) {
        spill_parked();
    }
    if (!tokens_.empty()) {
        const std::size_t end = tokens_.size();
        write_slot(tokens_, checkpoints_, state_.save_rolling(), live_slot_,
                   [&](std::size_t k) { return buffer_chunk(k, end); });
    }
}

std::string PrefixState::take_slot_error() {
    return std::exchange(slot_error_, {});
}

std::vector<std::size_t> PrefixState::checkpoint_positions() const {
    std::vector<std::size_t> out;
    out.reserve(checkpoints_.size());
    for (const Checkpoint& point : checkpoints_) {
        out.push_back(point.position);
    }
    return out;
}

std::span<const std::int32_t> PrefixState::parked_tokens() const {
    if (!parked_) {
        return {};
    }
    return parked_->tokens;
}

std::uint64_t PrefixState::parked_bytes() const {
    return parked_ ? parked_->bytes : 0;
}

bool PrefixState::can_set_aside() const {
    return (options_.max_park_bytes > 0 || options_.slots != nullptr) && state_.save_rolling &&
           state_.restore_rolling && state_.entry_bytes && state_.save_entries &&
           state_.restore_entries;
}

void PrefixState::set_aside(const Plan& plan) {
    if (tokens_.empty()) {
        return;
    }
    // The RAM place is for the newest conversation: the one there goes to the SSD.
    if (parked_) {
        spill_parked();
    }
    Parked aside{.tokens = tokens_, .rolling = state_.save_rolling(), .slot = live_slot_};
    // The live conversation keeps the checkpoints up to the one that it goes back to. The
    // conversation that goes aside keeps them all.
    std::vector<Checkpoint> kept;
    if (plan.checkpoint) {
        kept.assign(checkpoints_.begin(),
                    checkpoints_.begin() + static_cast<std::ptrdiff_t>(*plan.checkpoint) + 1);
    }
    aside.checkpoints = std::exchange(checkpoints_, std::move(kept));
    aside.bytes = aside.rolling.size() + checkpoint_bytes(aside.checkpoints);
    if (options_.max_park_bytes > 0 && aside.bytes <= options_.max_park_bytes) {
        parked_ = std::move(aside);
        return;
    }
    // No room in RAM: straight into a slot, while the model's buffers still hold it all.
    const std::size_t end = aside.tokens.size();
    write_slot(aside.tokens, aside.checkpoints, aside.rolling, aside.slot,
               [&](std::size_t k) { return buffer_chunk(k, end); });
}

Status PrefixState::swap() {
    Parked back = std::move(*parked_);
    parked_.reset();
    Parked aside{.tokens = std::exchange(tokens_, {}),
                 .checkpoints = std::exchange(checkpoints_, {}),
                 .rolling = state_.save_rolling(),
                 .slot = std::exchange(live_slot_, {})};
    aside.bytes = aside.rolling.size() + checkpoint_bytes(aside.checkpoints);
    // The parked conversation's copies go back in place. The live conversation's entries
    // there go aside first, as far as it has any.
    const std::size_t live_end = aside.tokens.size();
    const std::size_t back_end = back.tokens.size();
    aside.copies.resize(chunk_count(live_end, options_.chunk));
    for (std::size_t k = 0; k < back.copies.size(); ++k) {
        if (!back.copies[k] || k >= aside.copies.size()) {
            continue;
        }
        auto copy = buffer_chunk(k, live_end);
        if (!copy) {
            reset();
            return forward_error(copy);
        }
        aside.bytes += copy->size();
        aside.copies[k] = std::move(*copy);
    }
    for (std::size_t k = 0; k < back.copies.size(); ++k) {
        if (!back.copies[k]) {
            continue;
        }
        const auto [from, to] = chunk_range(k, back_end);
        if (auto restored = state_.restore_entries(static_cast<std::int64_t>(from),
                                                   static_cast<std::int64_t>(to), *back.copies[k]);
            !restored) {
            reset();
            return restored;
        }
    }
    if (auto restored = state_.restore_rolling(back.rolling, static_cast<std::int64_t>(back_end));
        !restored) {
        reset();
        return restored;
    }
    tokens_ = std::move(back.tokens);
    checkpoints_ = std::move(back.checkpoints);
    live_slot_ = back.slot;
    if (aside.tokens.empty()) {
        return {};
    }
    parked_ = std::move(aside);
    if (parked_->bytes > options_.max_park_bytes) {
        spill_parked();
    }
    return {};
}

PrefixState::Start PrefixState::load(std::uint64_t id, const Plan& plan,
                                     std::span<const std::int32_t> prompt) {
    StateSlots& slots = *options_.slots;
    // Used now, so that the writes below keep it. The live conversation goes aside whole:
    // the slot writes over its entries. If it, or the parked one, came from this slot, it
    // goes into a new slot: a replacement would delete the slot before it loads.
    slots.touch(id);
    if (live_slot_ == id) {
        live_slot_.reset();
    }
    if (parked_ && parked_->slot == id) {
        parked_->slot.reset();
    }
    set_aside(Plan{});
    const auto fallback = [&](const Error& error) {
        slot_error_ = "a slot did not load, so its conversation is read again: " + error.describe();
        slots.remove(id);
        restart();
        return Start{};
    };
    const StateSlots::Slot* slot = slots.find(id);
    if (slot == nullptr) {
        restart();
        return Start{};
    }
    const std::size_t at =
        plan.extends ? slot->tokens.size() : slot->checkpoints[*plan.checkpoint].position;
    const std::size_t count = plan.extends ? slot->checkpoints.size() : *plan.checkpoint + 1;
    const std::vector<std::int32_t> tokens(slot->tokens.begin(),
                                           slot->tokens.begin() + static_cast<std::ptrdiff_t>(at));
    std::vector<Checkpoint> checkpoints;
    for (std::size_t i = 0; i < count; ++i) {
        auto point = slots.read_checkpoint(id, i);
        if (!point) {
            return fallback(point.error());
        }
        checkpoints.push_back(std::move(*point));
    }
    auto rolling = plan.extends ? slots.read_rolling(id)
                                : Result<std::vector<std::byte>>(checkpoints.back().rolling);
    if (!rolling) {
        return fallback(rolling.error());
    }
    // From here the model's buffers change. A parked conversation keeps its entries first.
    restart();
    auto entries = slots.read_entries(
        id, at, [&](std::size_t from, std::size_t to, std::span<const std::byte> bytes) -> Status {
            if (auto kept = keep_parked(from, to); !kept) {
                return kept;
            }
            return state_.restore_entries(static_cast<std::int64_t>(from),
                                          static_cast<std::int64_t>(to), bytes);
        });
    if (!entries) {
        return fallback(entries.error());
    }
    if (auto restored = state_.restore_rolling(*rolling, static_cast<std::int64_t>(at));
        !restored) {
        return fallback(restored.error());
    }
    tokens_ = tokens;
    checkpoints_ = std::move(checkpoints);
    live_slot_ = id;
    Start out{.reused = at, .loaded = true};
    if (plan.retry) {
        out.reused = prompt.size();
        out.logits = checkpoints_.back().logits;
    }
    return out;
}

std::pair<std::size_t, std::size_t> PrefixState::chunk_range(std::size_t k, std::size_t end) const {
    return {k * options_.chunk, std::min((k + 1) * options_.chunk, end)};
}

Result<std::vector<std::byte>> PrefixState::buffer_chunk(std::size_t k, std::size_t end) const {
    const auto [from, to] = chunk_range(k, end);
    std::vector<std::byte> out(
        state_.entry_bytes(static_cast<std::int64_t>(from), static_cast<std::int64_t>(to)));
    if (auto saved = state_.save_entries(static_cast<std::int64_t>(from),
                                         static_cast<std::int64_t>(to), out);
        !saved) {
        return forward_error(saved);
    }
    return out;
}

Status PrefixState::keep_parked(std::size_t from, std::size_t to) {
    if (!parked_) {
        return {};
    }
    Parked& parked = *parked_;
    const std::size_t end = parked.tokens.size();
    to = std::min(to, end);
    if (from >= to) {
        return {}; // past the parked conversation's end
    }
    parked.copies.resize(chunk_count(end, options_.chunk));
    const std::size_t first = from / options_.chunk;
    const std::size_t last = chunk_count(to, options_.chunk);
    std::uint64_t bytes = 0;
    for (std::size_t k = first; k < last; ++k) {
        if (!parked.copies[k]) {
            const auto [a, b] = chunk_range(k, end);
            bytes += state_.entry_bytes(static_cast<std::int64_t>(a), static_cast<std::int64_t>(b));
        }
    }
    if (parked.bytes + bytes > options_.max_park_bytes) {
        spill_parked(); // too big for RAM: it goes to the SSD before the model writes over it
        return {};
    }
    for (std::size_t k = first; k < last; ++k) {
        if (parked.copies[k]) {
            continue;
        }
        auto copy = buffer_chunk(k, end);
        if (!copy) {
            return forward_error(copy);
        }
        parked.bytes += copy->size();
        parked.copies[k] = std::move(*copy);
    }
    return {};
}

void PrefixState::write_slot(
    std::span<const std::int32_t> tokens, std::span<const Checkpoint> checkpoints,
    std::span<const std::byte> rolling, std::optional<std::uint64_t>& slot,
    const std::function<Result<std::vector<std::byte>>(std::size_t k)>& chunks) {
    if (options_.slots == nullptr || tokens.empty()) {
        return;
    }
    StateSlots& slots = *options_.slots;
    std::optional<std::uint64_t> replace;
    if (const StateSlots::Slot* old = slot ? slots.find(*slot) : nullptr; old != nullptr) {
        const std::span<const std::int32_t> held = old->tokens;
        if (tokens.size() <= held.size() && std::ranges::equal(tokens, held.first(tokens.size()))) {
            slots.touch(old->id); // the slot holds all of it already
            return;
        }
        if (held.size() < tokens.size() && std::ranges::equal(held, tokens.first(held.size()))) {
            replace = old->id; // it goes on from the slot: the new slot replaces it
        }
    }
    auto id = slots.save({.tokens = tokens,
                          .checkpoints = checkpoints,
                          .rolling = rolling,
                          .chunk = options_.chunk,
                          .chunk_entries = chunks},
                         replace);
    if (!id) {
        slot_error_ = "a conversation did not go into a slot: " + id.error().describe();
        return;
    }
    slot = *id;
}

void PrefixState::spill_parked() {
    Parked parked = std::move(*parked_);
    parked_.reset();
    const std::size_t end = parked.tokens.size();
    write_slot(parked.tokens, parked.checkpoints, parked.rolling, parked.slot,
               [&](std::size_t k) -> Result<std::vector<std::byte>> {
                   if (k < parked.copies.size() && parked.copies[k]) {
                       return *parked.copies[k];
                   }
                   return buffer_chunk(k, end);
               });
}

Result<std::span<const float>> PrefixState::read(std::span<const std::int32_t> tokens) {
    if (auto kept = keep_parked(tokens_.size(), tokens_.size() + tokens.size()); !kept) {
        reset();
        return forward_error(kept);
    }
    auto logits = state_.read(tokens);
    if (!logits) {
        reset();
        return forward_error(logits);
    }
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    return logits;
}

Status PrefixState::go_back(std::size_t index) {
    const Checkpoint& point = checkpoints_[index];
    if (auto restored =
            state_.restore_rolling(point.rolling, static_cast<std::int64_t>(point.position));
        !restored) {
        reset();
        return restored;
    }
    // The model writes after this point next, over the entries of later checkpoints.
    tokens_.resize(point.position);
    checkpoints_.erase(checkpoints_.begin() + static_cast<std::ptrdiff_t>(index) + 1,
                       checkpoints_.end());
    return {};
}

void PrefixState::restart() {
    reset_();
    tokens_.clear();
    checkpoints_.clear();
    live_slot_.reset();
}

} // namespace macinfer::generate
