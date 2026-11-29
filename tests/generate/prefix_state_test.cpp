// Tests for PrefixState (generate/prefix_state.hpp) with a fake model whose state copies
// behave like DeepSeek-V4's on a small scale. The main test sends random requests (new
// prompts, longer prompts, retries, changed last messages, rewritten histories, other
// conversations and returns to them), cancels some and makes some reads fail. After every
// request the model's state must hold exactly the request's tokens: a wrong restore, a
// checkpoint that outlived its entries or a parked conversation that lost one shows up there.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>

#include "generate/prefix_state.hpp"
#include "test_support.hpp"

namespace macinfer::generate {
namespace {

// The fake model. Like DeepSeek-V4 it has two parts of state:
//   - entries: block k holds the tokens at positions [k * kRatio, (k + 1) * kRatio). The model
//     writes a block once, when it reads the block's last token.
//   - the rolling state: the position, the open block, and a ring of the last kWindow tokens.
// Like the real runner, a restore of the rolling state and a reset write no entries. The old
// entries after the position stay until a read writes over them, and the state reads them
// as its own: a stale entry shows up in sequence() as another conversation's tokens.
class BlockModel {
public:
    static constexpr std::size_t kRatio = 4;
    static constexpr std::size_t kWindow = 6;

    std::size_t reads = 0;        // the read calls
    std::size_t read_tokens = 0;  // the tokens that those calls read
    std::size_t entry_copies = 0; // the save_entries calls
    int fail_in = -1;             // the read fails after this many more tokens; -1: never

    ModelStep decode() {
        return [this](std::span<const std::int32_t> tokens) { return step(tokens); };
    }
    ModelState state() {
        ModelState out;
        out.read = [this](std::span<const std::int32_t> tokens) {
            ++reads;
            read_tokens += tokens.size();
            return step(tokens);
        };
        out.position = [this] { return rolling_.position; };
        out.save_rolling = [this] {
            std::vector<std::byte> bytes(sizeof(Rolling));
            std::memcpy(bytes.data(), &rolling_, sizeof(Rolling));
            return bytes;
        };
        out.restore_rolling = [this](std::span<const std::byte> bytes,
                                     std::int64_t position) -> Status {
            if (bytes.size() != sizeof(Rolling)) {
                return fail(ErrorCode::InvalidArgument, "not a rolling state of this model");
            }
            std::memcpy(&rolling_, bytes.data(), sizeof(Rolling));
            if (rolling_.position != position) {
                return fail(ErrorCode::InvalidArgument, "the position does not match");
            }
            return {};
        };
        // Blocks from / kRatio up to to / kRatio, as in GpuRunner::entry_bytes().
        out.entry_bytes = [](std::int64_t from, std::int64_t to) {
            constexpr auto ratio = static_cast<std::int64_t>(kRatio);
            return static_cast<std::uint64_t>(to / ratio - from / ratio) * sizeof(Block);
        };
        out.save_entries = [this](std::int64_t from, std::int64_t to,
                                  std::span<std::byte> bytes) -> Status {
            const auto [first, count] = blocks(from, to, bytes.size());
            if (count == SIZE_MAX) {
                return fail(ErrorCode::InvalidArgument, "save_entries: the wrong size");
            }
            entries_.resize(std::max(entries_.size(), first + count));
            std::memcpy(bytes.data(), entries_.data() + first, bytes.size());
            ++entry_copies;
            return {};
        };
        out.restore_entries = [this](std::int64_t from, std::int64_t to,
                                     std::span<const std::byte> bytes) -> Status {
            const auto [first, count] = blocks(from, to, bytes.size());
            if (count == SIZE_MAX) {
                return fail(ErrorCode::InvalidArgument, "restore_entries: the wrong size");
            }
            entries_.resize(std::max(entries_.size(), first + count));
            std::memcpy(entries_.data() + first, bytes.data(), bytes.size());
            return {};
        };
        return out;
    }
    void reset() { rolling_ = {}; }

    // The sequence that the state holds: the closed blocks, then the open block. A ring that
    // does not match it gives a -1 at the end.
    std::vector<std::int32_t> sequence() const {
        const auto position = static_cast<std::size_t>(rolling_.position);
        std::vector<std::int32_t> out;
        for (std::size_t p = 0; p < position; ++p) {
            const std::size_t block = p / kRatio;
            const bool closed = block < position / kRatio;
            out.push_back(closed ? entries_.at(block)[p % kRatio] : rolling_.open[p % kRatio]);
        }
        for (std::size_t p = position - std::min(position, kWindow); p < position; ++p) {
            if (rolling_.ring[p % kWindow] != out[p]) {
                out.push_back(-1);
                break;
            }
        }
        return out;
    }
    // The "logits" of a state that holds `tokens`: a hash of them, and their count.
    static std::vector<float> logits_of(std::span<const std::int32_t> tokens) {
        std::uint32_t hash = 2166136261U;
        for (const std::int32_t token : tokens) {
            hash = (hash ^ static_cast<std::uint32_t>(token)) * 16777619U;
        }
        return {static_cast<float>(hash & 0xFFFFU), static_cast<float>(tokens.size())};
    }

private:
    using Block = std::array<std::int32_t, kRatio>;
    struct Rolling {
        std::int64_t position = 0;
        std::array<std::int32_t, kRatio> open{};
        std::array<std::int32_t, kWindow> ring{};
    };

    Result<std::span<const float>> step(std::span<const std::int32_t> tokens) {
        for (const std::int32_t token : tokens) {
            if (fail_in == 0) {
                fail_in = -1;
                return fail(ErrorCode::Metal, "the fake read fails");
            }
            if (fail_in > 0) {
                --fail_in;
            }
            const auto p = static_cast<std::size_t>(rolling_.position);
            rolling_.open[p % kRatio] = token;
            rolling_.ring[p % kWindow] = token;
            if (p % kRatio == kRatio - 1) {
                entries_.resize(std::max(entries_.size(), p / kRatio + 1));
                entries_[p / kRatio] = rolling_.open;
            }
            ++rolling_.position;
        }
        logits_ = logits_of(sequence());
        return std::span<const float>(logits_);
    }
    // The first block and the count of a copy of [from, to), or a count of SIZE_MAX when the
    // copy has the wrong size.
    static std::pair<std::size_t, std::size_t> blocks(std::int64_t from, std::int64_t to,
                                                      std::size_t bytes) {
        const auto first = static_cast<std::size_t>(from) / kRatio;
        const auto count = static_cast<std::size_t>(to) / kRatio - first;
        return {first, from <= to && bytes == count * sizeof(Block) ? count : SIZE_MAX};
    }

    Rolling rolling_;
    std::vector<Block> entries_;
    std::vector<float> logits_;
};

PrefixState make_state(BlockModel& model, std::size_t max_checkpoints, std::size_t read_chunk = 5,
                       std::uint64_t park_bytes = 0, std::size_t chunk = 3,
                       StateSlots* slots = nullptr) {
    return PrefixState(model.decode(), model.state(), [&model] { model.reset(); },
                       {.max_checkpoints = max_checkpoints,
                        .read_chunk = read_chunk,
                        .max_park_bytes = park_bytes,
                        .chunk = chunk,
                        .slots = slots});
}

std::vector<std::int32_t> join(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
    std::vector<std::int32_t> out(a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

const auto kNever = [] { return false; };

// The whole flow of one request: start, read, generate, and the answer's checkpoint.
struct Served {
    PrefixState::Start start;
    std::vector<std::int32_t> held; // what the state holds after the answer
};
Served serve(PrefixState& state, BlockModel& model, std::span<const std::int32_t> prompt,
             std::size_t base, std::span<const std::int32_t> answer) {
    auto start = state.start(prompt);
    EXPECT_TRUE(start);
    if (start->logits.empty()) {
        auto read = state.read_prompt(prompt, base, kNever);
        EXPECT_TRUE(read && !read->empty());
    }
    for (const std::int32_t token : answer) {
        EXPECT_TRUE(state.decode(token));
    }
    if (!answer.empty()) {
        state.checkpoint();
    }
    EXPECT_EQ(model.sequence(),
              std::vector<std::int32_t>(state.tokens().begin(), state.tokens().end()));
    return {*start, {state.tokens().begin(), state.tokens().end()}};
}

// A retried request finds the prompt's end with its logits: no reading at all.
TEST(PrefixState, ARetryNeedsNoReading) {
    BlockModel model;
    auto state = make_state(model, 4);
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    (void)serve(state, model, prompt, 0, std::vector<std::int32_t>{20, 21, 22});
    const std::size_t reads = model.reads;

    auto again = state.start(prompt);
    ASSERT_TRUE(again);
    EXPECT_EQ(again->reused, prompt.size());
    EXPECT_EQ(std::vector<float>(again->logits.begin(), again->logits.end()),
              BlockModel::logits_of(prompt));
    EXPECT_EQ(model.reads, reads);
    EXPECT_EQ(model.sequence(), prompt);
    // The answer's checkpoint lay after the prompt: the next answer writes over it.
    EXPECT_EQ(state.checkpoint_positions(), (std::vector<std::size_t>{prompt.size()}));
}

// The client changes its last message: the model goes back to the end of its last answer,
// not to the start, and reads only the new message.
TEST(PrefixState, AChangedLastMessageGoesBackToTheAnswersEnd) {
    BlockModel model;
    auto state = make_state(model, 4);
    const std::vector<std::int32_t> first = {1, 2, 3, 4, 5, 6, 7};
    const auto turn = serve(state, model, first, 0, std::vector<std::int32_t>{30, 31, 32, 33});
    // The answer's last token is not read yet: the next prompt starts with it.
    const auto asked = join(turn.held, std::vector<std::int32_t>{40, 41, 42, 43, 44, 45});
    (void)serve(state, model, asked, 0, std::vector<std::int32_t>{50, 51});

    const auto changed = join(turn.held, std::vector<std::int32_t>{60, 61});
    const std::size_t before = model.read_tokens;
    auto start = state.start(changed);
    ASSERT_TRUE(start);
    EXPECT_EQ(start->reused, turn.held.size());
    auto read = state.read_prompt(changed, 0, kNever);
    ASSERT_TRUE(read);
    EXPECT_EQ(model.read_tokens - before, 2U);
    EXPECT_EQ(model.sequence(), changed);
    EXPECT_EQ(std::vector<float>(read->begin(), read->end()), BlockModel::logits_of(changed));
}

// A client that rewrites the history (a compaction) keeps the system prompt and the tools:
// the checkpoint near `base` saves reading them again. It lies at the last piece end before
// `base`, so the first read needs no extra piece.
TEST(PrefixState, ARewrittenHistoryKeepsTheBase) {
    BlockModel model;
    auto state = make_state(model, 4, 4);
    const std::vector<std::int32_t> system = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto prompt = join(system, std::vector<std::int32_t>{10, 11, 12, 13, 14, 15, 16});
    (void)serve(state, model, prompt, system.size(), std::vector<std::int32_t>{20, 21});
    EXPECT_EQ(model.reads, 4U) << "16 tokens in pieces of 4";
    EXPECT_EQ(state.checkpoint_positions().front(), 8U) << "the piece end before 9";

    const auto rewritten = join(system, std::vector<std::int32_t>{70, 71, 72});
    const std::size_t before = model.read_tokens;
    const auto served = serve(state, model, rewritten, system.size(), {});
    EXPECT_EQ(served.start.reused, 8U);
    EXPECT_EQ(model.read_tokens - before, 4U) << "the last system token and the new ones";
    EXPECT_EQ(served.held, rewritten);
}

// Over the limit, the second oldest checkpoint goes: the base stays, and so do the newest.
TEST(PrefixState, TheBaseAndTheNewestCheckpointsStay) {
    BlockModel model;
    auto state = make_state(model, 3, 5);
    std::vector<std::int32_t> held = {1, 2, 3, 4, 5};
    auto prompt = join(held, std::vector<std::int32_t>{6, 7});
    (void)serve(state, model, prompt, held.size(), {});
    for (std::int32_t turn = 0; turn < 3; ++turn) {
        prompt = join(prompt, std::vector<std::int32_t>{100 + turn, 200 + turn});
        (void)serve(state, model, prompt, held.size(), {});
    }
    EXPECT_EQ(state.checkpoint_positions(), (std::vector<std::size_t>{5, 11, 13}));
}

// A model without state copies gets no checkpoints: a prompt that leaves the path starts over.
TEST(PrefixState, WithoutStateCopiesADifferentPromptStartsOver) {
    BlockModel model;
    ModelState plain = model.state();
    plain.save_rolling = {};
    PrefixState state(model.decode(), plain, [&model] { model.reset(); },
                      {.max_checkpoints = 4, .read_chunk = 4});
    const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6};
    ASSERT_TRUE(state.start(prompt));
    ASSERT_TRUE(state.read_prompt(prompt, 3, kNever));
    EXPECT_TRUE(state.checkpoint_positions().empty());
    auto again = state.start(prompt);
    ASSERT_TRUE(again);
    EXPECT_EQ(again->reused, 0U);
    EXPECT_TRUE(state.tokens().empty());
}

// A title request between two turns of a conversation parks it. The conversation's next turn
// swaps it back and reads only the new tokens, and a retry of the title request swaps again
// and needs no reading.
TEST(PrefixState, ATitleRequestParksTheConversation) {
    BlockModel model;
    auto state = make_state(model, 4, 8, 1 << 20);
    std::vector<std::int32_t> main(23);
    std::ranges::iota(main, 1);
    const auto turn = serve(state, model, main, 9, std::vector<std::int32_t>{30, 31, 32});

    const std::vector<std::int32_t> title = {90, 91, 92, 93, 94, 95, 96};
    const auto titled = serve(state, model, title, 0, std::vector<std::int32_t>{97, 98});
    EXPECT_TRUE(titled.start.parked);
    EXPECT_EQ(titled.start.reused, 0U);
    EXPECT_TRUE(std::ranges::equal(state.parked_tokens(), turn.held));
    EXPECT_GT(state.parked_bytes(), 0U);

    const auto next = join(turn.held, std::vector<std::int32_t>{40, 41});
    const std::size_t before = model.read_tokens;
    const auto back = serve(state, model, next, 9, {});
    EXPECT_TRUE(back.start.swapped);
    EXPECT_EQ(back.start.reused, turn.held.size());
    EXPECT_EQ(model.read_tokens - before, 2U) << "only the new message";
    EXPECT_TRUE(std::ranges::equal(state.parked_tokens(), titled.held));

    const std::size_t reads = model.reads;
    auto retry = state.start(title);
    ASSERT_TRUE(retry);
    EXPECT_TRUE(retry->swapped);
    EXPECT_EQ(retry->reused, title.size());
    EXPECT_EQ(std::vector<float>(retry->logits.begin(), retry->logits.end()),
              BlockModel::logits_of(title));
    EXPECT_EQ(model.reads, reads);
    EXPECT_EQ(model.sequence(), title);
}

// A changed last message keeps most of the conversation: nothing is parked.
TEST(PrefixState, AChangedLastMessageParksNothing) {
    BlockModel model;
    auto state = make_state(model, 4, 8, 1 << 20);
    std::vector<std::int32_t> main(20);
    std::ranges::iota(main, 1);
    const auto turn = serve(state, model, main, 0, std::vector<std::int32_t>{30, 31, 32});
    const auto asked = join(turn.held, std::vector<std::int32_t>{40, 41, 42});
    (void)serve(state, model, asked, 0, std::vector<std::int32_t>{50});
    const auto changed = serve(state, model, join(turn.held, std::vector<std::int32_t>{60}), 0, {});
    EXPECT_FALSE(changed.start.parked);
    EXPECT_EQ(changed.start.reused, turn.held.size());
    EXPECT_TRUE(state.parked_tokens().empty());
}

// The parked conversation holds only the entries that the other one wrote over, copied a
// few positions ahead. Past its limit it goes, and its next turn reads everything again.
TEST(PrefixState, AParkedConversationStaysInItsLimit) {
    std::vector<std::int32_t> main(40);
    std::ranges::iota(main, 1);
    const std::vector<std::int32_t> other = {90, 91, 92, 93, 94};

    for (const bool small : {false, true}) {
        SCOPED_TRACE(small);
        BlockModel model;
        // The parked conversation's rolling state and its 2 checkpoints (the prompt's end
        // with 2 logits, the answer's end), and room for 4 positions of copies (4 bytes each)
        // or for 40.
        const std::uint64_t rolling = model.state().save_rolling().size();
        const std::uint64_t fixed = 3 * rolling + 2 * sizeof(float);
        auto state = make_state(model, 4, 64, fixed + (small ? 16 : 160), 4);
        const auto turn = serve(state, model, main, 0, std::vector<std::int32_t>{50});
        const auto parked = serve(state, model, other, 0, std::vector<std::int32_t>{95, 96});
        EXPECT_TRUE(parked.start.parked);
        if (small) {
            EXPECT_TRUE(state.parked_tokens().empty()) << "8 positions: over the limit";
        } else {
            EXPECT_EQ(state.parked_bytes(), fixed + 8 * 4) << "copies up to position 8";
        }
        const auto back =
            serve(state, model, join(turn.held, std::vector<std::int32_t>{60}), 0, {});
        EXPECT_EQ(back.start.reused, small ? 0U : turn.held.size());
    }
}

// A third conversation sends the older set-aside one to the SSD. Each conversation comes
// back without a full read: from RAM if it is the parked one, else from its slot.
TEST(PrefixState, AThirdConversationGoesToTheSsd) {
    test::TempDir folder;
    auto slots = StateSlots::open({.folder = folder.path(), .max_bytes = 1 << 20});
    ASSERT_TRUE(slots);
    BlockModel model;
    auto state = make_state(model, 4, 8, 1 << 20, 4, &*slots);
    std::vector<std::int32_t> a(23);
    std::ranges::iota(a, 1);
    std::vector<std::int32_t> b(17);
    std::ranges::iota(b, 100);
    std::vector<std::int32_t> c(11);
    std::ranges::iota(c, 200);
    const auto turn_a = serve(state, model, a, 0, std::vector<std::int32_t>{30, 31});
    const auto turn_b = serve(state, model, b, 0, std::vector<std::int32_t>{130});
    const auto turn_c = serve(state, model, c, 0, std::vector<std::int32_t>{230, 231, 232});
    EXPECT_TRUE(turn_c.start.parked);
    EXPECT_TRUE(std::ranges::equal(state.parked_tokens(), turn_b.held));
    ASSERT_EQ(slots->slots().size(), 1U) << "a went to the SSD";
    EXPECT_EQ(slots->slots()[0].tokens, turn_a.held);

    // a comes back from its slot and reads only its new message. c is parked, b goes to the
    // SSD.
    const std::size_t before = model.read_tokens;
    const auto back_a =
        serve(state, model, join(turn_a.held, std::vector<std::int32_t>{40, 41}), 0, {});
    EXPECT_TRUE(back_a.start.loaded);
    EXPECT_EQ(back_a.start.reused, turn_a.held.size());
    EXPECT_EQ(model.read_tokens - before, 2U);
    EXPECT_TRUE(std::ranges::equal(state.parked_tokens(), turn_c.held));

    const auto back_b =
        serve(state, model, join(turn_b.held, std::vector<std::int32_t>{140}), 0, {});
    EXPECT_TRUE(back_b.start.loaded);
    EXPECT_EQ(back_b.start.reused, turn_b.held.size());
    const auto back_c =
        serve(state, model, join(turn_c.held, std::vector<std::int32_t>{240}), 0, {});
    EXPECT_TRUE(back_c.start.loaded);
    EXPECT_EQ(back_c.start.reused, turn_c.held.size());
    EXPECT_TRUE(state.take_slot_error().empty());
}

// save_all() writes the conversations into slots, and a new server finds them: the next
// turn of a conversation reads only its new message, and a new conversation with the same
// system prompt starts at the checkpoint near the base.
TEST(PrefixState, SlotsOutlastTheServer) {
    test::TempDir folder;
    std::vector<std::int32_t> system(9);
    std::ranges::iota(system, 1);
    const auto main = join(system, std::vector<std::int32_t>{50, 51, 52, 53, 54, 55, 56, 57});
    std::vector<std::int32_t> held;
    {
        auto slots = StateSlots::open({.folder = folder.path(), .max_bytes = 1 << 20});
        BlockModel model;
        auto state = make_state(model, 4, 4, 1 << 20, 4, &*slots);
        held = serve(state, model, main, system.size(), std::vector<std::int32_t>{60, 61}).held;
        EXPECT_EQ(state.checkpoint_positions().front(), 8U) << "the piece end before 9";
        state.save_all();
        ASSERT_EQ(slots->slots().size(), 1U);
    }
    for (const bool other_first : {true, false}) {
        SCOPED_TRACE(other_first);
        auto slots = StateSlots::open({.folder = folder.path(), .max_bytes = 1 << 20});
        BlockModel model;
        auto state = make_state(model, 4, 4, 1 << 20, 4, &*slots);
        const auto other = join(system, std::vector<std::int32_t>{80, 81, 82});
        if (other_first) {
            const auto served = serve(state, model, other, system.size(), {});
            EXPECT_TRUE(served.start.loaded);
            EXPECT_EQ(served.start.reused, 8U);
            EXPECT_EQ(model.read_tokens, 4U) << "the last system token and the new ones";
        }
        const std::size_t before = model.read_tokens;
        const auto next =
            serve(state, model, join(held, std::vector<std::int32_t>{70}), system.size(), {});
        EXPECT_TRUE(next.start.loaded);
        EXPECT_EQ(next.start.reused, held.size());
        EXPECT_EQ(model.read_tokens - before, 1U);
    }
}

// Random requests of every kind, with cancels and failed reads. After each one the state
// holds the request's tokens, and the reuse is at least what the best checkpoint allows. Some
// runs park conversations with no room limit, some with room for a few copies only, and some
// park none.
TEST(PrefixState, RandomRequestsAlwaysEndWithTheirOwnTokens) {
    std::size_t parks = 0;
    std::size_t swaps = 0;
    std::size_t loads = 0;
    std::size_t restarts = 0;
    for (std::uint32_t seed = 1; seed <= 40; ++seed) {
        SCOPED_TRACE(seed);
        std::mt19937 rng(seed);
        const auto pick = [&](std::size_t low, std::size_t high) {
            return std::uniform_int_distribution<std::size_t>(low, high)(rng);
        };
        const auto random_tokens = [&](std::size_t count) {
            std::vector<std::int32_t> out(count);
            for (auto& token : out) {
                token = static_cast<std::int32_t>(pick(1, 9));
            }
            return out;
        };
        // A server: the model, its slots and the state-> A restart makes a new one, with a
        // new model and the same folder of slots.
        const std::uint64_t rolling = BlockModel().state().save_rolling().size();
        const std::array<std::uint64_t, 3> park_bytes = {0, 8 * rolling + 64U,
                                                         std::uint64_t{1} << 24};
        const std::size_t max_checkpoints = pick(1, 5);
        const std::size_t read_chunk = pick(1, 7);
        const std::uint64_t park = park_bytes.at(pick(0, 2));
        const std::size_t chunk = pick(1, 9);
        // No slots, room for about 3 small ones, or room for all.
        const std::array<std::uint64_t, 3> slot_bytes = {0, 3000, std::uint64_t{1} << 24};
        const std::uint64_t slot_limit = slot_bytes.at(pick(0, 2));
        test::TempDir folder;
        std::unique_ptr<BlockModel> model;
        std::optional<StateSlots> slots;
        std::unique_ptr<PrefixState> state;
        const auto start_server = [&] {
            state.reset(); // the old server goes first: it points at the old model
            model = std::make_unique<BlockModel>();
            slots.reset();
            if (slot_limit > 0) {
                auto opened = StateSlots::open({.folder = folder.path(), .max_bytes = slot_limit});
                ASSERT_TRUE(opened) << opened.error().describe();
                slots.emplace(std::move(*opened));
            }
            state = std::make_unique<PrefixState>(make_state(
                *model, max_checkpoints, read_chunk, park, chunk, slots ? &*slots : nullptr));
        };
        start_server();
        const auto system = random_tokens(pick(3, 14));
        std::vector<std::vector<std::int32_t>> seen; // earlier prompts and answers
        std::vector<std::int32_t> last_prompt = system;

        for (int request = 0; request < 150; ++request) {
            if (slot_limit > 0 && pick(0, 24) == 0) {
                state->save_all();
                ASSERT_EQ(state->take_slot_error().find("did not load"), std::string::npos);
                start_server();
                ++restarts;
            }
            std::vector<std::int32_t> prompt;
            switch (pick(0, 5)) {
            case 0: // the next turn
                prompt = join(state->tokens(), random_tokens(pick(1, 12)));
                break;
            case 1: // a retry
                prompt = last_prompt;
                break;
            case 2: { // an earlier point, then something else
                const auto& earlier = seen.empty() ? system : seen[pick(0, seen.size() - 1)];
                prompt.assign(earlier.begin(), earlier.begin() + static_cast<std::ptrdiff_t>(
                                                                     pick(0, earlier.size())));
                prompt = join(prompt, random_tokens(pick(1, 10)));
                break;
            }
            case 3: // a rewritten history
                prompt = join(system, random_tokens(pick(1, 20)));
                break;
            case 4: // the parked conversation's next turn, if there is one
                prompt = join(state->parked_tokens(), random_tokens(pick(1, 12)));
                break;
            default: // another conversation
                prompt = random_tokens(pick(1, 20));
                break;
            }
            const std::size_t base =
                std::ranges::equal(std::span(prompt).first(std::min(prompt.size(), system.size())),
                                   system) &&
                        prompt.size() > system.size()
                    ? system.size()
                    : 0;

            // The least reuse that the rule promises.
            const auto held =
                std::vector<std::int32_t>(state->tokens().begin(), state->tokens().end());
            const auto common =
                static_cast<std::size_t>(std::ranges::mismatch(held, prompt).in2 - prompt.begin());
            std::size_t promised = 0;
            if (common == held.size() && common < prompt.size()) {
                promised = common;
            } else {
                for (const std::size_t at : state->checkpoint_positions()) {
                    if (at <= std::min(common, prompt.size() - 1)) {
                        promised = at;
                    }
                }
            }
            // A parked conversation that the prompt goes on after comes back whole.
            const auto parked = state->parked_tokens();
            if (!parked.empty() && parked.size() < prompt.size() &&
                std::ranges::equal(parked, std::span(prompt).first(parked.size()))) {
                promised = std::max(promised, parked.size());
            }

            auto start = state->start(prompt);
            ASSERT_TRUE(start) << start.error().describe();
            ASSERT_GE(start->reused, promised);
            parks += start->parked ? 1 : 0;
            swaps += start->swapped ? 1 : 0;
            loads += start->loaded ? 1 : 0;
            const auto reused = std::vector<std::int32_t>(
                prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(start->reused));
            ASSERT_EQ(model->sequence(), reused);
            if (!start->logits.empty()) {
                ASSERT_EQ(start->reused, prompt.size());
                ASSERT_EQ(std::vector<float>(start->logits.begin(), start->logits.end()),
                          BlockModel::logits_of(prompt));
            } else {
                ASSERT_LT(start->reused, prompt.size());
                // A read fails inside the prompt, or the client leaves before a piece.
                const bool fails = pick(0, 19) == 0;
                const std::size_t cancel_at = fails ? SIZE_MAX : pick(0, 40);
                if (fails) {
                    model->fail_in = static_cast<int>(pick(0, prompt.size() - start->reused - 1));
                }
                std::size_t asked = 0;
                auto read = state->read_prompt(prompt, base, [&] { return asked++ == cancel_at; });
                if (fails) {
                    ASSERT_FALSE(read);
                    ASSERT_TRUE(state->tokens().empty());
                    ASSERT_TRUE(state->checkpoint_positions().empty());
                    ASSERT_TRUE(state->parked_tokens().empty());
                    ASSERT_TRUE(model->sequence().empty());
                    continue;
                }
                ASSERT_TRUE(read) << read.error().describe();
                const auto now =
                    std::vector<std::int32_t>(state->tokens().begin(), state->tokens().end());
                ASSERT_EQ(model->sequence(), now);
                if (read->empty()) { // cancelled: the state holds a start of the prompt
                    ASSERT_TRUE(std::ranges::equal(now, std::span(prompt).first(now.size())));
                    continue;
                }
                ASSERT_EQ(now, prompt);
                ASSERT_EQ(std::vector<float>(read->begin(), read->end()),
                          BlockModel::logits_of(prompt));
            }
            last_prompt = prompt;

            const auto answer = random_tokens(pick(0, 6));
            for (const std::int32_t token : answer) {
                auto logits = state->decode(token);
                ASSERT_TRUE(logits);
            }
            if (!answer.empty()) {
                state->checkpoint();
            }
            const auto now =
                std::vector<std::int32_t>(state->tokens().begin(), state->tokens().end());
            ASSERT_EQ(model->sequence(), join(prompt, answer));
            ASSERT_EQ(now, join(prompt, answer));
            seen.push_back(now);

            const auto positions = state->checkpoint_positions();
            ASSERT_TRUE(std::ranges::adjacent_find(positions, std::greater_equal<>{}) ==
                        positions.end());
            ASSERT_TRUE(positions.empty() || positions.back() <= now.size());
        }
    }
    std::cout << parks << " parks, " << swaps << " swaps, " << loads << " slot loads, " << restarts
              << " restarts\n";
    EXPECT_GT(parks, 300U);
    EXPECT_GT(swaps, 300U);
    EXPECT_GT(loads, 300U);
    EXPECT_GT(restarts, 50U);
}

} // namespace
} // namespace macinfer::generate
