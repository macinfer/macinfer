// The tokens that a model holds, and checkpoints that let it go back to an earlier point
// (design doc: Architecture; `macinfer serve`).
//
// A server gets the whole conversation with every request. If the new prompt starts with the
// tokens that the model read last time, the model reads only the rest. But a prompt can also
// leave that path: a client retries a request, changes its last message, or rewrites the
// history. Without a way back, the model then reads everything again, which takes about a
// minute for a long agent prompt on DeepSeek-V4-Flash.
//
// A checkpoint is a copy of the rolling state at one position (model_state.hpp). The entries
// before that position stay in the model's buffers, because the model writes each entry once
// and only when it reads past it. So a restore of the rolling state alone takes the model
// back, as long as no later read wrote over those entries. That gives the rule that keeps
// every checkpoint valid: when the model goes back to position w and reads other tokens,
// each checkpoint after w goes. All checkpoints then lie on the path of the tokens that the
// model holds, and their positions grow with their age.
//
// The checkpoints that a prompt gets:
//   - near `base`, the end of the part that a client sends the same in each request (the
//     system prompt and the tools). A client that rewrites the history keeps that part. The
//     checkpoint goes at the last piece end at or before `base`, not at `base` itself: a read
//     cut at `base` needs one more prompt pass, which costs seconds on DeepSeek-V4.
//     After a restore, the few tokens up to `base` go into the same pass as the new ones.
//   - at the end of the prompt, with the last token's logits. A retried request then needs no
//     reading at all.
//   - at the end of the answer, where the client's next message starts.
// Each one costs one copy of the rolling state (about 17.0 MiB on DeepSeek-V4-Flash, plus
// 0.5 MiB of logits). Over the limit, the second oldest goes: the oldest is usually the one
// near `base`, and the newest serve retries and changed last messages.
//
// A second conversation can wait in RAM: the parked one. A client sends short requests next
// to its main conversation, for example a request for the session's title. Without a parked
// conversation, the title request writes over the start of the main one, which the model
// then reads again (about a minute for an agent prompt). So a request that keeps less than
// half of the live conversation parks it: its tokens, its checkpoints and a copy of its
// rolling state go aside. Its entries stay in the model's buffers until a read writes over
// them, and before each read and decode step the chunks of positions that it will write go
// into a copy first ("copy on write"). So the parked conversation costs only the entries that
// the other requests overwrite: about 35 MB for a title request. A later request that the
// parked conversation serves better than the live one swaps the two: the live conversation's
// entries in the copied chunks go aside, and the parked ones go back in their place.
//
// Behind RAM, the slots on the SSD hold more conversations (state_slots.hpp). A conversation
// goes into a slot when it leaves RAM: when a newer one takes the parked place, when it grows
// past max_park_bytes, and when the server stops (save_all). A request that a slot serves
// better than the live and the parked conversation loads that slot, after it parked the live
// one. The parked copies use the slots' chunks, so a parked conversation goes to the SSD
// without a trip through the model's buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"
#include "generate/model_state.hpp"
#include "generate/state_slots.hpp"

namespace macinfer::generate {

class PrefixState {
public:
    struct Options {
        std::size_t max_checkpoints = 4;
        std::size_t read_chunk = 2048; // the most tokens in one read call
        // The most bytes that a parked conversation holds in RAM: its rolling state, its
        // checkpoints and its copied entries. Over it, the parked conversation goes to a slot,
        // or is lost without slots. 0: none is parked in RAM.
        std::uint64_t max_park_bytes = 0;
        // The positions of one chunk of entries: a parked conversation's copies and a slot's
        // entries go in chunks. A decode step copies a whole chunk, so copies are rare.
        std::size_t chunk = 2048;
        StateSlots* slots = nullptr; // the conversations on the SSD, or null for none
    };

    // decode: one generated token, with the router that the caller wants for answers.
    // reset: a new sequence at position 0.
    PrefixState(ModelStep decode, ModelState state, std::function<void()> reset, Options options);

    struct Start {
        std::size_t reused = 0; // the prompt tokens that the model holds now
        // The last prompt token's logits, when a checkpoint holds them. Then reused is the
        // prompt's size and nothing is left to read. The span lives until the next call.
        std::span<const float> logits;
        bool swapped = false; // the parked conversation came back
        bool parked = false;  // the live conversation went aside for this prompt
        bool loaded = false;  // a slot came back from the SSD
    };

    // Takes the model to the longest start of the prompt that it can reach without reading:
    // the tokens that it holds, a checkpoint, or position 0, in the live conversation, the
    // parked one or a slot. At least the last prompt token stays to read, unless a checkpoint
    // holds its logits.
    Result<Start> start(std::span<const std::int32_t> prompt);

    // Reads the rest of the prompt after start(), in pieces of at most read_chunk tokens, with
    // the checkpoints near `base` and at the end. Between two pieces it asks `cancelled`, and
    // when that is true it stops and returns empty logits: the model keeps what it read.
    Result<std::span<const float>> read_prompt(std::span<const std::int32_t> prompt,
                                               std::size_t base,
                                               const std::function<bool()>& cancelled);

    // Reads one generated token.
    Result<std::span<const float>> decode(std::int32_t token);

    // Saves a checkpoint at the current position, with the last token's logits if given. A
    // model without state copies (no save_rolling) gets none.
    void checkpoint(std::span<const float> logits = {});

    // Forgets everything in RAM, the parked conversation too: after a failed read the state
    // can be half written. Read and decode call it on a failure. The slots stay.
    void reset();

    // Writes the parked and the live conversation into slots, for the next server run.
    void save_all();

    // The last slot error since the previous call, or an empty string. A slot error never
    // fails a request: the conversation in question is read again when it comes back.
    std::string take_slot_error();

    std::span<const std::int32_t> tokens() const { return tokens_; }
    std::vector<std::size_t> checkpoint_positions() const;
    // The parked conversation's tokens, or none.
    std::span<const std::int32_t> parked_tokens() const;
    std::uint64_t parked_bytes() const;

private:
    // A conversation that is not in the model's state now.
    struct Parked {
        std::vector<std::int32_t> tokens;
        std::vector<Checkpoint> checkpoints;
        std::vector<std::byte> rolling; // at position tokens.size()
        // By chunk: its entries that another conversation wrote over. For a chunk without a
        // copy, the model's buffers hold its entries.
        std::vector<std::optional<std::vector<std::byte>>> copies;
        std::optional<std::uint64_t> slot; // the slot that it came from or went into
        std::uint64_t bytes = 0;           // everything above
    };
    // Where start() takes the model in one conversation: on after the held tokens, back to a
    // checkpoint, or else to position 0.
    struct Plan {
        std::size_t reused = 0;
        bool extends = false; // the prompt goes on after the held tokens
        std::optional<std::size_t> checkpoint;
        bool retry = false; // that checkpoint has the prompt's last logits
    };
    static Plan plan(std::span<const std::int32_t> held, std::span<const StateSlots::Mark> marks,
                     std::span<const std::int32_t> prompt);
    static std::vector<StateSlots::Mark> marks(const std::vector<Checkpoint>& checkpoints);
    Result<Start> follow(const Plan& plan, std::span<const std::int32_t> prompt);

    bool can_set_aside() const;
    // The live conversation goes aside, into RAM or else into a slot. The model stays where
    // it is, and the live conversation keeps the checkpoints up to the plan's.
    void set_aside(const Plan& plan);
    // The parked conversation comes back, and the live one goes aside.
    Status swap();
    // Loads a slot whose plan beats RAM. On a slot error the model starts over at position 0.
    Start load(std::uint64_t id, const Plan& plan, std::span<const std::int32_t> prompt);
    // Before the model writes the positions [from, to): copies the parked conversation's
    // entries there that it did not copy yet.
    Status keep_parked(std::size_t from, std::size_t to);

    // The bytes of one entry chunk of a conversation that ends at `end`.
    std::pair<std::size_t, std::size_t> chunk_range(std::size_t k, std::size_t end) const;
    Result<std::vector<std::byte>> buffer_chunk(std::size_t k, std::size_t end) const;
    // Writes a conversation into a slot, unless its slot holds it already.
    void write_slot(std::span<const std::int32_t> tokens, std::span<const Checkpoint> checkpoints,
                    std::span<const std::byte> rolling, std::optional<std::uint64_t>& slot,
                    const std::function<Result<std::vector<std::byte>>(std::size_t k)>& chunks);
    // The parked conversation goes into a slot and leaves RAM.
    void spill_parked();

    Result<std::span<const float>> read(std::span<const std::int32_t> tokens);
    // Restores a checkpoint and drops the ones after it.
    Status go_back(std::size_t index);
    // A new live sequence at position 0. The parked conversation stays.
    void restart();

    ModelStep decode_;
    ModelState state_;
    std::function<void()> reset_;
    Options options_;
    std::vector<std::int32_t> tokens_;       // the tokens that the model's state holds, in order
    std::vector<Checkpoint> checkpoints_;    // by position, all on the path of tokens_
    std::optional<std::uint64_t> live_slot_; // the slot that the live conversation came from
    std::optional<Parked> parked_;
    std::string slot_error_;
};

} // namespace macinfer::generate
