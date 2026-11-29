// Conversations saved on the SSD: the slots of `macinfer serve` (design doc: Architecture;
// `macinfer serve`).
//
// PrefixState (prefix_state.hpp) holds the live conversation in the model's buffers and one
// parked conversation in RAM. A client like DeepSeek Harness runs more conversations than
// that: a main one, sub-agents next to it, a title request. And the server stops when the app
// that started it quits, which loses the state of all of them. Reading an agent's prompt again
// takes about a minute on DeepSeek-V4-Flash, but reading its saved state from the SSD takes
// well under a second. So a conversation that leaves RAM goes into a slot: one file with its
// tokens, its checkpoints, its rolling state and its entries.
//
// The entries go in chunks of positions [k * chunk, (k + 1) * chunk), each the bytes of
// ModelState::save_entries() for that range. A restore at position w needs only the chunks
// below w: the entries after w are written again before the model reads them.
//
// One folder holds the slots of one model (the caller makes its name from the model, see
// `macinfer serve`). The folder has a size limit: before it goes over, the slot that was used
// least recently goes. A slot's file time is the time of its last use, so the order lasts
// across server runs. A file is written under a temporary name and renamed when complete, so
// a crash leaves no half file under a slot's name.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "core/error.hpp"

namespace macinfer::generate {

// A copy of the rolling state at one position, with the last token's logits if it has them.
struct Checkpoint {
    std::size_t position = 0;
    std::vector<std::byte> rolling;
    std::vector<float> logits; // empty when the checkpoint has none
};

class StateSlots {
public:
    // Version 1: the layout that state_slots.cpp writes.
    static constexpr std::uint64_t kFormatVersion = 1;

    struct Options {
        std::filesystem::path folder;
        std::uint64_t max_bytes = 0;          // the folder's limit
        std::size_t max_positions = SIZE_MAX; // longer slots are skipped (the model's context)
    };

    struct Mark {
        std::size_t position = 0;
        bool logits = false;
    };
    struct Slot {
        std::uint64_t id = 0;
        std::vector<std::int32_t> tokens;
        std::vector<Mark> checkpoints;
        std::uint64_t bytes = 0; // of the file
        std::uint64_t used = 0;  // the time of the last use, in nanoseconds
        // Where the parts lie in the file.
        std::size_t chunk = 0;
        std::uint64_t rolling_bytes = 0;
        std::vector<std::uint64_t> checkpoint_at;
        std::uint64_t rolling_at = 0;
        std::vector<std::uint64_t> chunk_at; // each: from, to, size, then the bytes
    };

    // What save() writes. chunk_entries gives the bytes of chunk k: the entries of the
    // positions [k * chunk, min((k + 1) * chunk, tokens.size())).
    struct Conversation {
        std::span<const std::int32_t> tokens;
        std::span<const Checkpoint> checkpoints;
        std::span<const std::byte> rolling; // at tokens.size()
        std::size_t chunk = 2048;
        std::function<Result<std::vector<std::byte>>(std::size_t k)> chunk_entries;
    };

    // Opens the folder, creates it if needed, and reads the slots in it. Files that are not
    // complete slots go.
    static Result<StateSlots> open(Options options);

    std::span<const Slot> slots() const { return slots_; }
    const Slot* find(std::uint64_t id) const;
    std::uint64_t total_bytes() const;
    // A slot longer than the model's context cannot go back into the model.
    bool fits(const Slot& slot) const;

    // Writes a slot and returns its id. `replace`: a slot that this conversation goes on
    // from, which the new one replaces. Older slots go until the folder fits its limit, and a
    // slot larger than the limit is not kept.
    Result<std::uint64_t> save(const Conversation& conversation,
                               std::optional<std::uint64_t> replace);

    Result<Checkpoint> read_checkpoint(std::uint64_t id, std::size_t index) const;
    Result<std::vector<std::byte>> read_rolling(std::uint64_t id) const;
    // Gives each chunk below position `to` to `restore`, in order.
    Status
    read_entries(std::uint64_t id, std::size_t to,
                 const std::function<Status(std::size_t from, std::size_t to,
                                            std::span<const std::byte> entries)>& restore) const;

    // Marks a slot as used now.
    void touch(std::uint64_t id);
    // Deletes a slot, for example one that a read found broken.
    void remove(std::uint64_t id);

private:
    explicit StateSlots(Options options) : options_(std::move(options)) {}
    std::filesystem::path path_of(std::uint64_t id) const;
    Result<Slot> read_index(const std::filesystem::path& path, std::uint64_t id) const;

    Options options_;
    std::vector<Slot> slots_;
    std::uint64_t next_id_ = 1;
};

} // namespace macinfer::generate
