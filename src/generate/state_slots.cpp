#include "generate/state_slots.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <format>
#include <string>
#include <system_error>

#include "core/file_io.hpp"

namespace macinfer::generate {
namespace {

// The layout of a slot file, in the byte order of the Mac that wrote it:
//   "MACINFSL", then the words: version, token count, checkpoint count, rolling bytes,
//   chunk, chunk count.
//   The tokens (int32 each).
//   Each checkpoint: position, logit count, its rolling state, its logits (float each).
//   The rolling state at the end.
//   Each chunk: from, to, byte count, its entries.
constexpr std::array<char, 8> kMagic = {'M', 'A', 'C', 'I', 'N', 'F', 'S', 'L'};

std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::filesystem::file_time_type::clock::now().time_since_epoch())
            .count());
}

std::size_t chunk_count(std::size_t positions, std::size_t chunk) {
    return (positions + chunk - 1) / chunk;
}

// Writes one part after the other.
class Writer {
public:
    explicit Writer(const File& file) : file_(file) {}
    Status bytes(std::span<const std::byte> data) {
        if (auto written = file_.write_exact(at_, data); !written) {
            return written;
        }
        at_ += data.size();
        return {};
    }
    Status word(std::uint64_t value) { return bytes(std::as_bytes(std::span(&value, 1))); }

private:
    const File& file_;
    std::uint64_t at_ = 0;
};

// Reads one part after the other, and never past the end of the file.
class Reader {
public:
    Reader(const File& file, std::uint64_t size, std::uint64_t at = 0)
        : file_(file), size_(size), at_(at) {}
    Status bytes(std::span<std::byte> out) {
        if (out.size() > size_ - std::min(at_, size_)) {
            return fail(ErrorCode::Format, "{}: ends early", file_.path().string());
        }
        if (auto read = file_.read_exact(at_, out); !read) {
            return read;
        }
        at_ += out.size();
        return {};
    }
    Result<std::uint64_t> word() {
        std::uint64_t value = 0;
        if (auto read = bytes(std::as_writable_bytes(std::span(&value, 1))); !read) {
            return forward_error(read);
        }
        return value;
    }
    Status skip(std::uint64_t count) {
        if (count > size_ - std::min(at_, size_)) {
            return fail(ErrorCode::Format, "{}: ends early", file_.path().string());
        }
        at_ += count;
        return {};
    }
    std::uint64_t at() const { return at_; }

private:
    const File& file_;
    std::uint64_t size_;
    std::uint64_t at_;
};

Result<File> open_no_cache(const std::filesystem::path& path) {
    auto file = File::open_read(path);
    if (!file) {
        return forward_error(file);
    }
    // A slot is read once into the model's buffers: a copy in the macOS file cache only
    // takes RAM from the expert cache.
    if (auto set = file->set_no_cache(true); !set) {
        return forward_error(set);
    }
    return file;
}

} // namespace

Result<StateSlots> StateSlots::open(Options options) {
    std::error_code error;
    std::filesystem::create_directories(options.folder, error);
    if (error) {
        return fail(ErrorCode::Io, "cannot create {}: {}", options.folder.string(),
                    error.message());
    }
    StateSlots out(std::move(options));
    for (const auto& entry : std::filesystem::directory_iterator(out.options_.folder, error)) {
        const std::filesystem::path& path = entry.path();
        if (path.extension() == ".tmp") {
            std::filesystem::remove(path, error); // a save that did not finish
            continue;
        }
        if (path.extension() != ".slot") {
            continue;
        }
        const std::string stem = path.stem().string();
        std::uint64_t id = 0;
        const auto parsed = std::from_chars(stem.data(), stem.data() + stem.size(), id, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != stem.data() + stem.size()) {
            continue;
        }
        auto slot = out.read_index(path, id);
        if (!slot) {
            std::filesystem::remove(path, error); // not a complete slot of this format
            continue;
        }
        out.next_id_ = std::max(out.next_id_, id + 1);
        out.slots_.push_back(std::move(*slot));
    }
    if (error) {
        return fail(ErrorCode::Io, "cannot list {}: {}", out.options_.folder.string(),
                    error.message());
    }
    return out;
}

std::filesystem::path StateSlots::path_of(std::uint64_t id) const {
    return options_.folder / std::format("{:016x}.slot", id);
}

Result<StateSlots::Slot> StateSlots::read_index(const std::filesystem::path& path,
                                                std::uint64_t id) const {
    auto file = open_no_cache(path);
    if (!file) {
        return forward_error(file);
    }
    auto size = file->size();
    if (!size) {
        return forward_error(size);
    }
    Reader in(*file, *size);
    std::array<char, 8> magic{};
    if (auto read = in.bytes(std::as_writable_bytes(std::span(magic))); !read) {
        return forward_error(read);
    }
    std::array<std::uint64_t, 6> head{};
    for (std::uint64_t& value : head) {
        auto word = in.word();
        if (!word) {
            return forward_error(word);
        }
        value = *word;
    }
    const auto [version, tokens, checkpoints, rolling_bytes, chunk, chunks] = head;
    if (magic != kMagic || version != kFormatVersion || chunk == 0 ||
        tokens > *size / sizeof(std::int32_t) || checkpoints > tokens ||
        chunks != chunk_count(tokens, chunk)) {
        return fail(ErrorCode::Format, "{}: not a slot of format {}", path.string(),
                    kFormatVersion);
    }
    Slot slot{.id = id,
              .tokens = std::vector<std::int32_t>(tokens),
              .bytes = *size,
              .chunk = chunk,
              .rolling_bytes = rolling_bytes};
    if (auto read = in.bytes(std::as_writable_bytes(std::span(slot.tokens))); !read) {
        return forward_error(read);
    }
    for (std::uint64_t i = 0; i < checkpoints; ++i) {
        slot.checkpoint_at.push_back(in.at());
        auto position = in.word();
        auto logits = in.word();
        if (!position || !logits) {
            return fail(ErrorCode::Format, "{}: ends early", path.string());
        }
        const std::size_t previous =
            slot.checkpoints.empty() ? 0 : slot.checkpoints.back().position;
        if (*position == 0 || *position > tokens || *position <= previous ||
            *logits > *size / sizeof(float)) {
            return fail(ErrorCode::Format, "{}: checkpoint {} is out of order", path.string(), i);
        }
        slot.checkpoints.push_back({.position = *position, .logits = *logits > 0});
        if (auto skipped = in.skip(rolling_bytes + *logits * sizeof(float)); !skipped) {
            return forward_error(skipped);
        }
    }
    slot.rolling_at = in.at();
    if (auto skipped = in.skip(rolling_bytes); !skipped) {
        return forward_error(skipped);
    }
    for (std::uint64_t k = 0; k < chunks; ++k) {
        slot.chunk_at.push_back(in.at());
        auto from = in.word();
        auto to = in.word();
        auto bytes = in.word();
        if (!from || !to || !bytes || *from != k * chunk ||
            *to != std::min((k + 1) * chunk, tokens)) {
            return fail(ErrorCode::Format, "{}: chunk {} is not in its place", path.string(), k);
        }
        if (auto skipped = in.skip(*bytes); !skipped) {
            return forward_error(skipped);
        }
    }
    if (in.at() != *size) {
        return fail(ErrorCode::Format, "{}: {} bytes after the last chunk", path.string(),
                    *size - in.at());
    }
    std::error_code error;
    const auto time = std::filesystem::last_write_time(path, error);
    slot.used =
        error ? 0
              : static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch())
                        .count());
    return slot;
}

const StateSlots::Slot* StateSlots::find(std::uint64_t id) const {
    const auto it = std::ranges::find(slots_, id, &Slot::id);
    return it == slots_.end() ? nullptr : &*it;
}

std::uint64_t StateSlots::total_bytes() const {
    std::uint64_t bytes = 0;
    for (const Slot& slot : slots_) {
        bytes += slot.bytes;
    }
    return bytes;
}

bool StateSlots::fits(const Slot& slot) const {
    return slot.tokens.size() <= options_.max_positions;
}

Result<std::uint64_t> StateSlots::save(const Conversation& conversation,
                                       std::optional<std::uint64_t> replace) {
    if (conversation.tokens.empty() || conversation.chunk == 0) {
        return fail(ErrorCode::InvalidArgument, "save: an empty conversation");
    }
    const std::uint64_t id = next_id_++;
    const std::filesystem::path path = path_of(id);
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    const auto write = [&]() -> Status {
        auto file = File::create(temporary);
        if (!file) {
            return forward_error(file);
        }
        if (auto set = file->set_no_cache(true); !set) {
            return set;
        }
        const std::size_t positions = conversation.tokens.size();
        const std::size_t chunks = chunk_count(positions, conversation.chunk);
        Writer out(*file);
        Status status = out.bytes(std::as_bytes(std::span(kMagic)));
        for (const std::uint64_t value :
             {kFormatVersion, std::uint64_t{positions},
              std::uint64_t{conversation.checkpoints.size()},
              std::uint64_t{conversation.rolling.size()}, std::uint64_t{conversation.chunk},
              std::uint64_t{chunks}}) {
            if (status) {
                status = out.word(value);
            }
        }
        if (status) {
            status = out.bytes(std::as_bytes(conversation.tokens));
        }
        for (const Checkpoint& point : conversation.checkpoints) {
            if (point.rolling.size() != conversation.rolling.size()) {
                return fail(ErrorCode::InvalidArgument,
                            "save: a checkpoint's rolling state has {} bytes, not {}",
                            point.rolling.size(), conversation.rolling.size());
            }
            if (status) {
                status = out.word(point.position);
            }
            if (status) {
                status = out.word(point.logits.size());
            }
            if (status) {
                status = out.bytes(point.rolling);
            }
            if (status) {
                status = out.bytes(std::as_bytes(std::span(point.logits)));
            }
        }
        if (status) {
            status = out.bytes(conversation.rolling);
        }
        for (std::size_t k = 0; status && k < chunks; ++k) {
            auto entries = conversation.chunk_entries(k);
            if (!entries) {
                return forward_error(entries);
            }
            status = out.word(k * conversation.chunk);
            if (status) {
                status = out.word(std::min((k + 1) * conversation.chunk, positions));
            }
            if (status) {
                status = out.word(entries->size());
            }
            if (status) {
                status = out.bytes(*entries);
            }
        }
        return status;
    };
    std::error_code error;
    if (auto written = write(); !written) {
        std::filesystem::remove(temporary, error);
        return forward_error(written);
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        return fail(ErrorCode::Io, "cannot rename {}: {}", temporary.string(), error.message());
    }
    auto slot = read_index(path, id);
    if (!slot) {
        std::filesystem::remove(path, error);
        return forward_error(slot);
    }
    if (replace) {
        remove(*replace);
    }
    const std::uint64_t bytes = slot->bytes;
    slots_.push_back(std::move(*slot));
    touch(id);
    // The least recently used slots go until the folder fits.
    while (total_bytes() > options_.max_bytes) {
        const auto oldest = std::ranges::min_element(slots_, {}, &Slot::used);
        if (oldest->id == id) {
            remove(id);
            return fail(ErrorCode::OutOfMemory, "a slot of {} bytes is over the limit of {}", bytes,
                        options_.max_bytes);
        }
        remove(oldest->id);
    }
    return id;
}

Result<Checkpoint> StateSlots::read_checkpoint(std::uint64_t id, std::size_t index) const {
    const Slot* slot = find(id);
    if (slot == nullptr || index >= slot->checkpoint_at.size()) {
        return fail(ErrorCode::NotFound, "no checkpoint {} in slot {}", index, id);
    }
    auto file = open_no_cache(path_of(id));
    if (!file) {
        return forward_error(file);
    }
    Reader in(*file, slot->bytes, slot->checkpoint_at[index]);
    auto position = in.word();
    auto logits = in.word();
    if (!position || !logits) {
        return fail(ErrorCode::Format, "slot {}: checkpoint {} ends early", id, index);
    }
    Checkpoint out{.position = *position,
                   .rolling = std::vector<std::byte>(slot->rolling_bytes),
                   .logits = std::vector<float>(*logits)};
    if (auto read = in.bytes(out.rolling); !read) {
        return forward_error(read);
    }
    if (auto read = in.bytes(std::as_writable_bytes(std::span(out.logits))); !read) {
        return forward_error(read);
    }
    return out;
}

Result<std::vector<std::byte>> StateSlots::read_rolling(std::uint64_t id) const {
    const Slot* slot = find(id);
    if (slot == nullptr) {
        return fail(ErrorCode::NotFound, "no slot {}", id);
    }
    auto file = open_no_cache(path_of(id));
    if (!file) {
        return forward_error(file);
    }
    std::vector<std::byte> out(slot->rolling_bytes);
    Reader in(*file, slot->bytes, slot->rolling_at);
    if (auto read = in.bytes(out); !read) {
        return forward_error(read);
    }
    return out;
}

Status StateSlots::read_entries(
    std::uint64_t id, std::size_t to,
    const std::function<Status(std::size_t from, std::size_t to, std::span<const std::byte>)>&
        restore) const {
    const Slot* slot = find(id);
    if (slot == nullptr) {
        return fail(ErrorCode::NotFound, "no slot {}", id);
    }
    auto file = open_no_cache(path_of(id));
    if (!file) {
        return forward_error(file);
    }
    const std::size_t chunks = chunk_count(std::min(to, slot->tokens.size()), slot->chunk);
    std::vector<std::byte> entries;
    for (std::size_t k = 0; k < chunks; ++k) {
        Reader in(*file, slot->bytes, slot->chunk_at[k]);
        auto from = in.word();
        auto end = in.word();
        auto bytes = in.word();
        if (!from || !end || !bytes) {
            return fail(ErrorCode::Format, "slot {}: chunk {} ends early", id, k);
        }
        entries.resize(*bytes);
        if (auto read = in.bytes(entries); !read) {
            return read;
        }
        if (auto restored = restore(*from, *end, entries); !restored) {
            return restored;
        }
    }
    return {};
}

void StateSlots::touch(std::uint64_t id) {
    const auto it = std::ranges::find(slots_, id, &Slot::id);
    if (it == slots_.end()) {
        return;
    }
    // Later than every earlier use, also when the clock is coarse.
    std::uint64_t latest = 0;
    for (const Slot& slot : slots_) {
        latest = std::max(latest, slot.used);
    }
    it->used = std::max(now_ns(), latest + 1);
    std::error_code error;
    std::filesystem::last_write_time(
        path_of(id),
        std::filesystem::file_time_type(
            std::chrono::duration_cast<std::filesystem::file_time_type::duration>(
                std::chrono::nanoseconds(it->used))),
        error);
}

void StateSlots::remove(std::uint64_t id) {
    std::error_code error;
    std::filesystem::remove(path_of(id), error);
    std::erase_if(slots_, [id](const Slot& slot) { return slot.id == id; });
}

} // namespace macinfer::generate
