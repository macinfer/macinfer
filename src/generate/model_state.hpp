// What a model offers for prompt reuse: its position, and copies of its state between calls
// (design doc: Architecture; `macinfer serve`).
//
// A server gets the whole conversation with every request, and most of it is the prompt of
// the request before. Reading it again costs about a minute for a long agent prompt on
// DeepSeek-V4. With these calls, the server keeps the model's state, goes back to the end of
// the part that matches, and reads only the rest. GpuRunner (model/deepseek_v4/gpu_runner.hpp)
// explains the two parts of the state: the entries, which each block writes once, and the
// rolling state, which every token overwrites in place.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "core/error.hpp"
#include "generate/generate.hpp"

namespace macinfer::generate {

struct ModelState {
    // Reads tokens at the position and returns the last one's logits, always with the exact
    // router: a prompt's state then depends on its tokens alone, not on the expert cache.
    ModelStep read;
    std::function<std::int64_t()> position;
    std::function<std::vector<std::byte>()> save_rolling;
    std::function<Status(std::span<const std::byte>, std::int64_t position)> restore_rolling;
    // The entries that reading the positions [from, to) writes.
    std::function<std::uint64_t(std::int64_t from, std::int64_t to)> entry_bytes;
    std::function<Status(std::int64_t from, std::int64_t to, std::span<std::byte>)> save_entries;
    std::function<Status(std::int64_t from, std::int64_t to, std::span<const std::byte>)>
        restore_entries;
};

} // namespace macinfer::generate
