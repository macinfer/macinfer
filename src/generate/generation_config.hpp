// The generation settings that a Hugging Face model ships in generation_config.json (design
// doc: Models and weight formats; milestone 3).
//
// Only the stop tokens matter to the engine. gpt-oss-20b lists three:
//   200002 <|return|>     the end of the final answer
//   200012 <|call|>       the end of a tool call
//   199999 <|endoftext|>  a safety net; the harmony format does not use it
// The file can give "eos_token_id" as one number or as a list.
#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "core/error.hpp"

namespace macinfer::generate {

struct GenerationConfig {
    std::vector<std::int32_t> stop_tokens;
};

Result<GenerationConfig> load_generation_config(const std::filesystem::path& path);

} // namespace macinfer::generate
