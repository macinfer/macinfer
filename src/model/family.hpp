// The model family of a model folder, from "model_type" in its config.json, and the longest
// context that its config allows (design doc: Models and weight formats). The command line,
// `macinfer serve` and `macinfer models` all ask these functions, so a folder gets the same
// answers everywhere.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

namespace macinfer {

enum class ModelFamily { GptOss, DeepseekV4, Inkling2, Qwen4, Glm5Next, Gemma4, Mistral5, Unknown };

// Unknown when config.json and params.json are missing, not a JSON object, or name another
// model_type.
ModelFamily model_family(const std::filesystem::path& dir);

// The same answer for the text of a config.json or params.json. `macinfer pull` asks it before it
// downloads the weights, so a repo of another model stops before the first large file.
ModelFamily model_family_from_config(std::string_view config_json);

// The id of a family in the output of `macinfer models` and in the control API:
// "gpt-oss", "deepseek-v4", "inkling-2-mini", "qwen4", "glm5-next", "gemma4" or "mistral5".
// Nothing for Unknown.
std::optional<std::string_view> family_id(ModelFamily family);

// The longest context of the model, as its family's config parser reads config.json:
// max_position_embeddings, or text_config.model_max_length for Inkling-2-Mini. Nothing for an
// Unknown family, or for a config.json that the parser refuses.
std::optional<std::int64_t> model_max_context(const std::filesystem::path& dir);

} // namespace macinfer
