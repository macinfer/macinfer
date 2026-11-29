#include "generate/generation_config.hpp"

#include <nlohmann/json.hpp>

#include "core/file_io.hpp"

namespace macinfer::generate {

Result<GenerationConfig> load_generation_config(const std::filesystem::path& path) {
    auto text = read_text_file(path);
    if (!text) {
        return forward_error(text);
    }
    const auto root = nlohmann::json::parse(*text, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return fail(ErrorCode::Format, "{} is not a JSON object", path.string());
    }
    GenerationConfig config;
    const auto eos = root.find("eos_token_id");
    if (eos == root.end()) {
        return fail(ErrorCode::Format, "{} has no eos_token_id", path.string());
    }
    const auto add = [&](const nlohmann::json& value) -> Status {
        if (!value.is_number_integer()) {
            return fail(ErrorCode::Format, "{}: eos_token_id {} is not a whole number",
                        path.string(), value.dump());
        }
        config.stop_tokens.push_back(value.get<std::int32_t>());
        return {};
    };
    if (eos->is_array()) {
        for (const auto& value : *eos) {
            if (auto ok = add(value); !ok) {
                return forward_error(ok);
            }
        }
    } else if (auto ok = add(*eos); !ok) {
        return forward_error(ok);
    }
    return config;
}

} // namespace macinfer::generate
