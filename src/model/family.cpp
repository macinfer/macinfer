// The model family of a model folder (model/family.hpp).
#include "model/family.hpp"

#include <nlohmann/json.hpp>
#include <string>

#include "core/file_io.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/gemma4/config.hpp"
#include "model/glm5_next/config.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/inkling2/config.hpp"
#include "model/mistral5/config.hpp"
#include "model/qwen4/config.hpp"

namespace macinfer {

ModelFamily model_family(const std::filesystem::path& dir) {
    if (auto text = read_text_file(dir / "config.json")) {
        const ModelFamily family = model_family_from_config(*text);
        if (family != ModelFamily::Unknown) {
            return family;
        }
    }
    if (auto params = read_text_file(dir / "params.json")) {
        return model_family_from_config(*params);
    }
    return ModelFamily::Unknown;
}

ModelFamily model_family_from_config(std::string_view config_json) {
    const auto root = nlohmann::json::parse(config_json, nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
        return ModelFamily::Unknown;
    }
    const auto found = root.find("model_type");
    if (found != root.end() && found->is_string()) {
        const auto type = found->get<std::string>();
        if (type == "deepseek_v4") {
            return ModelFamily::DeepseekV4;
        }
        if (type == "inkling2_loop") {
            return ModelFamily::Inkling2;
        }
        if (type == "gpt_oss") {
            return ModelFamily::GptOss;
        }
        if (type == "qwen4_moe") {
            return ModelFamily::Qwen4;
        }
        if (type == "glm5_next") {
            return ModelFamily::Glm5Next;
        }
        if (type == "gemma4") {
            return ModelFamily::Gemma4;
        }
        if (type == "mistral_large5" || type == "mistral5") {
            return ModelFamily::Mistral5;
        }
    }
    if (mistral5::Mistral5Config::is_mistral5_json(config_json)) {
        return ModelFamily::Mistral5;
    }
    return ModelFamily::Unknown;
}

std::optional<std::string_view> family_id(ModelFamily family) {
    switch (family) {
    case ModelFamily::GptOss:
        return "gpt-oss";
    case ModelFamily::DeepseekV4:
        return "deepseek-v4";
    case ModelFamily::Inkling2:
        return "inkling-2-mini";
    case ModelFamily::Qwen4:
        return "qwen4";
    case ModelFamily::Glm5Next:
        return "glm5-next";
    case ModelFamily::Gemma4:
        return "gemma4";
    case ModelFamily::Mistral5:
        return "mistral5";
    case ModelFamily::Unknown:
        break;
    }
    return std::nullopt;
}

std::optional<std::int64_t> model_max_context(const std::filesystem::path& dir) {
    // Each parser checks the whole file, so a config that a runner refuses gives nothing.
    const auto positions = [](const auto& config) -> std::optional<std::int64_t> {
        if (!config || config->max_position_embeddings <= 0) {
            return std::nullopt;
        }
        return config->max_position_embeddings;
    };
    const auto path = dir / "config.json";
    switch (model_family(dir)) {
    case ModelFamily::DeepseekV4:
        return positions(deepseek_v4::DeepseekV4Config::load(path));
    case ModelFamily::Inkling2:
        return positions(inkling2::Inkling2Config::load(path));
    case ModelFamily::GptOss:
        return positions(gpt_oss::GptOssConfig::load(path));
    case ModelFamily::Qwen4:
        return positions(qwen4::Qwen4Config::load(path));
    case ModelFamily::Glm5Next:
        return positions(glm5_next::Glm5NextConfig::load(path));
    case ModelFamily::Gemma4:
        return positions(gemma4::Gemma4Config::load(path));
    case ModelFamily::Mistral5:
        return positions(mistral5::Mistral5Config::load_dir(dir));
    case ModelFamily::Unknown:
        break;
    }
    return std::nullopt;
}

} // namespace macinfer
