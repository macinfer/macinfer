// What `macinfer serve` runs, and the model folders in a folder (server/catalog.hpp).
#include "server/catalog.hpp"

#include "core/version.hpp"

#include <algorithm>
#include <array>
#include <system_error>

#include "experts/repack.hpp"
#include "server/status.hpp"

namespace macinfer::server {
namespace {

using Json = nlohmann::ordered_json;

// DeepSeek-V4's format has three efforts (deepseek_chat.cpp, kEffortPrompts).
constexpr std::array<std::string_view, 3> kDeepseekEfforts = {"low", "high", "max"};
// The names of Inkling's effort map that the Messages API takes (server/inkling2/format.cpp).
constexpr std::array<std::string_view, 4> kInkling2Efforts = {"low", "medium", "high", "max"};
// The names that the Qwen 4 format of the shared server takes (server/qwen4/format.hpp): low,
// high and max become low, high and xhigh. It also takes "medium" and reads it as "high", so
// the list leaves "medium" out, as DeepSeek-V4's does.
constexpr std::array<std::string_view, 3> kQwen4Efforts = {"low", "high", "max"};

// GLM-5.3-Flash supports low, high and max reasoning efforts (glm5_next_chat.hpp).
constexpr std::array<std::string_view, 3> kGlm5NextEfforts = {"low", "high", "max"};
// Gemma 4 toggles thinking on or off with no effort levels in chat_template.jinja.
constexpr std::array<std::string_view, 1> kGemma4Efforts = {"high"};
// Mistral 5 NemoChonk supports low, high, and max reasoning efforts (mistral5_chat.hpp).
constexpr std::array<std::string_view, 3> kMistral5Efforts = {"low", "high", "max"};

constexpr std::array<ServedFamily, 6> kServedFamilies = {{
    {.family = ModelFamily::DeepseekV4,
     .id = "deepseek-v4",
     .default_thinking = false,
     .efforts = kDeepseekEfforts,
     .default_effort = "low",
     .default_context = 65536},
    {.family = ModelFamily::Inkling2,
     .id = "inkling-2-mini",
     .default_thinking = true,
     .efforts = kInkling2Efforts,
     .default_effort = "high",
     // 65,536 positions take 2 GiB of bfloat16 caches (ADR-080) and leave 9.46 GB of expert
     // cache on a 24 GB Mac. Longer contexts take --context.
     .default_context = 65536},
    {.family = ModelFamily::Qwen4,
     .id = "qwen4",
     .default_thinking = true,
     .efforts = kQwen4Efforts,
     .default_effort = "high",
     // Only 10 of its 40 layers keep keys and values: 65,536 positions take about 1.3 GB.
     .default_context = 65536},
    {.family = ModelFamily::Glm5Next,
     .id = "glm5-next",
     .default_thinking = true,
     .efforts = kGlm5NextEfforts,
     .default_effort = "max",
     // Only 11 of its 45 layers are DSA with 512-dim latent KV cache: 65,536 positions take 1.48
     // GB.
     .default_context = 65536},
    {.family = ModelFamily::Gemma4,
     .id = "gemma4",
     .default_thinking = false,
     .efforts = kGemma4Efforts,
     .default_effort = "high",
     // 25 sliding layers (window 1,024) plus 5 global k_eq_v layers in bfloat16: 65,536 positions
     // take 0.89 GB.
     .default_context = 65536},
    {.family = ModelFamily::Mistral5,
     .id = "mistral5",
     .default_thinking = true,
     .efforts = kMistral5Efforts,
     .default_effort = "high",
     // Sparse MQA (n_kv_heads = 1, head_dim = 256) plus 128-dim DSA indexer keys in bfloat16 on 8
     // (Nano) or 12 (Flash) blocks: 65,536 positions take 0.67 GB (Nano) or 1.01 GB (Flash).
     .default_context = 65536},
}};

Json efforts_json(const ServedFamily& family) {
    Json efforts = Json::array();
    for (const std::string_view effort : family.efforts) {
        efforts.push_back(effort);
    }
    return efforts;
}

} // namespace

std::span<const ServedFamily> served_families() {
    return kServedFamilies;
}

const ServedFamily* served_family(ModelFamily family) {
    const auto found = std::ranges::find(kServedFamilies, family, &ServedFamily::family);
    return found == kServedFamilies.end() ? nullptr : &*found;
}

const ServedFamily* served_family(std::string_view id) {
    const auto found = std::ranges::find(kServedFamilies, id, &ServedFamily::id);
    return found == kServedFamilies.end() ? nullptr : &*found;
}

Json family_json(const ServedFamily& family) {
    return {{"id", family.id},
            {"serve", true},
            {"default_thinking", family.default_thinking},
            {"efforts", efforts_json(family)},
            {"default_effort", family.default_effort},
            {"default_context", family.default_context}};
}

Json supported_families_json() {
    Json families = Json::array();
    for (const ServedFamily& family : kServedFamilies) {
        families.push_back(family_json(family));
    }
    return families;
}

Json capabilities_json(std::string_view active_family) {
    return {{"server_version", macinfer::version()},
            {"control_api_version", kControlApiVersion},
            {"active_family", active_family},
            {"supported_families", supported_families_json()}};
}

Result<std::vector<ModelFolder>> find_model_folders(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code error;
    const fs::path root = fs::absolute(dir, error);
    if (error || !fs::is_directory(root, error)) {
        return fail(ErrorCode::NotFound, "{} is not a folder", dir.string());
    }
    std::vector<ModelFolder> folders;
    // increment(error) instead of a range-for, which throws when the next entry fails.
    for (fs::directory_iterator it(root, error); !error && it != fs::directory_iterator();
         it.increment(error)) {
        const fs::path& path = it->path();
        const std::string name = path.filename().string();
        // is_directory() follows a link, so a link to a model folder counts as one.
        std::error_code ignored;
        if (name.starts_with('.') || !fs::is_directory(path, ignored) ||
            (!fs::is_regular_file(path / "config.json", ignored) &&
             !fs::is_regular_file(path / "params.json", ignored))) {
            continue;
        }
        folders.push_back({.id = name,
                           .path = path,
                           .family = model_family(path),
                           .repacked = experts::is_repacked(path / "macinfer"),
                           .max_context = model_max_context(path),
                           .disk = hub::read_folder_disk(path)});
    }
    if (error) {
        return fail(ErrorCode::Io, "cannot read {}: {}", root.string(), error.message());
    }
    std::ranges::sort(folders, {}, &ModelFolder::id);
    return folders;
}

Json model_folder_json(const ModelFolder& folder) {
    const auto id = family_id(folder.family);
    const ServedFamily* served = served_family(folder.family);
    Json out = {{"id", folder.id},
                {"name", folder.id},
                {"path", folder.path.string()},
                {"family", id ? Json(*id) : Json(nullptr)},
                {"serve", served != nullptr},
                {"repacked", folder.repacked},
                {"max_context", folder.max_context ? Json(*folder.max_context) : Json(nullptr)},
                {"state", hub::folder_state_id(folder.disk.state)},
                {"bytes", folder.disk.bytes},
                {"repo", folder.disk.repo ? Json(*folder.disk.repo) : Json(nullptr)},
                {"commit", folder.disk.commit ? Json(*folder.disk.commit) : Json(nullptr)}};
    if (served != nullptr) {
        out["default_thinking"] = served->default_thinking;
        out["efforts"] = efforts_json(*served);
        out["default_effort"] = served->default_effort;
        out["default_context"] = served->default_context;
    }
    return out;
}

Json models_report_json(std::span<const ModelFolder> folders) {
    Json models = Json::array();
    for (const ModelFolder& folder : folders) {
        models.push_back(model_folder_json(folder));
    }
    return {{"server_version", macinfer::version()},
            {"supported_families", supported_families_json()},
            {"models", std::move(models)}};
}

} // namespace macinfer::server
