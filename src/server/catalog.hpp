// What `macinfer serve` runs, and the model folders in a folder (design doc: Architecture;
// `macinfer serve`; ADR-062). The command `macinfer models`, GET /macinfer/v1/capabilities
// and the model object of GET /macinfer/v1/status all read this one table. So a client such
// as aistudio or jharness does not keep its own list of families, efforts and contexts, and
// that list cannot drift from the server.
//
// One server process runs one family: a folder of Inkling-2-Mini starts the server of
// Inkling-2-Mini, a folder of Qwen 4 the shared server with the Qwen 4 format, and any other
// start gives the server of DeepSeek-V4 (server/serve.hpp, server/inkling2/serve.hpp,
// server/shared/serve.hpp). Each family's request parser accepts its efforts.
#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "hub/model_store.hpp"
#include "model/family.hpp"

namespace macinfer::server {

struct ServedFamily {
    ModelFamily family = ModelFamily::Unknown;
    std::string_view id; // family_id(family)
    // Whether a request that says nothing about thinking gets it. DeepSeek-V4 thinks only
    // when a request turns thinking on. Inkling-2-Mini thinks unless a request turns it off.
    bool default_thinking = false;
    // The values of output_config.effort, from the least thinking to the most. The server of
    // DeepSeek-V4 also takes "medium" and reads it as "high", so its list leaves "medium" out.
    std::span<const std::string_view> efforts;
    // The effort of a request that turns thinking on and names no effort. It is the default
    // of the family's chat format (deepseek_chat.hpp, inkling2_chat.hpp).
    std::string_view default_effort;
    // The context of a load that names none: the default of serve's --context.
    std::int64_t default_context = 0;
};

// The families that `macinfer serve` runs.
std::span<const ServedFamily> served_families();
// The entry of a family, or nullptr when serve does not run it (gpt-oss, Unknown).
const ServedFamily* served_family(ModelFamily family);
const ServedFamily* served_family(std::string_view id);

// {"id", "serve": true, "default_thinking", "efforts", "default_effort",
// "default_context"}.
nlohmann::ordered_json family_json(const ServedFamily& family);
// The array of family_json() objects, in the order of served_families().
nlohmann::ordered_json supported_families_json();
// The body of GET /macinfer/v1/capabilities: server_version, control_api_version,
// active_family and supported_families.
nlohmann::ordered_json capabilities_json(std::string_view active_family);

// A model folder that find_model_folders() found.
struct ModelFolder {
    std::string id;             // the folder's name
    std::filesystem::path path; // absolute
    ModelFamily family = ModelFamily::Unknown;
    bool repacked = false;                   // experts::is_repacked() of <path>/macinfer
    std::optional<std::int64_t> max_context; // model_max_context() of the folder
    // The size, the state and the source of the folder on the SSD (hub/model_store.hpp).
    hub::FolderDisk disk;
};

// The model folders right inside `dir`, sorted by name. A model folder is a folder, or a link
// to one, with a config.json. Hidden folders and other entries are left out. A folder whose
// model_type no family knows is still listed, with family Unknown. An error when `dir` is not
// a readable folder.
Result<std::vector<ModelFolder>> find_model_folders(const std::filesystem::path& dir);

// {"id", "name", "path", "family" (a family id or null), "serve", "repacked", "max_context"
// (or null), "state" (hub::folder_state_id()), "bytes", "repo" and "commit" (the source that
// `macinfer pull` recorded, or null)}, and for a folder that serve runs also
// "default_thinking", "efforts", "default_effort" and "default_context".
nlohmann::ordered_json model_folder_json(const ModelFolder& folder);
// The output of `macinfer models --json`: server_version, supported_families and models.
nlohmann::ordered_json models_report_json(std::span<const ModelFolder> folders);

} // namespace macinfer::server
