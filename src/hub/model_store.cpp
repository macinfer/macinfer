// The model folders on the SSD: size, state, source and removal (hub/model_store.hpp).
#include "hub/model_store.hpp"

#include <format>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <system_error>
#include <vector>

#include "core/file_io.hpp"
#include "experts/repack.hpp"
#include "hub/catalog.hpp"
#include "hub/hub_api.hpp"

namespace macinfer::hub {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kRepackFolder = "macinfer";
constexpr std::string_view kIndexName = "model.safetensors.index.json";
constexpr std::string_view kConsolidatedIndexName = "consolidated.safetensors.index.json";

struct FileScan {
    std::uint64_t bytes = 0;
    std::size_t part_files = 0;
};

// Adds the sizes of the regular files in `folder` and below it, and counts the part files. The
// walk does not follow links inside the folder: a link costs no space, and a link to a parent
// folder would never end. A subfolder that the user cannot read is left out.
FileScan scan_files(const fs::path& folder) {
    FileScan scan;
    std::error_code error;
    // increment(error) instead of a range-for, which throws when the next entry fails.
    for (fs::recursive_directory_iterator it(folder, fs::directory_options::skip_permission_denied,
                                             error);
         !error && it != fs::recursive_directory_iterator(); it.increment(error)) {
        std::error_code ignored;
        if (!fs::is_regular_file(it->symlink_status(ignored))) {
            continue;
        }
        const std::uint64_t size = it->file_size(ignored);
        if (!ignored) {
            // A sum that cannot wrap around to a small number.
            scan.bytes = size > std::numeric_limits<std::uint64_t>::max() - scan.bytes
                             ? std::numeric_limits<std::uint64_t>::max()
                             : scan.bytes + size;
        }
        if (it->path().filename().string().ends_with(kPartSuffix)) {
            ++scan.part_files;
        }
    }
    return scan;
}

// The files that macinfer-repack reads, relative to the folder: config.json, and the index
// with the weight files that it lists. Without an index, the .safetensors files at the top of
// the folder (choose_files() in hub/pull.hpp makes the same choice).
std::vector<std::string> repack_inputs(const fs::path& folder) {
    std::vector<std::string> inputs;
    std::error_code error;
    if (fs::is_regular_file(folder / "config.json", error)) {
        inputs.emplace_back("config.json");
    }
    if (fs::is_regular_file(folder / "params.json", error)) {
        inputs.emplace_back("params.json");
    }
    std::string_view index_name;
    if (fs::is_regular_file(folder / kIndexName, error)) {
        index_name = kIndexName;
    } else if (fs::is_regular_file(folder / kConsolidatedIndexName, error)) {
        index_name = kConsolidatedIndexName;
    }
    if (!index_name.empty()) {
        inputs.emplace_back(index_name);
        const auto text = read_text_file(folder / index_name);
        if (!text) {
            return inputs;
        }
        const auto index = nlohmann::json::parse(*text, nullptr, false);
        if (!index.is_object() || !index.contains("weight_map") ||
            !index["weight_map"].is_object()) {
            return inputs;
        }
        // Each tensor names its file, so most files appear many times.
        std::set<std::string> files;
        for (const auto& item : index["weight_map"].items()) {
            if (item.value().is_string()) {
                files.insert(item.value().get<std::string>());
            }
        }
        inputs.insert(inputs.end(), files.begin(), files.end());
        return inputs;
    }
    for (fs::directory_iterator it(folder, error); !error && it != fs::directory_iterator();
         it.increment(error)) {
        std::string name = it->path().filename().string();
        if (name.ends_with(".safetensors")) {
            inputs.push_back(std::move(name));
        }
    }
    return inputs;
}

FolderState state_of(const fs::path& folder, std::size_t part_files) {
    if (part_files > 0) {
        return FolderState::DownloadStopped;
    }
    const auto repacked_at = repack_time(folder);
    if (!repacked_at) {
        return FolderState::NotRepacked;
    }
    for (const std::string& input : repack_inputs(folder)) {
        std::error_code error;
        const auto written = fs::last_write_time(folder / input, error);
        if (!error && written > *repacked_at) {
            return FolderState::RepackDue;
        }
    }
    return FolderState::Ready;
}

// The repo and the commit that `macinfer pull` wrote into the record. A folder that pull did
// not make has no record, and a broken record gives no source.
void read_source(const fs::path& folder, FolderDisk& disk) {
    const auto text = read_text_file(folder / kRecordName);
    if (!text) {
        return;
    }
    const auto root = nlohmann::json::parse(*text, nullptr, false);
    if (!root.is_object()) {
        return;
    }
    if (root.contains("repo") && root["repo"].is_string()) {
        disk.repo = root["repo"].get<std::string>();
    }
    if (root.contains("commit") && root["commit"].is_string()) {
        disk.commit = root["commit"].get<std::string>();
    }
}

// True when the folder holds a file that only a model folder has. `macinfer pull` writes
// config.json among its first files, so even a pull that stopped early leaves one of these.
bool looks_like_model_folder(const fs::path& folder) {
    std::error_code error;
    if (fs::is_regular_file(folder / "config.json", error) ||
        fs::is_regular_file(folder / "params.json", error) ||
        fs::is_regular_file(folder / kRecordName, error) ||
        fs::is_regular_file(folder / kRepackFolder / "experts.json", error)) {
        return true;
    }
    for (fs::directory_iterator it(folder, error); !error && it != fs::directory_iterator();
         it.increment(error)) {
        if (it->path().filename().string().ends_with(kPartSuffix)) {
            return true;
        }
    }
    return false;
}

} // namespace

bool is_repack_input(std::string_view path) {
    return path.ends_with(".safetensors") || path == kIndexName || path == kConsolidatedIndexName ||
           path == "config.json" || path == "params.json";
}

std::optional<fs::file_time_type> repack_time(const fs::path& folder) {
    const fs::path repack = folder / kRepackFolder;
    if (!experts::is_repacked(repack)) {
        return std::nullopt;
    }
    std::error_code error;
    const auto written = fs::last_write_time(repack / "experts.json", error);
    if (error) {
        return std::nullopt;
    }
    return written;
}

std::string size_text(std::uint64_t bytes) {
    const auto value = static_cast<double>(bytes);
    if (bytes < 1'000'000) {
        return std::format("{:.1f} KB", value / 1e3);
    }
    if (bytes < 1'000'000'000) {
        return std::format("{:.1f} MB", value / 1e6);
    }
    return std::format("{:.1f} GB", value / 1e9);
}

std::string_view folder_state_id(FolderState state) {
    switch (state) {
    case FolderState::Ready:
        return "ready";
    case FolderState::NotRepacked:
        return "not_repacked";
    case FolderState::RepackDue:
        return "repack_due";
    case FolderState::DownloadStopped:
        return "download_stopped";
    }
    return "not_repacked";
}

std::string_view folder_state_text(FolderState state) {
    switch (state) {
    case FolderState::Ready:
        return "ready";
    case FolderState::NotRepacked:
        return "not repacked";
    case FolderState::RepackDue:
        return "repack due";
    case FolderState::DownloadStopped:
        return "download stopped";
    }
    return "not repacked";
}

FolderDisk read_folder_disk(const fs::path& folder) {
    const FileScan scan = scan_files(folder);
    FolderDisk disk{.bytes = scan.bytes, .part_files = scan.part_files};
    read_source(folder, disk);
    disk.state = state_of(folder, scan.part_files);
    return disk;
}

Result<std::string> model_folder_name(std::string_view text) {
    if (text.find('@') != std::string_view::npos) {
        return fail(ErrorCode::InvalidArgument,
                    "\"{}\" names a revision, but one model folder holds one revision. Use the "
                    "id that macinfer models shows",
                    text);
    }
    std::string name(text);
    if (text.find('/') != std::string_view::npos) {
        // "owner/name", maybe with a "hf.co/" prefix: the folder that pull makes for it.
        auto ref = parse_model_ref(text);
        if (!ref) {
            return fail(ErrorCode::InvalidArgument,
                        "\"{}\" is not a model folder name or a Hugging Face repo id. Use the id "
                        "that macinfer models shows, not a path",
                        text);
        }
        name = ref->folder;
    }
    // A repo id cannot hold "/" or a NUL byte in its name, but ".hidden" is a valid repo name.
    if (name.empty() || name.starts_with('.') || name.find('\0') != std::string::npos) {
        return fail(ErrorCode::InvalidArgument, "\"{}\" is not a model folder name", text);
    }
    return name;
}

Result<RemovalTarget> find_removal_target(const fs::path& models_dir, std::string_view name) {
    std::error_code error;
    const fs::path dir = fs::absolute(models_dir, error);
    if (error || !fs::is_directory(dir, error)) {
        return fail(ErrorCode::NotFound, "{} is not a folder", models_dir.string());
    }
    RemovalTarget target{.path = dir / name};
    const fs::file_status status = fs::symlink_status(target.path, error);
    if (error || !fs::exists(status)) {
        return fail(ErrorCode::NotFound, "{} has no model folder \"{}\"", dir.string(), name);
    }
    if (fs::is_symlink(status)) {
        target.is_link = true;
        target.link_target = fs::read_symlink(target.path, error);
        return target;
    }
    if (!fs::is_directory(status)) {
        return fail(ErrorCode::InvalidArgument, "{} is not a folder", target.path.string());
    }
    if (!looks_like_model_folder(target.path)) {
        return fail(ErrorCode::InvalidArgument,
                    "{} is not a model folder: it has no config.json, .macinfer-pull.json, "
                    "repack or part file",
                    target.path.string());
    }
    target.bytes = scan_files(target.path).bytes;
    return target;
}

Status remove_model_folder(const RemovalTarget& target) {
    std::error_code error;
    // remove_all() deletes links inside the folder, not the files that they name.
    if (target.is_link) {
        fs::remove(target.path, error);
    } else {
        fs::remove_all(target.path, error);
    }
    if (error) {
        return fail(ErrorCode::Io, "cannot delete {}: {}. The files that were not deleted stay",
                    target.path.string(), error.message());
    }
    return {};
}

} // namespace macinfer::hub
