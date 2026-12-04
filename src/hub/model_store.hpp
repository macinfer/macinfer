// The model folders on the SSD (design doc: Model downloads; ADR-088): their size, what they
// still need before a model runs, the repo that `macinfer pull` got them from, and their
// removal with `macinfer rm`. `macinfer models` shows the first three for each folder.
//
// A model folder holds the checkpoint as Hugging Face stores it, and in macinfer/ the repack
// that the runners read, so it takes about twice the size of the checkpoint. For example, a
// folder of DeepSeek-V4-Flash-0731 takes about 323 GB: 167 GB of checkpoint and 156 GB of
// repack. The size of each folder tells the user which folder to remove when the SSD is full.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "core/error.hpp"

namespace macinfer::hub {

// A file that macinfer-repack reads: a .safetensors file, the index or config.json. `path` is
// relative to the model folder.
bool is_repack_input(std::string_view path);

// The time of the folder's repack: the last write time of macinfer/experts.json, which
// macinfer-repack writes last. Empty when the folder has no complete repack
// (experts::is_repacked()).
std::optional<std::filesystem::file_time_type> repack_time(const std::filesystem::path& folder);

// A size for a line of text, in KB, MB or GB, so that a small file does not show as "0.0 GB".
std::string size_text(std::uint64_t bytes);

// What a model folder needs before a model runs from it.
enum class FolderState {
    Ready,           // a current repack, and no stopped download
    NotRepacked,     // no complete repack: run macinfer-repack
    RepackDue,       // a file that the repack reads is newer than the repack
    DownloadStopped, // part files of a pull that stopped: run the same pull again
};
// "ready", "not_repacked", "repack_due", "download_stopped": the values of `--json`.
std::string_view folder_state_id(FolderState state);
// "ready", "not repacked", "repack due", "download stopped": the words of the table.
std::string_view folder_state_text(FolderState state);

// What a model folder holds on the SSD.
struct FolderDisk {
    // The bytes of the regular files in the folder and its subfolders. Links inside the folder
    // are not followed, so this is what a removal of the folder frees. When the folder itself
    // is a link, these are the files of the folder that the link names.
    std::uint64_t bytes = 0;
    std::size_t part_files = 0;        // "*.part" files of a pull that stopped
    std::optional<std::string> repo;   // the repo in .macinfer-pull.json
    std::optional<std::string> commit; // the commit in .macinfer-pull.json
    FolderState state = FolderState::NotRepacked;
};

// Reads the names, sizes and times of the folder's files. Of their contents it reads only
// .macinfer-pull.json and model.safetensors.index.json. A file that it cannot read counts as 0
// bytes, so every folder gets an answer.
//
// The repack is due when config.json, the index or a weight file that the index lists is newer
// than macinfer/experts.json. Without an index, the weight files are the .safetensors files at
// the top of the folder, as in `macinfer pull`. A missing weight file does not make the repack
// due, because the runners read the weights only from the repack.
FolderDisk read_folder_disk(const std::filesystem::path& folder);

// The name of the folder that `text` names in a models folder. `text` is one of these:
// - the name of a folder, as `macinfer models` shows it, for example "gpt-oss-20b"
// - a short name of the catalog, for example "inkling-2-mini"
// - a Hugging Face repo id: the folder that `macinfer pull` makes for it, for example
//   "inkling-2-mini" for "thinkingmachines/Inkling-2-Mini"
// A path, a hidden name, "." and ".." are errors, so the name never leaves the models folder.
// A revision ("owner/name@v2") is an error too: one folder holds one revision.
Result<std::string> model_folder_name(std::string_view text);

// A model folder that `macinfer rm` removes.
struct RemovalTarget {
    std::filesystem::path path; // <models_dir>/<name>
    // A link to a folder: the removal deletes the link, and the files that it names stay.
    bool is_link = false;
    std::filesystem::path link_target;
    std::uint64_t bytes = 0; // what the removal frees: 0 for a link
};

// Finds the folder `name` (model_folder_name()) right inside `models_dir` for a removal. A link
// is always accepted, because its removal deletes no file. A folder must look like a model
// folder: it holds config.json, .macinfer-pull.json, macinfer/experts.json or a part file. So a
// wrong --dir never removes a folder of the user's documents.
Result<RemovalTarget> find_removal_target(const std::filesystem::path& models_dir,
                                          std::string_view name);

// Deletes the link, or the folder with everything in it. When a file cannot be deleted, the
// error names the folder, and the files that were not deleted yet stay.
Status remove_model_folder(const RemovalTarget& target);

} // namespace macinfer::hub
