// `macinfer pull`: downloads a model folder from Hugging Face (design doc: Model downloads;
// ADR-087).
//
// A pull runs these steps:
// 1. It reads the commit and the file list of the repo, and its config.json. If the config
//    names a family that MacInfer does not run, or a Qwen 4 release that is not the FP8 one,
//    the pull stops before the first large file.
// 2. It picks the files. It takes every file except the weight files that the engine never
//    reads: weight files that model.safetensors.index.json does not list. Examples are the
//    drafter of Inkling-2-Mini and the copies for other engines in gpt-oss-20b.
// 3. It makes sure that the SSD has space for the download and for the repack after it. If
//    the folder has no current repack, or if a file that the repack reads will change, the
//    repack counts.
// 4. It downloads the missing files, several at once. Each file goes into "<name>.part"
//    first. After a break, the next pull continues at the end of the part file. A file gets
//    its final name only when its size and checksum match the file list.
// 5. It writes .macinfer-pull.json into the folder, the record of the checked files. A later
//    pull trusts a file of the record when its size and time did not change, so it does not
//    read a folder of 160 GB again. With verify, it reads every file again.
// The repack is a step of the command line after the pull (cli/main.cpp).
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "hub/catalog.hpp"
#include "hub/hub_api.hpp"
#include "model/family.hpp"

namespace macinfer::hub {

struct PullOptions {
    std::filesystem::path models_dir; // the folder of model folders
    HubConfig hub;
    bool verify = false;      // read every file again, also the files of the record
    bool count_repack = true; // the space check includes the repack
    int jobs = 4;             // files that download at the same time
    int attempts = 5;         // tries of one file before the pull fails
    // The wait before the second try. It doubles before each later try.
    std::chrono::milliseconds retry_delay{1000};
    // The free bytes of the volume of a folder. Empty: std::filesystem::space(). Tests set it.
    std::function<std::uint64_t(const std::filesystem::path&)> free_bytes;
};

// Where a pull tells what it does. Worker threads call it, but a pull never calls it from two
// threads at the same time.
class PullReporter {
public:
    virtual ~PullReporter() = default;
    // One finished step, as a line of text.
    virtual void line(std::string_view text) = 0;
    // The bytes done and the bytes in total of the current phase. A pull calls it about four
    // times per second while it checks or downloads files.
    virtual void progress(std::uint64_t done, std::uint64_t total) {
        (void)done;
        (void)total;
    }
};

struct PullResult {
    std::filesystem::path folder;
    ModelFamily family = ModelFamily::Unknown;
    std::string commit;
    std::size_t downloaded_files = 0;
    std::uint64_t downloaded_bytes = 0;
    double download_seconds = 0;
    // The folder needs macinfer-repack: it has no complete repack, or a file that the repack
    // reads is newer than the repack (repack_is_current()).
    bool repack_due = true;
};

Result<PullResult> pull_model(const ModelRef& ref, const PullOptions& options,
                              PullReporter& reporter);

// The steps of a pull that need no network, for tests.

// A file with the extension of a weight format: .safetensors, .bin, .gguf, .pt, .pth, .ckpt,
// .h5, .msgpack or .onnx.
bool is_weight_file(std::string_view path);

struct FileChoice {
    std::vector<RepoFile> keep;
    std::vector<RepoFile> skip; // weight files that the engine never reads
};

// With an index, the weight files that its weight_map names stay. Without an index, the
// .safetensors files at the top of the repo stay, the files that Checkpoint::open() reads.
// Every other file stays too. An index that names a file that the repo does not have is an
// error.
Result<FileChoice> choose_files(std::span<const RepoFile> files,
                                const std::optional<std::string>& index_json);

// The bytes that macinfer-repack will write, at most: the sum of the .safetensors files.
std::uint64_t repack_estimate(std::span<const RepoFile> files);

// Whether <folder>/macinfer holds a complete repack that is not older than any file of `files`
// that the repack reads (.safetensors files, the index, config.json). macinfer-repack writes
// experts.json last, so a repack that stopped early, or a pull with --no-repack after new
// weights, leaves an experts.json that is older than the weights. A repack that the user ran
// by hand after a download counts as current.
bool repack_is_current(const std::filesystem::path& folder, std::span<const RepoFile> files);

// An error with the numbers when the free bytes are fewer than the download and the repack
// need. A margin of 1% of the need, and at least 1 GB, stays free for macOS. The sums cannot
// wrap around, also for sizes near the 64-bit limit.
Status check_free_space(std::uint64_t download_bytes, std::uint64_t repack_bytes,
                        std::uint64_t free_bytes);

} // namespace macinfer::hub
