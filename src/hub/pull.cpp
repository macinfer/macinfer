// `macinfer pull`: downloads a model folder from Hugging Face (hub/pull.hpp).
#include "hub/pull.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <thread>
#include <unistd.h>

#include "core/file_io.hpp"
#include "hub/digest.hpp"
#include "hub/http.hpp"
#include "hub/model_store.hpp"
#include "model/gemma4/config.hpp"
#include "model/glm5_next/config.hpp"
#include "model/mistral5/config.hpp"
#include "model/qwen4/config.hpp"

namespace macinfer::hub {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr double kGB = 1e9;

double gb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / kGB;
}

// a + b, or the largest value when the sum does not fit. Sizes come from the Hub, so a sum
// of them must never wrap around to a small number.
std::uint64_t add_bytes(std::uint64_t a, std::uint64_t b) {
    return b > std::numeric_limits<std::uint64_t>::max() - a
               ? std::numeric_limits<std::uint64_t>::max()
               : a + b;
}

// "1 file", "2 files".
std::string files_text(std::size_t count) {
    return std::format("{} {}", count, count == 1 ? "file" : "files");
}

// What the record keeps of one checked file.
struct RecordEntry {
    std::uint64_t size = 0;
    std::string checksum;
    std::int64_t mtime = 0; // the file's last write time, in the clock ticks of std::filesystem
};

std::int64_t mtime_of(const fs::path& path) {
    std::error_code error;
    const auto time = fs::last_write_time(path, error);
    return error ? 0 : static_cast<std::int64_t>(time.time_since_epoch().count());
}

// The record of a folder, or an empty one when the file is missing or broken. A broken record
// costs only time: the pull checks the files again.
std::map<std::string, RecordEntry> load_record(const fs::path& folder) {
    std::map<std::string, RecordEntry> record;
    auto text = read_text_file(folder / kRecordName);
    if (!text) {
        return record;
    }
    const auto root = nlohmann::json::parse(*text, nullptr, false);
    if (!root.is_object() || !root.contains("files") || !root["files"].is_object()) {
        return record;
    }
    for (const auto& [path, item] : root["files"].items()) {
        if (item.is_object() && item.contains("size") && item["size"].is_number_unsigned() &&
            item.contains("checksum") && item["checksum"].is_string() && item.contains("mtime") &&
            item["mtime"].is_number_integer()) {
            record[path] = {item["size"].get<std::uint64_t>(), item["checksum"].get<std::string>(),
                            item["mtime"].get<std::int64_t>()};
        }
    }
    return record;
}

// Writes the record into a temporary file and renames it, so a crash never leaves half a
// record behind.
Status save_record(const fs::path& folder, std::string_view repo, std::string_view commit,
                   const std::map<std::string, RecordEntry>& record) {
    nlohmann::ordered_json root;
    root["repo"] = repo;
    root["commit"] = commit;
    nlohmann::ordered_json files = nlohmann::ordered_json::object();
    for (const auto& [path, entry] : record) {
        files[path] = {{"size", entry.size}, {"checksum", entry.checksum}, {"mtime", entry.mtime}};
    }
    root["files"] = std::move(files);
    const fs::path temporary = folder / (std::string(kRecordName) + ".tmp");
    if (auto written = write_text_file(temporary, root.dump(2) + "\n"); !written) {
        return written;
    }
    std::error_code error;
    fs::rename(temporary, folder / kRecordName, error);
    if (error) {
        return fail(ErrorCode::Io, "cannot rename {}: {}", temporary.string(), error.message());
    }
    return {};
}

// The bytes of a file that already exists, following links, or nothing.
std::optional<std::uint64_t> existing_size(const fs::path& path) {
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return std::nullopt;
    }
    const auto size = fs::file_size(path, error);
    return error ? std::nullopt : std::optional<std::uint64_t>(size);
}

fs::path part_path(const fs::path& dest) {
    return dest.string() + std::string(kPartSuffix);
}

// The reporter of a pull, shared by worker threads: one call at a time.
class SharedReporter {
public:
    explicit SharedReporter(PullReporter& reporter) : reporter_(reporter) {}
    void line(std::string_view text) {
        const std::scoped_lock lock(mutex_);
        reporter_.line(text);
    }
    void progress(std::uint64_t done, std::uint64_t total) {
        const std::scoped_lock lock(mutex_);
        reporter_.progress(done, total);
    }

private:
    PullReporter& reporter_;
    std::mutex mutex_;
};

// Calls progress() about four times per second until it dies, and one last time then.
class ProgressTicker {
public:
    ProgressTicker(SharedReporter& reporter, const std::atomic<std::uint64_t>& done,
                   std::uint64_t total)
        : reporter_(reporter), done_(done), total_(total), thread_([this] { run(); }) {}
    ProgressTicker(const ProgressTicker&) = delete;
    ProgressTicker& operator=(const ProgressTicker&) = delete;
    ~ProgressTicker() {
        {
            const std::scoped_lock lock(mutex_);
            stopped_ = true;
        }
        wake_.notify_all();
        thread_.join();
        reporter_.progress(done_.load(), total_);
    }

private:
    void run() {
        std::unique_lock lock(mutex_);
        while (!wake_.wait_for(lock, std::chrono::milliseconds(250), [this] { return stopped_; })) {
            lock.unlock();
            reporter_.progress(done_.load(), total_);
            lock.lock();
        }
    }

    SharedReporter& reporter_;
    const std::atomic<std::uint64_t>& done_;
    std::uint64_t total_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopped_ = false;
    std::thread thread_;
};

// Runs work(i) for i in [0, count) on up to `jobs` threads. After the first error, the other
// threads take no new item, and `stop` tells running items to end early.
Status run_parallel(std::size_t count, int jobs, std::atomic<bool>& stop,
                    const std::function<Status(std::size_t)>& work) {
    std::atomic<std::size_t> next{0};
    std::mutex error_mutex;
    std::optional<Error> first_error;
    const auto worker = [&] {
        while (!stop.load()) {
            const std::size_t i = next.fetch_add(1);
            if (i >= count) {
                return;
            }
            if (auto done = work(i); !done) {
                const std::scoped_lock lock(error_mutex);
                if (!first_error) {
                    first_error = done.error();
                }
                stop.store(true);
            }
        }
    };
    const auto threads = static_cast<std::size_t>(std::max(1, jobs));
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < std::min(threads, count); ++t) {
        pool.emplace_back(worker);
    }
    for (auto& thread : pool) {
        thread.join();
    }
    if (first_error) {
        return std::unexpected(*first_error);
    }
    return {};
}

// The error of one try of a download, and whether another try can help.
struct AttemptError {
    Error error;
    bool retry = false;
};
using Attempt = std::expected<void, AttemptError>;

std::unexpected<AttemptError> attempt_failed(Error error, bool retry) {
    return std::unexpected(AttemptError{std::move(error), retry});
}

// Writes the body of a download into the part file and feeds the checksum. It starts at the
// end of the part file, or at byte 0 when the server sends the whole file.
class PartSink : public DownloadSink {
public:
    PartSink(const RepoFile& file, File& out, std::uint64_t offset, Hasher& hasher,
             std::atomic<std::uint64_t>& done, const std::atomic<bool>& stop)
        : file_(file), out_(out), position_(offset), hasher_(hasher), done_(done), stop_(stop) {}

    Status begin(const HttpResponse& head) override {
        if (head.status == 206) {
            // "Content-Range: bytes <first>-<last>/<size>": the first byte must be the one
            // that the request asked for.
            const auto range = head.header("content-range");
            const std::string expected = std::format("bytes {}-", position_);
            if (!range || !range->starts_with(expected)) {
                // The bytes do not fit the part file. The next try starts at byte 0.
                if (auto emptied = restart(); !emptied) {
                    return emptied;
                }
                return fail(ErrorCode::Io, "{}: the server sent another range ({})", file_.path,
                            range.value_or("none"));
            }
            return {};
        }
        // The server ignored the range and sends the whole file: start again at byte 0.
        return position_ > 0 ? restart() : Status{};
    }

    Status write(std::span<const std::byte> bytes) override {
        if (stop_.load()) {
            failed_ = true;
            return fail(ErrorCode::Io, "stopped after an error in another file");
        }
        if (position_ + bytes.size() > file_.size) {
            failed_ = true;
            return fail(ErrorCode::Format,
                        "{}: the server sent more than the {} bytes of the "
                        "file list",
                        file_.path, file_.size);
        }
        if (auto written = out_.write_exact(position_, bytes); !written) {
            failed_ = true; // for example a full SSD: another try does not help
            return written;
        }
        hasher_.update(bytes);
        position_ += bytes.size();
        done_.fetch_add(bytes.size());
        return {};
    }

    std::uint64_t position() const noexcept { return position_; }
    // The error came from the sink, not from the network.
    bool failed() const noexcept { return failed_; }

private:
    // Empties the part file, so the bytes of the body start at byte 0.
    Status restart() {
        if (::ftruncate(out_.fd(), 0) != 0) {
            failed_ = true;
            return fail(ErrorCode::Io, "cannot empty the part file of {}", file_.path);
        }
        done_.fetch_sub(position_);
        position_ = 0;
        hasher_ = Hasher(file_.checksum.kind, file_.size);
        return {};
    }

    const RepoFile& file_;
    File& out_;
    std::uint64_t position_;
    Hasher& hasher_;
    std::atomic<std::uint64_t>& done_;
    const std::atomic<bool>& stop_;
    bool failed_ = false;
};

// One try of one file: continue the part file, check the size and checksum, then rename.
Attempt download_attempt(const HubConfig& hub, std::string_view repo, std::string_view commit,
                         const RepoFile& file, const fs::path& dest,
                         std::atomic<std::uint64_t>& done, const std::atomic<bool>& stop) {
    const fs::path part = part_path(dest);
    std::error_code fs_error;
    fs::create_directories(dest.parent_path(), fs_error);
    if (fs_error) {
        return attempt_failed(
            Error{ErrorCode::Io, std::format("cannot create {}: {}", dest.parent_path().string(),
                                             fs_error.message())},
            false);
    }
    std::uint64_t offset = existing_size(part).value_or(0);
    if (offset > file.size) {
        // A part file of another version of the file: start again.
        fs::remove(part, fs_error);
        offset = 0;
    }
    auto out = File::open_write(part);
    if (!out) {
        return attempt_failed(out.error(), false);
    }
    Hasher hasher(file.checksum.kind, file.size);
    if (offset > 0) {
        // The checksum covers the whole file, so the bytes of the part file go in first.
        auto in = File::open_read(part);
        if (!in) {
            return attempt_failed(in.error(), false);
        }
        std::vector<std::byte> buffer(std::size_t{8} << 20);
        for (std::uint64_t at = 0; at < offset;) {
            const auto size =
                static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), offset - at));
            const std::span<std::byte> chunk(buffer.data(), size);
            if (auto read = in->read_exact(at, chunk); !read) {
                return attempt_failed(read.error(), false);
            }
            hasher.update(chunk);
            at += size;
        }
    }

    // A part file can already hold every byte, when a pull stopped after the download and
    // before the rename. A request for the bytes after its end would get HTTP 416, so the
    // part file goes to the checksum without a request.
    std::uint64_t received = offset;
    if (offset < file.size || file.size == 0) {
        PartSink sink(file, *out, offset, hasher, done, stop);
        const HttpRequest request{
            .url = file_url(hub, repo, commit, file.path), .token = hub.token, .offset = offset};
        auto response = http_download(request, sink);
        if (!response) {
            // A network failure can pass, a failure of the sink (disk, stop) cannot.
            return attempt_failed(response.error(), !sink.failed());
        }
        const long status = response->status;
        if (status == 416) {
            // The server cannot send the bytes after the end of the part file. The part file
            // does not fit the file, so the next try starts at byte 0.
            out = File();
            fs::remove(part, fs_error);
            done.fetch_sub(offset);
            return attempt_failed(
                Error{ErrorCode::Io, std::format("{}: the server refused the range from byte {} "
                                                 "(HTTP 416)",
                                                 file.path, offset)},
                true);
        }
        if (status != 200 && status != 206) {
            const bool passing = status == 408 || status == 429 || status >= 500;
            return attempt_failed(hub_status_error(status, repo, file.path), passing);
        }
        received = sink.position();
    }
    if (received != file.size) {
        return attempt_failed(Error{ErrorCode::Io, std::format("{}: got {} of {} bytes", file.path,
                                                               received, file.size)},
                              true);
    }
    const std::string checksum = hasher.finish();
    if (checksum != file.checksum.hex) {
        // The bytes are wrong somewhere, maybe in the old part. The next try starts at 0.
        out = File();
        fs::remove(part, fs_error);
        done.fetch_sub(file.size);
        return attempt_failed(
            Error{ErrorCode::Format, std::format("{}: the checksum {} differs from {} of the "
                                                 "file list",
                                                 file.path, checksum, file.checksum.hex)},
            true);
    }
    if (auto synced = out->sync(); !synced) {
        return attempt_failed(synced.error(), false);
    }
    out = File();
    // A rename replaces an old file, or a link, of the same name in one step.
    fs::rename(part, dest, fs_error);
    if (fs_error) {
        return attempt_failed(Error{ErrorCode::Io, std::format("cannot rename {}: {}",
                                                               part.string(), fs_error.message())},
                              false);
    }
    return {};
}

// Tries one file up to `attempts` times, with a doubling wait between the tries.
Status download_file(const PullOptions& options, std::string_view repo, std::string_view commit,
                     const RepoFile& file, const fs::path& dest, std::atomic<std::uint64_t>& done,
                     const std::atomic<bool>& stop, SharedReporter& reporter) {
    auto delay = options.retry_delay;
    for (int attempt = 1;; ++attempt) {
        auto tried = download_attempt(options.hub, repo, commit, file, dest, done, stop);
        if (tried) {
            return {};
        }
        if (!tried.error().retry || attempt >= options.attempts || stop.load()) {
            return std::unexpected(tried.error().error);
        }
        reporter.line(std::format("  try {} of {} for {} after: {}", attempt + 1, options.attempts,
                                  file.path, tried.error().error.message));
        std::this_thread::sleep_for(delay);
        delay *= 2;
    }
}

std::string seconds_text(double seconds) {
    if (seconds < 60) {
        return std::format("{:.1f} s", seconds);
    }
    const auto whole = static_cast<long>(seconds);
    return std::format("{}m{:02}s", whole / 60, whole % 60);
}

} // namespace

bool is_weight_file(std::string_view path) {
    static constexpr std::array<std::string_view, 9> kExtensions = {
        ".safetensors", ".bin", ".gguf", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".onnx"};
    return std::ranges::any_of(
        kExtensions, [&](std::string_view extension) { return path.ends_with(extension); });
}

Result<FileChoice> choose_files(std::span<const RepoFile> files,
                                const std::optional<std::string>& index_json) {
    std::set<std::string, std::less<>> wanted;
    if (index_json) {
        const auto index = nlohmann::json::parse(*index_json, nullptr, false);
        if (index.is_discarded() || !index.is_object() || !index.contains("weight_map") ||
            !index["weight_map"].is_object()) {
            return fail(ErrorCode::Format, "model.safetensors.index.json has no weight_map object");
        }
        for (const auto& [tensor, name] : index["weight_map"].items()) {
            if (!name.is_string()) {
                return fail(ErrorCode::Format, "model.safetensors.index.json names no file for {}",
                            tensor);
            }
            wanted.insert(name.get<std::string>());
        }
        for (const std::string& name : wanted) {
            const bool listed =
                std::ranges::any_of(files, [&](const RepoFile& file) { return file.path == name; });
            if (!listed) {
                return fail(ErrorCode::Format,
                            "model.safetensors.index.json names {}, but the repo has no such file",
                            name);
            }
        }
    }
    FileChoice choice;
    for (const RepoFile& file : files) {
        bool keep = true;
        if (is_weight_file(file.path)) {
            keep = index_json ? wanted.contains(file.path)
                              : file.path.ends_with(".safetensors") &&
                                    file.path.find('/') == std::string::npos;
        }
        (keep ? choice.keep : choice.skip).push_back(file);
    }
    return choice;
}

std::uint64_t repack_estimate(std::span<const RepoFile> files) {
    std::uint64_t bytes = 0;
    for (const RepoFile& file : files) {
        if (file.path.ends_with(".safetensors")) {
            bytes = add_bytes(bytes, file.size);
        }
    }
    return bytes;
}

bool repack_is_current(const std::filesystem::path& folder, std::span<const RepoFile> files) {
    // macinfer-repack writes experts.json last. A repack that stopped early leaves the old
    // experts.json, which is older than the new weights.
    const auto repacked_at = repack_time(folder);
    if (!repacked_at) {
        return false;
    }
    for (const RepoFile& file : files) {
        if (!is_repack_input(file.path)) {
            continue;
        }
        std::error_code error;
        const auto written = fs::last_write_time(folder / file.path, error);
        if (error || written > *repacked_at) {
            return false;
        }
    }
    return true;
}

Status check_free_space(std::uint64_t download_bytes, std::uint64_t repack_bytes,
                        std::uint64_t free_bytes) {
    const std::uint64_t need = add_bytes(download_bytes, repack_bytes);
    const std::uint64_t margin = std::max<std::uint64_t>(need / 100, 1'000'000'000);
    // free >= need + margin, written so that no sum can wrap around.
    if (need == 0 || (free_bytes >= need && free_bytes - need >= margin)) {
        return {};
    }
    return fail(ErrorCode::OutOfMemory,
                "the SSD has {:.1f} GB free, but the pull needs {:.1f} GB: {:.1f} GB for the "
                "download, {:.1f} GB for the repack and {:.1f} GB to keep free. Free some space, "
                "or pass --dir with a folder on another disk.",
                gb(free_bytes), gb(add_bytes(need, margin)), gb(download_bytes), gb(repack_bytes),
                gb(margin));
}

Result<PullResult> pull_model(const ModelRef& ref, const PullOptions& options, PullReporter& out) {
    SharedReporter reporter(out);
    const HubConfig& hub = options.hub;
    if (auto endpoint = check_endpoint(hub.endpoint); !endpoint) {
        return forward_error(endpoint);
    }

    // 1. The commit, the file list and the config of the repo.
    auto info = fetch_repo_info(hub, ref.repo, ref.revision);
    if (!info) {
        return forward_error(info);
    }
    auto files = fetch_file_list(hub, ref.repo, info->commit);
    if (!files) {
        return forward_error(files);
    }
    const auto listed = [&](std::string_view path) {
        return std::ranges::any_of(*files, [&](const RepoFile& file) { return file.path == path; });
    };
    const bool has_config_json = listed("config.json");
    const bool has_params_json = listed("params.json");
    if (!has_config_json && !has_params_json) {
        return fail(ErrorCode::Unsupported,
                    "{} has no config.json or params.json, so it is not a model that "
                    "MacInfer runs",
                    ref.repo);
    }
    std::string_view config_file = has_config_json ? "config.json" : "params.json";
    auto config = fetch_text_file(hub, ref.repo, info->commit, config_file);
    if (!config) {
        return forward_error(config);
    }
    ModelFamily family = model_family_from_config(*config);
    if (family == ModelFamily::Unknown && has_config_json && has_params_json) {
        auto params_text = fetch_text_file(hub, ref.repo, info->commit, "params.json");
        if (!params_text) {
            return forward_error(params_text);
        }
        const ModelFamily from_params = model_family_from_config(*params_text);
        if (from_params != ModelFamily::Unknown) {
            family = from_params;
            config = std::move(params_text);
            config_file = "params.json";
        }
    }
    if (family == ModelFamily::Unknown) {
        const auto root = nlohmann::json::parse(*config, nullptr, false);
        const std::string type =
            root.is_object() && root.contains("model_type") && root["model_type"].is_string()
                ? root["model_type"].get<std::string>()
                : std::string("none");
        return fail(ErrorCode::Unsupported,
                    "{} has model_type \"{}\". MacInfer runs gpt_oss, deepseek_v4, "
                    "inkling2_loop, qwen4_moe, glm5_next, gemma4 and mistral5.",
                    ref.repo, type);
    }
    // MacInfer runs Qwen 4 from its FP8 release: the repack copies the FP8 experts and n-gram
    // table with their block scales as they ship (milestone 11). A release in BF16 would need
    // weights that MacInfer quantizes itself, which it never does. So pull reads the config as
    // the engine does, and stops before the weights of a repo that the engine would refuse.
    if (family == ModelFamily::Qwen4) {
        auto qwen = qwen4::Qwen4Config::parse(*config);
        if (!qwen) {
            return fail(ErrorCode::Unsupported, "{} is a Qwen 4 model that MacInfer cannot run: {}",
                        ref.repo, qwen.error().message);
        }
        if (!qwen->fp8) {
            return fail(ErrorCode::Unsupported,
                        "{} holds Qwen 4 weights in BF16. MacInfer runs Qwen 4 from its FP8 "
                        "release, which `macinfer pull` knows as qwen4-35b-a3b-fp8 "
                        "(Qwen/Qwen4-35B-A3B-FP8), and never quantizes weights itself.",
                        ref.repo);
        }
    }

    if (family == ModelFamily::Glm5Next) {
        auto glm = glm5_next::Glm5NextConfig::parse(*config);
        if (!glm) {
            return fail(ErrorCode::Unsupported,
                        "{} is a GLM-5.3-Flash model that MacInfer cannot run: {}", ref.repo,
                        glm.error().message);
        }
        if (!glm->fp8) {
            return fail(ErrorCode::Unsupported,
                        "{} holds GLM-5.3-Flash weights in BF16. MacInfer runs GLM-5.3-Flash from "
                        "its FP8 release, which `macinfer pull` knows as glm-5.3-flash "
                        "(zai-org/GLM-5.3-Flash), and never quantizes weights itself.",
                        ref.repo);
        }
    }

    if (family == ModelFamily::Gemma4) {
        auto gemma = gemma4::Gemma4Config::parse(*config);
        if (!gemma) {
            return fail(ErrorCode::Unsupported,
                        "{} is a Gemma 4 model that MacInfer cannot run: {}", ref.repo,
                        gemma.error().message);
        }
    }

    if (family == ModelFamily::Mistral5) {
        // Prefer params.json when both config.json and params.json exist, matching
        // Mistral5Config::config_path().
        if (has_params_json && config_file != "params.json") {
            auto params_text = fetch_text_file(hub, ref.repo, info->commit, "params.json");
            if (!params_text) {
                return forward_error(params_text);
            }
            config = std::move(params_text);
            config_file = "params.json";
        }
        auto mistral = mistral5::Mistral5Config::parse(*config);
        if (!mistral) {
            return fail(ErrorCode::Unsupported,
                        "{} is a Mistral 5 model that MacInfer cannot run: {}", ref.repo,
                        mistral.error().message);
        }
    }

    // 2. The files that the engine reads.
    std::optional<std::string> index;
    const std::string_view index_file =
        listed("model.safetensors.index.json")
            ? "model.safetensors.index.json"
            : (listed("consolidated.safetensors.index.json") ? "consolidated.safetensors.index.json"
                                                             : "");
    if (!index_file.empty()) {
        auto text = fetch_text_file(hub, ref.repo, info->commit, index_file);
        if (!text) {
            return forward_error(text);
        }
        index = std::move(*text);
    }
    auto choice = choose_files(*files, index);
    if (!choice) {
        return forward_error(choice);
    }
    std::uint64_t total_bytes = 0;
    for (const RepoFile& file : choice->keep) {
        total_bytes = add_bytes(total_bytes, file.size);
    }
    const fs::path folder = options.models_dir / ref.folder;
    reporter.line(std::format("{} at commit {}, family {}{}{}", ref.repo,
                              info->commit.substr(0, 12), family_id(family).value_or("unknown"),
                              info->license.empty() ? "" : ", license ", info->license));
    reporter.line(std::format("{}, {}, into {}", files_text(choice->keep.size()),
                              size_text(total_bytes), folder.string()));
    if (!choice->skip.empty()) {
        std::string names;
        std::uint64_t skipped = 0;
        for (const RepoFile& file : choice->skip) {
            names += (names.empty() ? "" : ", ") + file.path;
            skipped = add_bytes(skipped, file.size);
        }
        reporter.line(std::format("skips {} weight {} that MacInfer does not read ({}): {}",
                                  choice->skip.size(), choice->skip.size() == 1 ? "file" : "files",
                                  size_text(skipped), names));
    }
    std::error_code fs_error;
    fs::create_directories(folder, fs_error);
    if (fs_error) {
        return fail(ErrorCode::Io, "cannot create {}: {}", folder.string(), fs_error.message());
    }

    // Which files are done, which need a check, and which need a download.
    auto record = load_record(folder);
    std::vector<const RepoFile*> to_check;
    std::vector<const RepoFile*> to_download;
    for (const RepoFile& file : choice->keep) {
        const fs::path dest = folder / file.path;
        const auto size = existing_size(dest);
        if (!size || *size != file.size) {
            to_download.push_back(&file);
            continue;
        }
        const auto entry = record.find(file.path);
        const bool trusted =
            !options.verify && entry != record.end() && entry->second.size == file.size &&
            entry->second.checksum == file.checksum.hex && entry->second.mtime == mtime_of(dest);
        if (!trusted) {
            to_check.push_back(&file);
        }
    }
    std::mutex record_mutex;
    const auto remember = [&](const RepoFile& file) -> Status {
        const std::scoped_lock lock(record_mutex);
        record[file.path] = {file.size, file.checksum.hex, mtime_of(folder / file.path)};
        return save_record(folder, ref.repo, info->commit, record);
    };

    std::atomic<bool> stop{false};
    if (!to_check.empty()) {
        std::uint64_t check_bytes = 0;
        for (const RepoFile* file : to_check) {
            check_bytes = add_bytes(check_bytes, file->size);
        }
        reporter.line(std::format("checks {} that {} already there ({})",
                                  files_text(to_check.size()), to_check.size() == 1 ? "is" : "are",
                                  size_text(check_bytes)));
        std::atomic<std::uint64_t> checked{0};
        std::mutex mismatch_mutex;
        std::vector<const RepoFile*> mismatched;
        {
            const ProgressTicker ticker(reporter, checked, check_bytes);
            auto ran =
                run_parallel(to_check.size(), options.jobs, stop, [&](std::size_t i) -> Status {
                    const RepoFile& file = *to_check[i];
                    auto checksum = file_checksum(folder / file.path, file.checksum.kind,
                                                  [&](std::uint64_t n) { checked.fetch_add(n); });
                    if (!checksum) {
                        return forward_error(checksum);
                    }
                    if (*checksum != file.checksum.hex) {
                        const std::scoped_lock lock(mismatch_mutex);
                        mismatched.push_back(&file);
                        return {};
                    }
                    return remember(file);
                });
            if (!ran) {
                return forward_error(ran);
            }
        }
        for (const RepoFile* file : mismatched) {
            reporter.line(std::format("{}: its checksum differs from the file list, so pull "
                                      "downloads it again",
                                      file->path));
            to_download.push_back(file);
        }
    }

    // 3. Space on the SSD.
    std::uint64_t download_bytes = 0;
    std::uint64_t part_bytes = 0;
    for (const RepoFile* file : to_download) {
        // A part file that is larger than the file belongs to another version of it. The
        // download deletes it and starts at byte 0.
        std::uint64_t part = existing_size(part_path(folder / file->path)).value_or(0);
        if (part > file->size) {
            part = 0;
        }
        part_bytes = add_bytes(part_bytes, part);
        download_bytes = add_bytes(download_bytes, file->size - part);
    }
    // macinfer-repack writes new files next to an old repack before it renames them, so a
    // repack after new weights needs the full space too.
    const bool inputs_change = std::ranges::any_of(
        to_download, [](const RepoFile* file) { return is_repack_input(file->path); });
    const bool repack_needed = inputs_change || !repack_is_current(folder, choice->keep);
    const std::uint64_t repack_bytes =
        options.count_repack && repack_needed ? repack_estimate(choice->keep) : 0;
    std::uint64_t free_bytes = 0;
    if (options.free_bytes) {
        free_bytes = options.free_bytes(folder);
    } else {
        const auto space = fs::space(folder, fs_error);
        if (fs_error) {
            return fail(ErrorCode::Io, "cannot read the free space of {}: {}", folder.string(),
                        fs_error.message());
        }
        free_bytes = space.available;
    }
    if (auto space = check_free_space(download_bytes, repack_bytes, free_bytes); !space) {
        return forward_error(space);
    }

    PullResult result;
    result.folder = folder;
    result.family = family;
    result.commit = info->commit;
    if (to_download.empty()) {
        reporter.line("every file is there, and every checksum matches");
        result.repack_due = !repack_is_current(folder, choice->keep);
        return result;
    }

    // 4. The downloads: small files first, so config.json and the tokenizer come early.
    std::ranges::sort(to_download, [](const RepoFile* a, const RepoFile* b) {
        return a->size != b->size ? a->size < b->size : a->path < b->path;
    });
    reporter.line(std::format(
        "downloads {}, {}{}", files_text(to_download.size()), size_text(download_bytes),
        part_bytes > 0 ? std::format(" ({} more are in part files)", size_text(part_bytes))
                       : std::string()));
    std::atomic<std::uint64_t> done{part_bytes};
    const auto start = Clock::now();
    {
        const ProgressTicker ticker(reporter, done, add_bytes(download_bytes, part_bytes));
        auto ran =
            run_parallel(to_download.size(), options.jobs, stop, [&](std::size_t i) -> Status {
                const RepoFile& file = *to_download[i];
                auto downloaded = download_file(options, ref.repo, info->commit, file,
                                                folder / file.path, done, stop, reporter);
                if (!downloaded) {
                    return downloaded;
                }
                reporter.line(std::format("  done {} ({})", file.path, size_text(file.size)));
                return remember(file);
            });
        if (!ran) {
            return forward_error(ran);
        }
    }
    result.download_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    result.downloaded_files = to_download.size();
    result.downloaded_bytes = download_bytes;
    result.repack_due = !repack_is_current(folder, choice->keep);
    const double rate = result.download_seconds > 0
                            ? static_cast<double>(download_bytes) / 1e6 / result.download_seconds
                            : 0.0;
    reporter.line(std::format("downloaded {} in {} ({:.0f} MB/s)", size_text(download_bytes),
                              seconds_text(result.download_seconds), rate));
    return result;
}

} // namespace macinfer::hub
