// The Hugging Face Hub API that `macinfer pull` reads (hub/hub_api.hpp).
#include "hub/hub_api.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <set>

#include "core/file_io.hpp"
#include "hub/http.hpp"

namespace macinfer::hub {
namespace {

std::string env_text(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    return text;
}

// The token file of huggingface_hub, in the order that the Python library looks for it.
std::filesystem::path token_file() {
    if (auto path = env_text("HF_TOKEN_PATH"); !path.empty()) {
        return path;
    }
    if (auto home = env_text("HF_HOME"); !home.empty()) {
        return std::filesystem::path(home) / "token";
    }
    if (auto cache = env_text("XDG_CACHE_HOME"); !cache.empty()) {
        return std::filesystem::path(cache) / "huggingface" / "token";
    }
    if (auto home = env_text("HOME"); !home.empty()) {
        return std::filesystem::path(home) / ".cache" / "huggingface" / "token";
    }
    return {};
}

bool is_name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
           c == '_' || c == '.';
}

// One part of a repo id: not empty, only name characters, and not "." or "..".
bool is_name(std::string_view part) {
    if (part.empty() || part == "." || part == "..") {
        return false;
    }
    for (const char c : part) {
        if (!is_name_char(c)) {
            return false;
        }
    }
    return true;
}

Result<nlohmann::json> parse_json(std::string_view json, std::string_view what) {
    auto root = nlohmann::json::parse(json, nullptr, false);
    if (root.is_discarded()) {
        return fail(ErrorCode::Format, "the {} from the Hub is not JSON", what);
    }
    return root;
}

std::string api_url(const HubConfig& hub, std::string_view repo, std::string_view route,
                    std::string_view revision) {
    return std::format("{}/api/models/{}/{}/{}", hub.endpoint, repo, route,
                       percent_encode(revision, false));
}

// ASCII lowercase. A macOS volume usually ignores case in file names, so pull compares names
// without case.
std::string lowercase(std::string_view text) {
    std::string out(text);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

// The largest file size that pull accepts from a file list: 1 PB. The largest real file is a
// few tens of GB, and the bound keeps every sum of sizes far from an overflow.
constexpr std::uint64_t kMaxFileSize = 1'000'000'000'000'000;

} // namespace

HubConfig hub_config_from_env() {
    HubConfig hub;
    if (auto endpoint = env_text("HF_ENDPOINT"); !endpoint.empty()) {
        while (endpoint.ends_with('/')) {
            endpoint.pop_back();
        }
        hub.endpoint = endpoint;
    }
    if (auto token = env_text("HF_TOKEN"); !token.empty()) {
        hub.token = trim(token);
        return hub;
    }
    if (const auto path = token_file(); !path.empty()) {
        std::error_code error;
        if (std::filesystem::is_regular_file(path, error)) {
            if (auto text = read_text_file(path)) {
                hub.token = trim(*text);
            }
        }
    }
    return hub;
}

Status check_repo_id(std::string_view repo) {
    const auto slash = repo.find('/');
    if (slash == std::string_view::npos || !is_name(repo.substr(0, slash)) ||
        !is_name(repo.substr(slash + 1))) {
        return fail(ErrorCode::InvalidArgument,
                    "\"{}\" is not a Hugging Face repo id; it must be owner/name, with letters, "
                    "digits, \"-\", \"_\" and \".\"",
                    repo);
    }
    return {};
}

Status check_repo_path(std::string_view path) {
    const auto refuse = [&] {
        return fail(ErrorCode::Format, "the repo has a file path that pull refuses: \"{}\"", path);
    };
    if (path.empty() || path.front() == '/' || path.find('\\') != std::string_view::npos ||
        path.find('\0') != std::string_view::npos) {
        return refuse();
    }
    std::size_t start = 0;
    while (start <= path.size()) {
        const auto end = std::min(path.find('/', start), path.size());
        const auto part = path.substr(start, end - start);
        if (part.empty() || part == "." || part == "..") {
            return refuse();
        }
        start = end + 1;
    }
    // Names that pull and the repack use in the folder: a part file of a download, the record
    // of the pull and its temporary file, and the repack folder.
    const std::string lower = lowercase(path);
    const std::string first = lower.substr(0, lower.find('/'));
    if (lower.ends_with(kPartSuffix) || first == "macinfer" || first.starts_with(kRecordName)) {
        return fail(ErrorCode::Format, "the repo has a file path that pull uses for itself: \"{}\"",
                    path);
    }
    return {};
}

Status check_unique_paths(std::span<const RepoFile> files) {
    std::set<std::string, std::less<>> seen;
    for (const RepoFile& file : files) {
        if (!seen.insert(lowercase(file.path)).second) {
            return fail(ErrorCode::Format,
                        "the file list from the Hub names \"{}\" twice (case does not count on "
                        "macOS)",
                        file.path);
        }
    }
    return {};
}

Status check_endpoint(std::string_view endpoint) {
    if (is_https_url(endpoint) ||
        (starts_with_scheme(endpoint, "http") && is_loopback_url(endpoint))) {
        return {};
    }
    return fail(ErrorCode::InvalidArgument,
                "HF_ENDPOINT \"{}\" must start with https://. Plain http:// works only for "
                "127.0.0.1, localhost and [::1], because a token would go over the network as "
                "clear text.",
                endpoint);
}

std::string percent_encode(std::string_view text, bool keep_slash) {
    static constexpr char kDigits[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        const bool unreserved = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '_' ||
                                c == '~' || (keep_slash && c == '/');
        if (unreserved) {
            out.push_back(c);
        } else {
            out.push_back('%');
            out.push_back(kDigits[byte >> 4]);
            out.push_back(kDigits[byte & 0x0f]);
        }
    }
    return out;
}

std::string file_url(const HubConfig& hub, std::string_view repo, std::string_view commit,
                     std::string_view path) {
    return std::format("{}/{}/resolve/{}/{}", hub.endpoint, repo, percent_encode(commit, false),
                       percent_encode(path, true));
}

Error hub_status_error(long status, std::string_view repo, std::string_view what) {
    if (status == 401 || status == 403) {
        // The Hub also answers 401 for a repo that does not exist, so that nobody can learn
        // the names of private repos.
        return Error{ErrorCode::NotFound,
                     std::format("Hugging Face refused {} of {} (HTTP {}). The repo does not "
                                 "exist, is private, or is gated. For a gated repo, accept its "
                                 "terms on its page, then set HF_TOKEN to an access token.",
                                 what, repo, status)};
    }
    if (status == 404) {
        return Error{ErrorCode::NotFound,
                     std::format("Hugging Face has no {} in {} (HTTP 404)", what, repo)};
    }
    return Error{ErrorCode::Io,
                 std::format("Hugging Face answered HTTP {} for {} of {}", status, what, repo)};
}

Result<RepoInfo> parse_repo_info(std::string_view json) {
    auto root = parse_json(json, "repo information");
    if (!root) {
        return forward_error(root);
    }
    if (!root->is_object() || !root->contains("sha") || !(*root)["sha"].is_string()) {
        return fail(ErrorCode::Format, "the repo information from the Hub has no commit (sha)");
    }
    RepoInfo info;
    info.commit = (*root)["sha"].get<std::string>();
    if (info.commit.size() != 40 ||
        info.commit.find_first_not_of("0123456789abcdef") != std::string::npos) {
        return fail(ErrorCode::Format, "the commit \"{}\" from the Hub is not 40 hex digits",
                    info.commit);
    }
    // "gated" is false, or the kind of gate: "auto" or "manual".
    if (const auto gated = root->find("gated"); gated != root->end()) {
        info.gated = gated->is_string() || (gated->is_boolean() && gated->get<bool>());
    }
    if (const auto card = root->find("cardData"); card != root->end() && card->is_object()) {
        if (const auto license = card->find("license");
            license != card->end() && license->is_string()) {
            info.license = license->get<std::string>();
        }
    }
    return info;
}

Result<std::vector<RepoFile>> parse_file_list(std::string_view json) {
    auto root = parse_json(json, "file list");
    if (!root) {
        return forward_error(root);
    }
    if (!root->is_array()) {
        return fail(ErrorCode::Format, "the file list from the Hub is not an array");
    }
    std::vector<RepoFile> files;
    for (const auto& item : *root) {
        if (!item.is_object()) {
            return fail(ErrorCode::Format, "the file list from the Hub holds an entry that is "
                                           "not an object");
        }
        // find() and is_string(), never value(): value() throws for a field of another type.
        const auto type = item.find("type");
        if (type == item.end() || !type->is_string()) {
            return fail(ErrorCode::Format, "an entry in the file list from the Hub has no type");
        }
        if (type->get<std::string>() != "file") {
            continue; // a folder: its files come as entries of their own
        }
        RepoFile file;
        if (!item.contains("path") || !item["path"].is_string() || !item.contains("size") ||
            !item["size"].is_number_unsigned()) {
            return fail(ErrorCode::Format, "a file in the list from the Hub has no path or size");
        }
        file.path = item["path"].get<std::string>();
        if (auto checked = check_repo_path(file.path); !checked) {
            return forward_error(checked);
        }
        file.size = item["size"].get<std::uint64_t>();
        if (file.size > kMaxFileSize) {
            return fail(ErrorCode::Format, "the file list from the Hub gives {} a size of {} bytes",
                        file.path, file.size);
        }
        const auto text_of = [](const nlohmann::json& object, const char* key) {
            const auto found = object.find(key);
            return found != object.end() && found->is_string() ? found->get<std::string>()
                                                               : std::string();
        };
        const auto lfs = item.find("lfs");
        if (lfs != item.end() && lfs->is_object()) {
            // A file in Git LFS or Xet: "oid" of the lfs object is the SHA-256 of its bytes.
            // The outer "oid" is the git id of the small pointer file, not of the bytes.
            file.checksum = {ChecksumKind::Sha256, text_of(*lfs, "oid")};
        } else {
            file.checksum = {ChecksumKind::GitBlobSha1, text_of(item, "oid")};
        }
        const std::size_t digits = file.checksum.kind == ChecksumKind::Sha256 ? 64 : 40;
        if (file.checksum.hex.size() != digits ||
            file.checksum.hex.find_first_not_of("0123456789abcdef") != std::string::npos) {
            return fail(ErrorCode::Format,
                        "the file list from the Hub has no valid checksum "
                        "for {}",
                        file.path);
        }
        files.push_back(std::move(file));
    }
    if (auto unique = check_unique_paths(files); !unique) {
        return forward_error(unique);
    }
    return files;
}

std::optional<std::string> next_page_url(std::string_view link_header) {
    // A Link header can hold several links, separated by commas: <url>; rel="next", ...
    std::size_t start = 0;
    while (start < link_header.size()) {
        const auto end = std::min(link_header.find(',', start), link_header.size());
        const auto link = link_header.substr(start, end - start);
        const auto open = link.find('<');
        const auto close = link.find('>');
        if (open != std::string_view::npos && close != std::string_view::npos && open < close &&
            (link.find("rel=\"next\"", close) != std::string_view::npos ||
             link.find("rel=next", close) != std::string_view::npos)) {
            return std::string(link.substr(open + 1, close - open - 1));
        }
        start = end + 1;
    }
    return std::nullopt;
}

Result<RepoInfo> fetch_repo_info(const HubConfig& hub, std::string_view repo,
                                 std::string_view revision) {
    auto response = http_get({.url = api_url(hub, repo, "revision", revision), .token = hub.token});
    if (!response) {
        return forward_error(response);
    }
    if (response->status != 200) {
        return std::unexpected(
            hub_status_error(response->status, repo, std::format("the revision {}", revision)));
    }
    return parse_repo_info(response->body);
}

Result<std::vector<RepoFile>> fetch_file_list(const HubConfig& hub, std::string_view repo,
                                              std::string_view commit) {
    std::vector<RepoFile> files;
    std::string url = api_url(hub, repo, "tree", commit) + "?recursive=true";
    // The Hub sends a long list in pages. Each page names the next one in its Link header.
    for (int page = 0; page < 1000; ++page) {
        auto response = http_get({.url = url, .token = hub.token});
        if (!response) {
            return forward_error(response);
        }
        if (response->status != 200) {
            return std::unexpected(hub_status_error(response->status, repo, "the file list"));
        }
        auto parsed = parse_file_list(response->body);
        if (!parsed) {
            return forward_error(parsed);
        }
        files.insert(files.end(), parsed->begin(), parsed->end());
        const auto link = response->header("link");
        const auto next = link ? next_page_url(*link) : std::nullopt;
        if (!next) {
            // Two pages can name the same file, and two downloads of one file would write
            // the same part file at the same time.
            if (auto unique = check_unique_paths(files); !unique) {
                return forward_error(unique);
            }
            return files;
        }
        // The token goes with each page, so the next page must be on the same server.
        if (!next->starts_with(hub.endpoint + "/")) {
            return fail(ErrorCode::Format,
                        "the next page of the file list is on another server: {}", *next);
        }
        url = *next;
    }
    return fail(ErrorCode::Format, "the file list of {} has more than 1000 pages", repo);
}

Result<std::string> fetch_text_file(const HubConfig& hub, std::string_view repo,
                                    std::string_view commit, std::string_view path) {
    auto response = http_get({.url = file_url(hub, repo, commit, path), .token = hub.token});
    if (!response) {
        return forward_error(response);
    }
    if (response->status != 200) {
        return std::unexpected(hub_status_error(response->status, repo, path));
    }
    return std::move(response->body);
}

} // namespace macinfer::hub
