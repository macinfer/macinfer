// The Hugging Face Hub API that `macinfer pull` reads (design doc: Model downloads; ADR-087).
//
//   GET {endpoint}/api/models/{repo}/revision/{revision}   the commit of a branch or a tag
//   GET {endpoint}/api/models/{repo}/tree/{commit}?recursive=true
//                                                          the files, with sizes and checksums
//   GET {endpoint}/{repo}/resolve/{commit}/{path}          the bytes of one file
//
// Pull reads every file at one commit. A branch can move during a download of hours, and
// files of two commits do not belong together.
//
// A mirror of Hugging Face, for example hf-mirror.com, serves the same API. HF_ENDPOINT
// names it, as for the Python library huggingface_hub.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "hub/digest.hpp"

namespace macinfer::hub {

constexpr std::string_view kDefaultEndpoint = "https://huggingface.co";
// Names that pull uses in a model folder (hub/pull.hpp). No repo file may have them.
constexpr std::string_view kRecordName = ".macinfer-pull.json";
constexpr std::string_view kPartSuffix = ".part";

struct HubConfig {
    std::string endpoint{kDefaultEndpoint}; // no "/" at the end
    std::string token;                      // empty for none
};

// HF_ENDPOINT, or Hugging Face itself. HF_TOKEN, or else the token file that `hf auth login`
// writes ($HF_HOME/token, by default ~/.cache/huggingface/token), or no token. Pull needs a
// token only for a gated or private repo.
HubConfig hub_config_from_env();

// What a repo says about one revision.
struct RepoInfo {
    std::string commit;  // the 40 hex digits of the commit
    std::string license; // the license of the model card, or empty
    bool gated = false;  // the repo asks each user to accept its terms
};

// One file of a repo at a commit.
struct RepoFile {
    std::string path; // relative to the repo, with "/" between folders
    std::uint64_t size = 0;
    Checksum checksum;
};

// Makes sure that a repo id is "owner/name" with letters, digits, "-", "_" and ".". The id goes
// into URLs and folder names, so other characters are refused.
Status check_repo_id(std::string_view repo);

// Makes sure that a file path of a repo stays inside the model folder: relative, no empty
// part, no "." or "..", and no backslash. A repo controls its file names, and a name such as
// "../../.zshrc" must not write outside the folder. The names that pull uses for itself are
// refused too, without case: a path that ends in ".part", the top-level "macinfer" folder of
// the repack, and the record ".macinfer-pull.json" with its temporary file.
Status check_repo_path(std::string_view path);

// Makes sure that no two files of a list have the same path, without case. A macOS volume
// usually ignores case, so "README.md" and "readme.md" are one file there.
Status check_unique_paths(std::span<const RepoFile> files);

// Makes sure that an endpoint uses HTTPS, or plain HTTP on 127.0.0.1, localhost or [::1] only.
// Over plain HTTP, a token would cross the network as clear text.
Status check_endpoint(std::string_view endpoint);

// Percent-encodes text for a URL. With keep_slash, "/" stays, for a path of folders.
std::string percent_encode(std::string_view text, bool keep_slash);

// The URL of the bytes of one file.
std::string file_url(const HubConfig& hub, std::string_view repo, std::string_view commit,
                     std::string_view path);

// The commit, license and gate of a revision (a branch, a tag or a commit).
Result<RepoInfo> fetch_repo_info(const HubConfig& hub, std::string_view repo,
                                 std::string_view revision);
// Every file of a repo at a commit, in all folders.
Result<std::vector<RepoFile>> fetch_file_list(const HubConfig& hub, std::string_view repo,
                                              std::string_view commit);
// The text of one small file, for example config.json, without a copy on the disk.
Result<std::string> fetch_text_file(const HubConfig& hub, std::string_view repo,
                                    std::string_view commit, std::string_view path);

// An error for an HTTP status that a Hub request got. 401 and 403 explain HF_TOKEN.
Error hub_status_error(long status, std::string_view repo, std::string_view what);

// The parsers that the fetch functions use, for tests.
Result<RepoInfo> parse_repo_info(std::string_view json);
// Folders are left out. A file with an "lfs" object gets its SHA-256, any other file its git
// object id. A path that check_repo_path() refuses, a path that comes twice, and a size above
// 1 PB are errors.
Result<std::vector<RepoFile>> parse_file_list(std::string_view json);
// The URL of the next page in a Link header ("<url>; rel=\"next\""), or nothing.
std::optional<std::string> next_page_url(std::string_view link_header);

} // namespace macinfer::hub
