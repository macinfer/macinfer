// Tests for the parts of `macinfer pull` that need no network: checksums, the Hub API
// parsers, the catalog and the name parser, the file choice and the space check
// (hub/digest.hpp, hub/hub_api.hpp, hub/catalog.hpp, hub/pull.hpp).
#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "hub/catalog.hpp"
#include "hub/digest.hpp"
#include "hub/http.hpp"
#include "hub/hub_api.hpp"
#include "hub/pull.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer::test {
namespace {

using hub::ChecksumKind;
using hub::RepoFile;

std::string checksum_of(std::string_view text, ChecksumKind kind) {
    hub::Hasher hasher(kind, text.size());
    hasher.update(std::as_bytes(std::span(text)));
    return hasher.finish();
}

TEST(HubDigest, MatchesKnownSha256AndGitIds) {
    // FIPS 180-2 test vector.
    EXPECT_EQ(checksum_of("abc", ChecksumKind::Sha256),
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    // `printf 'hello\n' | git hash-object --stdin`, and the id of an empty file.
    EXPECT_EQ(checksum_of("hello\n", ChecksumKind::GitBlobSha1),
              "ce013625030ba8dba906f756967f9e9ca394464a");
    EXPECT_EQ(checksum_of("", ChecksumKind::GitBlobSha1),
              "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
}

TEST(HubDigest, GivesTheSameChecksumInPartsAndForAFile) {
    std::string text;
    for (int i = 0; i < 100000; ++i) {
        text += static_cast<char>(i * 7 + 3);
    }
    hub::Hasher parts(ChecksumKind::Sha256, text.size());
    const auto bytes = std::as_bytes(std::span(text));
    parts.update(bytes.first(12345));
    parts.update(bytes.subspan(12345));
    const std::string whole = checksum_of(text, ChecksumKind::Sha256);
    EXPECT_EQ(parts.finish(), whole);

    TempDir dir;
    const auto path = dir.path() / "file.bin";
    ASSERT_TRUE(write_text_file(path, text));
    std::uint64_t seen = 0;
    auto from_file =
        hub::file_checksum(path, ChecksumKind::Sha256, [&](std::uint64_t n) { seen += n; });
    ASSERT_TRUE(from_file) << from_file.error().describe();
    EXPECT_EQ(*from_file, whole);
    EXPECT_EQ(seen, text.size());
}

TEST(HubApi, ChecksRepoIdsAndFilePaths) {
    EXPECT_TRUE(hub::check_repo_id("thinkingmachines/Inkling-2-Mini"));
    EXPECT_TRUE(hub::check_repo_id("a_b/c.d-e"));
    for (const char* bad : {"name", "a/b/c", "../x", "a/..", "/x", "a/", "a b/c", "a/b?c"}) {
        EXPECT_FALSE(hub::check_repo_id(bad)) << bad;
    }
    EXPECT_TRUE(hub::check_repo_path("config.json"));
    EXPECT_TRUE(hub::check_repo_path("encoding/tests/input 1.json"));
    for (const char* bad :
         {"", "/etc/passwd", "../x", "a/../../x", "a//b", "a/./b", ".", "a\\b", "a/"}) {
        EXPECT_FALSE(hub::check_repo_path(bad)) << bad;
    }
}

TEST(HubApi, BuildsUrls) {
    EXPECT_EQ(hub::percent_encode("a b/c#d~e", true), "a%20b/c%23d~e");
    EXPECT_EQ(hub::percent_encode("refs/pr/1", false), "refs%2Fpr%2F1");
    const hub::HubConfig config{.endpoint = "https://huggingface.co", .token = ""};
    EXPECT_EQ(hub::file_url(config, "acme/m", "abc", "sub dir/x.json"),
              "https://huggingface.co/acme/m/resolve/abc/sub%20dir/x.json");
}

TEST(HubApi, ParsesRepoInfo) {
    auto info = hub::parse_repo_info(
        R"({"id":"a/b","sha":"7872f01b1d1fe23eabc4c98b48bffcef5a386062","gated":"manual",)"
        R"("cardData":{"license":"mit"}})");
    ASSERT_TRUE(info) << info.error().describe();
    EXPECT_EQ(info->commit, "7872f01b1d1fe23eabc4c98b48bffcef5a386062");
    EXPECT_TRUE(info->gated);
    EXPECT_EQ(info->license, "mit");

    auto open = hub::parse_repo_info(R"({"sha":"7872f01b1d1fe23eabc4c98b48bffcef5a386062",
                                         "gated":false})");
    ASSERT_TRUE(open);
    EXPECT_FALSE(open->gated);
    EXPECT_TRUE(open->license.empty());

    EXPECT_FALSE(hub::parse_repo_info(R"({"sha":"main"})"));
    EXPECT_FALSE(hub::parse_repo_info(R"({"id":"a/b"})"));
    EXPECT_FALSE(hub::parse_repo_info("not json"));
}

TEST(HubApi, ParsesAFileList) {
    const std::string sha256(64, 'a');
    const std::string sha1(40, 'b');
    const std::string json = R"([
        {"type":"directory","oid":")" +
                             sha1 + R"(","size":0,"path":"tiktoken"},
        {"type":"file","oid":")" +
                             sha1 + R"(","size":2722,"path":"config.json"},
        {"type":"file","oid":")" +
                             std::string(40, 'c') + R"(","size":19526019168,
         "lfs":{"oid":")" + sha256 +
                             R"(","size":19526019168,"pointerSize":135},
         "xetHash":"x","path":"model-00001-of-00001.safetensors"}])";
    auto files = hub::parse_file_list(json);
    ASSERT_TRUE(files) << files.error().describe();
    ASSERT_EQ(files->size(), 2u);
    EXPECT_EQ((*files)[0].path, "config.json");
    EXPECT_EQ((*files)[0].checksum.kind, ChecksumKind::GitBlobSha1);
    EXPECT_EQ((*files)[0].checksum.hex, sha1);
    EXPECT_EQ((*files)[1].size, 19526019168u);
    EXPECT_EQ((*files)[1].checksum.kind, ChecksumKind::Sha256);
    EXPECT_EQ((*files)[1].checksum.hex, sha256);

    // A repo controls its file names: one outside the folder stops the pull.
    auto evil = hub::parse_file_list(R"([{"type":"file","oid":")" + sha1 +
                                     R"(","size":1,"path":"../../.zshrc"}])");
    ASSERT_FALSE(evil);
    EXPECT_NE(evil.error().message.find("../../.zshrc"), std::string::npos);
    EXPECT_FALSE(hub::parse_file_list(R"([{"type":"file","size":1,"path":"a"}])"));
    EXPECT_FALSE(hub::parse_file_list(R"({"files":[]})"));
}

TEST(HubApi, RefusesFieldsOfTheWrongTypeWithoutAnException) {
    // nlohmann's value() throws for a field of another type. The parser must return an error.
    const std::string sha1(40, 'b');
    for (const std::string& json : std::vector<std::string>{
             R"([{"type":null,"path":"a","size":1,"oid":")" + sha1 + R"("}])",
             R"([{"type":"file","path":"a","size":1,"oid":5}])",
             R"([{"type":"file","path":"a","size":1,"oid":null,"lfs":{"oid":null}}])",
             R"([{"type":"file","path":7,"size":1,"oid":")" + sha1 + R"("}])",
             R"([{"type":"file","path":"a","size":-1,"oid":")" + sha1 + R"("}])",
             R"([7])",
         }) {
        auto files = hub::parse_file_list(json);
        EXPECT_FALSE(files) << json;
    }
}

TEST(HubApi, RefusesDuplicatePathsAndThePathsOfPull) {
    const std::string sha1(40, 'b');
    const auto entry = [&](const std::string& path) {
        return R"({"type":"file","size":1,"oid":")" + sha1 + R"(","path":")" + path + R"("})";
    };
    auto twice = hub::parse_file_list("[" + entry("README.md") + "," + entry("readme.md") + "]");
    ASSERT_FALSE(twice);
    EXPECT_NE(twice.error().message.find("twice"), std::string::npos);
    for (const char* reserved :
         {"model.safetensors.part", "A.PART", "macinfer", "macinfer/experts.json", "MacInfer/x",
          ".macinfer-pull.json", ".macinfer-pull.json.tmp"}) {
        EXPECT_FALSE(hub::check_repo_path(reserved)) << reserved;
        EXPECT_FALSE(hub::parse_file_list("[" + entry(reserved) + "]")) << reserved;
    }
    // The same names deeper in the repo, or as a part of a longer name, are fine.
    for (const char* fine : {"docs/macinfer", "macinfer.md", "partial.json", "a.parts"}) {
        EXPECT_TRUE(hub::check_repo_path(fine)) << fine;
    }
    EXPECT_FALSE(hub::parse_file_list(R"([{"type":"file","size":1000000000000001,"oid":")" + sha1 +
                                      R"(","path":"big"}])"));
}

TEST(HubApi, AcceptsHttpsAndPlainHttpOnlyOnThisMac) {
    for (const char* good :
         {"https://huggingface.co", "HTTPS://hf-mirror.com", "http://127.0.0.1:8080",
          "http://localhost", "HTTP://LocalHost:1", "http://[::1]:9000"}) {
        EXPECT_TRUE(hub::check_endpoint(good)) << good;
    }
    for (const char* bad :
         {"http://hf-mirror.com", "http://127.0.0.1.example.com", "http://localhost@evil.example",
          "ftp://huggingface.co", "huggingface.co", ""}) {
        EXPECT_FALSE(hub::check_endpoint(bad)) << bad;
    }
    EXPECT_TRUE(hub::is_loopback_url("http://user@127.0.0.1:1/x?y"));
    EXPECT_FALSE(hub::is_loopback_url("http://127.0.0.1.example.com/"));
    EXPECT_TRUE(hub::is_https_url("hTTps://x"));
    EXPECT_FALSE(hub::is_https_url("https:/x"));
}

TEST(HubApi, NeverSendsATokenOverPlainHttpToAnotherHost) {
    // The guard acts before any connection, so the test needs no network.
    auto refused = hub::http_get({.url = "http://hf-mirror.invalid/api", .token = "hf_secret"});
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code, ErrorCode::InvalidArgument);
    EXPECT_EQ(refused.error().message.find("hf_secret"), std::string::npos);
}

TEST(HubApi, FindsTheNextPage) {
    EXPECT_EQ(hub::next_page_url(R"(<https://huggingface.co/api/x?cursor=2>; rel="next")"),
              "https://huggingface.co/api/x?cursor=2");
    EXPECT_EQ(hub::next_page_url(R"(<https://h/a>; rel="prev", <https://h/b>; rel="next")"),
              "https://h/b");
    EXPECT_EQ(hub::next_page_url(R"(<https://h/a>; rel="prev")"), std::nullopt);
    EXPECT_EQ(hub::next_page_url(""), std::nullopt);
}

// Sets an environment variable for one test and puts the old value back.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name)) {
            old_ = old;
        }
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ~ScopedEnv() {
        if (old_) {
            ::setenv(name_, old_->c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }

private:
    const char* name_;
    std::optional<std::string> old_;
};

TEST(HubApi, ReadsTheEndpointAndTokenFromTheEnvironment) {
    TempDir dir;
    const auto token_path = dir.path() / "token";
    ASSERT_TRUE(write_text_file(token_path, "hf_from_file\n"));
    {
        const ScopedEnv endpoint("HF_ENDPOINT", "https://hf-mirror.com/");
        const ScopedEnv token("HF_TOKEN", " hf_from_env\n");
        const auto config = hub::hub_config_from_env();
        EXPECT_EQ(config.endpoint, "https://hf-mirror.com");
        EXPECT_EQ(config.token, "hf_from_env");
    }
    {
        const ScopedEnv endpoint("HF_ENDPOINT", nullptr);
        const ScopedEnv token("HF_TOKEN", nullptr);
        const ScopedEnv path("HF_TOKEN_PATH", token_path.c_str());
        const auto config = hub::hub_config_from_env();
        EXPECT_EQ(config.endpoint, hub::kDefaultEndpoint);
        EXPECT_EQ(config.token, "hf_from_file");
    }
    {
        const ScopedEnv token("HF_TOKEN", nullptr);
        const ScopedEnv path("HF_TOKEN_PATH", (dir.path() / "missing").c_str());
        EXPECT_TRUE(hub::hub_config_from_env().token.empty());
    }
}

TEST(HubCatalog, ParsesModelNames) {
    auto by_id = hub::parse_model_ref("inkling-2-mini");
    ASSERT_TRUE(by_id) << by_id.error().describe();
    EXPECT_EQ(by_id->repo, "thinkingmachines/Inkling-2-Mini");
    EXPECT_EQ(by_id->revision, by_id->known->commit);
    EXPECT_EQ(by_id->folder, "inkling-2-mini");

    // A repo id of a catalog model gets the pinned commit, in any case.
    auto by_repo = hub::parse_model_ref("https://huggingface.co/ThinkingMachines/inkling-2-mini/");
    ASSERT_TRUE(by_repo) << by_repo.error().describe();
    EXPECT_EQ(by_repo->known, by_id->known);
    EXPECT_EQ(by_repo->revision, by_id->revision);
    EXPECT_EQ(by_repo->folder, "inkling-2-mini");

    auto newest = hub::parse_model_ref("deepseek-ai/DeepSeek-V4-Flash-0731@main");
    ASSERT_TRUE(newest);
    EXPECT_EQ(newest->revision, "main");
    EXPECT_EQ(newest->folder, "deepseek-v4-flash-0731");

    auto glm = hub::parse_model_ref("glm-5.3-flash");
    ASSERT_TRUE(glm) << glm.error().describe();
    EXPECT_EQ(glm->repo, "zai-org/GLM-5.3-Flash");
    EXPECT_EQ(glm->revision, glm->known->commit);
    EXPECT_EQ(glm->folder, "glm-5.3-flash");

    auto m5_nano = hub::parse_model_ref("mistral-5-nano");
    ASSERT_TRUE(m5_nano) << m5_nano.error().describe();
    EXPECT_EQ(m5_nano->repo, "mistralai/NemoChonk-Nano-95B-A7B-Preview");
    EXPECT_EQ(m5_nano->revision, m5_nano->known->commit);
    EXPECT_EQ(m5_nano->folder, "mistral-5-nano");

    auto m5_flash = hub::parse_model_ref("mistral-5-flash");
    ASSERT_TRUE(m5_flash) << m5_flash.error().describe();
    EXPECT_EQ(m5_flash->repo, "mistralai/NemoChonk-Flash-422B-A24B-Preview");
    EXPECT_EQ(m5_flash->revision, m5_flash->known->commit);
    EXPECT_EQ(m5_flash->folder, "mistral-5-flash");

    auto other = hub::parse_model_ref("hf.co/acme/My-Model@v1.0");
    ASSERT_TRUE(other) << other.error().describe();
    EXPECT_EQ(other->repo, "acme/My-Model");
    EXPECT_EQ(other->revision, "v1.0");
    EXPECT_EQ(other->folder, "my-model");
    EXPECT_EQ(other->known, nullptr);

    auto main_branch = hub::parse_model_ref("acme/model");
    ASSERT_TRUE(main_branch);
    EXPECT_EQ(main_branch->revision, "main");

    for (const char* bad : {"llama-3", "acme/a/b", "../x/y", "acme/x@bad rev", "acme/x@"}) {
        EXPECT_FALSE(hub::parse_model_ref(bad)) << bad;
    }
    auto unknown = hub::parse_model_ref("llama-3");
    EXPECT_NE(unknown.error().message.find("gpt-oss-20b"), std::string::npos);
}

TEST(HubCatalog, PinsEveryModelToACommit) {
    for (const hub::CatalogModel& model : hub::catalog_models()) {
        EXPECT_TRUE(hub::check_repo_id(model.repo)) << model.id;
        EXPECT_EQ(model.commit.size(), 40u) << model.id;
        EXPECT_NE(model.family, ModelFamily::Unknown) << model.id;
        EXPECT_EQ(hub::find_catalog_model(model.id), &model);
    }
    EXPECT_EQ(hub::find_catalog_model("none"), nullptr);
}

RepoFile file(const std::string& path, std::uint64_t size = 10) {
    return {path, size, {ChecksumKind::Sha256, std::string(64, '0')}};
}

std::vector<std::string> paths(const std::vector<RepoFile>& files) {
    std::vector<std::string> out;
    for (const auto& f : files) {
        out.push_back(f.path);
    }
    return out;
}

TEST(HubPull, ChoosesTheWeightFilesThatTheIndexNames) {
    // The layout of gpt-oss-20b and Inkling-2-Mini: copies for other engines and a drafter.
    const std::vector<RepoFile> files = {
        file("config.json"),         file("model-00001-of-00002.safetensors"),
        file("tokenizer.json"),      file("model-00002-of-00002.safetensors"),
        file("mtp.safetensors"),     file("original/model.safetensors"),
        file("metal/model.bin"),     file("model.safetensors.index.json"),
        file("original/config.json")};
    const std::string index = R"({"metadata":{},"weight_map":{
        "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors",
        "c": "model-00001-of-00002.safetensors"}})";
    auto choice = hub::choose_files(files, index);
    ASSERT_TRUE(choice) << choice.error().describe();
    EXPECT_EQ(paths(choice->keep),
              (std::vector<std::string>{"config.json", "model-00001-of-00002.safetensors",
                                        "tokenizer.json", "model-00002-of-00002.safetensors",
                                        "model.safetensors.index.json", "original/config.json"}));
    EXPECT_EQ(paths(choice->skip),
              (std::vector<std::string>{"mtp.safetensors", "original/model.safetensors",
                                        "metal/model.bin"}));

    auto missing = hub::choose_files(files, R"({"weight_map":{"a":"model-9.safetensors"}})");
    ASSERT_FALSE(missing);
    EXPECT_NE(missing.error().message.find("model-9.safetensors"), std::string::npos);
    EXPECT_FALSE(hub::choose_files(files, std::string("{}")));
}

TEST(HubPull, KeepsTopSafetensorsFilesWithoutAnIndex) {
    const std::vector<RepoFile> files = {file("config.json"), file("model.safetensors"),
                                         file("sub/model.safetensors"), file("model.gguf"),
                                         file("pytorch_model.bin")};
    auto choice = hub::choose_files(files, std::nullopt);
    ASSERT_TRUE(choice);
    EXPECT_EQ(paths(choice->keep), (std::vector<std::string>{"config.json", "model.safetensors"}));
    EXPECT_EQ(hub::repack_estimate(choice->keep), 10u);
}

TEST(HubPull, ChecksFreeSpace) {
    constexpr std::uint64_t kGB = 1'000'000'000;
    EXPECT_TRUE(hub::check_free_space(0, 0, 0));
    EXPECT_TRUE(hub::check_free_space(20 * kGB, 19 * kGB, 41 * kGB));
    auto short_of_space = hub::check_free_space(167 * kGB, 167 * kGB, 300 * kGB);
    ASSERT_FALSE(short_of_space);
    EXPECT_EQ(short_of_space.error().code, ErrorCode::OutOfMemory);
    EXPECT_NE(short_of_space.error().message.find("300.0 GB free"), std::string::npos);
    EXPECT_NE(short_of_space.error().message.find("167.0 GB for the download"), std::string::npos);
    // Sizes near the 64-bit limit must not wrap around to a small need.
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    EXPECT_FALSE(hub::check_free_space(kMax, 1, kMax));
    EXPECT_FALSE(hub::check_free_space(std::uint64_t{1} << 63, std::uint64_t{1} << 63, kMax));
    EXPECT_FALSE(hub::check_free_space(kMax - 10, 0, kMax));
}

TEST(HubPull, ARepackIsCurrentWhenItIsNewerThanItsInputs) {
    TempDir dir;
    const std::vector<RepoFile> files = {file("config.json"), file("model.safetensors"),
                                         file("tokenizer.json")};
    write_model_folder(dir.path(), "gpt_oss", false);
    ASSERT_TRUE(write_text_file(dir / "model.safetensors", "w"));
    ASSERT_TRUE(write_text_file(dir / "tokenizer.json", "t"));
    EXPECT_FALSE(hub::repack_is_current(dir.path(), files)) << "no repack";

    write_model_folder(dir.path(), "gpt_oss", true);
    const auto now = std::filesystem::file_time_type::clock::now();
    for (const char* name : {"config.json", "model.safetensors", "tokenizer.json"}) {
        std::filesystem::last_write_time(dir / name, now - std::chrono::hours(2));
    }
    std::filesystem::last_write_time(dir / "macinfer" / "experts.json",
                                     now - std::chrono::hours(1));
    EXPECT_TRUE(hub::repack_is_current(dir.path(), files));
    // A new tokenizer needs no repack. New weights do.
    std::filesystem::last_write_time(dir / "tokenizer.json", now);
    EXPECT_TRUE(hub::repack_is_current(dir.path(), files));
    std::filesystem::last_write_time(dir / "model.safetensors", now);
    EXPECT_FALSE(hub::repack_is_current(dir.path(), files));
}

} // namespace
} // namespace macinfer::test
