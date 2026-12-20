// Tests for what `macinfer serve` runs and the model folders in a folder (server/catalog.hpp):
// the table agrees with each family's request parser, the scan finds each folder's family and
// repack, and the JSON has the fields that apps read.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <format>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "server/anthropic.hpp"
#include "server/catalog.hpp"
#include "server/deepseek_v4/format.hpp"
#include "server/gemma4/format.hpp"
#include "server/glm5_next/format.hpp"
#include "server/inkling2/format.hpp"
#include "server/mistral5/format.hpp"
#include "server/model_folders.hpp"
#include "server/qwen4/format.hpp"
#include "server/shared/request.hpp"
#include "server/status.hpp"
#include "test_support.hpp"

namespace macinfer::server {
namespace {

// A request body with one user message, thinking on, and an effort when `effort` is not empty.
std::string thinking_request(std::string_view effort) {
    std::string body = R"({"model": "m", "max_tokens": 16, "thinking": {"type": "enabled"}, )";
    if (!effort.empty()) {
        body += std::format(R"("output_config": {{"effort": "{}"}}, )", effort);
    }
    return body + R"("messages": [{"role": "user", "content": "Hello"}]})";
}

// A request that says nothing about thinking or its effort.
constexpr std::string_view kSilentRequest =
    R"({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello"}]})";

TEST(Catalog, ServesDeepseekV4Inkling2Qwen4Glm5NextGemma4AndMistral5) {
    const auto families = served_families();
    ASSERT_EQ(families.size(), 6u);
    EXPECT_EQ(families[0].id, "deepseek-v4");
    EXPECT_EQ(families[1].id, "inkling-2-mini");
    EXPECT_EQ(families[2].id, "qwen4");
    EXPECT_EQ(families[3].id, "glm5-next");
    EXPECT_EQ(families[4].id, "gemma4");
    EXPECT_EQ(families[5].id, "mistral5");
    EXPECT_FALSE(families[0].default_thinking);
    EXPECT_TRUE(families[1].default_thinking);
    EXPECT_TRUE(families[2].default_thinking);
    EXPECT_TRUE(families[3].default_thinking);
    EXPECT_FALSE(families[4].default_thinking);
    EXPECT_TRUE(families[5].default_thinking);
    for (const ServedFamily& family : families) {
        EXPECT_EQ(family_id(family.family), family.id);
        EXPECT_EQ(served_family(family.family), &family);
        EXPECT_EQ(served_family(family.id), &family);
        EXPECT_TRUE(std::ranges::contains(family.efforts, family.default_effort)) << family.id;
        EXPECT_GT(family.default_context, 0) << family.id;
    }
    EXPECT_EQ(served_family(ModelFamily::GptOss), nullptr);
    EXPECT_EQ(served_family(ModelFamily::Unknown), nullptr);
    EXPECT_EQ(served_family("gpt-oss"), nullptr);
}

// The table must say what the server does: each listed effort passes the family's format and
// reaches the chat template as it is, a request with thinking and no effort gets the default
// effort, and a request that says nothing about thinking thinks as default_thinking says.
TEST(Catalog, EffortsAreWhatEachServerAccepts) {
    const ServedFamily& deepseek = *served_family(ModelFamily::DeepseekV4);
    const auto deepseek_format = deepseek_v4::deepseek_format();
    const auto deepseek_options = [&](std::string_view body) {
        auto request = shared::parse_messages_request(body, *deepseek_format);
        EXPECT_TRUE(request) << body;
        auto options = deepseek_v4::deepseek_options(*request);
        EXPECT_TRUE(options) << options.error().message;
        return options.value_or(tokenizer::DeepseekChatOptions{});
    };
    for (const std::string_view effort : deepseek.efforts) {
        EXPECT_EQ(deepseek_options(thinking_request(effort)).reasoning_effort, effort);
    }
    const auto plain = deepseek_options(thinking_request(""));
    EXPECT_EQ(plain.reasoning_effort, deepseek.default_effort);
    EXPECT_TRUE(plain.thinking);
    EXPECT_EQ(deepseek_options(kSilentRequest).thinking, deepseek.default_thinking);

    const ServedFamily& inkling = *served_family(ModelFamily::Inkling2);
    const auto inkling_format = inkling2::inkling2_format();
    const auto inkling_effort = [&](std::string_view body) {
        auto request = shared::parse_messages_request(body, *inkling_format);
        EXPECT_TRUE(request) << body;
        auto effort = inkling2::inkling2_effort(*request);
        EXPECT_TRUE(effort) << effort.error().message;
        return effort.value_or("");
    };
    for (const std::string_view effort : inkling.efforts) {
        EXPECT_EQ(inkling_effort(thinking_request(effort)), effort);
    }
    EXPECT_EQ(inkling_effort(thinking_request("")), inkling.default_effort);
    // Inkling's format turns thinking off with the effort "none".
    EXPECT_EQ(inkling_effort(kSilentRequest) != "none", inkling.default_thinking);

    // Qwen 4 runs on the shared server: its format takes each listed effort, and maps them to
    // its own (server/qwen4/format.hpp).
    const ServedFamily& qwen = *served_family(ModelFamily::Qwen4);
    const auto qwen_format = qwen4::qwen4_format();
    for (const std::string_view effort : qwen.efforts) {
        auto request = shared::parse_messages_request(thinking_request(effort), *qwen_format);
        ASSERT_TRUE(request) << effort << ": " << request.error().message;
        EXPECT_TRUE(qwen_format->check(*request)) << effort;
    }
    auto qwen_plain = shared::parse_messages_request(thinking_request(""), *qwen_format);
    ASSERT_TRUE(qwen_plain);
    EXPECT_EQ(*qwen4::qwen4_effort(*qwen_plain), qwen.default_effort);
    auto qwen_silent = shared::parse_messages_request(kSilentRequest, *qwen_format);
    ASSERT_TRUE(qwen_silent);
    EXPECT_EQ(*qwen4::qwen4_effort(*qwen_silent) != "off", qwen.default_thinking);

    const ServedFamily& glm5 = *served_family(ModelFamily::Glm5Next);
    const auto glm5_format = glm5_next::glm5_next_format();
    for (const std::string_view effort : glm5.efforts) {
        auto request = shared::parse_messages_request(thinking_request(effort), *glm5_format);
        ASSERT_TRUE(request) << effort << ": " << request.error().message;
        EXPECT_TRUE(glm5_format->check(*request)) << effort;
        EXPECT_EQ(glm5_next::glm5_next_effort(*request)->effort, effort);
    }
    auto glm5_plain = shared::parse_messages_request(thinking_request(""), *glm5_format);
    ASSERT_TRUE(glm5_plain);
    EXPECT_EQ(glm5_next::glm5_next_effort(*glm5_plain)->effort, glm5.default_effort);
    auto glm5_silent = shared::parse_messages_request(kSilentRequest, *glm5_format);
    ASSERT_TRUE(glm5_silent);
    EXPECT_EQ(glm5_next::glm5_next_effort(*glm5_silent)->thinking, glm5.default_thinking);

    const ServedFamily& gemma4 = *served_family(ModelFamily::Gemma4);
    const auto g4_format = gemma4::gemma4_format();
    for (const std::string_view effort : gemma4.efforts) {
        auto request = shared::parse_messages_request(thinking_request(effort), *g4_format);
        ASSERT_TRUE(request) << effort << ": " << request.error().message;
        EXPECT_TRUE(g4_format->check(*request)) << effort;
        EXPECT_EQ(gemma4::gemma4_effort(*request)->effort, effort);
    }
    auto g4_plain = shared::parse_messages_request(thinking_request(""), *g4_format);
    ASSERT_TRUE(g4_plain);
    EXPECT_EQ(gemma4::gemma4_effort(*g4_plain)->effort, gemma4.default_effort);
    EXPECT_TRUE(gemma4::gemma4_effort(*g4_plain)->thinking);
    auto g4_silent = shared::parse_messages_request(kSilentRequest, *g4_format);
    ASSERT_TRUE(g4_silent);
    EXPECT_EQ(gemma4::gemma4_effort(*g4_silent)->thinking, gemma4.default_thinking);

    const ServedFamily& mistral5 = *served_family(ModelFamily::Mistral5);
    const auto m5_format = mistral5::mistral5_format();
    for (const std::string_view effort : mistral5.efforts) {
        auto request = shared::parse_messages_request(thinking_request(effort), *m5_format);
        ASSERT_TRUE(request) << effort << ": " << request.error().message;
        EXPECT_TRUE(m5_format->check(*request)) << effort;
        EXPECT_EQ(mistral5::mistral5_effort(*request)->effort, effort);
    }
    auto m5_plain = shared::parse_messages_request(thinking_request(""), *m5_format);
    ASSERT_TRUE(m5_plain);
    EXPECT_EQ(mistral5::mistral5_effort(*m5_plain)->effort, mistral5.default_effort);
    auto m5_silent = shared::parse_messages_request(kSilentRequest, *m5_format);
    ASSERT_TRUE(m5_silent);
    EXPECT_EQ(mistral5::mistral5_effort(*m5_silent)->thinking, mistral5.default_thinking);
}

TEST(Catalog, TheCapabilitiesNameTheActiveFamily) {
    const auto json = capabilities_json("inkling-2-mini");
    EXPECT_TRUE(json["server_version"].is_string());
    EXPECT_EQ(json["control_api_version"], kControlApiVersion);
    EXPECT_EQ(json["active_family"], "inkling-2-mini");
    ASSERT_EQ(json["supported_families"].size(), 6u);
    const auto& deepseek = json["supported_families"][0];
    EXPECT_EQ(deepseek["id"], "deepseek-v4");
    EXPECT_EQ(deepseek["serve"], true);
    EXPECT_EQ(deepseek["default_thinking"], false);
    EXPECT_EQ(deepseek["efforts"], nlohmann::ordered_json({"low", "high", "max"}));
    EXPECT_EQ(deepseek["default_effort"], "low");
    EXPECT_EQ(deepseek["default_context"], 65536);
    const auto& inkling = json["supported_families"][1];
    EXPECT_EQ(inkling["default_thinking"], true);
    EXPECT_EQ(inkling["efforts"], nlohmann::ordered_json({"low", "medium", "high", "max"}));
    EXPECT_EQ(inkling["default_effort"], "high");
    EXPECT_EQ(inkling["default_context"], 65536);
    const auto& qwen = json["supported_families"][2];
    EXPECT_EQ(qwen["id"], "qwen4");
    EXPECT_EQ(qwen["default_thinking"], true);
    EXPECT_EQ(qwen["efforts"], nlohmann::ordered_json({"low", "high", "max"}));
    EXPECT_EQ(qwen["default_effort"], "high");
    EXPECT_EQ(qwen["default_context"], 65536);
    const auto& glm5 = json["supported_families"][3];
    EXPECT_EQ(glm5["id"], "glm5-next");
    EXPECT_EQ(glm5["default_thinking"], true);
    EXPECT_EQ(glm5["efforts"], nlohmann::ordered_json({"low", "high", "max"}));
    EXPECT_EQ(glm5["default_effort"], "max");
    EXPECT_EQ(glm5["default_context"], 65536);
    const auto& gemma4 = json["supported_families"][4];
    EXPECT_EQ(gemma4["id"], "gemma4");
    EXPECT_EQ(gemma4["default_thinking"], false);
    EXPECT_EQ(gemma4["efforts"], nlohmann::ordered_json({"high"}));
    EXPECT_EQ(gemma4["default_effort"], "high");
    EXPECT_EQ(gemma4["default_context"], 65536);
    const auto& mistral5 = json["supported_families"][5];
    EXPECT_EQ(mistral5["id"], "mistral5");
    EXPECT_EQ(mistral5["default_thinking"], true);
    EXPECT_EQ(mistral5["efforts"], nlohmann::ordered_json({"low", "high", "max"}));
    EXPECT_EQ(mistral5["default_effort"], "high");
    EXPECT_EQ(mistral5["default_context"], 65536);
}

TEST(Catalog, FindsModelFoldersWithTheirFamilyAndRepack) {
    test::TempDir root;
    test::write_model_folder(root / "v4", "deepseek_v4", true);
    test::write_model_folder(root / "ink", "inkling2_loop", false);
    // A whole config gives the longest context: 4,096 in this small Inkling config.
    std::filesystem::copy_file(test::fixture("inkling2/small_config.json"),
                               root / "ink" / "config.json",
                               std::filesystem::copy_options::overwrite_existing);
    test::write_model_folder(root / "gpt", "gpt_oss", true);
    test::write_model_folder(root / "other", "llama", false);
    // An index without fixed.safetensors is half a repack.
    test::write_model_folder(root / "half", "deepseek_v4", false);
    std::filesystem::create_directories(root / "half" / "macinfer");
    ASSERT_TRUE(experts::write_expert_index(root / "half" / "macinfer" / "experts.json", {}));
    // Left out: a folder without config.json, a hidden folder and a file.
    std::filesystem::create_directories(root / "notes");
    test::write_model_folder(root / ".trash", "deepseek_v4", true);
    test::write_file(root / "README.txt", "models");
    // A link to a model folder counts, as models/ holds links in a worktree.
    std::filesystem::create_directory_symlink(root / "v4", root / "v4-link");

    auto found = find_model_folders(root.path());
    ASSERT_TRUE(found) << found.error().describe();
    std::vector<std::string> ids;
    for (const ModelFolder& folder : *found) {
        ids.push_back(folder.id);
        EXPECT_TRUE(folder.path.is_absolute()) << folder.id;
    }
    EXPECT_EQ(ids, (std::vector<std::string>{"gpt", "half", "ink", "other", "v4", "v4-link"}));

    const auto by_id = [&](std::string_view id) {
        return model_folder_json(*std::ranges::find(*found, std::string(id), &ModelFolder::id));
    };
    const auto v4 = by_id("v4");
    EXPECT_EQ(v4["id"], "v4");
    EXPECT_EQ(v4["name"], "v4");
    EXPECT_EQ(v4["path"], (root / "v4").string());
    EXPECT_EQ(v4["family"], "deepseek-v4");
    EXPECT_EQ(v4["serve"], true);
    EXPECT_EQ(v4["repacked"], true);
    EXPECT_EQ(v4["efforts"], nlohmann::ordered_json({"low", "high", "max"}));
    EXPECT_EQ(v4["default_effort"], "low");
    EXPECT_EQ(v4["default_context"], 65536);
    EXPECT_EQ(v4["default_thinking"], false);
    EXPECT_TRUE(v4["max_context"].is_null()) << "its config has only a model_type";
    EXPECT_EQ(by_id("v4-link")["repacked"], true);
    EXPECT_EQ(by_id("half")["repacked"], false);
    // What the folder holds on the SSD (hub/model_store.hpp). A link shows the files that it
    // names. No folder here came from `macinfer pull`, so none has a source.
    EXPECT_EQ(v4["state"], "ready");
    EXPECT_TRUE(v4["bytes"].is_number_unsigned());
    EXPECT_GT(v4["bytes"].get<std::uint64_t>(), 0u);
    EXPECT_EQ(by_id("v4-link")["bytes"], v4["bytes"]);
    EXPECT_EQ(by_id("half")["state"], "not_repacked");
    EXPECT_TRUE(v4["repo"].is_null());
    EXPECT_TRUE(v4["commit"].is_null());

    const auto ink = by_id("ink");
    EXPECT_EQ(ink["family"], "inkling-2-mini");
    EXPECT_EQ(ink["serve"], true);
    EXPECT_EQ(ink["repacked"], false);
    EXPECT_EQ(ink["default_context"], 65536);
    EXPECT_EQ(ink["default_thinking"], true);
    EXPECT_EQ(ink["max_context"], 4096);

    const auto gpt = by_id("gpt");
    EXPECT_EQ(gpt["family"], "gpt-oss");
    EXPECT_EQ(gpt["serve"], false);
    EXPECT_EQ(gpt["repacked"], true);
    EXPECT_FALSE(gpt.contains("efforts")) << "serve does not run gpt-oss";
    EXPECT_FALSE(gpt.contains("default_context"));
    EXPECT_FALSE(gpt.contains("default_thinking"));
    EXPECT_TRUE(gpt.contains("max_context")) << "every folder has the field";

    const auto other = by_id("other");
    EXPECT_TRUE(other["family"].is_null());
    EXPECT_EQ(other["serve"], false);

    const auto report = models_report_json(*found);
    EXPECT_TRUE(report["server_version"].is_string());
    EXPECT_EQ(report["supported_families"], supported_families_json());
    EXPECT_EQ(report["models"].size(), 6u);
}

TEST(Catalog, AFolderThatIsNotThereIsAnError) {
    test::TempDir root;
    test::write_file(root / "file", "x");
    EXPECT_FALSE(find_model_folders(root / "missing"));
    EXPECT_FALSE(find_model_folders(root / "file"));
    auto empty = find_model_folders(root.path());
    ASSERT_TRUE(empty);
    EXPECT_TRUE(empty->empty());
    EXPECT_EQ(models_report_json(*empty)["models"], nlohmann::ordered_json::array());
}

} // namespace
} // namespace macinfer::server
