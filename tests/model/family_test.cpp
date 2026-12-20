// Tests for the model family of a folder and its longest context (model/family.hpp): each
// model_type, the folders that name none, and the real model folders when they are there.
#include <gtest/gtest.h>

#include <filesystem>
#include <string_view>
#include <utility>

#include "model/family.hpp"
#include "model/synthetic_gpt_oss.hpp"
#include "server/model_folders.hpp"
#include "test_support.hpp"

namespace macinfer {
namespace {

TEST(ModelFamily, ReadsTheModelTypeOfConfigJson) {
    test::TempDir dir;
    const std::pair<std::string_view, ModelFamily> cases[] = {
        {R"({"model_type": "deepseek_v4"})", ModelFamily::DeepseekV4},
        {R"({"model_type": "inkling2_loop"})", ModelFamily::Inkling2},
        {R"({"model_type": "gpt_oss"})", ModelFamily::GptOss},
        {R"({"model_type": "qwen4_moe"})", ModelFamily::Qwen4},
        {R"({"model_type": "glm5_next"})", ModelFamily::Glm5Next},
        {R"({"model_type": "gemma4"})", ModelFamily::Gemma4},
        {R"({"model_type": "mistral_large5"})", ModelFamily::Mistral5},
        {R"({"hybrid_layer_pattern": "M-", "gdp": {}, "residual": {"wide_residual": {}}})",
         ModelFamily::Mistral5},
        {R"({"model_type": "llama"})", ModelFamily::Unknown},
        {R"({"model_type": 7})", ModelFamily::Unknown},
        {R"({"hidden_size": 4096})", ModelFamily::Unknown},
        {R"(["model_type"])", ModelFamily::Unknown},
        {"not json", ModelFamily::Unknown},
    };
    for (const auto& [text, family] : cases) {
        test::write_file(dir / "config.json", text);
        EXPECT_EQ(model_family(dir.path()), family) << text;
        // `macinfer pull` asks with the text, before the folder exists.
        EXPECT_EQ(model_family_from_config(text), family) << text;
    }
    std::filesystem::remove(dir / "config.json");
    EXPECT_EQ(model_family(dir.path()), ModelFamily::Unknown) << "no config.json";
}

TEST(ModelFamily, HasAnIdForEachKnownFamily) {
    EXPECT_EQ(family_id(ModelFamily::DeepseekV4), "deepseek-v4");
    EXPECT_EQ(family_id(ModelFamily::Inkling2), "inkling-2-mini");
    EXPECT_EQ(family_id(ModelFamily::GptOss), "gpt-oss");
    EXPECT_EQ(family_id(ModelFamily::Qwen4), "qwen4");
    EXPECT_EQ(family_id(ModelFamily::Glm5Next), "glm5-next");
    EXPECT_EQ(family_id(ModelFamily::Gemma4), "gemma4");
    EXPECT_EQ(family_id(ModelFamily::Mistral5), "mistral5");
    EXPECT_FALSE(family_id(ModelFamily::Unknown).has_value());
}

TEST(ModelFamily, TheLongestContextComesFromTheFamilysParser) {
    test::TempDir gpt;
    test::write_synthetic_gpt_oss(gpt.path()); // max_position_embeddings 1024
    EXPECT_EQ(model_max_context(gpt.path()), 1024);
    test::TempDir inkling; // text_config.model_max_length 4096
    std::filesystem::copy_file(test::fixture("inkling2/small_config.json"),
                               inkling / "config.json");
    EXPECT_EQ(model_max_context(inkling.path()), 4096);
    test::TempDir glm; // text_config.max_position_embeddings 4096
    std::filesystem::copy_file(test::fixture("glm5_next/small_config.json"), glm / "config.json");
    EXPECT_EQ(model_max_context(glm.path()), 4096);
    test::TempDir gemma4; // text_config.max_position_embeddings 4096
    std::filesystem::copy_file(test::fixture("gemma4/small_config.json"), gemma4 / "config.json");
    EXPECT_EQ(model_max_context(gemma4.path()), 4096);
    test::TempDir mistral5; // params.json max_position_embeddings 1024
    std::filesystem::copy_file(test::fixture("mistral5/small_params.json"),
                               mistral5 / "params.json");
    EXPECT_EQ(model_family(mistral5.path()), ModelFamily::Mistral5);
    EXPECT_EQ(model_max_context(mistral5.path()), 1024);
    // A config that its parser refuses gives nothing, as does an unknown family.
    test::TempDir partial;
    test::write_file(partial / "config.json", R"({"model_type": "deepseek_v4"})");
    EXPECT_FALSE(model_max_context(partial.path()).has_value());
    test::write_file(partial / "config.json",
                     R"({"model_type": "llama", "max_position_embeddings": 8})");
    EXPECT_FALSE(model_max_context(partial.path()).has_value());
}

TEST(ModelFamily, KnowsTheRealModelFolders) {
    const std::pair<const char*, ModelFamily> folders[] = {
        {"deepseek-v4-flash-0731", ModelFamily::DeepseekV4},
        {"inkling-2-mini", ModelFamily::Inkling2},
        {"gpt-oss-20b", ModelFamily::GptOss},
    };
    int found = 0;
    for (const auto& [name, family] : folders) {
        const auto dir = test::model_dir(name);
        if (!std::filesystem::exists(dir / "config.json")) {
            continue;
        }
        ++found;
        EXPECT_EQ(model_family(dir), family) << name;
        // 1,048,576 for both V4-Flash and Inkling-2-Mini, 131,072 for gpt-oss-20b.
        EXPECT_EQ(model_max_context(dir), family == ModelFamily::GptOss ? 131072 : 1048576) << name;
    }
    if (found == 0) {
        GTEST_SKIP() << "no model folder in models/";
    }
}

} // namespace
} // namespace macinfer
