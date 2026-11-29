// Tests for the generation loop with a scripted model, the stop tokens from
// generation_config.json, and the whole text path with no GPU: scripted model, sampler,
// harmony parser and streaming decoder.
#include <gtest/gtest.h>

#include <fstream>

#include "core/trace.hpp"
#include "generate/generate.hpp"
#include "generate/generation_config.hpp"
#include "generate/scripted_model.hpp"
#include "test_support.hpp"
#include "tokenizer/byte_tokenizer.hpp"
#include "tokenizer/harmony_parser.hpp"

namespace macinfer::generate {
namespace {

using Ids = std::vector<std::int32_t>;

TEST(Generate, PrefillThenOneTokenPerCallUntilTheStopToken) {
    ScriptedModel model({5, 6, 7, 9, 8}, 16);
    GenerateOptions options;
    options.stop_tokens = {9};
    const Ids prompt{1, 2, 3};
    const auto before = trace::totals();
    auto result = generate(step_of(model), prompt, options);
    ASSERT_TRUE(result) << result.error().describe();
    EXPECT_EQ((trace::totals() - before).count_of(trace::Phase::Sample), 4u)
        << "one sampling interval per token";
    EXPECT_EQ(result->tokens, (Ids{5, 6, 7, 9})) << "the stop token ends the list";
    EXPECT_EQ(result->stop, StopReason::StopToken);
    // Prefill reads the whole prompt; each decode call reads the token before it. Nothing
    // reads the stop token.
    EXPECT_EQ(model.calls(), (std::vector<Ids>{{1, 2, 3}, {5}, {6}, {7}}));
    EXPECT_EQ(result->stats.prompt_tokens, 3);
    EXPECT_EQ(result->stats.new_tokens, 4);
    EXPECT_GE(result->stats.prefill_seconds, 0.0);
    EXPECT_GE(result->stats.decode_seconds, 0.0);
}

TEST(Generate, TokenLimitAndCallerStop) {
    ScriptedModel limited({5, 6, 7, 8}, 16);
    GenerateOptions options;
    options.max_new_tokens = 2;
    auto result = generate(step_of(limited), Ids{1}, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->tokens, (Ids{5, 6}));
    EXPECT_EQ(result->stop, StopReason::MaxTokens);
    EXPECT_EQ(limited.calls().size(), 2u) << "no call after the last allowed token";

    ScriptedModel stopped({5, 6, 7, 8}, 16);
    options.max_new_tokens = 10;
    Ids seen;
    result = generate(step_of(stopped), Ids{1}, options, [&](std::int32_t token) {
        seen.push_back(token);
        return token != 6;
    });
    ASSERT_TRUE(result);
    EXPECT_EQ(result->tokens, (Ids{5, 6}));
    EXPECT_EQ(seen, result->tokens);
    EXPECT_EQ(result->stop, StopReason::Caller);

    ScriptedModel unused({5}, 16);
    options.max_new_tokens = 0;
    result = generate(step_of(unused), Ids{1}, options);
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->tokens.empty());
    EXPECT_TRUE(unused.calls().empty());
}

TEST(Generate, Errors) {
    ScriptedModel model({5}, 16);
    EXPECT_FALSE(generate(step_of(model), Ids{}, {})) << "an empty prompt";
    GenerateOptions options;
    options.max_new_tokens = 5;
    auto result = generate(step_of(model), Ids{1}, options);
    ASSERT_FALSE(result) << "the model fails on its second call";
    EXPECT_NE(result.error().message.find("no more tokens"), std::string::npos);
    options.sampling.temperature = -1.0f;
    ScriptedModel again({5}, 16);
    EXPECT_FALSE(generate(step_of(again), Ids{1}, options)) << "a bad sampler setting";
}

TEST(Generate, SameSeedSameTokens) {
    // Flat logits: with temperature 1 every token is equally likely, so only the seed
    // decides. The same seed must give the same tokens.
    const std::vector<float> flat(1000, 0.0f);
    const ModelStep model = [&](std::span<const std::int32_t>) -> Result<std::span<const float>> {
        return std::span<const float>(flat);
    };
    GenerateOptions options;
    options.max_new_tokens = 20;
    options.sampling = {.temperature = 1.0f, .top_p = 1.0f, .seed = 42};
    auto first = generate(model, Ids{1}, options);
    auto second = generate(model, Ids{1}, options);
    ASSERT_TRUE(first && second);
    EXPECT_EQ(first->tokens, second->tokens);
    options.sampling.seed = 43;
    auto other = generate(model, Ids{1}, options);
    ASSERT_TRUE(other);
    EXPECT_NE(first->tokens, other->tokens);
}

TEST(GenerationConfig, ReadsOneOrManyStopTokens) {
    const test::TempDir dir;
    std::ofstream(dir / "one.json") << R"({"eos_token_id": 2})";
    std::ofstream(dir / "many.json") << R"({"eos_token_id": [200002, 199999, 200012]})";
    std::ofstream(dir / "none.json") << R"({"bos_token_id": 1})";
    std::ofstream(dir / "bad.json") << R"({"eos_token_id": "x"})";
    EXPECT_EQ(load_generation_config(dir / "one.json")->stop_tokens, (Ids{2}));
    EXPECT_EQ(load_generation_config(dir / "many.json")->stop_tokens,
              (Ids{200002, 199999, 200012}));
    EXPECT_FALSE(load_generation_config(dir / "none.json"));
    EXPECT_FALSE(load_generation_config(dir / "bad.json"));
    EXPECT_FALSE(load_generation_config(dir / "missing.json"));

    const auto real = test::model_dir("gpt-oss-20b") / "generation_config.json";
    if (std::filesystem::exists(real)) {
        EXPECT_EQ(load_generation_config(real)->stop_tokens, (Ids{200002, 199999, 200012}));
    }
}

TEST(Generate, TextPathWithNoGpu) {
    // Scripted model, sampler, harmony parser and streaming decoder together: the program
    // prints only the final channel, as it arrives.
    const test::TempDir dir;
    const auto tokenizer = test::byte_tokenizer(dir);
    auto script = tokenizer.encode("<|channel|>analysis<|message|>Easy.<|end|>"
                                   "<|start|>assistant<|channel|>final<|message|>Ciao 😀<|return|>",
                                   true);
    ASSERT_TRUE(script);
    ScriptedModel model(*script, tokenizer.vocab_size());
    auto parser = tokenizer::HarmonyParser::create(tokenizer);
    ASSERT_TRUE(parser);

    std::string printed;
    std::string error;
    GenerateOptions options;
    options.stop_tokens = {200002, 200012};
    auto result = generate(step_of(model), Ids{200006}, options, [&](std::int32_t token) {
        auto step = parser->push(token);
        if (!step) {
            error = step.error().describe();
            return false;
        }
        if (parser->messages().back().channel == "final") {
            printed += step->text;
        }
        return true;
    });
    ASSERT_TRUE(result) << result.error().describe();
    EXPECT_EQ(error, "");
    EXPECT_EQ(result->stop, StopReason::StopToken);
    EXPECT_EQ(printed, "Ciao 😀");
    EXPECT_TRUE(parser->turn_done());
    ASSERT_EQ(parser->messages().size(), 2u);
    EXPECT_EQ(parser->messages()[0].content, "Easy.");
}

} // namespace
} // namespace macinfer::generate
