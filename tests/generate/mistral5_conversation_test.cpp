// Tests for Mistral5Conversation (generate/mistral5_conversation.hpp): multi-turn prefix reuse,
// EOS placement between turns, reasoning/answer separation, and reset().
#include <gtest/gtest.h>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "generate/mistral5_conversation.hpp"
#include "test_support.hpp"
#include "tokenizer/mistral5_chat.hpp"
#include "tokenizer/mistral5_test_tokenizer.hpp"

namespace macinfer::generate {
namespace {

TEST(Mistral5ConversationTest, FeedsOnlyNewTokensAcrossTurnsAndResets) {
    const test::TempDir dir;
    const tokenizer::BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");
    const std::int32_t eos = *tok.token_id(tokenizer::kMistral5Eos);
    const std::int32_t think_open = *tok.token_id(tokenizer::kMistral5ThinkOpen);
    const std::int32_t think_close = *tok.token_id(tokenizer::kMistral5ThinkClose);
    const std::int32_t hello = *tok.token_id("hello");

    // Scripted model emits [THINK] hello [/THINK] hello </s> on each turn.
    const std::vector<std::int32_t> reply = {think_open, hello, think_close, hello, eos};
    std::size_t reply_pos = 0;
    std::vector<std::int32_t> all_fed;
    std::vector<float> logits(tok.vocab_size(), -10.0f);
    int resets = 0;

    ModelStep model = [&](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
        all_fed.insert(all_fed.end(), tokens.begin(), tokens.end());
        std::ranges::fill(logits, -10.0f);
        const std::int32_t next = reply[reply_pos % reply.size()];
        ++reply_pos;
        logits[static_cast<std::size_t>(next)] = 10.0f;
        return std::span<const float>(logits);
    };

    Mistral5ConversationOptions opts;
    opts.system = "Be helpful.";
    opts.reasoning_effort = "high";
    opts.thinking = true;
    opts.generate.max_new_tokens = 16;
    opts.generate.stop_tokens = {eos};
    opts.generate.sampling.temperature = 0.0f;

    auto conv = Mistral5Conversation::create(tok, model, [&] { ++resets; }, opts);
    ASSERT_TRUE(conv) << conv.error().describe();

    std::string r1;
    std::string a1;
    auto turn1 = conv->say("hi", {.answer = [&](std::string_view s) { a1 += s; },
                                  .reasoning = [&](std::string_view s) { r1 += s; }});
    ASSERT_TRUE(turn1) << turn1.error().describe();
    EXPECT_EQ(r1, "hello");
    EXPECT_EQ(a1, "hello");

    // Turn 2 must feed </s> followed by [INST]next[/INST] without re-feeding turn 1!
    std::string a2;
    auto turn2 = conv->say("next", {.answer = [&](std::string_view s) { a2 += s; }});
    ASSERT_TRUE(turn2) << turn2.error().describe();
    EXPECT_EQ(a2, "hello");
    ASSERT_FALSE(turn2->fed.empty());
    EXPECT_EQ(turn2->fed.front(), eos);
    EXPECT_EQ(turn2->fed[1], *tok.token_id(tokenizer::kMistral5InstOpen));

    // Context tokens must match a fresh full re-render of the 2-turn transcript.
    auto expected_pieces = tokenizer::render_mistral5_pieces(
        conv->messages(),
        {.reasoning_effort = "high", .thinking = true, .add_generation_prompt = false});
    ASSERT_TRUE(expected_pieces);
    auto expected_ids = tokenizer::encode_mistral5_prompt(tok, *expected_pieces);
    ASSERT_TRUE(expected_ids);
    EXPECT_EQ(conv->context(), *expected_ids);

    conv->reset();
    EXPECT_EQ(resets, 1);
    EXPECT_EQ(conv->context_tokens(), 0U);
}

} // namespace
} // namespace macinfer::generate
