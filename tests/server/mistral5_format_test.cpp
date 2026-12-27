// Tests for the Mistral 5 server format (server/mistral5/format.hpp): effort mapping, Anthropic
// Messages and OpenAI Chat Completions prompt rendering, AnswerMemory splicing, and forced tool
// call opening.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "server/mistral5/format.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/request.hpp"
#include "test_support.hpp"
#include "tokenizer/mistral5_chat.hpp"
#include "tokenizer/mistral5_test_tokenizer.hpp"

namespace macinfer::server::mistral5 {
namespace {

TEST(Mistral5FormatTest, MapsEffortsAndDisablesThinking) {
    const auto format = mistral5_format();
    auto check_effort = [&](std::string_view body) {
        auto req = shared::parse_messages_request(body, *format);
        EXPECT_TRUE(req) << body;
        return mistral5_effort(*req);
    };
    auto def = check_effort(
        R"({"model":"m","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]})");
    ASSERT_TRUE(def);
    EXPECT_TRUE(def->thinking);
    EXPECT_EQ(def->effort, "high");

    auto med = check_effort(
        R"({"model":"m","max_tokens":16,"output_config":{"effort":"medium"},"messages":[{"role":"user","content":"Hi"}]})");
    ASSERT_TRUE(med);
    EXPECT_EQ(med->effort, "high");

    auto off = check_effort(
        R"({"model":"m","max_tokens":16,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Hi"}]})");
    ASSERT_TRUE(off);
    EXPECT_FALSE(off->thinking);

    // OpenAI Chat Completions reasoning_effort="none" disables thinking.
    auto chat = parse_chat_request(
        R"({"model":"m","reasoning_effort":"none","messages":[{"role":"user","content":"Hi"}]})");
    ASSERT_TRUE(chat);
    auto mapped = format->chat_request(*chat);
    ASSERT_TRUE(mapped);
    auto mapped_eff = mistral5_effort(*mapped);
    ASSERT_TRUE(mapped_eff);
    EXPECT_FALSE(mapped_eff->thinking);
}

TEST(Mistral5FormatTest, SplicesRememberedAnswersAndForcesToolCalls) {
    const test::TempDir dir;
    const tokenizer::BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");
    const auto format = mistral5_format();

    // First turn: remember an answer body.
    const std::string body1 =
        R"({"model":"m","max_tokens":32,"messages":[{"role":"user","content":"hello"}]})";
    auto req1 = shared::parse_messages_request(body1, *format);
    ASSERT_TRUE(req1);
    shared::AnswerMemory answers;
    auto pt1 = format->prompt_tokens(*req1, tok, answers);
    ASSERT_TRUE(pt1) << pt1.error().describe();
    EXPECT_GT(pt1->base, 0U);
    EXPECT_LT(pt1->base, pt1->tokens.size());

    auto parser1 = format->parser(*req1, tok);
    ASSERT_TRUE(parser1);
    const std::vector<std::int32_t> gen = {
        *tok.token_id(tokenizer::kMistral5ThinkOpen), *tok.token_id("hello"),
        *tok.token_id(tokenizer::kMistral5ThinkClose), *tok.token_id("world"),
        *tok.token_id(tokenizer::kMistral5Eos)};
    for (auto id : gen) {
        ASSERT_TRUE((*parser1)->push(id));
    }
    const auto saved_body = (*parser1)->answer_body(gen, /*done=*/true);
    EXPECT_EQ((*parser1)->prompt_tokens_in_body(), 0U);
    ASSERT_EQ(saved_body.size(), gen.size() - 1); // EOS stripped from body

    // Remember by answer key and verify splicing on turn 2.
    tokenizer::ChatMessage assistant{.role = tokenizer::ChatMessage::Role::Assistant,
                                     .content = (*parser1)->answer(),
                                     .thinking = (*parser1)->reasoning()};
    shared::TokenHash prompt_hash;
    prompt_hash.add(pt1->tokens);
    answers.remember("msg_1", shared::canonical_answer(assistant), saved_body,
                     shared::visible_answer(assistant), prompt_hash.value());

    const std::string body2 =
        R"({"model":"m","max_tokens":32,"messages":[)"
        R"({"role":"user","content":"hello"},)"
        R"({"role":"assistant","content":[{"type":"thinking","thinking":"hello","signature":"msg_1"},{"type":"text","text":"world"}]},)"
        R"({"role":"user","content":"world"}]})";
    auto req2 = shared::parse_messages_request(body2, *format);
    ASSERT_TRUE(req2);
    auto pt2 = format->prompt_tokens(*req2, tok, answers);
    ASSERT_TRUE(pt2) << pt2.error().describe();
    EXPECT_EQ(pt2->spliced, 1U);

    // Forced tool choice injects [TOOL_CALLS] name [ARGS] after reasoning (or at start if no
    // think).
    const std::string forced_body =
        R"({"model":"m","max_tokens":32,)"
        R"("tools":[{"name":"get_weather","input_schema":{"type":"object"}}],)"
        R"("tool_choice":{"type":"tool","name":"get_weather"},)"
        R"("messages":[{"role":"user","content":"hello"}]})";
    auto req_forced = shared::parse_messages_request(forced_body, *format);
    ASSERT_TRUE(req_forced) << req_forced.error().message;
    auto forced_parser = format->parser(*req_forced, tok);
    ASSERT_TRUE(forced_parser);
    // Sampling [THINK] first is allowed!
    const std::int32_t think_open = *tok.token_id(tokenizer::kMistral5ThinkOpen);
    EXPECT_TRUE((*forced_parser)->instead_of(think_open).empty());
    ASSERT_TRUE((*forced_parser)->push(think_open));
    ASSERT_TRUE((*forced_parser)->push(*tok.token_id(tokenizer::kMistral5ThinkClose)));
    // Now in Answer state, next sampled token is replaced by [TOOL_CALLS]get_weather[ARGS].
    const auto opening = (*forced_parser)->instead_of(*tok.token_id("hello"));
    ASSERT_GE(opening.size(), 3U);
    EXPECT_EQ(opening.front(), *tok.token_id(tokenizer::kMistral5ToolCalls));
    EXPECT_EQ(opening.back(), *tok.token_id(tokenizer::kMistral5Args));
    // Only fires once.
    EXPECT_TRUE((*forced_parser)->instead_of(*tok.token_id("hello")).empty());
}

TEST(Mistral5FormatTest, DropsMalformedAndTruncatedToolCallsFromAnswerBody) {
    const test::TempDir dir;
    const tokenizer::BpeTokenizer tok = test::make_test_tekken_tokenizer(dir / "tekken.json");
    const auto format = mistral5_format();

    const std::string req_json =
        R"({"model":"m","max_tokens":32,"messages":[{"role":"user","content":"hello"}]})";
    auto req = shared::parse_messages_request(req_json, *format);
    ASSERT_TRUE(req);

    // Truncated mid-call (stopped at max_tokens while still in CallArgs).
    auto truncated = format->parser(*req, tok);
    ASSERT_TRUE(truncated);
    std::vector<std::int32_t> trunc_gen = {*tok.token_id(tokenizer::kMistral5ToolCalls)};
    auto fn_ids = tok.encode("ping", /*allow_special=*/false);
    ASSERT_TRUE(fn_ids);
    trunc_gen.insert(trunc_gen.end(), fn_ids->begin(), fn_ids->end());
    trunc_gen.push_back(*tok.token_id(tokenizer::kMistral5Args));
    for (const auto id : trunc_gen) {
        ASSERT_TRUE((*truncated)->push(id));
    }
    EXPECT_TRUE((*truncated)->answer_body(trunc_gen, /*done=*/false).empty());

    // Malformed JSON tool call finished at EOS.
    auto malformed = format->parser(*req, tok);
    ASSERT_TRUE(malformed);
    std::vector<std::int32_t> bad_gen = trunc_gen;
    auto bad_args = tok.encode("{not_json", /*allow_special=*/false);
    ASSERT_TRUE(bad_args);
    bad_gen.insert(bad_gen.end(), bad_args->begin(), bad_args->end());
    bad_gen.push_back(*tok.token_id(tokenizer::kMistral5Eos));
    for (const auto id : bad_gen) {
        ASSERT_TRUE((*malformed)->push(id));
    }
    EXPECT_TRUE((*malformed)->malformed_tool_calls());
    EXPECT_TRUE((*malformed)->answer_body(bad_gen, /*done=*/true).empty());

    // Even if an empty body were present in AnswerMemory, prompt_tokens must re-encode the turn
    // rather than splicing zero tokens and erasing it.
    shared::AnswerMemory answers;
    tokenizer::ChatMessage turn{.role = tokenizer::ChatMessage::Role::Assistant,
                                .content = "world"};
    answers.remember("msg_empty", shared::canonical_answer(turn), {}, shared::visible_answer(turn),
                     0);
    const std::string follow_json =
        R"({"model":"m","max_tokens":32,"messages":[)"
        R"({"role":"user","content":"hello"},)"
        R"({"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"msg_empty"},{"type":"text","text":"world"}]},)"
        R"({"role":"user","content":"hello"}]})";
    auto req_follow = shared::parse_messages_request(follow_json, *format);
    ASSERT_TRUE(req_follow);
    auto pt = format->prompt_tokens(*req_follow, tok, answers);
    ASSERT_TRUE(pt);
    EXPECT_EQ(pt->spliced, 0U);
}

} // namespace
} // namespace macinfer::server::mistral5
