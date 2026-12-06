// What a model family gives the shared server of `macinfer serve`: its chat format and its
// output parser (design doc: Architecture; `macinfer serve`).
//
// The server in this folder runs any model family through these two interfaces. It knows the
// Anthropic Messages API (request.hpp), the OpenAI Chat Completions and Responses APIs
// (server/openai.hpp, server/responses.hpp, ADR-089, ADR-090), the engine thread with its
// prompt reuse (engine.hpp), the loaded model and the control API (control.hpp), and the HTTP
// side (http.hpp). A family knows how its prompt looks, how a Chat Completions request maps to
// it, and how to read what its model writes. Every family uses this server (ADR-093):
// DeepSeek-V4 (server/deepseek_v4/format.hpp), Inkling-2-Mini (server/inkling2/format.hpp) and
// Qwen 4 (server/qwen4/format.hpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "server/anthropic.hpp"
#include "server/openai.hpp"
#include "server/shared/answers.hpp"
#include "server/shared/request.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::server::shared {

// The tokens of a request's prompt.
struct PromptTokens {
    std::vector<std::int32_t> tokens;
    std::size_t spliced = 0; // answers whose own tokens went in (answers.hpp)
    // The tokens of the part that a client sends the same in each request: the tools, the
    // system prompt and the format's own settings. The engine keeps a checkpoint there.
    std::size_t base = 0;
};

// Reads what the model writes, one token at a time: the reasoning, the answer text and the
// tool calls, and the end of the turn.
class OutputParser {
public:
    enum class Part { Reasoning, Answer, Other };
    struct Step {
        Part part = Part::Answer; // the part that `text` belongs to; Other goes to no client
        std::string text;
        bool done = false; // the turn ended: its end token, or a stop sequence
        // The calls that ended with this token. The ids stay empty: the server gives them.
        std::vector<tokenizer::ToolCall> tool_calls;
        std::string stop_sequence; // the stop sequence that ended the turn, if any
        // This token starts a tool call. No text of the call has gone out yet, so with
        // tool_choice none the engine can end the answer here.
        bool call_started = false;
    };

    virtual ~OutputParser() = default;
    // A token after the end of the turn is an error.
    virtual Result<Step> push(std::int32_t token) = 0;
    // The output stops early: the text that the parser still holds back.
    virtual Step finish() = 0;
    virtual const std::string& reasoning() const = 0;
    virtual const std::string& answer() const = 0;
    virtual const std::vector<tokenizer::ToolCall>& tool_calls() const = 0;
    virtual bool malformed_tool_calls() const = 0;
    // A named function of tool_choice: the tokens that the engine writes in place of the token
    // that the model sampled, once the model starts its answer. They open the call of that
    // function, and the model writes the arguments. Empty: the sampled token stays. The parser
    // gives the tokens once, and push() then reads them as any others.
    virtual std::vector<std::int32_t> instead_of(std::int32_t sampled) = 0;
    // The tokens to keep for the answer (answers.hpp): what the client's copy of the answer
    // renders as, from the tokens that the model wrote. `done` is false when the turn stopped
    // early, so the answer gets the tokens that close it.
    virtual std::vector<std::int32_t> answer_body(std::span<const std::int32_t> generated,
                                                  bool done) const = 0;
    // The last prompt tokens that answer_body() repeats at its start: a format whose
    // generation prompt already opens the answer has some. The prompt that the model answered,
    // for AnswerMemory::find_after(), is the prompt without them.
    virtual std::size_t prompt_tokens_in_body() const = 0;
    // A tag that the engine adds to the keys of the kept answer (AnswerMemory::remember), for
    // a format whose answers fit only requests of the same mode. DeepSeek-V4 keeps a thinking
    // answer apart from a chat answer, because the template writes the two kinds of turn in
    // other ways. The format's prompt_tokens() looks an answer up with the same tag. Empty for
    // a format whose answers fit any request.
    virtual std::string answer_tag() const { return {}; }
};

class ChatFormat {
public:
    virtual ~ChatFormat() = default;
    // How the tools' message writes one tool, from its function as JSON (name, description
    // and parameters). A tool result that refers to a tool shows this text. Nothing when the
    // function does not fit the format.
    virtual std::optional<std::string> tool_spec(std::string_view function) const = 0;
    // A tool that the client marks for later (defer_loading), once a tool result refers to
    // it: true when it joins the tools' message, false when its spec shows only where the
    // reference stands (ADR-084). Inkling-2-Mini calls only the tools of that message, so it
    // needs the first. DeepSeek-V4 keeps the start of its prompt as it was, so the server does
    // not read the whole prompt again.
    virtual bool referenced_tools_join() const { return true; }
    // The error for the client when the request asks for an effort or a thinking mode that
    // the model does not have.
    virtual std::expected<void, ApiError> check(const MessagesRequest& request) const = 0;
    // A Chat Completions request as the MessagesRequest of this format, so both APIs share the
    // prompt tokens, the answer memory and the engine (ADR-089). It sets find_answers_by_text
    // and copies the tool_choice.
    virtual std::expected<MessagesRequest, ApiError>
    chat_request(const ChatRequest& chat) const = 0;
    // The prompt's tokens, with the kept tokens of the server's own answers in place of the
    // client's copies: by the answer's id and content, and with find_answers_by_text also by
    // its text and calls after the same prompt tokens (AnswerMemory::find_after).
    virtual Result<PromptTokens> prompt_tokens(const MessagesRequest& request,
                                               const tokenizer::BpeTokenizer& tokenizer,
                                               const AnswerMemory& answers) const = 0;
    // A parser for the answer to this request, with the request's stop sequences and
    // tool_choice.
    virtual Result<std::unique_ptr<OutputParser>>
    parser(const MessagesRequest& request, const tokenizer::BpeTokenizer& tokenizer) const = 0;
};

} // namespace macinfer::server::shared
