// What a model family gives the shared server of `macinfer serve`: its chat format and its
// output parser (design doc: Architecture; `macinfer serve`).
//
// The server in this folder runs any model family through these two interfaces. It knows the
// Anthropic Messages API (request.hpp), the engine thread with its prompt reuse (engine.hpp),
// the loaded model and the control API (control.hpp), and the HTTP side (http.hpp). A family
// knows how its prompt looks and how to read what its model writes. Qwen 4 is the first family
// that uses this server (server/qwen4/format.hpp). DeepSeek-V4 (server/) and Inkling-2-Mini
// (server/inkling2/) keep their own copies until each moves here in its own change, with its
// own measurements (owner, 2026-12-04).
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
    // The tokens to keep for the answer (answers.hpp): what the client's copy of the answer
    // renders as, from the tokens that the model wrote. `done` is false when the turn stopped
    // early, so the answer gets the tokens that close it.
    virtual std::vector<std::int32_t> answer_body(std::span<const std::int32_t> generated,
                                                  bool done) const = 0;
};

class ChatFormat {
public:
    virtual ~ChatFormat() = default;
    // How the tools' message writes one tool, from its function as JSON (name, description
    // and parameters). A tool result that refers to a tool shows this text. Nothing when the
    // function does not fit the format.
    virtual std::optional<std::string> tool_spec(std::string_view function) const = 0;
    // The error for the client when the request asks for an effort or a thinking mode that
    // the model does not have.
    virtual std::expected<void, ApiError> check(const MessagesRequest& request) const = 0;
    // The prompt's tokens, with the kept tokens of the server's own answers in place of the
    // client's copies.
    virtual Result<PromptTokens> prompt_tokens(const MessagesRequest& request,
                                               const tokenizer::BpeTokenizer& tokenizer,
                                               const AnswerMemory& answers) const = 0;
    // A parser for the answer to this request.
    virtual Result<std::unique_ptr<OutputParser>>
    parser(const MessagesRequest& request, const tokenizer::BpeTokenizer& tokenizer) const = 0;
};

} // namespace macinfer::server::shared
