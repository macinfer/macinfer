// The Qwen 4 family for the shared server (server/qwen4/format.hpp; design doc: Architecture;
// `macinfer serve`, milestone 11).
#include "server/qwen4/format.hpp"

#include <algorithm>
#include <utility>

#include "tokenizer/qwen4_chat.hpp"
#include "tokenizer/qwen4_parser.hpp"

namespace macinfer::server::qwen4 {
namespace {

using shared::MessagesRequest;
using shared::OutputParser;
using tokenizer::Qwen4Parser;

class Qwen4Output final : public OutputParser {
public:
    Qwen4Output(Qwen4Parser parser, bool starts_in_reasoning, std::int32_t think_close,
                std::int32_t end_of_text)
        : parser_(std::move(parser)), starts_in_reasoning_(starts_in_reasoning),
          think_close_(think_close), end_of_text_(end_of_text) {}

    Result<Step> push(std::int32_t token) override {
        auto step = parser_.push(token);
        if (!step) {
            return forward_error(step);
        }
        return convert(std::move(*step));
    }
    Step finish() override { return convert(parser_.finish()); }
    const std::string& reasoning() const override { return parser_.reasoning(); }
    const std::string& answer() const override { return parser_.answer(); }
    const std::vector<tokenizer::ToolCall>& tool_calls() const override {
        return parser_.tool_calls();
    }
    bool malformed_tool_calls() const override { return parser_.malformed_tool_calls(); }

    std::vector<std::int32_t> answer_body(std::span<const std::int32_t> generated,
                                          bool done) const override {
        std::vector<std::int32_t> body;
        if (!starts_in_reasoning_) {
            body.push_back(think_close_); // the generation prompt wrote it
        }
        body.insert(body.end(), generated.begin(), generated.end());
        if (done && !body.empty() && body.back() == end_of_text_) {
            body.pop_back(); // closing_tokens() puts <|im_end|> in its place
        }
        const auto closing = parser_.closing_tokens();
        body.insert(body.end(), closing.begin(), closing.end());
        return body;
    }

private:
    static Step convert(Qwen4Parser::Step step) {
        Step out;
        out.part = step.part == Qwen4Parser::Part::Reasoning ? Part::Reasoning
                   : step.part == Qwen4Parser::Part::Answer  ? Part::Answer
                                                             : Part::Other;
        out.text = std::move(step.text);
        out.done = step.done;
        out.tool_calls = std::move(step.tool_calls);
        out.stop_sequence = std::move(step.stop_sequence);
        return out;
    }

    Qwen4Parser parser_;
    bool starts_in_reasoning_;
    std::int32_t think_close_;
    std::int32_t end_of_text_;
};

class Qwen4Format final : public shared::ChatFormat {
public:
    std::optional<std::string> tool_spec(std::string_view function) const override {
        return tokenizer::qwen4_tool_spec(function);
    }

    std::expected<void, ApiError> check(const MessagesRequest& request) const override {
        if (auto effort = qwen4_effort(request); !effort) {
            return std::unexpected(effort.error());
        }
        return {};
    }

    Result<shared::PromptTokens> prompt_tokens(const MessagesRequest& request,
                                               const tokenizer::BpeTokenizer& tokenizer,
                                               const shared::AnswerMemory& answers) const override {
        auto effort = qwen4_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        auto rendered = tokenizer::render_qwen4_turns(
            request.messages, {.reasoning_effort = *effort, .tools = request.tools});
        if (!rendered) {
            return forward_error(rendered);
        }
        shared::PromptTokens out;
        // The bodies to replace, from the last to the first, so the earlier ranges stay valid.
        auto& pieces = rendered->pieces;
        for (std::size_t i = request.messages.size(); i-- > 0;) {
            const auto [first, last] = rendered->bodies[i];
            if (first == last) {
                continue;
            }
            const std::string id = i < request.answer_keys.size() ? request.answer_keys[i] : "";
            auto body = answers.find(id, shared::canonical_answer(request.messages[i]));
            if (!body) {
                continue;
            }
            pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(first),
                         pieces.begin() + static_cast<std::ptrdiff_t>(last));
            pieces.insert(
                pieces.begin() + static_cast<std::ptrdiff_t>(first),
                tokenizer::Qwen4Piece{.text = "", .control = false, .ids = std::move(*body)});
            ++out.spliced;
        }
        // The base ends at the start of the first turn that is not a system turn. Each segment
        // becomes tokens on its own, so two calls give the same tokens as one.
        const std::span<const tokenizer::Qwen4Piece> all(pieces);
        const auto first_turn = std::ranges::find_if(all, [](const tokenizer::Qwen4Piece& p) {
            if (!p.ids.empty()) {
                return true;
            }
            if (!p.control || !p.text.starts_with(tokenizer::kQwen4ImStart)) {
                return false;
            }
            const std::string_view role =
                std::string_view(p.text).substr(tokenizer::kQwen4ImStart.size());
            return !role.starts_with("system");
        });
        const auto split = static_cast<std::size_t>(first_turn - all.begin());
        auto head = tokenizer::encode_qwen4_prompt(tokenizer, all.first(split));
        if (!head) {
            return forward_error(head);
        }
        auto tail = tokenizer::encode_qwen4_prompt(tokenizer, all.subspan(split));
        if (!tail) {
            return forward_error(tail);
        }
        out.base = head->size();
        out.tokens = std::move(*head);
        out.tokens.insert(out.tokens.end(), tail->begin(), tail->end());
        return out;
    }

    Result<std::unique_ptr<OutputParser>>
    parser(const MessagesRequest& request,
           const tokenizer::BpeTokenizer& tokenizer) const override {
        auto effort = qwen4_effort(request);
        if (!effort) {
            return fail(ErrorCode::InvalidArgument, "{}", effort.error().message);
        }
        const bool reasoning = *effort != "off";
        auto parser = Qwen4Parser::create(tokenizer, {.starts_in_reasoning = reasoning,
                                                      .stop_sequences = request.stop_sequences});
        if (!parser) {
            return forward_error(parser);
        }
        const auto think_close = tokenizer.token_id(tokenizer::kQwen4ThinkClose);
        const auto end_of_text = tokenizer.token_id("<|endoftext|>");
        if (!think_close || !end_of_text) {
            return fail(ErrorCode::NotFound, "the tokenizer is not Qwen 4's");
        }
        return std::unique_ptr<OutputParser>(
            new Qwen4Output(std::move(*parser), reasoning, *think_close, *end_of_text));
    }
};

} // namespace

std::expected<std::string, ApiError> qwen4_effort(const MessagesRequest& request) {
    if (request.thinking.has_value() && !*request.thinking) {
        return "off";
    }
    if (!request.effort) {
        return "high";
    }
    const std::string& effort = *request.effort;
    if (effort == "low" || effort == "high" || effort == "xhigh" || effort == "off") {
        return effort;
    }
    if (effort == "medium") {
        return "high";
    }
    if (effort == "max") {
        return "xhigh";
    }
    return std::unexpected(invalid_request(
        "output_config.effort: low, medium, high or max, or Qwen 4's xhigh and off"));
}

std::shared_ptr<const shared::ChatFormat> qwen4_format() {
    return std::make_shared<Qwen4Format>();
}

} // namespace macinfer::server::qwen4
