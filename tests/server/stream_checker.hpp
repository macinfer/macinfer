// A strict reader of an Anthropic Messages event stream, for the server tests. It applies the
// rules that DeepSeek Harness checks (packages/llm/llm-deepseek, translate.ts and sse.ts at
// commit 4b399c3), so a stream that passes here passes there:
//   - Each event's name is its data's "type". Comment lines (": ...") are skipped.
//   - The first event is message_start, and it has message.usage. A ping before it fails.
//   - A block is text (with a text string), thinking (with a thinking string) or tool_use
//     (with a non-empty id and name and an input object). One block is open at a time.
//   - Deltas: text_delta in a text block, thinking_delta and signature_delta in a thinking
//     block, input_json_delta in a tool_use block. Every block closes.
//   - message_delta has a stop_reason of end_turn, stop_sequence, tool_use, max_tokens or
//     refusal. message_stop ends the stream, and nothing follows it.
//   - A normal stop with no block is an empty answer, which dsh retries.
#pragma once

#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace macinfer::test {

struct CheckedStream {
    std::string error; // empty: the stream follows the rules
    nlohmann::json usage;
    std::string reasoning;
    std::string signature;
    std::string text;
    struct ToolUse {
        std::string id;
        std::string name;
        nlohmann::json input;
    };
    std::vector<ToolUse> tool_uses;
    std::string stop_reason;
    nlohmann::json stop_sequence;
    std::int64_t output_tokens = -1;
    int events = 0;
};

inline CheckedStream check_stream(std::string_view sse) {
    using nlohmann::json;
    CheckedStream out;
    const auto failed = [&](std::string why) {
        out.error = std::move(why);
        return out;
    };
    // Split into events at blank lines.
    std::vector<std::pair<std::string, std::string>> events; // name, data
    std::string name;
    std::string data;
    std::istringstream lines{std::string(sse)};
    for (std::string line; std::getline(lines, line);) {
        if (line.empty()) {
            if (!name.empty() || !data.empty()) {
                events.emplace_back(name, data);
            }
            name.clear();
            data.clear();
        } else if (line.starts_with(':')) {
            continue; // a comment
        } else if (line.starts_with("event: ")) {
            name = line.substr(7);
        } else if (line.starts_with("data: ")) {
            data += line.substr(6);
        } else {
            return failed("a line that is not SSE: " + line);
        }
    }
    if (!name.empty() || !data.empty()) {
        return failed("the last event does not end with a blank line");
    }

    bool started = false;
    bool stopped = false;
    int open = -1;         // the index of the open block
    std::string open_type; // its type
    std::string tool_json; // the input_json_delta parts of the open tool_use block
    int next_index = 0;
    for (const auto& [event, payload] : events) {
        ++out.events;
        const json message = json::parse(payload, nullptr, false);
        if (message.is_discarded() || !message.is_object() || !message.contains("type")) {
            return failed("data is not a JSON object with a type: " + payload);
        }
        const std::string type = message["type"];
        if (type != event) {
            return failed("event " + event + " has data of type " + type);
        }
        if (stopped) {
            return failed("an event after message_stop: " + type);
        }
        if (type == "error") {
            return failed("an error event: " + payload);
        }
        if (!started && type != "message_start") {
            return failed("the first event is " + type + ", not message_start");
        }
        if (type == "message_start") {
            if (started || !message.contains("message") || !message["message"].contains("usage")) {
                return failed("message_start twice or without message.usage");
            }
            started = true;
            out.usage = message["message"]["usage"];
        } else if (type == "content_block_start") {
            if (open >= 0 || message.value("index", -1) != next_index) {
                return failed("a block starts while another is open, or at the wrong index");
            }
            const json& block = message["content_block"];
            open_type = block.value("type", "");
            if (open_type == "text") {
                if (!block.contains("text") || !block["text"].is_string()) {
                    return failed("a text block without a text string");
                }
            } else if (open_type == "thinking") {
                if (!block.contains("thinking") || !block["thinking"].is_string()) {
                    return failed("a thinking block without a thinking string");
                }
            } else if (open_type == "tool_use") {
                if (block.value("id", "").empty() || block.value("name", "").empty() ||
                    !block.contains("input") || !block["input"].is_object()) {
                    return failed("a tool_use block without an id, a name or an input object");
                }
                out.tool_uses.push_back({block["id"], block["name"], json::object()});
                tool_json.clear();
            } else {
                return failed("a block of type " + open_type);
            }
            open = next_index++;
        } else if (type == "content_block_delta") {
            if (message.value("index", -2) != open) {
                return failed("a delta for a block that is not open");
            }
            const json& delta = message["delta"];
            const std::string kind = delta.value("type", "");
            if (kind == "text_delta" && open_type == "text") {
                out.text += delta["text"].get<std::string>();
            } else if (kind == "thinking_delta" && open_type == "thinking") {
                out.reasoning += delta["thinking"].get<std::string>();
            } else if (kind == "signature_delta" && open_type == "thinking") {
                out.signature += delta["signature"].get<std::string>();
            } else if (kind == "input_json_delta" && open_type == "tool_use") {
                tool_json += delta["partial_json"].get<std::string>();
            } else {
                return failed("a " + kind + " in a " + open_type + " block");
            }
        } else if (type == "content_block_stop") {
            if (message.value("index", -2) != open) {
                return failed("a stop for a block that is not open");
            }
            if (open_type == "tool_use") {
                const json input =
                    json::parse(tool_json.empty() ? "{}" : tool_json, nullptr, false);
                if (input.is_discarded() || !input.is_object()) {
                    return failed("the input of a tool_use block is not a JSON object");
                }
                out.tool_uses.back().input = input;
            }
            open = -1;
        } else if (type == "message_delta") {
            const std::string reason = message["delta"].value("stop_reason", "");
            if (reason != "end_turn" && reason != "stop_sequence" && reason != "tool_use" &&
                reason != "max_tokens" && reason != "refusal") {
                return failed("message_delta with stop_reason " + reason);
            }
            out.stop_reason = reason;
            out.stop_sequence = message["delta"].value("stop_sequence", json(nullptr));
            if (message.contains("usage")) {
                out.output_tokens = message["usage"].value("output_tokens", -1);
            }
        } else if (type == "message_stop") {
            if (open >= 0 || out.stop_reason.empty()) {
                return failed("message_stop with a block open or without a stop reason");
            }
            stopped = true;
        } else if (type != "ping") {
            continue; // dsh ignores other events
        }
    }
    if (!stopped) {
        return failed("the stream ends before message_stop");
    }
    if (next_index == 0) {
        return failed("an answer without blocks");
    }
    return out;
}

} // namespace macinfer::test
