// A strict reader of an OpenAI Chat Completions event stream, for the server tests (ADR-089).
// It applies the rules that the openai SDKs and their stream helpers read:
//   - Each event is one "data: " line with a JSON object, or "data: [DONE]". Comment lines
//     (": ...") are skipped. [DONE] comes last, and nothing follows it.
//   - Each chunk is a chat.completion.chunk with an id that starts with "chatcmpl-", the same
//     id, created and model in every chunk, and one choice with index 0 and a delta object.
//   - The first delta has the role assistant. Then come reasoning_content, content and
//     tool_calls deltas. The first delta of a call has its index, an id, the type function
//     and the function's name. Later deltas of the same index add to its arguments.
//   - One chunk has a finish_reason of stop, length or tool_calls, and no choice follows it.
//     With usage, the chunk after it has no choices and a usage object.
//   - A data line of {"error": ...} ends the answer. The reader keeps the error.
#pragma once

#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace macinfer::test {

struct CheckedChunks {
    std::string error; // empty: the stream follows the rules
    std::string id;
    std::string reasoning;
    std::string content;
    struct Call {
        std::string id;
        std::string name;
        std::string arguments;
    };
    std::vector<Call> calls; // by index
    std::string finish_reason;
    nlohmann::json usage;     // the usage chunk's usage, or null
    nlohmann::json api_error; // the error of an {"error": ...} line, or null
    bool done = false;        // data: [DONE] came
};

inline CheckedChunks check_chunks(std::string_view body) {
    CheckedChunks out;
    const auto broken = [&](std::string why) {
        out.error = std::move(why);
        return out;
    };
    std::istringstream lines{std::string(body)};
    std::string line;
    bool role = false;
    nlohmann::json first;
    while (std::getline(lines, line)) {
        if (line.empty() || line.starts_with(":")) {
            continue;
        }
        if (!line.starts_with("data: ")) {
            return broken("a line that is not data: " + line);
        }
        if (out.done) {
            return broken("a line after [DONE]: " + line);
        }
        const std::string data = line.substr(6);
        if (data == "[DONE]") {
            out.done = true;
            continue;
        }
        const auto chunk = nlohmann::json::parse(data, nullptr, false);
        if (!chunk.is_object()) {
            return broken("data that is not a JSON object: " + data);
        }
        if (chunk.contains("error")) {
            out.api_error = chunk["error"];
            continue;
        }
        if (chunk.value("object", "") != "chat.completion.chunk") {
            return broken("a chunk that is not chat.completion.chunk: " + data);
        }
        if (first.is_null()) {
            first = chunk;
            out.id = chunk.value("id", "");
            if (!out.id.starts_with("chatcmpl-") || !chunk["created"].is_number_integer() ||
                !chunk["model"].is_string()) {
                return broken("a first chunk without an id, created or model: " + data);
            }
        } else if (chunk["id"] != first["id"] || chunk["created"] != first["created"] ||
                   chunk["model"] != first["model"]) {
            return broken("a chunk with another id, created or model: " + data);
        }
        const auto& choices = chunk["choices"];
        if (!choices.is_array()) {
            return broken("a chunk without choices: " + data);
        }
        if (choices.empty()) {
            if (out.finish_reason.empty() || !chunk["usage"].is_object()) {
                return broken("a chunk without choices that is not the usage after the end");
            }
            out.usage = chunk["usage"];
            continue;
        }
        if (!out.finish_reason.empty()) {
            return broken("a choice after the finish_reason: " + data);
        }
        if (choices.size() != 1 || choices[0].value("index", -1) != 0 ||
            !choices[0]["delta"].is_object()) {
            return broken("a chunk without one choice of index 0 with a delta: " + data);
        }
        const auto& delta = choices[0]["delta"];
        if (!role) {
            if (delta.value("role", "") != "assistant") {
                return broken("a first delta without the role assistant: " + data);
            }
            role = true;
        }
        if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
            out.reasoning += delta["reasoning_content"].get<std::string>();
        }
        if (delta.contains("content") && delta["content"].is_string()) {
            out.content += delta["content"].get<std::string>();
        }
        if (delta.contains("tool_calls")) {
            for (const auto& call : delta["tool_calls"]) {
                if (!call.contains("index") || !call["index"].is_number_integer()) {
                    return broken("a tool call delta without an index: " + data);
                }
                const auto index = call["index"].get<std::size_t>();
                if (index == out.calls.size()) {
                    if (!call.contains("id") || call.value("type", "") != "function" ||
                        call["function"].value("name", "").empty()) {
                        return broken("a new call without its id, type or name: " + data);
                    }
                    out.calls.push_back({call["id"], call["function"]["name"], ""});
                } else if (index > out.calls.size()) {
                    return broken("a call index that skips one: " + data);
                }
                if (call.contains("function") && call["function"].contains("arguments")) {
                    out.calls[index].arguments += call["function"]["arguments"].get<std::string>();
                }
            }
        }
        const auto& finish = choices[0]["finish_reason"];
        if (!finish.is_null()) {
            out.finish_reason = finish.get<std::string>();
            if (out.finish_reason != "stop" && out.finish_reason != "length" &&
                out.finish_reason != "tool_calls") {
                return broken("an unknown finish_reason: " + data);
            }
        }
    }
    if (!out.done) {
        return broken("no data: [DONE] at the end");
    }
    if (out.finish_reason.empty() && out.api_error.is_null()) {
        return broken("no finish_reason and no error");
    }
    return out;
}

} // namespace macinfer::test
