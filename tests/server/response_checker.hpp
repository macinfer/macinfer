// A strict reader of an OpenAI Responses event stream, for the server tests (ADR-090). It
// applies the rules that Codex and the openai SDKs read:
//   - Each event is an "event: <type>" line, a "data: " line with a JSON object, and a blank
//     line. The data's type is the event's type. sequence_number counts from 0 by one.
//     Comment lines (": ...") are skipped.
//   - response.created comes first, then response.in_progress. More response.in_progress
//     events can follow at any time. Each response object has the same id ("resp_"), the
//     object "response" and a status.
//   - Each output item opens with response.output_item.added at the next output_index and
//     closes with response.output_item.done at the same index, before the next one opens.
//     Item ids are unique.
//   - A delta event names the open item and its output_index. A message item gets its
//     content_part.added before its first output_text delta. The done events carry the whole
//     text of the deltas, and the done item carries it too.
//   - A function_call item has a call_id and a name, and its done item has arguments that
//     are a JSON object.
//   - response.completed, response.incomplete or response.failed comes last, with the output
//     of the done items in order. Nothing follows it.
#pragma once

#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace macinfer::test {

struct CheckedResponse {
    std::string error; // empty: the stream follows the rules
    std::string id;
    std::string status; // completed, incomplete or failed
    std::string reasoning;
    std::string encrypted_content; // of the last reasoning item
    std::string content;
    struct Call {
        std::string call_id;
        std::string name;
        std::string arguments;
        std::string space; // the namespace, or empty
    };
    std::vector<Call> calls;
    nlohmann::json usage;    // of the last response object
    nlohmann::json response; // the last response object
    nlohmann::json output;   // the done items, in order
    int in_progress = 0;     // response.in_progress events
};

inline CheckedResponse check_responses(std::string_view body) {
    using Json = nlohmann::json;
    CheckedResponse out;
    out.output = Json::array();
    const auto broken = [&](std::string why) {
        out.error = std::move(why);
        return out;
    };
    std::istringstream lines{std::string(body)};
    std::string line;
    std::string type;
    long long sequence = 0;
    bool ended = false;
    bool open = false;
    bool part = false; // a message item's content part was added
    Json item;
    std::string text; // the deltas of the open item
    std::set<std::string> ids;
    while (std::getline(lines, line)) {
        if (line.empty() || line.starts_with(":")) {
            continue;
        }
        if (line.starts_with("event: ")) {
            if (!type.empty()) {
                return broken("an event line without data: " + type);
            }
            type = line.substr(7);
            continue;
        }
        if (!line.starts_with("data: ")) {
            return broken("a line that is neither event nor data: " + line);
        }
        if (type.empty()) {
            return broken("a data line without an event line: " + line);
        }
        if (ended) {
            return broken("an event after the end: " + type);
        }
        const Json data = Json::parse(line.substr(6), nullptr, false);
        if (!data.is_object() || data.value("type", "") != type) {
            return broken("the data's type is not the event's: " + line);
        }
        if (data.value("sequence_number", -1LL) != sequence++) {
            return broken("sequence_number out of order: " + line);
        }
        const auto check_response = [&](const Json& response) {
            if (!response.is_object() || response.value("object", "") != "response" ||
                !response.value("id", "").starts_with("resp_") ||
                (!out.id.empty() && response["id"] != out.id)) {
                return false;
            }
            out.id = response["id"];
            out.response = response;
            out.usage = response.value("usage", Json());
            return true;
        };
        const std::size_t index = out.output.size();
        const bool here = data.value("output_index", -1LL) == static_cast<long long>(index) &&
                          (!data.contains("item_id") || data["item_id"] == item.value("id", ""));
        if (sequence == 1 && type != "response.created") {
            return broken("the first event is not response.created: " + type);
        }
        if (sequence == 2 && type != "response.in_progress") {
            return broken("the second event is not response.in_progress: " + type);
        }
        if (type == "response.created" || type == "response.in_progress") {
            if (!check_response(data["response"]) || data["response"]["status"] != "in_progress") {
                return broken("a broken response object: " + line);
            }
            out.in_progress += type == "response.in_progress";
        } else if (type == "response.output_item.added") {
            if (open || data.value("output_index", -1LL) != static_cast<long long>(index)) {
                return broken("an item opens at the wrong place: " + line);
            }
            item = data["item"];
            const std::string id = item.value("id", "");
            if (id.empty() || !ids.insert(id).second) {
                return broken("an item id is empty or not unique: " + line);
            }
            open = true;
            part = false;
            text.clear();
        } else if (type == "response.content_part.added") {
            if (!open || !here || item["type"] != "message") {
                return broken("a content part outside a message item: " + line);
            }
            part = true;
        } else if (type == "response.output_text.delta" ||
                   type == "response.reasoning_text.delta" ||
                   type == "response.function_call_arguments.delta") {
            const std::string want = type == "response.output_text.delta"      ? "message"
                                     : type == "response.reasoning_text.delta" ? "reasoning"
                                                                               : "function_call";
            if (!open || !here || item["type"] != want || (want == "message" && !part)) {
                return broken("a delta outside its item: " + line);
            }
            text += data.value("delta", "");
        } else if (type == "response.output_text.done" || type == "response.reasoning_text.done") {
            if (!open || !here || data.value("text", "") != text) {
                return broken("a done event without the text of the deltas: " + line);
            }
        } else if (type == "response.function_call_arguments.done") {
            if (!open || !here || data.value("arguments", "") != text) {
                return broken("arguments that are not the deltas: " + line);
            }
        } else if (type == "response.content_part.done") {
            if (!open || !here || data["part"].value("text", "") != text) {
                return broken("a content part without the text of the deltas: " + line);
            }
        } else if (type == "response.output_item.done") {
            const Json& done = data["item"];
            if (!open || data.value("output_index", -1LL) != static_cast<long long>(index) ||
                done.value("id", "") != item.value("id", "") || done["type"] != item["type"]) {
                return broken("an item closes that is not open: " + line);
            }
            const std::string kind = done["type"];
            if (kind == "message") {
                if (done["role"] != "assistant" || done["content"].size() != 1 ||
                    done["content"][0]["type"] != "output_text" ||
                    done["content"][0]["text"] != text) {
                    return broken("a message item without its text: " + line);
                }
                out.content += text;
            } else if (kind == "reasoning") {
                if (!done["summary"].is_array() || done["content"][0]["text"] != text) {
                    return broken("a reasoning item without its text: " + line);
                }
                out.reasoning += text;
                out.encrypted_content = done.value("encrypted_content", "");
            } else if (kind == "function_call") {
                const Json arguments = Json::parse(done.value("arguments", ""), nullptr, false);
                if (done.value("call_id", "").empty() || done.value("name", "").empty() ||
                    !arguments.is_object() || done["arguments"] != text) {
                    return broken("a function_call item without its call: " + line);
                }
                out.calls.push_back({done["call_id"], done["name"], done["arguments"],
                                     done.value("namespace", "")});
            } else {
                return broken("an item of an unknown type: " + line);
            }
            out.output.push_back(done);
            open = false;
        } else if (type == "response.completed" || type == "response.incomplete" ||
                   type == "response.failed") {
            if (open && type != "response.failed") {
                return broken("the response ends with an open item: " + line);
            }
            if (!check_response(data["response"]) || data["response"]["status"] != type.substr(9)) {
                return broken("a broken final response object: " + line);
            }
            if (type != "response.failed" && data["response"]["output"] != out.output) {
                return broken("the final output is not the done items: " + line);
            }
            out.status = type.substr(9);
            ended = true;
        } else {
            return broken("an event of an unknown type: " + type);
        }
        type.clear();
    }
    if (!ended) {
        return broken("the stream has no end event");
    }
    return out;
}

} // namespace macinfer::test
