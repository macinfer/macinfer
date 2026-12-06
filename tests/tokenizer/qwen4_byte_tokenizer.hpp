// A synthetic tokenizer in the shape of Qwen 4's, for tests that need no downloaded model: one
// token per byte, no merges, and the control tokens of the chat format with their real IDs.
// Every character outside ASCII becomes several tokens, which tests the code that holds back
// unfinished characters.
#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "test_support.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/byte_tokenizer.hpp"

namespace macinfer::test {

inline constexpr std::int32_t kQwen4EndOfText = 248044;
inline constexpr std::int32_t kQwen4ImStartId = 248045;
inline constexpr std::int32_t kQwen4ImEndId = 248046;
inline constexpr std::int32_t kQwen4ToolCallOpenId = 248058;
inline constexpr std::int32_t kQwen4ToolCallCloseId = 248059;
inline constexpr std::int32_t kQwen4ThinkOpenId = 248068;
inline constexpr std::int32_t kQwen4ThinkCloseId = 248069;

inline tokenizer::BpeTokenizer qwen4_byte_tokenizer(const TempDir& dir) {
    using nlohmann::json;
    json vocab = json::object();
    const auto& table = tokenizer::byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        vocab[table[static_cast<std::size_t>(b)]] = b;
    }
    json added = json::array();
    for (const auto& [content, id] :
         std::vector<std::pair<std::string, int>>{{"<|endoftext|>", kQwen4EndOfText},
                                                  {"<|im_start|>", kQwen4ImStartId},
                                                  {"<|im_end|>", kQwen4ImEndId},
                                                  {"<tool_call>", kQwen4ToolCallOpenId},
                                                  {"</tool_call>", kQwen4ToolCallCloseId},
                                                  {"<think>", kQwen4ThinkOpenId},
                                                  {"</think>", kQwen4ThinkCloseId}}) {
        added.push_back(json{{"id", id}, {"content", content}, {"special", true}});
    }
    const json split = {{"type", "Split"},
                        {"pattern", {{"Regex", "\\S+|\\s+"}}},
                        {"behavior", "Isolated"},
                        {"invert", false}};
    json root;
    root["normalizer"] = nullptr;
    root["pre_tokenizer"] = {
        {"type", "Sequence"},
        {"pretokenizers", json::array({split, json{{"type", "ByteLevel"}, {"use_regex", false}}})}};
    root["added_tokens"] = added;
    root["model"] = {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}};
    auto loaded = load_tokenizer_json(dir, root);
    if (!loaded) {
        throw std::runtime_error(loaded.error().describe()); // gtest reports it as a failure
    }
    return std::move(*loaded);
}

} // namespace macinfer::test
