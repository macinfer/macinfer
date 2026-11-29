// Synthetic tokenizers for tests: one token per byte, no merges, and the added tokens of
// gpt-oss or DeepSeek-V4 with their real IDs. They need no downloaded model, and every
// character outside ASCII becomes several tokens, which tests the code that holds back
// unfinished characters.
#pragma once

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "test_support.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::test {

inline tokenizer::BpeTokenizer byte_tokenizer(const TempDir& dir) {
    using nlohmann::json;
    json vocab = json::object();
    const auto& table = tokenizer::byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        vocab[table[static_cast<std::size_t>(b)]] = b;
    }
    json added = json::array();
    for (const auto& [content, id] :
         std::vector<std::pair<std::string, int>>{{"<|endoftext|>", 199999},
                                                  {"<|return|>", 200002},
                                                  {"<|constrain|>", 200003},
                                                  {"<|channel|>", 200005},
                                                  {"<|start|>", 200006},
                                                  {"<|end|>", 200007},
                                                  {"<|message|>", 200008},
                                                  {"<|call|>", 200012}}) {
        added.push_back(json{{"id", id}, {"content", content}});
    }
    json split = {{"type", "Split"},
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
    const auto path = dir / "byte_tokenizer.json";
    std::ofstream(path) << root.dump();
    auto loaded = tokenizer::BpeTokenizer::load(path);
    if (!loaded) {
        throw std::runtime_error(loaded.error().describe()); // gtest reports it as a failure
    }
    return std::move(*loaded);
}

// The tokens of each byte in deepseek_byte_tokenizer(): 0 and 1 belong to added tokens.
inline std::int32_t deepseek_byte_id(unsigned char byte) {
    return static_cast<std::int32_t>(byte) + 2;
}

// A tokenizer.json in DeepSeek-V4's shape, with one token per byte and no merges: an empty
// Sequence normalizer, two Split steps, the added tokens of the chat format with their real
// IDs, and a vocabulary entry that is also an added token, as DeepSeek's has.
inline nlohmann::json deepseek_byte_tokenizer_json() {
    using nlohmann::json;
    json vocab = json::object();
    const auto& table = tokenizer::byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        vocab[table[static_cast<std::size_t>(b)]] = deepseek_byte_id(static_cast<unsigned char>(b));
    }
    vocab["<｜begin▁of▁sentence｜>"] = 0; // not in the byte-to-unicode form
    json added = json::array();
    for (const auto& [content, id, special] :
         std::vector<std::tuple<std::string, int, bool>>{{"<｜begin▁of▁sentence｜>", 0, true},
                                                         {"<｜end▁of▁sentence｜>", 1, true},
                                                         {"<｜User｜>", 128803, false},
                                                         {"<｜Assistant｜>", 128804, false},
                                                         {"<think>", 128821, false},
                                                         {"</think>", 128822, false}}) {
        added.push_back(json{{"id", id}, {"content", content}, {"special", special}});
    }
    const auto split = [](const char* regex) {
        return json{{"type", "Split"},
                    {"pattern", {{"Regex", regex}}},
                    {"behavior", "Isolated"},
                    {"invert", false}};
    };
    json root;
    root["normalizer"] = {{"type", "Sequence"}, {"normalizers", json::array()}};
    root["pre_tokenizer"] = {
        {"type", "Sequence"},
        {"pretokenizers",
         json::array(
             {split("\\p{N}{1,3}"), split("\\S+|\\s+"),
              json{{"type", "ByteLevel"}, {"use_regex", false}, {"add_prefix_space", false}}})}};
    root["added_tokens"] = added;
    root["model"] = {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}};
    return root;
}

inline Result<tokenizer::BpeTokenizer> load_tokenizer_json(const TempDir& dir,
                                                           const nlohmann::json& root) {
    const auto path = dir / "tokenizer.json";
    std::ofstream(path) << root.dump();
    return tokenizer::BpeTokenizer::load(path);
}

inline tokenizer::BpeTokenizer deepseek_byte_tokenizer(const TempDir& dir) {
    auto loaded = load_tokenizer_json(dir, deepseek_byte_tokenizer_json());
    if (!loaded) {
        throw std::runtime_error(loaded.error().describe()); // gtest reports it as a failure
    }
    return std::move(*loaded);
}

} // namespace macinfer::test
