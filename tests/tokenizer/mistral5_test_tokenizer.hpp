// Shared synthetic Tekken v15 tokenizer builder for Mistral 5 tokenizer, chat, conversation, and
// server format tests.
#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/bpe.hpp"

namespace macinfer::test {

inline std::string base64_encode(std::string_view bytes) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        const auto b0 = static_cast<unsigned char>(bytes[i]);
        const bool has1 = i + 1 < bytes.size();
        const bool has2 = i + 2 < bytes.size();
        const auto b1 = has1 ? static_cast<unsigned char>(bytes[i + 1]) : 0U;
        const auto b2 = has2 ? static_cast<unsigned char>(bytes[i + 2]) : 0U;
        out.push_back(kTable[b0 >> 2]);
        out.push_back(kTable[((b0 & 0x03U) << 4) | (b1 >> 4)]);
        out.push_back(has1 ? kTable[((b1 & 0x0FU) << 2) | (b2 >> 6)] : '=');
        out.push_back(has2 ? kTable[b2 & 0x3FU] : '=');
    }
    return out;
}

inline tokenizer::BpeTokenizer make_test_tekken_tokenizer(
    const std::filesystem::path& path,
    const std::vector<std::string>& extra_merges = {"he", "ll", "lo", "hel", "hell", "hello", " wo",
                                                    "wor", "world", " world", "get_", "weather"}) {
    nlohmann::json root;
    root["config"] = {
        {"pattern",
         R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)"},
        {"default_num_special_tokens", 40},
        {"default_vocab_size", 40 + 256 + static_cast<int>(extra_merges.size())},
        {"version", "v15"},
    };
    root["special_tokens"] = nlohmann::json::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 3}, {"token_str", "[INST]"}, {"is_control", true}},
        {{"rank", 4}, {"token_str", "[/INST]"}, {"is_control", true}},
        {{"rank", 5}, {"token_str", "[AVAILABLE_TOOLS]"}, {"is_control", true}},
        {{"rank", 6}, {"token_str", "[/AVAILABLE_TOOLS]"}, {"is_control", true}},
        {{"rank", 7}, {"token_str", "[TOOL_RESULTS]"}, {"is_control", true}},
        {{"rank", 8}, {"token_str", "[/TOOL_RESULTS]"}, {"is_control", true}},
        {{"rank", 9}, {"token_str", "[TOOL_CALLS]"}, {"is_control", true}},
        {{"rank", 17}, {"token_str", "[SYSTEM_PROMPT]"}, {"is_control", true}},
        {{"rank", 18}, {"token_str", "[/SYSTEM_PROMPT]"}, {"is_control", true}},
        {{"rank", 32}, {"token_str", "[ARGS]"}, {"is_control", true}},
        {{"rank", 33}, {"token_str", "[CALL_ID]"}, {"is_control", true}},
        {{"rank", 34}, {"token_str", "[THINK]"}, {"is_control", true}},
        {{"rank", 35}, {"token_str", "[/THINK]"}, {"is_control", true}},
        {{"rank", 36}, {"token_str", "[MODEL_SETTINGS]"}, {"is_control", true}},
        {{"rank", 37}, {"token_str", "[/MODEL_SETTINGS]"}, {"is_control", true}},
    });
    auto vocab = nlohmann::json::array();
    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        vocab.push_back({
            {"rank", b},
            {"token_bytes", base64_encode(std::string_view(&ch, 1))},
            {"token_str", nullptr},
        });
    }
    for (std::size_t i = 0; i < extra_merges.size(); ++i) {
        vocab.push_back({
            {"rank", 256 + static_cast<int>(i)},
            {"token_bytes", base64_encode(extra_merges[i])},
            {"token_str", extra_merges[i]},
        });
    }
    root["vocab"] = std::move(vocab);
    std::ofstream(path) << root.dump();
    auto loaded = tokenizer::BpeTokenizer::load(path);
    EXPECT_TRUE(loaded) << (loaded ? "" : loaded.error().describe());
    return std::move(*loaded);
}

} // namespace macinfer::test
