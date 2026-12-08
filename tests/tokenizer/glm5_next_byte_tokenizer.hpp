// A synthetic byte tokenizer with GLM-5.3-Flash's control tokens, for Stage 5 tests that need no
// downloaded checkpoint (design doc: Repository layout, tokenizer/).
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

inline constexpr std::int32_t kGlm5NextEndOfTextId = 154820;
inline constexpr std::int32_t kGlm5NextGmaskId = 154822;
inline constexpr std::int32_t kGlm5NextSopId = 154824;
inline constexpr std::int32_t kGlm5NextSystemId = 154826;
inline constexpr std::int32_t kGlm5NextUserId = 154827;
inline constexpr std::int32_t kGlm5NextAssistantId = 154828;
inline constexpr std::int32_t kGlm5NextObservationId = 154829;
inline constexpr std::int32_t kGlm5NextThinkOpenId = 154835;
inline constexpr std::int32_t kGlm5NextThinkCloseId = 154836;
inline constexpr std::int32_t kGlm5NextToolCallOpenId = 154837;
inline constexpr std::int32_t kGlm5NextToolCallCloseId = 154838;

inline tokenizer::BpeTokenizer glm5_next_byte_tokenizer(const TempDir& dir) {
    using nlohmann::json;
    json vocab = json::object();
    const auto& table = tokenizer::byte_to_unicode();
    for (int b = 0; b < 256; ++b) {
        vocab[table[static_cast<std::size_t>(b)]] = b;
    }
    json added = json::array();
    for (const auto& [content, id] :
         std::vector<std::pair<std::string, int>>{{"<|endoftext|>", kGlm5NextEndOfTextId},
                                                  {"[gMASK]", kGlm5NextGmaskId},
                                                  {"<sop>", kGlm5NextSopId},
                                                  {"<|system|>", kGlm5NextSystemId},
                                                  {"<|user|>", kGlm5NextUserId},
                                                  {"<|assistant|>", kGlm5NextAssistantId},
                                                  {"<|observation|>", kGlm5NextObservationId},
                                                  {"<think>", kGlm5NextThinkOpenId},
                                                  {"</think>", kGlm5NextThinkCloseId},
                                                  {"<tool_call>", kGlm5NextToolCallOpenId},
                                                  {"</tool_call>", kGlm5NextToolCallCloseId}}) {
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
        throw std::runtime_error(loaded.error().describe());
    }
    return std::move(*loaded);
}

} // namespace macinfer::test
