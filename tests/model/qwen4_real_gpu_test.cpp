// The Qwen 4 GPU runner on the real Qwen4-35B-A3B repack: the next token of three short
// prompts, as Qwen4RealModel checks them on the CPU, then 64 greedy tokens, with the decode
// speed and the expert cache's hit rate in the test output. A prompt pass keeps the top
// token and the greedy tokens after it, and a last test chats two turns through the model
// step and the conversation of `macinfer chat`.
//
// It needs the repack in models/qwen4-35b-a3b-fp8/macinfer, and it runs in the release build
// only. The expert cache is 10 GB, so that the test fits next to other programs on a 24 GB Mac.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

#include "core/safetensors.hpp"
#include "generate/generation_config.hpp"
#include "generate/qwen4_conversation.hpp"
#include "model/qwen4/gpu_runner.hpp"
#include "model/qwen4/runner.hpp"
#include "model/qwen4/weights.hpp"
#include "test_support.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::qwen4 {
namespace {

std::int32_t argmax(std::span<const float> logits) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) -
                                     logits.begin());
}

TEST(Qwen4RealGpu, PredictsTheObviousNextTokenAndDecodes) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build: "
                    "ctest --preset release -R Qwen4RealGpu";
#endif
    const auto dir = test::model_dir("qwen4-35b-a3b-fp8");
    if (!experts::is_repacked(dir / "macinfer") ||
        !std::filesystem::exists(dir / "macinfer" / kNgramFile)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer";
    }
    auto runner = GpuRunner::open(dir, {.cache_bytes = std::uint64_t{10} << 30,
                                        .max_context = 4096,
                                        .metallib = MACINFER_METALLIB_PATH});
    ASSERT_TRUE(runner) << runner.error().describe();
    GpuRunner& r = **runner;
    std::cout << "fixed " << static_cast<double>(r.fixed_bytes()) / 1e9 << " GB, expert cache "
              << static_cast<double>(r.cache_bytes()) / 1e9 << " GB\n";

    // The token ids come from the release's tokenizer-compat/tokenizer.json.
    const struct {
        std::vector<std::int32_t> prompt;
        std::int32_t next;
    } cases[] = {
        {{760, 6511, 314, 9338, 369}, 11751},                                    // France, Paris
        {{760, 6511, 314, 14898, 369}, 21047},                                   // Italy, Rome
        {{16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11, 220}, 21}, // 1, ..., 5, 6
    };
    for (const auto& c : cases) {
        r.reset();
        std::span<const float> logits;
        for (const std::int32_t token : c.prompt) {
            auto step = r.decode(token);
            ASSERT_TRUE(step) << step.error().describe();
            logits = *step;
        }
        EXPECT_EQ(argmax(logits), c.next) << "prompt of " << c.prompt.size() << " tokens";
    }

    // Greedy decode after the first prompt. The first 8 tokens warm the cache up.
    r.reset();
    std::int32_t token = 0;
    for (const std::int32_t t : cases[0].prompt) {
        auto step = r.decode(t);
        ASSERT_TRUE(step) << step.error().describe();
        token = argmax(*step);
    }
    constexpr int kWarm = 8;
    constexpr int kTimed = 56;
    const auto before = r.store_stats();
    std::chrono::steady_clock::time_point start;
    r.reset_profile();
    std::vector<std::int32_t> generated;
    for (int i = 0; i < kWarm + kTimed; ++i) {
        if (i == kWarm) {
            start = std::chrono::steady_clock::now();
            r.reset_profile();
        }
        generated.push_back(token);
        auto step = r.decode(token);
        ASSERT_TRUE(step) << step.error().describe();
        token = argmax(*step);
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    const auto after = r.store_stats();
    const auto hits = after.hits - before.hits;
    const auto misses = after.misses - before.misses;
    std::cout << "decode: " << kTimed / elapsed.count() << " tokens/s over " << kTimed
              << " tokens; expert hit rate "
              << 100.0 * static_cast<double>(hits) / static_cast<double>(hits + misses) << "%\n";
    const DecodeProfile p = r.profile();
    const double ms = 1000.0 / static_cast<double>(p.tokens);
    std::cout << "per token: wall " << p.wall_seconds * ms << " ms, GPU busy "
              << p.gpu_busy_seconds * ms << " ms, GPU idle " << p.gpu_idle_seconds * ms
              << " ms, CPU waits for the GPU " << p.gpu_wait_seconds * ms << " ms, for experts "
              << p.expert_wait_seconds * ms << " ms, encodes " << p.encode_seconds * ms
              << " ms, prefetch calls " << p.prefetch_seconds * ms << " ms; "
              << static_cast<double>(p.submits) / static_cast<double>(p.tokens) << " submits, "
              << static_cast<double>(p.expert_misses) / static_cast<double>(p.tokens)
              << " expert misses\n";
    std::cout << "tokens:";
    for (const std::int32_t t : generated) {
        std::cout << ' ' << t;
    }
    std::cout << "\n";

    // The same decode with GPU timestamps between the parts of each layer. The first runner
    // goes first: two runners would hold two expert caches.
    runner->reset();
    auto profiled = GpuRunner::open(dir, {.cache_bytes = std::uint64_t{10} << 30,
                                          .max_context = 4096,
                                          .metallib = MACINFER_METALLIB_PATH,
                                          .profile_parts = true});
    ASSERT_TRUE(profiled) << profiled.error().describe();
    GpuRunner& q = **profiled;
    for (std::size_t i = 0; i < generated.size(); ++i) {
        if (i == static_cast<std::size_t>(kWarm)) {
            q.reset_profile();
        }
        ASSERT_TRUE(q.decode(generated[i]));
    }
    const DecodeProfile parts = q.profile();
    std::cout << "GPU ms per token by part:";
    for (std::size_t i = 0; i < parts.part_seconds.size(); ++i) {
        std::cout << ' ' << part_name(static_cast<DecodePart>(i)) << ' '
                  << 1000.0 * parts.part_seconds[i] / static_cast<double>(parts.tokens);
    }
    std::cout << "\n";
}

// The first tokens of the real-layer data's prompt, the start of docs/design.md
// (make_qwen4_fixtures.py --real), or nothing when the data is not here.
std::vector<std::int32_t> data_prompt(std::size_t count) {
    const auto path = std::filesystem::path(MACINFER_SOURCE_DIR) / "tests" / "data" /
                      "qwen4-35b-a3b-fp8" / "layers.safetensors";
    auto file = SafetensorsFile::open(path);
    if (!file) {
        return {};
    }
    const TensorInfo* tensor = file->find("tokens");
    if (tensor == nullptr) {
        return {};
    }
    auto bytes = file->read_all(*tensor);
    if (!bytes || bytes->size() < count * 4) {
        return {};
    }
    std::vector<std::int32_t> tokens(count);
    std::memcpy(tokens.data(), bytes->data(), count * 4);
    return tokens;
}

struct Read {
    std::vector<float> logits;          // after the prompt
    std::vector<std::int32_t> greedy{}; // the greedy tokens after it
};

// Reads the prompt token by token or in one pass, then 4 greedy tokens.
Read read_prompt(const std::filesystem::path& dir, std::span<const std::int32_t> prompt, bool pass,
                 bool float_inputs) {
    Read read;
    auto runner = GpuRunner::open(dir, {.cache_bytes = std::uint64_t{5} << 30,
                                        .max_context = 4096,
                                        .metallib = MACINFER_METALLIB_PATH,
                                        .prompt_float_inputs = float_inputs});
    EXPECT_TRUE(runner) << runner.error().describe();
    if (!runner) {
        return read;
    }
    std::span<const float> logits;
    if (pass) {
        auto done = (*runner)->prompt(prompt);
        EXPECT_TRUE(done) << done.error().describe();
        if (!done) {
            return read;
        }
        logits = *done;
        EXPECT_EQ((*runner)->prompt_profile().passes, 1U);
    } else {
        for (const std::int32_t token : prompt) {
            auto done = (*runner)->decode(token);
            EXPECT_TRUE(done) << done.error().describe();
            if (!done) {
                return read;
            }
            logits = *done;
        }
    }
    read.logits.assign(logits.begin(), logits.end());
    std::int32_t token = argmax(logits);
    for (int i = 0; i < 4; ++i) {
        read.greedy.push_back(token);
        auto done = (*runner)->decode(token);
        EXPECT_TRUE(done) << done.error().describe();
        if (!done) {
            return read;
        }
        token = argmax(*done);
    }
    return read;
}

double cosine(std::span<const float> a, std::span<const float> b) {
    double ab = 0;
    double aa = 0;
    double bb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

// A 64-token prompt in one pass against the same tokens one by one. A pass adds in another
// order than decode, and the router's top 8 of 256 experts has near ties: over 64 tokens and
// 40 layers a rounding can switch an expert of a token, which spreads. On the M5 Pro the logits
// on float inputs kept a cosine of 1 - 5e-6 and all 4 greedy tokens (1 - 5e-9 after 8 tokens),
// and on half inputs a cosine of 1 - 1.5e-3, the top token and the next two greedy tokens.
TEST(Qwen4RealGpu, PromptPassKeepsTheTopTokens) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build: "
                    "ctest --preset release -R Qwen4RealGpu";
#endif
    const auto dir = test::model_dir("qwen4-35b-a3b-fp8");
    if (!experts::is_repacked(dir / "macinfer") ||
        !std::filesystem::exists(dir / "macinfer" / kNgramFile)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer";
    }
    const auto prompt = data_prompt(64);
    if (prompt.empty()) {
        GTEST_SKIP() << "needs tests/data/qwen4-35b-a3b-fp8/layers.safetensors";
    }
    const Read decoded = read_prompt(dir, prompt, false, false);
    const Read float_pass = read_prompt(dir, prompt, true, true);
    const Read half_pass = read_prompt(dir, prompt, true, false);
    ASSERT_FALSE(decoded.logits.empty());
    ASSERT_EQ(float_pass.logits.size(), decoded.logits.size());
    ASSERT_EQ(half_pass.logits.size(), decoded.logits.size());
    const double float_cos = cosine(float_pass.logits, decoded.logits);
    const double half_cos = cosine(half_pass.logits, decoded.logits);
    std::cout << "pass against decode: cosine 1 - " << 1.0 - float_cos << " on float inputs, 1 - "
              << 1.0 - half_cos << " on half inputs\n";
    EXPECT_GT(float_cos, 1.0 - 1e-4);
    EXPECT_GT(half_cos, 0.995);
    EXPECT_EQ(float_pass.greedy, decoded.greedy);
    ASSERT_FALSE(half_pass.greedy.empty());
    EXPECT_EQ(half_pass.greedy[0], decoded.greedy[0]) << "the top token after the pass";
}

// A pass whose wait gives up while the GPU still runs its layers, as a GPU that takes too long
// makes it. The runner waits for that work at the next call, gives the pass's slots back, and
// starts again at position 0: the same prompt then gives the same top token and nearly the
// same logits. Two passes can split their experts into other chunks, which adds in another
// order, so the logits need not match bit for bit.
TEST(Qwen4RealGpu, AFailedPassStartsAgainClean) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build: "
                    "ctest --preset release -R Qwen4RealGpu";
#endif
    const auto dir = test::model_dir("qwen4-35b-a3b-fp8");
    if (!experts::is_repacked(dir / "macinfer") ||
        !std::filesystem::exists(dir / "macinfer" / kNgramFile)) {
        GTEST_SKIP() << "needs the repack in " << dir / "macinfer";
    }
    const auto prompt = data_prompt(64);
    if (prompt.empty()) {
        GTEST_SKIP() << "needs tests/data/qwen4-35b-a3b-fp8/layers.safetensors";
    }
    auto runner = GpuRunner::open(dir, {.cache_bytes = std::uint64_t{5} << 30,
                                        .max_context = 4096,
                                        .metallib = MACINFER_METALLIB_PATH});
    ASSERT_TRUE(runner) << runner.error().describe();
    GpuRunner& r = **runner;
    auto first = r.prompt(prompt);
    ASSERT_TRUE(first) << first.error().describe();
    const std::vector<float> expected(first->begin(), first->end());

    r.reset();
    r.fail_a_wait_after(20); // a few layers into the pass
    auto failed = r.prompt(prompt);
    ASSERT_FALSE(failed);
    std::cout << "the failed pass: " << failed.error().describe() << "\n";
    EXPECT_EQ(r.lent_slots(), 0U) << "the failed pass kept its loan";
    r.reset();
    auto again = r.prompt(prompt);
    ASSERT_TRUE(again) << again.error().describe();
    const std::vector<float> actual(again->begin(), again->end());
    const double cos = cosine(actual, expected);
    std::cout << "the pass after the failure against the first: cosine 1 - " << 1.0 - cos << "\n";
    EXPECT_GT(cos, 0.995);
    EXPECT_EQ(argmax(actual), argmax(expected));
    EXPECT_EQ(r.prompt_profile().passes, 2U) << "the pass after the failure found no slots";
}

// Two turns of a greedy chat with the effort off: the second turn reads only its new tokens,
// so its answer shows that the model kept the first turn.
TEST(Qwen4RealGpu, ChatsInTheReleaseFormat) {
#ifndef NDEBUG
    GTEST_SKIP() << "the whole model takes too long in a debug build; run the release build: "
                    "ctest --preset release -R Qwen4RealGpu";
#endif
    const auto dir = test::model_dir("qwen4-35b-a3b-fp8");
    if (!missing_for_run(dir).empty()) {
        GTEST_SKIP() << "needs the model's small files and the repack in " << dir;
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(tokenizer_path(dir));
    ASSERT_TRUE(tokenizer) << tokenizer.error().describe();
    auto generation = generate::load_generation_config(dir / "generation_config.json");
    ASSERT_TRUE(generation) << generation.error().describe();
    auto model = open_runner(dir, {.max_context = 4096, .cache_bytes = std::uint64_t{10} << 30});
    ASSERT_TRUE(model) << model.error().describe();
    generate::Qwen4ConversationOptions options;
    options.reasoning_effort = "off";
    options.generate.max_new_tokens = 24;
    options.generate.stop_tokens = generation->stop_tokens;
    auto chat = generate::Qwen4Conversation::create(*tokenizer, model->step, model->reset, options);
    ASSERT_TRUE(chat) << chat.error().describe();

    auto first = chat->say("What is the capital of France? Answer with one word.", {});
    ASSERT_TRUE(first) << first.error().describe();
    std::cout << "first answer: " << first->answer << "\n";
    EXPECT_EQ(first->generation.stop, generate::StopReason::StopToken);
    EXPECT_NE(first->answer.find("Paris"), std::string::npos);
    EXPECT_TRUE(first->reasoning.empty());

    auto second = chat->say("And of Italy? One word again.", {});
    ASSERT_TRUE(second) << second.error().describe();
    std::cout << "second answer: " << second->answer << "\n";
    EXPECT_NE(second->answer.find("Rome"), std::string::npos);
    EXPECT_LT(second->fed.size(), first->fed.size()) << "the second turn reads only its tokens";
}

} // namespace
} // namespace macinfer::qwen4
