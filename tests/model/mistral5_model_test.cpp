// Full-model and per-block parity tests for Mistral 5 CPU reference against Python fixtures.
#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <vector>

#include "model/mistral5/model.hpp"
#include "model/mistral5_fixture.hpp"

namespace macinfer::mistral5 {
namespace {

TEST(Mistral5ModelTest, PromptAndDecodeMatchReference) {
    const auto f = test::load_fixture();
    const auto prompt_ids = f.run_i32("prompt_ids");
    const auto decode_ids = f.run_i32("decode_ids");
    const auto ref_prompt_logits = f.run_f32("prompt_logits");
    const auto ref_decode_logits = f.run_f32("decode_logits");

    Model model(f.config, f.model_weights->weights(), f.block_ptrs());

    std::vector<BlockTrace> traces;
    auto prompt_logits = model.forward(prompt_ids, &traces);
    ASSERT_TRUE(prompt_logits.has_value()) << prompt_logits.error().describe();
    ASSERT_EQ(static_cast<int>(traces.size()), f.config.num_blocks);

    for (int b = 0; b < f.config.num_blocks; ++b) {
        const auto ref_out = f.run_f32(std::format("prompt_block_{}_out", b));
        EXPECT_LT(test::max_abs_diff(traces[static_cast<std::size_t>(b)].out, ref_out), 2e-5f)
            << "prompt block " << b;

        const auto& spec = f.config.blocks[static_cast<std::size_t>(b)];
        if (spec.mixer == MixerKind::SparseMqa) {
            const auto ref_picks = f.run_i32(std::format("prompt_block_{}_picks", b));
            EXPECT_EQ(traces[static_cast<std::size_t>(b)].picks, ref_picks);
        }
        if (spec.ffn == FfnKind::Moe) {
            const auto ref_exp = f.run_i32(std::format("prompt_block_{}_experts", b));
            EXPECT_EQ(traces[static_cast<std::size_t>(b)].experts, ref_exp);
        }
    }
    EXPECT_LT(test::max_abs_diff(*prompt_logits, ref_prompt_logits), 5e-5f);

    const auto vocab = static_cast<std::size_t>(f.config.vocab_size);
    for (std::size_t s = 0; s < decode_ids.size(); ++s) {
        const std::int32_t tok = decode_ids[s];
        auto step_logits = model.forward(std::span<const std::int32_t>(&tok, 1), &traces);
        ASSERT_TRUE(step_logits.has_value()) << step_logits.error().describe();

        for (int b = 0; b < f.config.num_blocks; ++b) {
            const auto ref_out = f.run_f32(std::format("decode_{}_block_{}_out", s, b));
            EXPECT_LT(test::max_abs_diff(traces[static_cast<std::size_t>(b)].out, ref_out), 2e-5f)
                << "decode step " << s << " block " << b;
        }
        const auto ref_step = std::span<const float>(ref_decode_logits).subspan(s * vocab, vocab);
        EXPECT_LT(test::max_abs_diff(*step_logits, ref_step), 5e-5f) << "decode step " << s;
    }
}

TEST(Mistral5ModelTest, TokenByTokenMatchesBatchedPrompt) {
    const auto f = test::load_fixture();
    const auto prompt_ids = f.run_i32("prompt_ids");

    Model batched(f.config, f.model_weights->weights(), f.block_ptrs());
    auto batched_logits = batched.forward(prompt_ids);
    ASSERT_TRUE(batched_logits.has_value());

    Model single(f.config, f.model_weights->weights(), f.block_ptrs());
    std::vector<float> last_logits;
    for (std::int32_t tok : prompt_ids) {
        auto out = single.forward(std::span<const std::int32_t>(&tok, 1));
        ASSERT_TRUE(out.has_value());
        last_logits = std::move(*out);
    }

    const auto vocab = static_cast<std::size_t>(f.config.vocab_size);
    const auto batched_last =
        std::span<const float>(*batched_logits).subspan((prompt_ids.size() - 1) * vocab, vocab);
    EXPECT_LT(test::max_abs_diff(last_logits, batched_last), 5e-5f);
}

TEST(Mistral5ModelTest, FlashLogitBiasAndDecayLowerBoundMode) {
    // Exercise Flash-specific config options: router_bias_space = Logit and decay lower bound.
    auto f = test::load_fixture();
    f.config.router_bias_space = RouterBiasSpace::Logit;
    f.config.gdp_decay_lower_bound = -20.0f;

    const auto prompt_ids = f.run_i32("prompt_ids");
    Model batched(f.config, f.model_weights->weights(), f.block_ptrs());
    auto batched_logits = batched.forward(prompt_ids);
    ASSERT_TRUE(batched_logits.has_value());

    Model single(f.config, f.model_weights->weights(), f.block_ptrs());
    std::vector<float> last_logits;
    for (std::int32_t tok : prompt_ids) {
        auto out = single.forward(std::span<const std::int32_t>(&tok, 1));
        ASSERT_TRUE(out.has_value());
        last_logits = std::move(*out);
    }
    const auto vocab = static_cast<std::size_t>(f.config.vocab_size);
    const auto batched_last =
        std::span<const float>(*batched_logits).subspan((prompt_ids.size() - 1) * vocab, vocab);
    EXPECT_LT(test::max_abs_diff(last_logits, batched_last), 5e-5f);
}

} // namespace
} // namespace macinfer::mistral5
