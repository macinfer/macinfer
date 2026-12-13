#include "model/deepseek_v4/dspark.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <optional>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "model/deepseek_v4/hyper_connections.hpp"
#include "model/deepseek_v4/linear.hpp"
#include "model/deepseek_v4/moe.hpp"
#include "model/deepseek_v4/norm.hpp"
#include "model/deepseek_v4/quant.hpp"
#include "model/deepseek_v4/rope.hpp"

namespace macinfer::deepseek_v4 {
namespace {

// The reference's KV round trip works on blocks of 64 values, as in attention.cpp.
constexpr std::size_t kKvBlock = 64;

// A matrix decoded to float32 once. An FP8 product of the reference first rounds its input to
// FP8, so apply() does that too. wo_a is the exception (InputRounding::None, linear.hpp).
struct Dense {
    std::vector<float> w; // [rows][cols]
    std::size_t rows = 0;
    std::size_t cols = 0;
    InputRounding rounding = InputRounding::Fp8;

    static Dense from(const Fp8Matrix& m, InputRounding rounding = InputRounding::Fp8) {
        return {.w = decode(m), .rows = m.rows, .cols = m.cols, .rounding = rounding};
    }
    static Dense from(const Bf16Matrix& m) {
        return {.w = decode(m), .rows = m.rows, .cols = m.cols, .rounding = InputRounding::None};
    }

    // y [tokens][rows] = x [tokens][cols] times the matrix transposed.
    void apply(std::span<const float> x, std::span<float> y) const {
        std::vector<float> in(x.begin(), x.end());
        round_input(in, rounding);
        linear(w, rows, in, y);
    }
    // The same with rows [first, first + count) only.
    void apply_rows(std::size_t first, std::size_t count, std::span<const float> x,
                    std::span<float> y) const {
        std::vector<float> in(x.begin(), x.end());
        round_input(in, rounding);
        linear(std::span(w).subspan(first * cols, count * cols), count, in, y);
    }
};

// C [m][n] = A [m][k] times B [n][k] transposed (b_transposed) or B [k][n].
void sgemm(std::span<const float> a, std::span<const float> b, std::span<float> c, std::size_t m,
           std::size_t n, std::size_t k, bool b_transposed) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, b_transposed ? CblasTrans : CblasNoTrans,
                static_cast<__LAPACK_int>(m), static_cast<__LAPACK_int>(n),
                static_cast<__LAPACK_int>(k), 1.0f, a.data(), static_cast<__LAPACK_int>(k),
                b.data(), static_cast<__LAPACK_int>(b_transposed ? k : n), 0.0f, c.data(),
                static_cast<__LAPACK_int>(n));
}

// One stage: a decoder layer whose attention reads the window ring and the block.
struct Stage {
    const LayerWeights* weights = nullptr;
    Dense wq_a;
    Dense wq_b;
    Dense wkv;
    Dense wo_a; // no input rounding
    Dense wo_b;
    std::optional<MoeLayer> moe;
    // The kv row of main_x at position p is in row p % sliding_window.
    std::vector<float> ring;
};

} // namespace

struct DsparkDrafter::State {
    const DeepseekV4Config* config = nullptr;
    const DsparkWeights* weights = nullptr;
    TensorLookup lookup;
    HcParams hc;
    RopeTable rope;
    Dense main_proj;
    Dense head;
    Dense markov_embed;
    Dense markov_head;
    std::vector<Stage> stages;
    std::int64_t observed = 0;
    std::vector<float> logits; // [block_size][vocab] of the last draft

    // The kv row of x (one token) at a position: kv_norm(wkv(x)), RoPE on the last
    // rope_head_dim values and an FP8 round trip of the others, as in attention.cpp.
    void kv_rows(const Stage& stage, std::span<const float> x, std::int64_t first,
                 std::span<float> kv) const;
    // DSparkAttention.forward for the block at positions first, first + 1, ...: x
    // [block][hidden] after attn_norm, out [block][hidden].
    void attention(const Stage& stage, std::span<const float> x, std::int64_t first,
                   std::span<float> out) const;
};

void dspark_main_hidden(const DeepseekV4Config& config, std::span<const float> layer_streams,
                        std::span<float> out) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto hc = static_cast<std::size_t>(config.hc_mult);
    const std::vector<int>& targets = config.dspark.target_layers;
    assert(layer_streams.size() == static_cast<std::size_t>(config.num_layers) * hc * hidden);
    assert(out.size() == targets.size() * hidden);
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const auto streams =
            layer_streams.subspan(static_cast<std::size_t>(targets[i]) * hc * hidden, hc * hidden);
        for (std::size_t j = 0; j < hidden; ++j) {
            float sum = 0.0f;
            for (std::size_t h = 0; h < hc; ++h) {
                sum += streams[h * hidden + j];
            }
            out[i * hidden + j] = sum / static_cast<float>(hc);
        }
    }
}

Result<DsparkDrafter> DsparkDrafter::create(const DeepseekV4Config& config,
                                            const DsparkWeights& weights,
                                            const TensorLookup& lookup) {
    const DsparkConfig& d = config.dspark;
    if (d.stages <= 0 || weights.stages.size() != static_cast<std::size_t>(d.stages)) {
        return fail(ErrorCode::InvalidArgument, "the weights have {} DSpark stages, the config {}",
                    weights.stages.size(), d.stages);
    }
    auto state = std::make_unique<State>(State{.config = &config,
                                               .weights = &weights,
                                               .lookup = lookup,
                                               .hc = HcParams::from(config),
                                               .rope = RopeTable::window(config)});
    state->main_proj = Dense::from(weights.main_proj);
    state->head = Dense::from(weights.head);
    state->markov_embed = Dense::from(weights.markov_embed);
    state->markov_head = Dense::from(weights.markov_head);
    const auto ring = static_cast<std::size_t>(config.sliding_window * config.head_dim);
    for (int s = 0; s < d.stages; ++s) {
        const LayerWeights& w = weights.stages[static_cast<std::size_t>(s)];
        auto moe = MoeLayer::create(config, config.num_layers + s, w.moe);
        if (!moe) {
            return forward_error(moe);
        }
        const AttentionWeights& a = w.attention;
        Stage& stage = state->stages.emplace_back();
        stage.weights = &w;
        stage.wq_a = Dense::from(a.wq_a);
        stage.wq_b = Dense::from(a.wq_b);
        stage.wkv = Dense::from(a.wkv);
        stage.wo_a = Dense::from(a.wo_a, InputRounding::None);
        stage.wo_b = Dense::from(a.wo_b);
        stage.moe.emplace(std::move(*moe));
        stage.ring.assign(ring, 0.0f);
    }
    return DsparkDrafter(std::move(state));
}

DsparkDrafter::DsparkDrafter(std::unique_ptr<State> state) : state_(std::move(state)) {}
DsparkDrafter::~DsparkDrafter() = default;
DsparkDrafter::DsparkDrafter(DsparkDrafter&&) noexcept = default;
DsparkDrafter& DsparkDrafter::operator=(DsparkDrafter&&) noexcept = default;

std::int64_t DsparkDrafter::observed() const {
    return state_->observed;
}

std::span<const float> DsparkDrafter::last_logits() const {
    return state_->logits;
}

void DsparkDrafter::reset() {
    state_->observed = 0;
    for (Stage& stage : state_->stages) {
        std::ranges::fill(stage.ring, 0.0f);
    }
}

void DsparkDrafter::State::kv_rows(const Stage& stage, std::span<const float> x, std::int64_t first,
                                   std::span<float> kv) const {
    const DeepseekV4Config& c = *config;
    const auto dim = static_cast<std::size_t>(c.head_dim);
    const std::size_t nope_dim = dim - static_cast<std::size_t>(c.rope_head_dim);
    stage.wkv.apply(x, kv);
    rms_norm(kv, stage.weights->attention.kv_norm, c.rms_norm_eps);
    for (std::size_t t = 0; t < kv.size() / dim; ++t) {
        auto row = kv.subspan(t * dim, dim);
        rope.rotate(row.subspan(nope_dim), first + static_cast<std::int64_t>(t));
        fp8_round_trip(row.first(nope_dim), kKvBlock);
    }
}

Status DsparkDrafter::observe(std::span<const float> main_hidden, std::int64_t position) {
    State& s = *state_;
    const DeepseekV4Config& c = *s.config;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    if (position != s.observed || main_hidden.size() != s.main_proj.cols) {
        return fail(ErrorCode::InvalidArgument,
                    "observe needs position {} and {} values, got position {} and {} values",
                    s.observed, s.main_proj.cols, position, main_hidden.size());
    }
    // main_x = main_norm(main_proj(main_hidden)), from stage 0. Every stage reads it.
    std::vector<float> main_x(hidden);
    s.main_proj.apply(main_hidden, main_x);
    rms_norm(main_x, s.weights->main_norm, c.rms_norm_eps);
    const auto dim = static_cast<std::size_t>(c.head_dim);
    const auto row = static_cast<std::size_t>(position % c.sliding_window);
    for (Stage& stage : s.stages) {
        s.kv_rows(stage, main_x, position, std::span(stage.ring).subspan(row * dim, dim));
    }
    s.observed += 1;
    return {};
}

void DsparkDrafter::State::attention(const Stage& stage, std::span<const float> x,
                                     std::int64_t first, std::span<float> out) const {
    const DeepseekV4Config& c = *config;
    const AttentionWeights& a = stage.weights->attention;
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto heads = static_cast<std::size_t>(c.num_heads);
    const auto dim = static_cast<std::size_t>(c.head_dim);
    const auto rope_dim = static_cast<std::size_t>(c.rope_head_dim);
    const std::size_t nope_dim = dim - rope_dim;
    const std::size_t tokens = x.size() / hidden;

    // q: [tokens][heads][dim], each head divided by its RMS, then RoPE.
    std::vector<float> qr(tokens * static_cast<std::size_t>(c.q_lora_rank));
    stage.wq_a.apply(x, qr);
    rms_norm(qr, a.q_norm, c.rms_norm_eps);
    std::vector<float> q(tokens * heads * dim);
    stage.wq_b.apply(qr, q);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t h = 0; h < heads; ++h) {
            auto q_head = std::span(q).subspan((t * heads + h) * dim, dim);
            const float scale = inverse_rms(q_head, c.rms_norm_eps);
            for (float& value : q_head) {
                value *= scale;
            }
            rope.rotate(q_head.subspan(nope_dim), first + static_cast<std::int64_t>(t));
        }
    }

    // The keys: the window rows that hold a position, then the block's own rows. Every block
    // token reads all of them (get_dspark_topk_idxs of the reference).
    const auto window = static_cast<std::size_t>(c.sliding_window);
    const std::size_t held = std::min(window, static_cast<std::size_t>(observed));
    std::vector<float> keys((held + tokens) * dim);
    std::copy_n(stage.ring.begin(), held * dim, keys.begin());
    kv_rows(stage, x, first, std::span(keys).subspan(held * dim));

    // scores = q keys^T / sqrt(dim), a softmax with the sink, o = weights keys, then the
    // inverse RoPE on each head.
    const std::size_t count = held + tokens;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(dim));
    std::vector<float> o(tokens * heads * dim);
    std::vector<float> scores(heads * count);
    for (std::size_t t = 0; t < tokens; ++t) {
        const auto q_t = std::span<const float>(q).subspan(t * heads * dim, heads * dim);
        sgemm(q_t, keys, scores, heads, count, dim, true);
        for (std::size_t h = 0; h < heads; ++h) {
            auto row = std::span(scores).subspan(h * count, count);
            const float sink = a.attn_sink[h];
            float best = sink;
            for (float& value : row) {
                value *= softmax_scale;
                best = std::max(best, value);
            }
            float sum = std::exp(sink - best);
            for (float& value : row) {
                value = std::exp(value - best);
                sum += value;
            }
            for (float& value : row) {
                value /= sum;
            }
        }
        auto o_t = std::span(o).subspan(t * heads * dim, heads * dim);
        sgemm(scores, keys, o_t, heads, dim, count, false);
        for (std::size_t h = 0; h < heads; ++h) {
            rope.rotate(o_t.subspan(h * dim + nope_dim, rope_dim),
                        first + static_cast<std::int64_t>(t), true);
        }
    }

    // The grouped output, as in attention.cpp: each group of heads through its own rows of
    // wo_a, then wo_b.
    const auto groups = static_cast<std::size_t>(c.o_groups);
    const auto rank = static_cast<std::size_t>(c.o_lora_rank);
    const std::size_t group_width = heads * dim / groups;
    std::vector<float> group_in(tokens * group_width);
    std::vector<float> group_out(tokens * rank);
    std::vector<float> low_rank(tokens * groups * rank);
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::size_t t = 0; t < tokens; ++t) {
            std::copy_n(o.begin() + static_cast<std::ptrdiff_t>(t * heads * dim + g * group_width),
                        group_width,
                        group_in.begin() + static_cast<std::ptrdiff_t>(t * group_width));
        }
        stage.wo_a.apply_rows(g * rank, rank, group_in, group_out);
        for (std::size_t t = 0; t < tokens; ++t) {
            std::copy_n(group_out.begin() + static_cast<std::ptrdiff_t>(t * rank), rank,
                        low_rank.begin() + static_cast<std::ptrdiff_t>((t * groups + g) * rank));
        }
    }
    stage.wo_b.apply(low_rank, out);
}

Result<DsparkDraft> DsparkDrafter::draft(std::int32_t next_token) {
    State& s = *state_;
    const DeepseekV4Config& c = *s.config;
    const DsparkConfig& d = c.dspark;
    if (s.observed == 0) {
        return fail(ErrorCode::InvalidArgument, "draft needs an observed position");
    }
    const auto hidden = static_cast<std::size_t>(c.hidden_size);
    const auto hc = static_cast<std::size_t>(c.hc_mult);
    const auto block = static_cast<std::size_t>(d.block_size);
    const auto vocab = static_cast<std::size_t>(c.vocab_size);
    const auto rank = static_cast<std::size_t>(d.markov_rank);
    // Only the assert on the expert choices reads k, and a release build (NDEBUG) drops it.
    [[maybe_unused]] const auto k = static_cast<std::size_t>(c.experts_per_token);
    const std::int64_t first = s.observed; // the position of the next token

    // Each block token's streams start as hc copies of its embedding row.
    std::vector<std::int32_t> ids(block, d.noise_token);
    ids[0] = next_token;
    auto embedded = embed_tokens(s.lookup, c, ids);
    if (!embedded) {
        return forward_error(embedded);
    }
    std::vector<float> streams(block * hc * hidden);
    for (std::size_t t = 0; t < block; ++t) {
        for (std::size_t j = 0; j < hc; ++j) {
            std::copy_n(embedded->begin() + static_cast<std::ptrdiff_t>(t * hidden), hidden,
                        streams.begin() + static_cast<std::ptrdiff_t>((t * hc + j) * hidden));
        }
    }

    // The stages, each as Block.forward: attention, then the experts, each between hc_pre and
    // hc_post.
    DsparkDraft result;
    std::vector<float> y(block * hidden);
    std::vector<float> post(block * hc);
    std::vector<float> comb(block * hc * hc);
    std::vector<float> mid(streams.size());
    std::vector<float> layer_out(block * hidden);
    for (Stage& stage : s.stages) {
        const LayerWeights& w = *stage.weights;
        hc_pre(s.hc, w.hc_attn, streams, y, post, comb);
        rms_norm(y, w.attn_norm, c.rms_norm_eps);
        s.attention(stage, y, first, layer_out);
        hc_post(s.hc, layer_out, streams, post, comb, mid);

        hc_pre(s.hc, w.hc_ffn, mid, y, post, comb);
        rms_norm(y, w.ffn_norm, c.rms_norm_eps);
        stage.moe->forward(y, ids, layer_out);
        hc_post(s.hc, layer_out, mid, post, comb, streams);
        const std::vector<std::int32_t>& experts = stage.moe->last_routing().experts;
        result.experts.insert(result.experts.end(), experts.begin(), experts.end());
        assert(experts.size() == block * k);
    }

    // The head of the last stage: hc_head, its norm, then the main model's output head.
    std::vector<float> x(block * hidden);
    hc_head(s.hc, s.weights->hc_head, streams, x);
    std::vector<float> normed = x;
    rms_norm(normed, s.weights->norm, c.rms_norm_eps);
    s.logits.resize(block * vocab);
    s.head.apply(normed, s.logits);

    // The Markov head, one position after the other: the bias of position i comes from the
    // token before it, which is the draft of position i - 1.
    result.tokens.resize(block);
    result.confidence.resize(block);
    std::vector<float> bias(vocab);
    std::int32_t previous = next_token;
    const std::span<const float> confidence = s.weights->confidence;
    for (std::size_t i = 0; i < block; ++i) {
        const auto embed = std::span<const float>(s.markov_embed.w)
                               .subspan(static_cast<std::size_t>(previous) * rank, rank);
        s.markov_head.apply(embed, bias);
        auto row = std::span(s.logits).subspan(i * vocab, vocab);
        for (std::size_t v = 0; v < vocab; ++v) {
            row[v] += bias[v];
        }
        // torch.argmax: the first of equal largest values.
        previous = static_cast<std::int32_t>(std::ranges::max_element(row) - row.begin());
        result.tokens[i] = previous;
        // proj of [hidden state; Markov embedding] in float32.
        float value = 0.0f;
        for (std::size_t j = 0; j < hidden; ++j) {
            value += confidence[j] * x[i * hidden + j];
        }
        for (std::size_t j = 0; j < rank; ++j) {
            value += confidence[hidden + j] * embed[j];
        }
        result.confidence[i] = value;
    }
    return result;
}

} // namespace macinfer::deepseek_v4
