#include "model/inkling2/layer.hpp"

#include <algorithm>
#include <cassert>

namespace macinfer::inkling2 {
namespace {

// The message order of the reference: query, key, value, experts.
enum Message { kQuery = 0, kKey = 1, kValue = 2, kMlp = 3 };

// [blocks..., extra]: the sources of a block mix.
std::vector<float> with_source(std::span<const float> blocks, std::span<const float> extra) {
    std::vector<float> sources(blocks.begin(), blocks.end());
    sources.insert(sources.end(), extra.begin(), extra.end());
    return sources;
}

} // namespace

LayerState::LayerState(const Inkling2Config& config)
    : attn(config), attn_conv(static_cast<std::size_t>(config.hidden_size),
                              static_cast<std::size_t>(config.conv_kernel_size)),
      mlp_conv(static_cast<std::size_t>(config.hidden_size),
               static_cast<std::size_t>(config.conv_kernel_size)) {}

void run_layer(const Inkling2Config& config, const LayerWeights& w, LayerState& state,
               const LayerInput& in, std::span<float> out, const LayerTrace& trace) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const std::size_t tokens = in.hidden.size() / hidden;
    const std::size_t size = tokens * hidden;
    const std::size_t block_count = in.blocks.size() / std::max<std::size_t>(size, 1);
    const bool global = config.attention(w.layer) == AttentionKind::Global;
    const bool boundary = config.block_boundary(w.layer);
    const bool messages = !in.messages.empty();
    assert(out.size() == size && (!messages || in.messages.size() == 4 * size));
    auto message = [&](Message m) { return in.messages.subspan(m * size, size); };

    // The attention inputs: one mix for a window layer, three for a global layer.
    const std::size_t inputs = global ? 3 : 1;
    std::vector<float> mixed(inputs * size);
    if (w.attn_query.empty()) {
        for (std::size_t i = 0; i < inputs; ++i) {
            std::ranges::copy(in.hidden, mixed.begin() + static_cast<std::ptrdiff_t>(i * size));
        }
    } else {
        block_mix(with_source(in.blocks, in.hidden), block_count + 1, hidden, w.attn_query, mixed);
    }
    std::span<float> q_in(mixed.data(), size);
    std::vector<float> kv_copy;
    std::span<float> k_in;
    std::span<float> v_in;
    if (global) {
        k_in = std::span(mixed).subspan(size, size);
        v_in = std::span(mixed).subspan(2 * size, size);
        if (messages) {
            message_gate(w.gates[kQuery], q_in, message(kQuery), hidden);
            message_gate(w.gates[kKey], k_in, message(kKey), hidden);
            message_gate(w.gates[kValue], v_in, message(kValue), hidden);
        }
        rms_norm(q_in, w.q_norm, config.rms_norm_eps);
        rms_norm(k_in, w.k_norm, config.rms_norm_eps);
        rms_norm(v_in, w.v_norm, config.rms_norm_eps);
    } else {
        // A window layer gates the one mix three times, then norms each result with the same
        // weights.
        kv_copy.resize(2 * size);
        std::copy_n(q_in.begin(), size, kv_copy.begin());
        std::copy_n(q_in.begin(), size, kv_copy.begin() + static_cast<std::ptrdiff_t>(size));
        k_in = std::span(kv_copy).first(size);
        v_in = std::span(kv_copy).subspan(size, size);
        if (messages) {
            message_gate(w.gates[kQuery], q_in, message(kQuery), hidden);
            message_gate(w.gates[kKey], k_in, message(kKey), hidden);
            message_gate(w.gates[kValue], v_in, message(kValue), hidden);
        }
        rms_norm(q_in, w.attn_norm, config.rms_norm_eps);
        rms_norm(k_in, w.attn_norm, config.rms_norm_eps);
        rms_norm(v_in, w.attn_norm, config.rms_norm_eps);
    }

    std::vector<float> attn_out(size);
    attention(config, w.layer, w.attn, state.attn, q_in, k_in, v_in, attn_out, trace.attn);
    if (trace.attn_out != nullptr) {
        *trace.attn_out = attn_out;
    }
    short_conv(state.attn_conv, w.attn_conv, attn_out);

    // At a block boundary, the layer input becomes a block, and the running sum starts again.
    std::vector<float> residual = std::move(attn_out);
    std::vector<float> blocks(in.blocks.begin(), in.blocks.end());
    if (boundary) {
        blocks.insert(blocks.end(), in.hidden.begin(), in.hidden.end());
    } else {
        for (std::size_t i = 0; i < size; ++i) {
            residual[i] += in.hidden[i];
        }
    }

    std::vector<float> moe_in(size);
    block_mix(with_source(blocks, residual), blocks.size() / std::max<std::size_t>(size, 1) + 1,
              hidden, w.mlp_query, moe_in);
    if (messages) {
        message_gate(w.gates[kMlp], moe_in, message(kMlp), hidden);
    }
    rms_norm(moe_in, w.mlp_norm, config.rms_norm_eps);
    if (trace.moe_in != nullptr) {
        *trace.moe_in = moe_in;
    }
    std::vector<float> moe_out(size);
    moe(config, w.moe, moe_in, moe_out, trace.routing);
    if (trace.moe_out != nullptr) {
        *trace.moe_out = moe_out;
    }
    short_conv(state.mlp_conv, w.mlp_conv, moe_out);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = residual[i] + moe_out[i];
    }
}

} // namespace macinfer::inkling2
