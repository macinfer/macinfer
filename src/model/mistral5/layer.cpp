// One Mistral 5 decoder block on the CPU (model/mistral5/layer.hpp; design doc: Models and
// weight formats).
#include "model/mistral5/layer.hpp"

#include <cassert>

namespace macinfer::mistral5 {

BlockState::BlockState(const Mistral5Config& config, int block_index) {
    if (config.blocks[static_cast<std::size_t>(block_index)].mixer == MixerKind::Gdp) {
        gdp.emplace(config);
    } else {
        attn.emplace();
    }
}

void run_block(const BlockWeights& w, const Mistral5Config& config, int block_index,
               BlockState& state, std::vector<float>& streams, BlockTrace* trace) {
    const BlockSpec& spec = config.blocks[static_cast<std::size_t>(block_index)];
    const auto num_streams = static_cast<std::size_t>(config.num_residual_streams);
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    assert(streams.size() % (num_streams * hidden) == 0);

    // Pre-mixer reads from the same residual streams.
    std::vector<float> mixer_in =
        wide_residual_read(streams, w.attn_conn.read_logit, num_streams, hidden);
    rms_norm(mixer_in, w.attention_norm, config.rms_norm_eps);

    std::vector<float> shortcut_in;
    if (spec.ffn == FfnKind::Moe) {
        shortcut_in = wide_residual_read(streams, w.moe.shortcut_read_logit, num_streams, hidden);
        rms_norm(shortcut_in, w.moe.shortcut_pre_norm, config.rms_norm_eps);
    }

    // Mixer (GDP or Sparse MQA).
    std::vector<float> mixer_out;
    if (spec.mixer == MixerKind::Gdp) {
        assert(state.gdp.has_value());
        mixer_out = gdp(w.gdp, config, *state.gdp, mixer_in);
    } else {
        assert(state.attn.has_value());
        mixer_out = sparse_mqa(w.attn, config, spec.has_indexer, *state.attn, mixer_in,
                               trace != nullptr ? &trace->picks : nullptr);
    }
    wide_residual_write(streams, mixer_out, w.attn_conn.write_logit, w.attn_conn.retention_logit,
                        config.wide_residual_max_forget, num_streams, hidden);

    // Optional FFN sublayer (dense or latent shortcut MoE).
    std::vector<float> ffn_in;
    std::vector<float> ffn_out;
    if (spec.ffn != FfnKind::None) {
        ffn_in = wide_residual_read(streams, w.ffn_conn.read_logit, num_streams, hidden);
        rms_norm(ffn_in, w.ffn_norm, config.rms_norm_eps);

        if (spec.ffn == FfnKind::Dense) {
            ffn_out = dense_ffn(w.dense_ffn, config.clamp_scale, ffn_in);
        } else {
            ffn_out = latent_moe(w.moe, config, ffn_in, shortcut_in,
                                 trace != nullptr ? &trace->router_logits : nullptr,
                                 trace != nullptr ? &trace->experts : nullptr);
        }
        wide_residual_write(streams, ffn_out, w.ffn_conn.write_logit, w.ffn_conn.retention_logit,
                            config.wide_residual_max_forget, num_streams, hidden);
    }

    if (trace != nullptr) {
        trace->mixer_in = std::move(mixer_in);
        trace->mixer_out = std::move(mixer_out);
        trace->ffn_in = std::move(ffn_in);
        trace->shortcut_in = std::move(shortcut_in);
        trace->ffn_out = std::move(ffn_out);
        trace->out = streams;
    }
}

} // namespace macinfer::mistral5
