// The gated residual of Qwen 4 on the CPU (model/qwen4/layer.hpp; design doc: Models and weight
// formats). Milestone 11 ports Qwen4MoeTextGatedResidual of transformers 5.26.0.
#include <cassert>
#include <cstddef>

#include "model/qwen4/layer.hpp"

namespace macinfer::qwen4 {

std::vector<float> gated_mix(const GatedResidualWeights& w, const Qwen4Config& config,
                             std::span<const float> streams, std::vector<float>* inject) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto hc = static_cast<std::size_t>(config.hc_count);
    const std::size_t tokens = streams.size() / (hc * hidden);
    std::vector<float> normed(streams.begin(), streams.end());
    rms_norm(normed, w.norm, config.rms_norm_eps, hidden);

    auto low = linear(w.down, normed);
    for (float& v : low) {
        v = silu(v / static_cast<float>(hc));
    }
    auto gate = linear(w.up, low);
    std::vector<float> mixed(tokens * hidden, 0.0f);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t j = 0; j < hidden; ++j) {
            float sum = 0.0f;
            for (std::size_t s = 0; s < hc; ++s) {
                const std::size_t i = t * hc * hidden + s * hidden + j;
                sum += sigmoid(gate[i]) * normed[i];
            }
            mixed[t * hidden + j] = sum / static_cast<float>(hc);
        }
    }
    if (inject != nullptr) {
        assert(w.inject.rows == hc);
        *inject = linear(w.inject, normed);
        for (float& v : *inject) {
            v = 2.0f * sigmoid(v / static_cast<float>(hc));
        }
    }
    return mixed;
}

void add_injection(std::span<float> streams, std::span<const float> out,
                   std::span<const float> inject, const Qwen4Config& config) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    const auto hc = static_cast<std::size_t>(config.hc_count);
    const std::size_t tokens = out.size() / hidden;
    assert(streams.size() == tokens * hc * hidden && inject.size() == tokens * hc);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t s = 0; s < hc; ++s) {
            const float weight = inject[t * hc + s];
            float* stream = streams.data() + t * hc * hidden + s * hidden;
            for (std::size_t j = 0; j < hidden; ++j) {
                stream[j] += weight * out[t * hidden + j];
            }
        }
    }
}

} // namespace macinfer::qwen4
