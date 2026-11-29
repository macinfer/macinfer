#include "model/deepseek_v4/norm.hpp"

#include <cassert>
#include <cmath>

namespace macinfer::deepseek_v4 {

float inverse_rms(std::span<const float> x, float eps) {
    double sum = 0.0;
    for (const float value : x) {
        sum += static_cast<double>(value) * value;
    }
    const auto mean = static_cast<float>(sum / static_cast<double>(x.size()));
    return 1.0f / std::sqrt(mean + eps);
}

void rms_norm(std::span<float> x, std::span<const float> weight, float eps) {
    const std::size_t dim = weight.size();
    assert(dim > 0 && x.size() % dim == 0);
    for (std::size_t begin = 0; begin < x.size(); begin += dim) {
        auto row = x.subspan(begin, dim);
        const float scale = inverse_rms(row, eps);
        for (std::size_t i = 0; i < dim; ++i) {
            row[i] = weight[i] * (row[i] * scale);
        }
    }
}

} // namespace macinfer::deepseek_v4
