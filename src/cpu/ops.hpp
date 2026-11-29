// The math of the gpt-oss forward pass on the CPU (design doc: Correctness and testing;
// ADR-005). These functions are the CPU reference: the CPU runner uses them to generate
// text before the Metal kernels exist, and the kernel tests will compare against them.
//
// Activations are float32. Weights stay in their checkpoint formats and are decoded while
// they are read, so no converted copy of a weight is ever stored:
//   BF16   the upper 16 bits of a float32, so a shift by 16 decodes it exactly.
//   MXFP4  4-bit E2M1 values in blocks of 32, with one E8M0 scale (a power of two) per
//          block. The block's dot product uses the raw values, then the scale multiplies
//          the block sum once. Both steps are exact up to float32 rounding. ADR-007
//          describes the NEON decoding.
//
// The matrix-vector products use NEON on Apple silicon and split their rows over all CPU
// cores with Grand Central Dispatch.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace macinfer::cpu {

// Runs body(begin, end) on consecutive ranges of [0, count), each at most `grain` long,
// on all CPU cores. Returns when every range is done.
void parallel_for(std::size_t count, std::size_t grain,
                  const std::function<void(std::size_t begin, std::size_t end)>& body);

// y[r] = sum over c of W[r][c] * x[c], plus bias[r] when bias is not empty. W is BF16 in
// row-major [rows][cols] order, the layout of a PyTorch nn.Linear weight (out x in).
void matvec_bf16(const std::uint16_t* w, std::size_t rows, std::size_t cols,
                 std::span<const float> x, std::span<const std::uint16_t> bias, std::span<float> y);

// One product of a BF16 batch: y = W x + bias, with W [y.size()][cols] in the layout of
// matvec_bf16 above.
struct Bf16Product {
    const std::uint16_t* w = nullptr;
    std::span<const std::uint16_t> bias; // empty for none
    std::span<const float> x;            // cols values
    std::span<float> y;                  // one value per row
};

// Several BF16 products with the same number of columns in one parallel loop. Their row
// counts can differ, as for a layer's q, k and v. Like the MXFP4 batch below, it waits for
// the slowest core once instead of once per product (ADR-009), and gives the same results
// as one call per product, bit for bit.
void matvec_bf16(std::span<const Bf16Product> products, std::size_t cols);

// The same products for `tokens` tokens at once, for prefill in chunks (ADR-016). Each x
// holds [tokens][cols] and each y holds [tokens][rows], with rows = y.size() / tokens. A
// weight row is read once for up to 4 tokens. Every value is summed in the same order as
// in the one-token call, so the results are the same as one call per token, bit for bit.
void matmul_bf16(std::span<const Bf16Product> products, std::size_t cols, std::size_t tokens);

// The same for an MXFP4 matrix: blocks holds [rows][cols / 32][16] bytes, two values per
// byte with the low nibble first; scales holds [rows][cols / 32] E8M0 bytes. cols must be
// a multiple of 32.
void matvec_mxfp4(const std::uint8_t* blocks, const std::uint8_t* scales, std::size_t rows,
                  std::size_t cols, std::span<const float> x, std::span<const std::uint16_t> bias,
                  std::span<float> y);

// One product of a batch: y = W x + bias, with W in the layout of matvec_mxfp4 above.
struct Mxfp4Product {
    const std::uint8_t* blocks = nullptr;
    const std::uint8_t* scales = nullptr;
    std::span<const std::uint16_t> bias; // empty for none
    std::span<const float> x;            // cols values
    std::span<float> y;                  // rows values
};

// Several products of the same shape in one parallel loop. Each loop ends with a wait for
// the slowest core, so one loop for a layer's experts waits once instead of once per
// expert (ADR-007). The results are the same as one call per product, bit for bit.
void matvec_mxfp4(std::span<const Mxfp4Product> products, std::size_t rows, std::size_t cols);

// One expert for several tokens (ADR-016): y[t] = W x[t] + bias for each token t. x[t]
// holds cols values and y[t] holds rows values. The tokens that chose one expert are not
// next to each other in memory, so each token has its own pointers.
struct Mxfp4Tokens {
    const std::uint8_t* blocks = nullptr;
    const std::uint8_t* scales = nullptr;
    std::span<const std::uint16_t> bias; // empty for none
    std::span<const float* const> x;     // one pointer per token
    std::span<float* const> y;           // one pointer per token
};

// Several experts, each for its own tokens, in one parallel loop. A block of weights is
// decoded once for up to 8 tokens. The results are the same as matvec_mxfp4 for each
// (expert, token) pair, bit for bit.
void matmul_mxfp4(std::span<const Mxfp4Tokens> products, std::size_t rows, std::size_t cols);

// out = x / sqrt(mean(x^2) + eps) * weight, with a BF16 weight.
void rms_norm(std::span<const float> x, std::span<const std::uint16_t> weight, float eps,
              std::span<float> out);

// Attention of one query position over the visible keys, with one learned sink per head.
// q holds [heads][head_dim]. keys[i] and values[i] point to the cache rows of the i-th
// visible position, each [kv_heads][head_dim]. Query head h reads KV head
// h / (heads / kv_heads). The softmax runs over the scaled scores and the head's sink
// logit; the sink then takes its share of the weight and adds nothing to the output.
void attention(std::span<const float> q, std::span<const float* const> keys,
               std::span<const float* const> values, std::span<const std::uint16_t> sinks,
               int heads, int kv_heads, int head_dim, std::span<float> out);

// The k largest logits (the lower index first on a tie) and the softmax over those k.
void top_k_softmax(std::span<const float> logits, std::span<int> ids, std::span<float> weights);

// gpt-oss's clamped SwiGLU. gate_up interleaves gate (even entries) and up (odd entries):
// out[i] = gate * sigmoid(alpha * gate) * (up + 1), with gate clamped above at limit and
// up clamped to [-limit, limit].
void swiglu(std::span<const float> gate_up, float alpha, float limit, std::span<float> out);

} // namespace macinfer::cpu
