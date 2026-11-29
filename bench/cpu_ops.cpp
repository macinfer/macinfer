// Benchmark: speed of the CPU matrix-vector products (ADR-005, ADR-007), at the shapes of
// gpt-oss-20b.
//
// Three cases, each the best of --repeats runs. The expert cases run twice: with one
// matvec_mxfp4 call per expert, and with one call per layer for its 4 experts.
//   experts, from RAM   one token's expert math: 24 layers x 4 experts, each a gate_up
//                       (5,760 x 2,880) and a down (2,880 x 2,880) product, as the CPU
//                       runner calls them. All 96 experts are different memory (1.27 GB),
//                       so the weights come from RAM, as in a real decode step.
//   experts, hot        the same calls on one layer's 4 experts (53 MB) again and again.
//                       Most of it stays in the caches, so this shows the speed of the math.
//   attention, from RAM one token's BF16 products: per layer q (4,096 x 2,880), k and v
//                       (512 x 2,880), o (2,880 x 4,096), the router and the guess for the
//                       next layer (32 x 2,880 each). 24 layers, 1.28 GB.
//   attention, hot      the same on one layer (53 MB), again and again.
//   lm_head, BF16       the 201,088 x 2,880 BF16 output matrix (1.16 GB), for comparison.
//   chunk of N tokens   one layer of prefill in chunks (ADR-016): all 32 experts (424 MB),
//                       each for N x 4 / 32 tokens, through matmul_mxfp4; and the layer's
//                       BF16 products for N tokens through matmul_bf16. The weights do not
//                       fit in the caches, so they come from RAM once per chunk, as in a
//                       real pass. --chunk sets N (512).
//
// GB/s counts the weight bytes that a product reads: MXFP4 blocks, scales and biases, or
// BF16 values. The chunk rows give the time per token and the multiply-adds per second.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "args.hpp"
#include "cpu/ops.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kHidden = 2880;
constexpr std::size_t kInter = 2880;
constexpr std::size_t kVocab = 201088;
constexpr std::size_t kLayers = 24;
constexpr std::size_t kExpertsPerToken = 4;
constexpr std::size_t kQDim = 4096;     // 64 query heads of 64
constexpr std::size_t kKvDim = 512;     // 8 KV heads of 64
constexpr std::size_t kRouterRows = 32; // experts per layer

// Fast repeatable bytes: filling 1.3 GB with std::mt19937 takes several seconds.
struct XorShift {
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    std::uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
};

// One expert's two matrices, in the layout of the repacked expert record.
struct Expert {
    std::vector<std::uint8_t> gate_up_blocks, gate_up_scales;
    std::vector<std::uint16_t> gate_up_bias;
    std::vector<std::uint8_t> down_blocks, down_scales;
    std::vector<std::uint16_t> down_bias;

    std::size_t bytes() const {
        return gate_up_blocks.size() + gate_up_scales.size() + 2 * gate_up_bias.size() +
               down_blocks.size() + down_scales.size() + 2 * down_bias.size();
    }
};

Expert random_expert(XorShift& rng) {
    auto fill_bytes = [&](std::vector<std::uint8_t>& v, std::size_t n) {
        v.resize(n);
        for (std::size_t i = 0; i < n; i += 8) {
            const std::uint64_t bits = rng.next();
            for (std::size_t k = 0; k < 8 && i + k < n; ++k) {
                v[i + k] = static_cast<std::uint8_t>(bits >> (8 * k));
            }
        }
    };
    // Scales 2^-10 .. 2^3 and biases near 1, as in the real weights.
    auto fill_scales = [&](std::vector<std::uint8_t>& v, std::size_t n) {
        v.resize(n);
        for (auto& s : v) {
            s = static_cast<std::uint8_t>(117 + rng.next() % 14);
        }
    };
    Expert e;
    const std::size_t gate_up_rows = 2 * kInter;
    fill_bytes(e.gate_up_blocks, gate_up_rows * kHidden / 2);
    fill_scales(e.gate_up_scales, gate_up_rows * kHidden / 32);
    e.gate_up_bias.assign(gate_up_rows, 0x3F80);
    fill_bytes(e.down_blocks, kHidden * kInter / 2);
    fill_scales(e.down_scales, kHidden * kInter / 32);
    e.down_bias.assign(kHidden, 0x3F80);
    return e;
}

// Runs the expert products of `layers` layers, kExpertsPerToken experts each, starting at
// expert `first` of the list, as one decode step of the CPU runner does. `batched` passes
// a layer's experts to one matvec_mxfp4 call, as the runner does since ADR-007; otherwise
// each product is its own call, as before.
void expert_step(const std::vector<Expert>& experts, std::size_t first, std::size_t layers,
                 bool batched, std::span<const float> x, std::span<float> gate_up,
                 std::span<float> down) {
    using macinfer::cpu::Mxfp4Product;
    for (std::size_t l = 0; l < layers; ++l) {
        std::array<Mxfp4Product, kExpertsPerToken> gate_ups{};
        std::array<Mxfp4Product, kExpertsPerToken> downs{};
        for (std::size_t k = 0; k < kExpertsPerToken; ++k) {
            const Expert& e = experts[(first + l * kExpertsPerToken + k) % experts.size()];
            gate_ups[k] = {e.gate_up_blocks.data(), e.gate_up_scales.data(), e.gate_up_bias, x,
                           gate_up.subspan(k * 2 * kInter, 2 * kInter)};
            downs[k] = {e.down_blocks.data(), e.down_scales.data(), e.down_bias, x.first(kInter),
                        down.subspan(k * kHidden, kHidden)};
        }
        if (batched) {
            macinfer::cpu::matvec_mxfp4(gate_ups, 2 * kInter, kHidden);
            macinfer::cpu::matvec_mxfp4(downs, kHidden, kInter);
        } else {
            for (std::size_t k = 0; k < kExpertsPerToken; ++k) {
                macinfer::cpu::matvec_mxfp4(std::span(gate_ups).subspan(k, 1), 2 * kInter, kHidden);
                macinfer::cpu::matvec_mxfp4(std::span(downs).subspan(k, 1), kHidden, kInter);
            }
        }
    }
}

// One layer's BF16 products: q, k and v read the normed input, o reads the attention
// output, and the router and the guess for the next layer read the normed input again.
struct AttentionLayer {
    std::vector<std::uint16_t> q, k, v, o, router, guess;
    std::vector<std::uint16_t> q_bias, k_bias, v_bias, o_bias, router_bias, guess_bias;

    std::size_t bytes() const {
        return 2 * (q.size() + k.size() + v.size() + o.size() + router.size() + guess.size() +
                    q_bias.size() + k_bias.size() + v_bias.size() + o_bias.size() +
                    router_bias.size() + guess_bias.size());
    }
};

AttentionLayer random_attention(XorShift& rng) {
    auto fill = [&](std::vector<std::uint16_t>& v, std::size_t n) {
        v.resize(n);
        for (auto& value : v) {
            value = static_cast<std::uint16_t>(0x3C00 + (rng.next() & 0xFF));
        }
    };
    AttentionLayer a;
    fill(a.q, kQDim * kHidden);
    fill(a.k, kKvDim * kHidden);
    fill(a.v, kKvDim * kHidden);
    fill(a.o, kHidden * kQDim);
    fill(a.router, kRouterRows * kHidden);
    fill(a.guess, kRouterRows * kHidden);
    fill(a.q_bias, kQDim);
    fill(a.k_bias, kKvDim);
    fill(a.v_bias, kKvDim);
    fill(a.o_bias, kHidden);
    fill(a.router_bias, kRouterRows);
    fill(a.guess_bias, kRouterRows);
    return a;
}

// Outputs of one layer's BF16 products.
struct AttentionOut {
    std::vector<float> q = std::vector<float>(kQDim);
    std::vector<float> k = std::vector<float>(kKvDim);
    std::vector<float> v = std::vector<float>(kKvDim);
    std::vector<float> o = std::vector<float>(kHidden);
    std::vector<float> router = std::vector<float>(kRouterRows);
    std::vector<float> guess = std::vector<float>(kRouterRows);
};

// The BF16 products of `count` layers, starting at layer `first`. `batched` groups them
// as the CPU runner does since ADR-009: q, k and v in one call, o alone, the router and the
// guess in one call. Otherwise each product is its own call, as before.
void attention_step(const std::vector<AttentionLayer>& layers, std::size_t first, std::size_t count,
                    bool batched, std::span<const float> x, std::span<const float> attn,
                    AttentionOut& out) {
    using macinfer::cpu::Bf16Product;
    using macinfer::cpu::matvec_bf16;
    for (std::size_t i = 0; i < count; ++i) {
        const AttentionLayer& a = layers[(first + i) % layers.size()];
        if (batched) {
            const std::array<Bf16Product, 3> qkv = {Bf16Product{a.q.data(), a.q_bias, x, out.q},
                                                    Bf16Product{a.k.data(), a.k_bias, x, out.k},
                                                    Bf16Product{a.v.data(), a.v_bias, x, out.v}};
            matvec_bf16(qkv, kHidden);
            matvec_bf16(a.o.data(), kHidden, kQDim, attn, a.o_bias, out.o);
            const std::array<Bf16Product, 2> routers = {
                Bf16Product{a.router.data(), a.router_bias, x, out.router},
                Bf16Product{a.guess.data(), a.guess_bias, x, out.guess}};
            matvec_bf16(routers, kHidden);
            continue;
        }
        matvec_bf16(a.q.data(), kQDim, kHidden, x, a.q_bias, out.q);
        matvec_bf16(a.k.data(), kKvDim, kHidden, x, a.k_bias, out.k);
        matvec_bf16(a.v.data(), kKvDim, kHidden, x, a.v_bias, out.v);
        matvec_bf16(a.o.data(), kHidden, kQDim, attn, a.o_bias, out.o);
        matvec_bf16(a.router.data(), kRouterRows, kHidden, x, a.router_bias, out.router);
        matvec_bf16(a.guess.data(), kRouterRows, kHidden, x, a.guess_bias, out.guess);
    }
}

template <typename Body> double best_seconds(int repeats, Body&& body) {
    double best = 1e30;
    for (int r = 0; r < repeats; ++r) {
        const auto start = Clock::now();
        body();
        best = std::min(best, std::chrono::duration<double>(Clock::now() - start).count());
    }
    return best;
}

void report(const std::string& name, double seconds, double bytes) {
    std::println("{:<42} {:8.2f} ms {:7.1f} GB/s", name, seconds * 1e3, bytes / seconds / 1e9);
}

// For a chunk: the time per token and the multiply-adds per second.
void report_chunk(const std::string& name, double seconds, std::size_t tokens, double macs) {
    std::println("{:<42} {:8.3f} ms per token {:6.0f} GMAC/s", name,
                 seconds * 1e3 / static_cast<double>(tokens), macs / seconds / 1e9);
}

// One layer's experts for a chunk of `tokens` tokens: each of the experts gets an equal
// share of the tokens' kExpertsPerToken choices, as one matmul_mxfp4 call for gate_up and
// one for down, as the CPU runner calls them.
void expert_chunk(const std::vector<Expert>& experts, std::size_t tokens, std::span<const float> x,
                  std::span<float> gate_up, std::span<float> down) {
    using macinfer::cpu::Mxfp4Tokens;
    const std::size_t per_expert = tokens * kExpertsPerToken / experts.size();
    std::vector<const float*> gate_up_x(experts.size() * per_expert);
    std::vector<float*> gate_up_y(gate_up_x.size());
    std::vector<const float*> down_x(gate_up_x.size());
    std::vector<float*> down_y(gate_up_x.size());
    std::vector<Mxfp4Tokens> gate_ups(experts.size());
    std::vector<Mxfp4Tokens> downs(experts.size());
    for (std::size_t e = 0; e < experts.size(); ++e) {
        for (std::size_t i = 0; i < per_expert; ++i) {
            const std::size_t pair = e * per_expert + i; // token pair / k, rank pair % k
            gate_up_x[pair] = x.data() + (pair / kExpertsPerToken) * kHidden;
            gate_up_y[pair] = gate_up.data() + pair * 2 * kInter;
            down_x[pair] = gate_up.data() + pair * 2 * kInter; // stands in for the SwiGLU output
            down_y[pair] = down.data() + pair * kHidden;
        }
        const Expert& ex = experts[e];
        const std::size_t at = e * per_expert;
        gate_ups[e] = {.blocks = ex.gate_up_blocks.data(),
                       .scales = ex.gate_up_scales.data(),
                       .bias = ex.gate_up_bias,
                       .x = std::span(gate_up_x).subspan(at, per_expert),
                       .y = std::span(gate_up_y).subspan(at, per_expert)};
        downs[e] = {.blocks = ex.down_blocks.data(),
                    .scales = ex.down_scales.data(),
                    .bias = ex.down_bias,
                    .x = std::span(down_x).subspan(at, per_expert),
                    .y = std::span(down_y).subspan(at, per_expert)};
    }
    macinfer::cpu::matmul_mxfp4(gate_ups, 2 * kInter, kHidden);
    macinfer::cpu::matmul_mxfp4(downs, kHidden, kInter);
}

// One layer's BF16 products for a chunk of `tokens` tokens, grouped as in attention_step.
void attention_chunk(const AttentionLayer& a, std::size_t tokens, std::span<const float> x,
                     std::span<const float> attn, std::vector<float>& out) {
    using macinfer::cpu::Bf16Product;
    using macinfer::cpu::matmul_bf16;
    const auto part = [&](std::size_t offset, std::size_t rows) {
        return std::span(out).subspan(offset * tokens, rows * tokens);
    };
    const std::array<Bf16Product, 3> qkv = {
        Bf16Product{a.q.data(), a.q_bias, x, part(0, kQDim)},
        Bf16Product{a.k.data(), a.k_bias, x, part(kQDim, kKvDim)},
        Bf16Product{a.v.data(), a.v_bias, x, part(kQDim + kKvDim, kKvDim)}};
    matmul_bf16(qkv, kHidden, tokens);
    const std::array<Bf16Product, 1> o = {
        Bf16Product{a.o.data(), a.o_bias, attn, part(kQDim + 2 * kKvDim, kHidden)}};
    matmul_bf16(o, kQDim, tokens);
    const std::size_t routers = kQDim + 2 * kKvDim + kHidden;
    const std::array<Bf16Product, 2> router = {
        Bf16Product{a.router.data(), a.router_bias, x, part(routers, kRouterRows)},
        Bf16Product{a.guess.data(), a.guess_bias, x, part(routers + kRouterRows, kRouterRows)}};
    matmul_bf16(router, kHidden, tokens);
}

} // namespace

int main(int argc, char** argv) {
    int repeats = 5;
    std::size_t chunk = 512;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--repeats" && i + 1 < argc) {
            repeats = static_cast<int>(bench::parse_int(argv[++i], "--repeats"));
        } else if (arg == "--chunk" && i + 1 < argc) {
            chunk = static_cast<std::size_t>(bench::parse_int(argv[++i], "--chunk"));
        } else {
            std::println(stderr, "usage: bench_cpu_ops [--repeats N] [--chunk N]");
            return 2;
        }
    }
    if (chunk < 8 || chunk % 8 != 0) {
        std::println(stderr, "error: --chunk needs a multiple of 8, so that 32 experts share "
                             "its 4 choices per token equally");
        return 2;
    }

    XorShift rng;
    std::vector<float> x(kHidden);
    for (auto& v : x) {
        v = static_cast<float>(static_cast<double>(rng.next() % 2001) / 1000.0 - 1.0);
    }
    std::vector<float> gate_up(kExpertsPerToken * 2 * kInter);
    std::vector<float> down(kExpertsPerToken * kHidden);

    std::println("building {} random experts ({:.2f} GB)", kLayers * kExpertsPerToken,
                 static_cast<double>(kLayers * kExpertsPerToken) * 13.25e6 / 1e9);
    std::vector<Expert> experts;
    experts.reserve(kLayers * kExpertsPerToken);
    for (std::size_t i = 0; i < kLayers * kExpertsPerToken; ++i) {
        experts.push_back(random_expert(rng));
    }
    const auto expert_bytes = static_cast<double>(experts[0].bytes());

    // Each repeat starts at another layer, so no repeat finds the previous one's last
    // experts in the caches.
    std::size_t first = 0;
    for (const bool batched : {false, true}) {
        const char* how = batched ? "one call per layer" : "one call per expert";
        const double from_ram = best_seconds(repeats, [&] {
            expert_step(experts, first, kLayers, batched, x, gate_up, down);
            first += 7 * kExpertsPerToken;
        });
        report(std::format("experts, from RAM, {}", how), from_ram,
               expert_bytes * static_cast<double>(kLayers * kExpertsPerToken));
        expert_step(experts, 0, 1, batched, x, gate_up, down); // warm the caches
        const double hot =
            best_seconds(repeats, [&] { expert_step(experts, 0, 1, batched, x, gate_up, down); });
        report(std::format("experts, hot, {}", how), hot, expert_bytes * kExpertsPerToken);
    }

    // Prefill in chunks: one layer's 32 experts for `chunk` tokens.
    {
        const std::vector<Expert> layer(experts.begin(), experts.begin() + 32);
        std::vector<float> xs(chunk * kHidden);
        for (auto& v : xs) {
            v = static_cast<float>(static_cast<double>(rng.next() % 2001) / 1000.0 - 1.0);
        }
        std::vector<float> chunk_gate_up(chunk * kExpertsPerToken * 2 * kInter);
        std::vector<float> chunk_down(chunk * kExpertsPerToken * kHidden);
        expert_chunk(layer, chunk, xs, chunk_gate_up, chunk_down); // warm the caches
        const double seconds = best_seconds(
            repeats, [&] { expert_chunk(layer, chunk, xs, chunk_gate_up, chunk_down); });
        const double macs = static_cast<double>(chunk * kExpertsPerToken) *
                            static_cast<double>(2 * kInter * kHidden + kHidden * kInter);
        report_chunk(std::format("experts, chunk of {}, one layer", chunk), seconds, chunk, macs);
    }

    experts.clear();
    experts.shrink_to_fit();

    std::println("building {} layers of random attention and router weights ({:.2f} GB)", kLayers,
                 static_cast<double>(kLayers) * 53.3e6 / 1e9);
    std::vector<AttentionLayer> layers;
    layers.reserve(kLayers);
    for (std::size_t i = 0; i < kLayers; ++i) {
        layers.push_back(random_attention(rng));
    }
    std::vector<float> attn(kQDim);
    for (auto& v : attn) {
        v = static_cast<float>(static_cast<double>(rng.next() % 2001) / 1000.0 - 1.0);
    }
    AttentionOut out;
    const auto layer_bytes = static_cast<double>(layers[0].bytes());
    for (const bool batched : {false, true}) {
        const char* how = batched ? "grouped" : "one call per product";
        const double from_ram = best_seconds(repeats, [&] {
            attention_step(layers, first, kLayers, batched, x, attn, out);
            first += 7;
        });
        report(std::format("attention, from RAM, {}", how), from_ram,
               layer_bytes * static_cast<double>(kLayers));
        attention_step(layers, 0, 1, batched, x, attn, out); // warm the caches
        const double hot =
            best_seconds(repeats, [&] { attention_step(layers, 0, 1, batched, x, attn, out); });
        report(std::format("attention, hot, {}", how), hot, layer_bytes);
    }
    // Prefill in chunks: one layer's BF16 products for `chunk` tokens.
    {
        std::vector<float> xs(chunk * kHidden);
        std::vector<float> attns(chunk * kQDim);
        for (auto& v : xs) {
            v = static_cast<float>(static_cast<double>(rng.next() % 2001) / 1000.0 - 1.0);
        }
        for (auto& v : attns) {
            v = static_cast<float>(static_cast<double>(rng.next() % 2001) / 1000.0 - 1.0);
        }
        std::vector<float> chunk_out(chunk * (kQDim + 2 * kKvDim + kHidden + 2 * kRouterRows));
        attention_chunk(layers[0], chunk, xs, attns, chunk_out); // warm the caches
        const double seconds =
            best_seconds(repeats, [&] { attention_chunk(layers[0], chunk, xs, attns, chunk_out); });
        report_chunk(std::format("attention, chunk of {}, one layer", chunk), seconds, chunk,
                     layer_bytes / 2.0 * static_cast<double>(chunk));
    }
    layers.clear();
    layers.shrink_to_fit();
    std::vector<std::uint16_t> lm_head(kVocab * kHidden);
    for (auto& value : lm_head) {
        value = static_cast<std::uint16_t>(0x3C00 + (rng.next() & 0xFF));
    }
    std::vector<float> logits(kVocab);
    const double bf16 = best_seconds(repeats, [&] {
        macinfer::cpu::matvec_bf16(lm_head.data(), kVocab, kHidden, x, {}, logits);
    });
    report("lm_head, BF16", bf16, 2.0 * static_cast<double>(lm_head.size()));
    return 0;
}
