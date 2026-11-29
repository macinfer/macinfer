// Benchmark: the prefill matmuls at the gpt-oss-20b shapes (design doc: Kernels;
// milestone 7; ADR-028, ADR-029).
//
//   bench_matmul [--tokens N] [--runs N] [--metallib <file>]
//
// A prefill pass multiplies the half inputs of its tokens by each weight matrix once:
// Y [tokens][rows] = X [tokens][cols] W^T + bias (kernels/matmul.h). The program times each
// kernel at the shapes that it serves. The experts run three ways: as MXFP4; as half
// weights alone; and as the dequantize-to-fp16 baseline of milestone 7, which first
// dequantizes the MXFP4 weights to half and then runs the half matmul (ADR-029).
//
// Each shape gets copies of its weight, about 256 MB in all, so that a matmul reads its
// weight from RAM and not from the GPU's caches. One command buffer runs the kernel once on
// each copy, with a barrier between two dispatches. The GPU time of the command buffer
// divided by the copies is the time of one matmul. The program prints the best time of the
// runs, the arithmetic speed (2 x tokens x rows x cols operations per matmul), and the
// weight bytes per second: for the baseline, the MXFP4 bytes that it starts from. Build it
// with the release preset.
#include <algorithm>
#include <cstdint>
#include <print>
#include <string>
#include <vector>

#include "args.hpp"
#include "gpu.hpp"
#include "kernels/params.h"
#include "metal/dispatch.hpp"
#include "metal/foundation.hpp"

namespace {

using namespace macinfer;
using bench::Gpu;

constexpr double kTargetBytes = 256e6; // the copies of one shape's weight fill about this much
constexpr std::size_t kThreads = std::size_t{32} * MACINFER_MATMUL_SIMDGROUPS;

// Baseline: dequantize_mxfp4 into a half matrix, then matmul_f16 on it.
enum class Kind { F16, Bf16, Mxfp4, Baseline };

// The weight bytes of one matrix of a kind, as stored.
std::size_t weight_bytes(Kind kind, std::size_t rows, std::size_t cols) {
    if (kind == Kind::Mxfp4 || kind == Kind::Baseline) {
        return rows * cols / 2 + rows * cols / 32; // codes, then scales
    }
    return rows * cols * 2;
}

// Fills half or BF16 values of moderate size: the high byte of each value is fixed, so no
// value is a NaN or a subnormal, which could change the speed.
void fill_16bit(MTL::Buffer* b, std::uint8_t high) {
    bench::fill_random(b, 7);
    auto* bytes = static_cast<std::uint8_t*>(b->contents());
    for (std::size_t i = 1; i < b->length(); i += 2) {
        bytes[i] = high;
    }
}

struct Result {
    double ms = 0;     // best time of one matmul
    double tflops = 0; // at that time
    double gbs = 0;    // weight bytes per second at that time
};

Result bench_shape(Gpu& gpu, Kind kind, std::uint32_t tokens, std::uint32_t rows,
                   std::uint32_t cols, int runs) {
    const bool mxfp4 = kind == Kind::Mxfp4 || kind == Kind::Baseline;
    const std::size_t codes = std::size_t{rows} * cols / 2;
    const std::size_t bytes = weight_bytes(kind, rows, cols);
    const auto copies =
        static_cast<std::size_t>(std::max(1.0, kTargetBytes / static_cast<double>(bytes)));
    std::vector<MTL::Buffer*> weights;
    for (std::size_t i = 0; i < copies; ++i) {
        auto* w = gpu.buffer(bytes);
        if (mxfp4) {
            // Random FP4 codes, as in real weights, and the scale 2^-1 (byte 0x7E).
            bench::fill_random(w, static_cast<std::uint32_t>(i));
            std::fill_n(static_cast<std::uint8_t*>(w->contents()) + codes,
                        std::size_t{rows} * cols / 32, std::uint8_t{0x7E});
        } else {
            fill_16bit(w, kind == Kind::F16 ? 0x38 : 0x3F); // values near 0.5 to 1
        }
        weights.push_back(w);
    }
    // The baseline's half matrix: one for all copies, because a barrier separates them.
    auto* dequantized = kind == Kind::Baseline ? gpu.buffer(std::size_t{rows} * cols * 2) : nullptr;
    auto* x = gpu.buffer(std::size_t{tokens} * cols * 2);
    fill_16bit(x, 0x2C); // small half values
    auto* bias = gpu.buffer(std::size_t{rows} * 2);
    fill_16bit(bias, 0x3C); // BF16 values near 0.01
    auto* y = gpu.buffer(std::size_t{tokens} * rows * 4);
    gpu.residency.commit();

    const kernels::MatmulParams p{.tokens = tokens, .rows = rows, .cols = cols, .has_bias = 1};
    auto* matmul = gpu.pipeline(kind == Kind::Bf16    ? "matmul_bf16"
                                : kind == Kind::Mxfp4 ? "matmul_mxfp4"
                                                      : "matmul_f16");
    auto* dequantize = gpu.pipeline("dequantize_mxfp4");
    const MTL::Size groups((rows + MACINFER_MATMUL_TILE_OUTPUTS - 1) / MACINFER_MATMUL_TILE_OUTPUTS,
                           (tokens + MACINFER_MATMUL_TILE_TOKENS - 1) / MACINFER_MATMUL_TILE_TOKENS,
                           1);
    double best = 0;
    for (int r = 0; r <= runs; ++r) {
        const double seconds = gpu.run([&](MTL4::ComputeCommandEncoder* encoder) {
            const auto params = gpu.param(p);
            for (std::size_t i = 0; i < copies; ++i) {
                if (i > 0) {
                    metal::barrier(encoder);
                }
                const MTL::GPUAddress w = weights[i]->gpuAddress();
                switch (kind) {
                case Kind::Mxfp4:
                    metal::dispatch(encoder, gpu.table.get(), matmul,
                                    {x->gpuAddress(), w, w + codes, bias->gpuAddress(),
                                     y->gpuAddress(), params},
                                    groups, kThreads);
                    break;
                case Kind::Baseline:
                    metal::dispatch(encoder, gpu.table.get(), dequantize,
                                    {w, w + codes, dequantized->gpuAddress(), params},
                                    (std::size_t{rows} * cols / 4 + 255) / 256, 256);
                    metal::barrier(encoder);
                    metal::dispatch(encoder, gpu.table.get(), matmul,
                                    {x->gpuAddress(), dequantized->gpuAddress(), bias->gpuAddress(),
                                     y->gpuAddress(), params},
                                    groups, kThreads);
                    break;
                default:
                    metal::dispatch(
                        encoder, gpu.table.get(), matmul,
                        {x->gpuAddress(), w, bias->gpuAddress(), y->gpuAddress(), params}, groups,
                        kThreads);
                }
            }
        });
        const double one = seconds / static_cast<double>(copies);
        if (r > 0 && (best == 0 || one < best)) { // run 0 warms up
            best = one;
        }
    }
    const double operations = 2.0 * tokens * rows * cols;
    return {.ms = 1e3 * best,
            .tflops = operations / best / 1e12,
            .gbs = static_cast<double>(bytes) / best / 1e9};
}

} // namespace

int main(int argc, char** argv) {
    int runs = 5;
    std::uint32_t tokens = 512;
    std::string metallib = MACINFER_METALLIB_PATH;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--runs" && has_value) {
            runs = static_cast<int>(bench::parse_int(argv[++i], "--runs"));
        } else if (arg == "--tokens" && has_value) {
            tokens = static_cast<std::uint32_t>(bench::parse_int(argv[++i], "--tokens"));
        } else if (arg == "--metallib" && has_value) {
            metallib = argv[++i];
        } else {
            std::println(stderr, "usage: bench_matmul [--tokens N] [--runs N] [--metallib <file>]");
            return 2;
        }
    }
    const metal::ScopedPool pool;
    auto gpu = Gpu::create("bench_matmul", metallib);
    std::println("device: {}; {} tokens per matmul, best of {} runs", gpu.device.info().name,
                 tokens, runs);
    std::println("{:<36} {:>9} {:>9} {:>9} {:>11}", "matmul (gpt-oss-20b shape)", "weight MB", "ms",
                 "TFLOP/s", "weight GB/s");
    const auto row = [&](const std::string& name, Kind kind, std::uint32_t rows,
                         std::uint32_t cols) {
        const auto r = bench_shape(gpu, kind, tokens, rows, cols, runs);
        std::println("{:<36} {:>9.1f} {:>9.3f} {:>9.2f} {:>11.1f}", name,
                     static_cast<double>(weight_bytes(kind, rows, cols)) / 1e6, r.ms, r.tflops,
                     r.gbs);
    };
    row("mxfp4 expert gate_up 5760 x 2880", Kind::Mxfp4, 5760, 2880);
    row("f16 expert gate_up 5760 x 2880", Kind::F16, 5760, 2880);
    row("baseline expert gate_up 5760 x 2880", Kind::Baseline, 5760, 2880);
    row("mxfp4 expert down 2880 x 2880", Kind::Mxfp4, 2880, 2880);
    row("f16 expert down 2880 x 2880", Kind::F16, 2880, 2880);
    row("baseline expert down 2880 x 2880", Kind::Baseline, 2880, 2880);
    row("bf16 q_proj 4096 x 2880", Kind::Bf16, 4096, 2880);
    row("bf16 k_proj 512 x 2880", Kind::Bf16, 512, 2880);
    row("bf16 o_proj 2880 x 4096", Kind::Bf16, 2880, 4096);
    return 0;
}
