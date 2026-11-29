// Benchmark: the read speed of the matrix-vector kernels at the gpt-oss-20b shapes
// (design doc: Kernels; milestone 4) and at the DeepSeek-V4-Flash shapes (milestone 9).
//
//   bench_matvec [--runs N] [--bandwidth GB/s] [--metallib <file>] [--model gpt-oss|v4]
//
// Decode reads each weight once per token, and a weight is long gone from the GPU's caches
// when the next token needs it. So each shape gets enough copies of its weight to fill about
// 1 GB, and one command buffer runs the kernel once on each copy, with a barrier between
// two dispatches, as in a decode segment. The GPU time of the command buffer divided by the
// copies is the time of one product; the weight bytes divided by that time is its GB/s.
// --bandwidth (the result of bench_calibrate_ram) adds the share of the real limit. --model
// runs the shapes of one model only. Build it with the release preset.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <future>
#include <memory>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "args.hpp"
#include "gpu.hpp"
#include "kernels/params.h"
#include "metal/dispatch.hpp"
#include "metal/foundation.hpp"

namespace {

using namespace macinfer;
using namespace macinfer::kernels;
using bench::fill_random;
using bench::Gpu;

constexpr std::size_t kThreads = 256;
constexpr std::size_t kRowsPerGroup = MACINFER_MATVEC_ROWS_PER_GROUP;
constexpr double kTargetBytes = 1e9; // the copies of one shape fill about this much

// Fills a BF16 weight buffer with small valid values in a repeating pattern. Random bits
// could give NaNs or subnormals, which could change a kernel's speed.
void fill(MTL::Buffer* b, std::uint8_t a, std::uint8_t c) {
    auto* bytes = static_cast<std::uint8_t*>(b->contents());
    for (std::size_t i = 0; i < b->length(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(i % 2 == 0 ? a + i % 7 : c);
    }
}

struct Speed {
    double best_gbs = 0;
    double median_gbs = 0;
    double us = 0; // best time of one product
};

Speed summarize(std::vector<double> seconds_per_product, double bytes) {
    std::ranges::sort(seconds_per_product);
    return {.best_gbs = bytes / seconds_per_product.front() / 1e9,
            .median_gbs = bytes / seconds_per_product[seconds_per_product.size() / 2] / 1e9,
            .us = 1e6 * seconds_per_product.front()};
}

Speed bench_bf16(Gpu& gpu, std::uint32_t rows, std::uint32_t cols, int runs) {
    const std::size_t bytes = std::size_t{rows} * cols * 2;
    const auto copies = static_cast<std::size_t>(std::max(1.0, kTargetBytes / double(bytes)));
    std::vector<MTL::Buffer*> weights;
    for (std::size_t i = 0; i < copies; ++i) {
        weights.push_back(gpu.buffer(bytes));
        fill(weights.back(), 0x10, 0x3F); // BF16 values near 0.5 to 0.7
    }
    auto* x = gpu.buffer(std::size_t{cols} * 4);
    auto* y = gpu.buffer(std::size_t{rows} * 4);
    auto* bias = gpu.buffer(std::size_t{rows} * 2);
    std::ranges::fill(std::span(static_cast<float*>(x->contents()), cols), 0.01f);
    gpu.residency.commit();
    const MatvecParams p{.rows = rows, .cols = cols, .has_bias = 1, .pad = 0};
    auto* pipeline = *gpu.pipelines.get("matvec_bf16");
    std::vector<double> times;
    for (int r = 0; r <= runs; ++r) {
        const double seconds = gpu.run([&](MTL4::ComputeCommandEncoder* encoder) {
            const auto params = gpu.param(p);
            for (std::size_t i = 0; i < copies; ++i) {
                if (i > 0) {
                    metal::barrier(encoder);
                }
                metal::dispatch(encoder, gpu.table.get(), pipeline,
                                {weights[i]->gpuAddress(), x->gpuAddress(), bias->gpuAddress(),
                                 y->gpuAddress(), params},
                                (rows + kRowsPerGroup - 1) / kRowsPerGroup, kThreads);
            }
        });
        if (r > 0) { // run 0 warms up
            times.push_back(seconds / double(copies));
        }
    }
    return summarize(times, double(bytes));
}

// k products of one MXFP4 shape, as the experts of one layer.
Speed bench_mxfp4(Gpu& gpu, std::uint32_t rows, std::uint32_t cols, std::uint32_t k, int runs) {
    const std::size_t blocks = std::size_t{rows} * cols / 2;
    const std::size_t scales = std::size_t{rows} * cols / 32;
    const std::size_t bias = std::size_t{rows} * 2;
    const std::size_t per_expert = (blocks + scales + bias + 255) / 256 * 256;
    const std::size_t bytes = per_expert * k; // weight bytes of one dispatch
    const auto copies = static_cast<std::size_t>(std::max(1.0, kTargetBytes / double(bytes)));
    std::vector<MTL::Buffer*> tables;
    for (std::size_t i = 0; i < copies; ++i) {
        auto* w = gpu.buffer(bytes);
        // Random FP4 codes, as in real weights: a kernel that looks codes up in a table can
        // depend on how many different codes the lanes read at once. Scales come below.
        fill_random(w, static_cast<std::uint32_t>(i));
        auto* table = gpu.buffer(k * sizeof(Mxfp4Product));
        auto* products = static_cast<Mxfp4Product*>(table->contents());
        for (std::uint32_t e = 0; e < k; ++e) {
            const std::uint64_t base = w->gpuAddress() + e * per_expert;
            products[e] = {.blocks = base,
                           .scales = base + blocks,
                           .bias = base + blocks + scales,
                           .x = 0,
                           .y = e * rows};
        }
        // A fixed scale byte: 0x7E is 2^-1.
        for (std::uint32_t e = 0; e < k; ++e) {
            std::memset(static_cast<std::uint8_t*>(w->contents()) + e * per_expert + blocks, 0x7E,
                        scales);
        }
        tables.push_back(table);
    }
    auto* x = gpu.buffer(std::size_t{cols} * 4);
    auto* y = gpu.buffer(std::size_t{rows} * k * 4);
    std::ranges::fill(std::span(static_cast<float*>(x->contents()), cols), 0.01f);
    gpu.residency.commit();
    const auto groups = static_cast<std::uint32_t>((rows + kRowsPerGroup - 1) / kRowsPerGroup);
    const Mxfp4Params p{.rows = rows, .cols = cols, .products = k, .groups_per_product = groups};
    auto* pipeline = *gpu.pipelines.get("matvec_mxfp4");
    std::vector<double> times;
    for (int r = 0; r <= runs; ++r) {
        const double seconds = gpu.run([&](MTL4::ComputeCommandEncoder* encoder) {
            const auto params = gpu.param(p);
            for (std::size_t i = 0; i < copies; ++i) {
                if (i > 0) {
                    metal::barrier(encoder);
                }
                metal::dispatch(encoder, gpu.table.get(), pipeline,
                                {x->gpuAddress(), y->gpuAddress(), tables[i]->gpuAddress(), params},
                                std::size_t{k} * groups, kThreads);
            }
        });
        if (r > 0) {
            times.push_back(seconds / double(copies));
        }
    }
    return summarize(times, double(bytes));
}

// One FP8 product of DeepSeek-V4 (fp8_matvec): E4M3 codes with one E8M0 scale per 128 x 128
// tile. rows_per_input splits the rows into groups that each read their own input, as the
// grouped output projection does.
Speed bench_fp8(Gpu& gpu, std::uint32_t rows, std::uint32_t cols, std::uint32_t rows_per_input,
                int runs) {
    const std::size_t codes = std::size_t{rows} * cols;
    const std::size_t scales = std::size_t{rows / 128} * (cols / 128);
    const std::size_t bytes = codes + scales;
    const auto copies = static_cast<std::size_t>(std::max(1.0, kTargetBytes / double(bytes)));
    std::vector<MTL::Buffer*> weights;
    for (std::size_t i = 0; i < copies; ++i) {
        auto* w = gpu.buffer(codes + scales);
        fill_random(w, static_cast<std::uint32_t>(i));
        auto* b = static_cast<std::uint8_t*>(w->contents());
        for (std::size_t j = 0; j < codes; ++j) {
            if ((b[j] & 0x7F) == 0x7F) { // the checkpoint holds no NaN codes
                b[j] = static_cast<std::uint8_t>(b[j] - 1);
            }
        }
        std::memset(b + codes, 0x7E, scales); // 2^-1
        weights.push_back(w);
    }
    const std::size_t inputs = rows / rows_per_input;
    auto* x = gpu.buffer(inputs * cols * 4);
    auto* y = gpu.buffer(std::size_t{rows} * 4);
    std::ranges::fill(std::span(static_cast<float*>(x->contents()), inputs * cols), 0.01f);
    gpu.residency.commit();
    const Fp8MatvecParams p{.rows = rows, .cols = cols, .rows_per_input = rows_per_input, .pad = 0};
    auto* pipeline = *gpu.pipelines.get("fp8_matvec");
    std::vector<double> times;
    for (int r = 0; r <= runs; ++r) {
        const double seconds = gpu.run([&](MTL4::ComputeCommandEncoder* encoder) {
            const auto params = gpu.param(p);
            for (std::size_t i = 0; i < copies; ++i) {
                if (i > 0) {
                    metal::barrier(encoder);
                }
                metal::dispatch(encoder, gpu.table.get(), pipeline,
                                {x->gpuAddress(), y->gpuAddress(), weights[i]->gpuAddress(),
                                 weights[i]->gpuAddress() + codes, params},
                                (rows + 7) / 8, kThreads);
            }
        });
        if (r > 0) {
            times.push_back(seconds / double(copies));
        }
    }
    return summarize(times, double(bytes));
}

} // namespace

int main(int argc, char** argv) {
    int runs = 5;
    double bandwidth = 0;
    std::string model = "all";
    std::string metallib = MACINFER_METALLIB_PATH;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--runs" && has_value) {
            runs = static_cast<int>(bench::parse_int(argv[++i], "--runs"));
        } else if (arg == "--bandwidth" && has_value) {
            bandwidth = bench::parse_double(argv[++i], "--bandwidth");
        } else if (arg == "--metallib" && has_value) {
            metallib = argv[++i];
        } else if (arg == "--model" && has_value &&
                   (std::string_view(argv[i + 1]) == "gpt-oss" ||
                    std::string_view(argv[i + 1]) == "v4")) {
            model = argv[++i];
        } else {
            std::println(stderr, "usage: bench_matvec [--runs N] [--bandwidth GB/s] "
                                 "[--metallib <file>] [--model gpt-oss|v4]");
            return 2;
        }
    }
    const metal::ScopedPool pool;
    auto gpu = Gpu::create("bench_matvec", metallib);

    std::println("device: {}; best and median of {} runs, about 1 GB of copies per shape",
                 gpu.device.info().name, runs);
    const auto header = [](const char* title) {
        std::println("{:<34} {:>10} {:>9} {:>9} {:>7}", title, "MB", "best GB/s", "median",
                     "share");
    };
    const auto row = [&](const std::string& name, double mb, const Speed& r) {
        std::println("{:<34} {:>10.2f} {:>9.1f} {:>9.1f} {:>6.0f}%", name, mb, r.best_gbs,
                     r.median_gbs, bandwidth > 0 ? 100.0 * r.best_gbs / bandwidth : 0.0);
    };
    if (model != "v4") {
        header("product (gpt-oss-20b shape)");
        row("bf16 q_proj 4096 x 2880", 23.6, bench_bf16(gpu, 4096, 2880, runs));
        row("bf16 k_proj 512 x 2880", 2.95, bench_bf16(gpu, 512, 2880, runs));
        row("bf16 o_proj 2880 x 4096", 23.6, bench_bf16(gpu, 2880, 4096, runs));
        row("bf16 router 32 x 2880", 0.18, bench_bf16(gpu, 32, 2880, runs));
        row("bf16 lm_head 201088 x 2880", 1158.2, bench_bf16(gpu, 201088, 2880, runs));
        row("mxfp4 gate_up 4 x 5760 x 2880", 35.3, bench_mxfp4(gpu, 5760, 2880, 4, runs));
        row("mxfp4 down 4 x 2880 x 2880", 17.7, bench_mxfp4(gpu, 2880, 2880, 4, runs));
    }
    if (model != "gpt-oss") {
        // The products of one DeepSeek-V4-Flash decode token, with their count per token. The
        // routed experts use 6 MXFP4 products of each matrix per layer; w1 and w3 go in one
        // dispatch of 12.
        header("product (DeepSeek-V4-Flash shape)");
        const auto fp8 = [&](std::uint32_t rows, std::uint32_t cols, std::uint32_t per_input,
                             const char* use) {
            const double mb = (double(rows) * cols + double(rows / 128) * (cols / 128)) / 1e6;
            row(std::format("fp8 {} x {} {}", rows, cols, use), mb,
                bench_fp8(gpu, rows, cols, per_input, runs));
        };
        fp8(4096, 8192, 4096, "(43)");
        fp8(32768, 1024, 32768, "(43)");
        fp8(8192, 4096, 1024, "(43)");
        fp8(2048, 4096, 2048, "(86)");
        fp8(4096, 2048, 4096, "(43)");
        fp8(1024, 4096, 1024, "(43)");
        fp8(8192, 1024, 8192, "(21)");
        fp8(512, 4096, 512, "(43)");
        const double expert_mb = 2048.0 * 4096 * (0.5 + 1.0 / 32) / 1e6;
        row("mxfp4 w1 w3 12 x 2048 x 4096 (43)", 12 * expert_mb,
            bench_mxfp4(gpu, 2048, 4096, 12, runs));
        row("mxfp4 w2 6 x 4096 x 2048 (43)", 6 * expert_mb, bench_mxfp4(gpu, 4096, 2048, 6, runs));
    }
    return 0;
}
