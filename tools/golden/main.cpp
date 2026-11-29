// macinfer-golden: writes the golden tokens of the greedy gate (design doc: Correctness and
// testing, "Greedy generation"; generate/greedy_gate.hpp).
//
//   macinfer-golden <model_dir> --prompts <file> --out <file> [--max-tokens N]
//
// The prompts file holds one JSON object per line, with a name and a user message, and
// optionally the reasoning effort and the date of the harmony system message. For each
// prompt the tool runs the CPU runner greedily from an empty KV cache and writes the new
// tokens, with the second-best token and the logit gap of each step. The CPU runner is the
// reference: it matches transformers on the whole model (ADR-014), and it computes the same
// bits on every Mac (ADR-015). Its prompt passes give the same bits as one token per pass
// (ADR-016), so the tool uses them.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include "generate/generation_config.hpp"
#include "generate/greedy_gate.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "model/gpt_oss/cpu_runner.hpp"
#include "tokenizer/bpe.hpp"

namespace {

void print_usage() {
    std::println(stderr, "usage: macinfer-golden <model_dir> --prompts <file> --out <file> "
                         "[--max-tokens N]");
}

int report(const macinfer::Error& error) {
    std::println(stderr, "error: {}", error.describe());
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    using namespace macinfer;
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::filesystem::path model_dir = argv[1];
    std::filesystem::path prompts_path;
    std::filesystem::path out_path;
    int max_tokens = 64; // the design doc's gate compares the first 64 tokens
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--prompts" && has_value) {
            prompts_path = argv[++i];
        } else if (arg == "--out" && has_value) {
            out_path = argv[++i];
        } else if (arg == "--max-tokens" && has_value) {
            const std::string_view value = argv[++i];
            const auto parsed =
                std::from_chars(value.data(), value.data() + value.size(), max_tokens);
            if (parsed.ec != std::errc{} || max_tokens < 1) {
                std::println(stderr, "error: --max-tokens needs a whole number above 0");
                return 2;
            }
        } else {
            print_usage();
            return 2;
        }
    }
    if (prompts_path.empty() || out_path.empty()) {
        print_usage();
        return 2;
    }

    auto prompts = generate::read_greedy_cases(prompts_path);
    if (!prompts) {
        return report(prompts.error());
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
    if (!tokenizer) {
        return report(tokenizer.error());
    }
    auto generation_config = generate::load_generation_config(model_dir / "generation_config.json");
    if (!generation_config) {
        return report(generation_config.error());
    }

    const metal::ScopedPool pool;
    auto device = metal::Device::create_default();
    if (!device) {
        return report(device.error());
    }
    auto runner = gpt_oss::CpuRunner::open(*device, model_dir, {});
    if (!runner) {
        return report(runner.error());
    }
    const generate::ModelStep step = [&runner](std::span<const std::int32_t> tokens) {
        return (*runner)->step(tokens);
    };

    std::vector<generate::GreedyCase> golden;
    for (const generate::GreedyCase& input : *prompts) {
        (*runner)->reset();
        const auto start = std::chrono::steady_clock::now();
        auto run = generate::record_greedy(*tokenizer, step, input, max_tokens,
                                           generation_config->stop_tokens);
        if (!run) {
            return report(run.error());
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        // The smallest gap shows how close this prompt came to a near tie.
        const auto closest = std::ranges::min_element(
            run->steps, {}, [](const generate::GreedyStep& s) { return s.gap; });
        std::println(stderr,
                     "{}: {} prompt tokens, {} new tokens in {:.1f} s, smallest gap {:.5f} "
                     "at token {}",
                     run->name, run->prompt_ids.size(), run->steps.size(), seconds,
                     closest == run->steps.end() ? 0.0f : closest->gap,
                     closest - run->steps.begin());
        golden.push_back(std::move(*run));
    }
    if (auto written = generate::write_greedy_cases(out_path, golden); !written) {
        return report(written.error());
    }
    std::println(stderr, "wrote {} golden runs to {}", golden.size(), out_path.string());
    return 0;
}
