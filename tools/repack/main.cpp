// macinfer-repack: the one-time repack of a model folder (design doc: Expert streaming,
// "On-disk layout"; milestone 2).
//
//   macinfer-repack <model_dir> [--out <dir>] [--verify-only]
//
// It writes experts.bin, experts.json and fixed.safetensors into <model_dir>/macinfer, or
// into --out, and then reads everything back and compares it byte for byte with the
// checkpoint. --verify-only skips the write and runs only the comparison. The model_type
// of config.json picks the layout: gpt_oss, deepseek_v4 (ADR-046), inkling2_loop (ADR-068),
// qwen4_moe or glm5_next. For inkling2_loop it also writes an index of each expert format
// (ADR-076).
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <print>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "core/file_io.hpp"
#include "core/log.hpp"
#include "core/safetensors.hpp"
#include "experts/repack.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "model/family.hpp"
#include "model/gemma4/config.hpp"
#include "model/gemma4/weights.hpp"
#include "model/glm5_next/config.hpp"
#include "model/glm5_next/weights.hpp"
#include "model/gpt_oss/config.hpp"
#include "model/inkling2/config.hpp"
#include "model/inkling2/weights.hpp"
#include "model/mistral5/config.hpp"
#include "model/mistral5/weights.hpp"
#include "model/qwen4/config.hpp"
#include "model/qwen4/weights.hpp"

namespace {

void print_usage() {
    std::println(stderr, "usage: macinfer-repack <model_dir> [--out <dir>] [--verify-only]");
}

double gigabytes(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1e9;
}

} // namespace

int main(int argc, char** argv) {
    using namespace macinfer;
    // A parent process, for example aistudio, reads the progress lines through a pipe. C stdio
    // holds the output for a pipe until its buffer is full or the program ends. With line
    // buffering, each line goes out when it is printed. This must come before the first print.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::filesystem::path model_dir = argv[1];
    std::filesystem::path out_dir = model_dir / "macinfer";
    bool verify_only = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--verify-only") {
            verify_only = true;
        } else {
            print_usage();
            return 2;
        }
    }

    // The model family decides which tensors hold the experts. Mistral 5 ships params.json rather
    // than config.json.
    const auto family = model_family(model_dir);
    auto text = read_text_file(family == ModelFamily::Mistral5
                                   ? mistral5::Mistral5Config::config_path(model_dir)
                                   : model_dir / "config.json");
    if (!text) {
        std::println(stderr, "error: {}", text.error().describe());
        return 1;
    }
    const auto json = nlohmann::json::parse(*text, nullptr, false);
    const std::string model_type =
        family == ModelFamily::Mistral5
            ? std::string("mistral5")
            : (json.is_object() ? json.value("model_type", std::string{}) : std::string{});
    experts::RepackSpec spec;
    if (model_type == "deepseek_v4") {
        auto config = deepseek_v4::DeepseekV4Config::parse(*text);
        if (!config) {
            std::println(stderr, "error: {}", config.error().describe());
            return 1;
        }
        spec = deepseek_v4::repack_spec(*config);
    } else if (model_type == "qwen4_moe") {
        auto config = qwen4::Qwen4Config::parse(*text);
        if (!config) {
            std::println(stderr, "error: {}", config.error().describe());
            return 1;
        }
        spec = qwen4::repack_spec(*config);
    } else if (model_type == "glm5_next") {
        auto config = glm5_next::Glm5NextConfig::parse(*text);
        if (!config) {
            std::println(stderr, "error: {}", config.error().describe());
            return 1;
        }
        spec = glm5_next::repack_spec(*config);
    } else if (model_type == "gemma4") {
        auto config = gemma4::Gemma4Config::parse(*text);
        if (!config) {
            std::println(stderr, "error: {}", config.error().describe());
            return 1;
        }
        spec = gemma4::repack_spec(*config);
    } else if (model_type == "mistral5") {
        auto config = mistral5::Mistral5Config::parse(*text);
        if (!config) {
            std::println(stderr, "error: {}", config.error().describe());
            return 1;
        }
        spec = mistral5::repack_spec(*config);
    } else if (model_type == "inkling2_loop") {
        auto config = inkling2::Inkling2Config::parse(*text);
        if (!config) {
            std::println(stderr, "error: {}", config.error().describe());
            return 1;
        }
        spec = inkling2::repack_spec(*config);
    } else {
        auto config = gpt_oss::GptOssConfig::parse(*text);
        if (!config) {
            std::println(stderr, "error: {}", config.error().describe());
            return 1;
        }
        spec = gpt_oss::repack_spec(*config);
    }
    auto checkpoint = Checkpoint::open(model_dir);
    if (!checkpoint) {
        std::println(stderr, "error: {}", checkpoint.error().describe());
        return 1;
    }
    const int expert_layers =
        spec.expert_layers.empty() ? spec.num_layers : static_cast<int>(spec.expert_layers.size());
    std::println("{}: {}, {} tensors, {} layers, {} experts per layer", model_dir.string(),
                 model_type, checkpoint->tensor_count(), expert_layers, spec.num_experts);

    const auto progress = [](std::string_view message) { std::println("  {}", message); };
    const auto start = std::chrono::steady_clock::now();

    // Qwen 4 keeps its n-gram table in a file of its own. It goes first: experts.json, the
    // last file of the repack, marks a complete repack.
    if (!verify_only && model_type == "qwen4_moe") {
        if (auto written = qwen4::write_ngram_table(*checkpoint, out_dir); !written) {
            std::println(stderr, "error: {}", written.error().describe());
            return 1;
        }
        std::println("wrote the n-gram table: {}", (out_dir / qwen4::kNgramFile).string());
    }
    if (!verify_only) {
        auto stats = experts::repack(*checkpoint, spec, out_dir, progress);
        if (!stats) {
            std::println(stderr, "error: {}", stats.error().describe());
            return 1;
        }
        std::println("wrote {}: experts {:.2f} GB (+{:.3f} GB alignment), fixed {:.2f} GB in {} "
                     "tensors, {} tensors left out, slot size {} bytes",
                     out_dir.string(), gigabytes(stats->expert_bytes),
                     gigabytes(stats->padding_bytes), gigabytes(stats->fixed_bytes),
                     stats->fixed_tensors, stats->left_out_tensors, stats->slot_size);
    }

    if (auto verified = experts::verify_repack(*checkpoint, spec, out_dir, progress); !verified) {
        std::println(stderr, "verify FAILED: {}", verified.error().describe());
        return 1;
    }
    if (model_type == "qwen4_moe") {
        if (auto verified = qwen4::verify_ngram_table(*checkpoint, out_dir); !verified) {
            std::println(stderr, "verify FAILED: {}", verified.error().describe());
            return 1;
        }
    }
    // Inkling-2-Mini has two expert formats, and the GPU runner keeps a store of each (ADR-076).
    if (model_type == "inkling2_loop") {
        auto written = inkling2::write_format_indexes(out_dir);
        if (!written) {
            std::println(stderr, "error: {}", written.error().describe());
            return 1;
        }
        for (const std::filesystem::path& dir : *written) {
            std::println("index of one expert format: {}", (dir / "experts.json").string());
        }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::println("verify passed: every byte matches the checkpoint ({:.1f} s)", elapsed.count());
    return 0;
}
