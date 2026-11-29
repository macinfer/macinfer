// bench_v4_dspark: how often the DSpark drafter of DeepSeek-V4-Flash guesses the main model's
// next tokens (ADR-063), before speculative decoding gets built (ADR-041). Milestone 9.
//
//   bench_v4_dspark record <model_dir> <out_dir> [--prompts FILE] [--tokens N]
//                          [--cache-bonus B] [--cache-gb GB] [--first N] [--ffn-inputs]
//   bench_v4_dspark draft <model_dir> <record_dir> <out.jsonl> [--first N]
//
// The drafter needs the main model's state at every position, and it runs on the CPU. The
// main model and the drafter's 4 GB do not fit next to each other in 24 GB, so the bench works
// in two steps.
//
// record runs the main model on the GPU, as `macinfer chat` does: each prompt of --prompts
// (default bench/prompts/dspark.jsonl) is one user message in chat mode, in a new
// conversation. It reads the prompt token by token and decodes greedily up to --tokens new
// tokens (default 400) or the end token. --cache-bonus (default 0.32, the default of chat)
// sets cache-aware routing (ADR-057). At each position it keeps the drafter's input, the mean
// streams of the target layers (dspark_main_hidden), and the 16 most likely next tokens with
// their probabilities at temperature 1. It writes per prompt <out_dir>/<id>.safetensors, one
// line of <out_dir>/index.jsonl, and the routing of every token to <out_dir>/trace.jsonl
// (experts/routing_trace.hpp), the prompt tokens included. --ffn-inputs also keeps each
// layer's router input at each position ("ffn_inputs", [positions][layers][hidden], 704 KB per
// position for V4-Flash), for research on the expert guesses of the prefetch.
//
// draft runs the drafter on the record. It observes each position in order and drafts a block
// after each position from the last prompt token on, with the main model's next token. A draft
// is right when it equals the token that the main model decoded at its position. Greedy
// speculative decoding accepts the drafts up to the first wrong one, so the number of right
// drafts before the first wrong one is the accepted count. It writes one JSON line per block
// with the drafts, the main model's tokens, the accepted count, the confidence values and each
// stage's experts, and prints the acceptance per block length. `tools/dspark.py` reads both
// outputs.
//
// The drafter decodes its dense weights to float32 (dspark.hpp) and reads its routed experts
// from the checkpoint's own files, not from the repack.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <print>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "args.hpp"
#include "core/safetensors.hpp"
#include "model/deepseek_v4/config.hpp"
#include "model/deepseek_v4/dspark.hpp"
#include "model/deepseek_v4/gpu_runner.hpp"
#include "model/deepseek_v4/weights.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"
#include "tokenizer/deepseek_chat.hpp"

namespace {

using namespace macinfer;

// The most likely next tokens that record keeps per position.
constexpr std::size_t kTop = 16;

struct Prompt {
    std::string id;
    std::string kind;
    std::string text;
};

Result<std::vector<Prompt>> load_prompts(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        return fail(ErrorCode::NotFound, "cannot open {}", path.string());
    }
    std::vector<Prompt> prompts;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const auto row = nlohmann::json::parse(line, nullptr, false);
        if (row.is_discarded() || !row.contains("id") || !row.contains("prompt")) {
            return fail(ErrorCode::Format, "{}: line {} is not a prompt", path.string(),
                        prompts.size() + 1);
        }
        prompts.push_back({row["id"].get<std::string>(), row.value("kind", ""),
                           row["prompt"].get<std::string>()});
    }
    return prompts;
}

std::int32_t argmax(std::span<const float> logits) {
    return static_cast<std::int32_t>(std::ranges::max_element(logits) - logits.begin());
}

// The kTop most likely tokens of a softmax at temperature 1, most likely first.
void top_tokens(std::span<const float> logits, std::span<std::int32_t> ids,
                std::span<float> probs) {
    const float best = *std::ranges::max_element(logits);
    double sum = 0;
    for (const float value : logits) {
        sum += std::exp(static_cast<double>(value - best));
    }
    std::vector<std::int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(kTop), order.end(),
                      [&](std::int32_t a, std::int32_t b) {
                          return logits[static_cast<std::size_t>(a)] >
                                 logits[static_cast<std::size_t>(b)];
                      });
    for (std::size_t i = 0; i < kTop; ++i) {
        ids[i] = order[i];
        probs[i] = static_cast<float>(
            std::exp(static_cast<double>(logits[static_cast<std::size_t>(order[i])] - best)) / sum);
    }
}

template <class T> std::span<const std::byte> bytes_of(const std::vector<T>& values) {
    return std::as_bytes(std::span(values));
}

int record(int argc, char** argv) {
    if (argc < 4) {
        std::println(stderr, "usage: bench_v4_dspark record <model_dir> <out_dir> [--prompts FILE] "
                             "[--tokens N] [--cache-bonus B] [--cache-gb GB] [--first N]");
        return 2;
    }
    const std::filesystem::path model_dir = argv[2];
    const std::filesystem::path out_dir = argv[3];
    std::filesystem::path prompts_path =
        std::filesystem::path(MACINFER_SOURCE_DIR) / "bench" / "prompts" / "dspark.jsonl";
    long long max_tokens = 400;
    double cache_bonus = 0.32;
    double cache_gb = 0;
    long long first = 0;
    bool ffn_inputs = false;
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--prompts" && has_value) {
            prompts_path = argv[++i];
        } else if (arg == "--tokens" && has_value) {
            max_tokens = bench::parse_int(argv[++i], "--tokens");
        } else if (arg == "--cache-bonus" && has_value) {
            cache_bonus = bench::parse_double(argv[++i], "--cache-bonus");
        } else if (arg == "--cache-gb" && has_value) {
            cache_gb = bench::parse_double(argv[++i], "--cache-gb");
        } else if (arg == "--first" && has_value) {
            first = bench::parse_int(argv[++i], "--first");
        } else if (arg == "--ffn-inputs") {
            ffn_inputs = true;
        } else {
            std::println(stderr, "error: unknown option {}", arg);
            return 2;
        }
    }
    auto prompts = load_prompts(prompts_path);
    if (!prompts) {
        std::println(stderr, "error: {}", prompts.error().describe());
        return 1;
    }
    if (first > 0 && static_cast<std::size_t>(first) < prompts->size()) {
        prompts->resize(static_cast<std::size_t>(first));
    }
    auto config = deepseek_v4::DeepseekV4Config::load(model_dir / "config.json");
    auto tokenizer = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
    if (!config || !tokenizer) {
        std::println(stderr, "error: {}",
                     (!config ? config.error() : tokenizer.error()).describe());
        return 1;
    }
    if (config->dspark.stages == 0) {
        std::println(stderr, "error: the config has no DSpark stages");
        return 1;
    }
    const std::int32_t end_token = tokenizer->token_id(tokenizer::kDeepseekEos).value_or(-1);
    std::filesystem::create_directories(out_dir);

    deepseek_v4::GpuRunnerOptions options;
    options.max_context = 4096;
    options.expert_cache_bytes = static_cast<std::uint64_t>(cache_gb * 1e9);
    options.cache_bonus = static_cast<float>(cache_bonus);
    // The drafter needs the streams after the target layers at every position, the prompt's
    // too. A prompt pass keeps only its last token's, so the prompt goes token by token.
    options.keep_layer_streams = true;
    options.keep_ffn_inputs = ffn_inputs;
    options.prompt_pass_tokens = 1;
    options.trace = out_dir / "trace.jsonl";
    auto runner = deepseek_v4::GpuRunner::create(*config, model_dir / "macinfer", options);
    if (!runner) {
        std::println(stderr, "error: {}", runner.error().describe());
        return 1;
    }
    auto& r = **runner;
    std::println(stderr, "{} prompts, cache bonus {:g}, greedy, up to {} new tokens",
                 prompts->size(), cache_bonus, max_tokens);

    const auto width =
        config->dspark.target_layers.size() * static_cast<std::size_t>(config->hidden_size);
    std::vector<float> logits(static_cast<std::size_t>(config->vocab_size));
    std::ofstream index(out_dir / "index.jsonl");
    for (const Prompt& prompt : *prompts) {
        const std::vector<tokenizer::ChatMessage> messages{
            {tokenizer::ChatMessage::Role::User, prompt.text, ""}};
        auto text = tokenizer::render_deepseek_v4(messages, {});
        auto encoded = text ? tokenizer->encode(*text, /*allow_special=*/true)
                            : Result<std::vector<std::int32_t>>(std::unexpected(text.error()));
        if (!encoded) {
            std::println(stderr, "error: {}: {}", prompt.id, encoded.error().describe());
            return 1;
        }
        r.reset();
        // ids: every token that the model read, then its last next token. hidden, top_ids
        // and top_probs: one row per token that the model read.
        std::vector<std::int32_t> ids;
        std::vector<float> hidden;
        std::vector<std::int32_t> top_ids;
        std::vector<float> top_probs;
        std::vector<float> inputs;
        const auto keep = [&](std::int32_t token) {
            inputs.insert(inputs.end(), r.ffn_inputs().begin(), r.ffn_inputs().end());
            ids.push_back(token);
            hidden.resize(hidden.size() + width);
            deepseek_v4::dspark_main_hidden(*config, r.layer_streams(),
                                            std::span(hidden).last(width));
            top_ids.resize(top_ids.size() + kTop);
            top_probs.resize(top_probs.size() + kTop);
            top_tokens(logits, std::span(top_ids).last(kTop), std::span(top_probs).last(kTop));
        };
        for (const std::int32_t token : *encoded) {
            if (auto read = r.prompt(std::span(&token, 1), logits); !read) {
                std::println(stderr, "error: {}: {}", prompt.id, read.error().describe());
                return 1;
            }
            keep(token);
        }
        const auto decode_start = std::chrono::steady_clock::now();
        std::int32_t next = argmax(logits);
        long long generated = 1;
        while (next != end_token && generated < max_tokens) {
            if (auto step = r.forward(next, logits); !step) {
                std::println(stderr, "error: {}: {}", prompt.id, step.error().describe());
                return 1;
            }
            keep(next);
            next = argmax(logits);
            generated += 1;
        }
        ids.push_back(next);
        const double decode_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_start).count();

        const auto positions = static_cast<std::int64_t>(ids.size() - 1);
        std::vector<TensorSource> sources{
            tensor_from_bytes("ids", DType::I32, {positions + 1}, bytes_of(ids)),
            tensor_from_bytes("hidden", DType::F32, {positions, static_cast<std::int64_t>(width)},
                              bytes_of(hidden)),
            tensor_from_bytes("top_ids", DType::I32, {positions, static_cast<std::int64_t>(kTop)},
                              bytes_of(top_ids)),
            tensor_from_bytes("top_probs", DType::F32, {positions, static_cast<std::int64_t>(kTop)},
                              bytes_of(top_probs)),
        };
        if (ffn_inputs) {
            sources.push_back(tensor_from_bytes(
                "ffn_inputs", DType::F32,
                {positions, config->num_layers, static_cast<std::int64_t>(config->hidden_size)},
                bytes_of(inputs)));
        }
        const Metadata metadata{{"prompt_tokens", std::to_string(encoded->size())}};
        if (auto written =
                write_safetensors(out_dir / (prompt.id + ".safetensors"), sources, metadata);
            !written) {
            std::println(stderr, "error: {}", written.error().describe());
            return 1;
        }
        const auto answer = tokenizer->decode(std::span(ids).subspan(encoded->size())).value_or("");
        const nlohmann::json row = {{"id", prompt.id},
                                    {"kind", prompt.kind},
                                    {"prompt_tokens", encoded->size()},
                                    {"positions", positions},
                                    {"new_tokens", generated},
                                    {"stop", next == end_token ? "end token" : "token limit"},
                                    {"cache_bonus", cache_bonus},
                                    {"decode_seconds", decode_s},
                                    {"answer", answer}};
        index << row.dump() << '\n';
        index.flush();
        std::println(stderr, "{:<20} {:4} prompt tokens, {:4} new tokens, {:5.2f} tokens/s",
                     prompt.id, encoded->size(), generated,
                     static_cast<double>(generated - 1) / decode_s);
    }
    return 0;
}

int draft(int argc, char** argv) {
    if (argc < 5) {
        std::println(
            stderr,
            "usage: bench_v4_dspark draft <model_dir> <record_dir> <out.jsonl> [--first N]");
        return 2;
    }
    const std::filesystem::path model_dir = argv[2];
    const std::filesystem::path record_dir = argv[3];
    const std::filesystem::path out_path = argv[4];
    long long first = 0;
    for (int i = 5; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--first" && i + 1 < argc) {
            first = bench::parse_int(argv[++i], "--first");
        } else {
            std::println(stderr, "error: unknown option {}", arg);
            return 2;
        }
    }
    auto config = deepseek_v4::DeepseekV4Config::load(model_dir / "config.json");
    if (!config) {
        std::println(stderr, "error: {}", config.error().describe());
        return 1;
    }
    auto checkpoint = Checkpoint::open(model_dir);
    if (!checkpoint) {
        std::println(stderr, "error: {}", checkpoint.error().describe());
        return 1;
    }
    const auto load_start = std::chrono::steady_clock::now();
    const deepseek_v4::TensorLookup lookup = deepseek_v4::lookup_in(*checkpoint);
    deepseek_v4::FileMaps maps;
    auto weights = deepseek_v4::DsparkWeightStore::load(lookup, *config, &maps);
    if (!weights) {
        std::println(stderr, "error: {}", weights.error().describe());
        return 1;
    }
    auto drafter = deepseek_v4::DsparkDrafter::create(*config, weights->weights(), lookup);
    if (!drafter) {
        std::println(stderr, "error: {}", drafter.error().describe());
        return 1;
    }
    std::println(
        stderr, "drafter ready in {:.1f} s",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count());

    std::vector<nlohmann::json> rows;
    {
        std::ifstream index(record_dir / "index.jsonl");
        std::string line;
        while (std::getline(index, line)) {
            if (!line.empty()) {
                rows.push_back(nlohmann::json::parse(line));
            }
        }
    }
    if (first > 0 && static_cast<std::size_t>(first) < rows.size()) {
        rows.resize(static_cast<std::size_t>(first));
    }
    const auto block = static_cast<std::size_t>(config->dspark.block_size);
    const auto width =
        config->dspark.target_layers.size() * static_cast<std::size_t>(config->hidden_size);
    std::ofstream out(out_path);
    // accepted[a]: the blocks with a accepted drafts, of those with all block_size answers.
    std::vector<std::uint64_t> accepted(block + 1, 0);
    double draft_seconds = 0;
    std::uint64_t drafts = 0;
    for (const nlohmann::json& row : rows) {
        const auto id = row["id"].get<std::string>();
        auto file = SafetensorsFile::open(record_dir / (id + ".safetensors"));
        if (!file) {
            std::println(stderr, "error: {}", file.error().describe());
            return 1;
        }
        const auto read = [&](const char* name) { return file->read_all(*file->find(name)); };
        auto id_bytes = read("ids");
        auto hidden_bytes = read("hidden");
        if (!id_bytes || !hidden_bytes) {
            std::println(stderr, "error: {}: the record has no ids or hidden", id);
            return 1;
        }
        std::vector<std::int32_t> ids(id_bytes->size() / 4);
        std::memcpy(ids.data(), id_bytes->data(), id_bytes->size());
        std::vector<float> hidden(hidden_bytes->size() / 4);
        std::memcpy(hidden.data(), hidden_bytes->data(), hidden_bytes->size());
        const std::size_t prompt_tokens = std::stoul(file->metadata().at("prompt_tokens"));
        const std::size_t positions = ids.size() - 1;

        drafter->reset();
        std::vector<std::uint64_t> local(block + 1, 0);
        for (std::size_t p = 0; p < positions; ++p) {
            if (auto seen = drafter->observe(std::span(hidden).subspan(p * width, width),
                                             static_cast<std::int64_t>(p));
                !seen) {
                std::println(stderr, "error: {}", seen.error().describe());
                return 1;
            }
            // The drafts of positions p + 2 ... need the main model's token there.
            if (p + 1 < prompt_tokens || p + 2 > positions) {
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            auto result = drafter->draft(ids[p + 1]);
            draft_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            drafts += 1;
            if (!result) {
                std::println(stderr, "error: {}", result.error().describe());
                return 1;
            }
            const std::size_t known = std::min(block, positions - p - 1);
            const std::vector<std::int32_t> truth(ids.begin() + static_cast<std::ptrdiff_t>(p + 2),
                                                  ids.begin() +
                                                      static_cast<std::ptrdiff_t>(p + 2 + known));
            std::size_t right = 0;
            while (right < known && result->tokens[right] == truth[right]) {
                ++right;
            }
            if (known == block) {
                accepted[right] += 1;
                local[right] += 1;
            }
            const nlohmann::json line = {{"id", id},
                                         {"kind", row.value("kind", "")},
                                         {"position", p},
                                         {"prompt_tokens", prompt_tokens},
                                         {"next", ids[p + 1]},
                                         {"drafts", result->tokens},
                                         {"truth", truth},
                                         {"accepted", right},
                                         {"confidence", result->confidence},
                                         {"experts", result->experts}};
            out << line.dump() << '\n';
        }
        out.flush();
        const std::uint64_t blocks = std::accumulate(local.begin(), local.end(), std::uint64_t{0});
        double mean = 0;
        for (std::size_t a = 0; a <= block; ++a) {
            mean += static_cast<double>(a * local[a]);
        }
        std::println(stderr, "{:<20} {:4} blocks, {:.2f} accepted drafts per block", id, blocks,
                     blocks > 0 ? mean / static_cast<double>(blocks) : 0.0);
    }

    // With a block of d drafts, a step accepts min(a, d) of them and adds the main model's own
    // token: 1 + E[min(a, d)] tokens per verify pass.
    const std::uint64_t blocks =
        std::accumulate(accepted.begin(), accepted.end(), std::uint64_t{0});
    std::println("{} blocks, drafter {:.0f} ms per block", blocks,
                 drafts > 0 ? 1000 * draft_seconds / static_cast<double>(drafts) : 0.0);
    std::print("accepted drafts per block:");
    for (std::size_t a = 0; a <= block; ++a) {
        std::print(" {}: {:.1f}%", a,
                   100.0 * static_cast<double>(accepted[a]) / static_cast<double>(blocks));
    }
    std::println("");
    for (std::size_t d = 1; d <= block; ++d) {
        double mean = 0;
        for (std::size_t a = 0; a <= block; ++a) {
            mean += static_cast<double>(std::min(a, d) * accepted[a]);
        }
        std::println("  {} drafts: {:.2f} tokens per verify pass", d,
                     1.0 + mean / static_cast<double>(blocks));
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "record") {
        return record(argc, argv);
    }
    if (mode == "draft") {
        return draft(argc, argv);
    }
    std::println(stderr, "usage: bench_v4_dspark record|draft ... (see bench/v4_dspark.cpp)");
    return 2;
}
