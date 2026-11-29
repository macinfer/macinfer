// bench_v4_quality: DeepSeek-V4-Flash's replies to a quality test with right and wrong
// answers (ADR-059), to see whether a change of the routing makes the answers worse, for
// example cache-aware routing (ADR-057). Milestone 9.
//
//   bench_v4_quality <model_dir> <out.jsonl> [--questions FILE] [--cache-bonus B]
//                    [--max-tokens N] [--cache-gb GB] [--first N]
//
// The questions come from bench/prompts/quality.jsonl (`uv run tools/quality.py make`). The
// program opens the runner once, as `macinfer chat` does. Each question gets a new
// conversation in chat mode: the model's state starts again at position 0, and the expert
// cache keeps what it holds, as in a long chat session. The program decodes greedily, up to
// --max-tokens new tokens (default 512), and writes one JSON line per question with the
// reply. `uv run tools/quality.py grade` grades one file, or compares two.
//
// --cache-bonus (default 0, the exact model) sets cache-aware routing. Greedy decoding with
// the exact model gives the same replies on every run; with a bonus, the replies can change
// from run to run (ADR-057). --cache-gb 0 takes the runner's default. --first runs only the
// first N questions.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <print>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "args.hpp"
#include "generate/generation_config.hpp"
#include "generate/session.hpp"
#include "model/deepseek_v4/runner.hpp"
#include "tokenizer/bpe.hpp"

namespace {

using namespace macinfer;

struct Question {
    std::string id;
    std::string prompt;
};

Result<std::vector<Question>> load_questions(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        return fail(ErrorCode::NotFound, "cannot open {}", path.string());
    }
    std::vector<Question> questions;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const auto row = nlohmann::json::parse(line, nullptr, false);
        if (row.is_discarded() || !row.contains("id") || !row.contains("prompt")) {
            return fail(ErrorCode::Format, "{}: line {} is not a question", path.string(),
                        questions.size() + 1);
        }
        questions.push_back({row["id"].get<std::string>(), row["prompt"].get<std::string>()});
    }
    return questions;
}

// The last line of a reply, short, for the progress lines.
std::string last_line(const std::string& text) {
    auto end = text.find_last_not_of(" \n");
    if (end == std::string::npos) {
        return "";
    }
    const auto start = text.rfind('\n', end);
    std::string line = text.substr(start == std::string::npos ? 0 : start + 1,
                                   end - (start == std::string::npos ? 0 : start + 1) + 1);
    return line.size() > 60 ? line.substr(0, 57) + "..." : line;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::println(stderr, "usage: bench_v4_quality <model_dir> <out.jsonl> [--questions FILE] "
                             "[--cache-bonus B] [--max-tokens N] [--cache-gb GB] [--first N]");
        return 2;
    }
    const std::filesystem::path model_dir = argv[1];
    const std::filesystem::path out_path = argv[2];
    std::filesystem::path questions_path =
        std::filesystem::path(MACINFER_SOURCE_DIR) / "bench" / "prompts" / "quality.jsonl";
    double cache_bonus = 0;
    double cache_gb = 0;
    long long max_tokens = 512;
    long long first = 0;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--questions" && has_value) {
            questions_path = argv[++i];
        } else if (arg == "--cache-bonus" && has_value) {
            cache_bonus = bench::parse_double(argv[++i], "--cache-bonus");
        } else if (arg == "--max-tokens" && has_value) {
            max_tokens = bench::parse_int(argv[++i], "--max-tokens");
        } else if (arg == "--cache-gb" && has_value) {
            cache_gb = bench::parse_double(argv[++i], "--cache-gb");
        } else if (arg == "--first" && has_value) {
            first = bench::parse_int(argv[++i], "--first");
        } else {
            std::println(stderr, "error: unknown option {}", arg);
            return 2;
        }
    }

    auto questions = load_questions(questions_path);
    if (!questions) {
        std::println(stderr, "error: {}", questions.error().describe());
        return 1;
    }
    if (first > 0 && static_cast<std::size_t>(first) < questions->size()) {
        questions->resize(static_cast<std::size_t>(first));
    }
    auto tokenizer = tokenizer::BpeTokenizer::load(model_dir / "tokenizer.json");
    if (!tokenizer) {
        std::println(stderr, "error: {}", tokenizer.error().describe());
        return 1;
    }
    auto config = generate::load_generation_config(model_dir / "generation_config.json");
    if (!config) {
        std::println(stderr, "error: {}", config.error().describe());
        return 1;
    }
    deepseek_v4::RunnerOptions runner_options;
    runner_options.max_context = 2048 + max_tokens;
    runner_options.expert_cache_bytes = static_cast<std::uint64_t>(cache_gb * 1e9);
    runner_options.cache_bonus = static_cast<float>(cache_bonus);
    auto runner = deepseek_v4::open_runner(model_dir, runner_options);
    if (!runner) {
        std::println(stderr, "error: {}", runner.error().describe());
        return 1;
    }
    std::println(stderr, "{}", runner->description);
    std::println(stderr, "{} questions, cache bonus {:g}, greedy, up to {} new tokens",
                 questions->size(), cache_bonus, max_tokens);

    std::ofstream out(out_path);
    if (!out) {
        std::println(stderr, "error: cannot write {}", out_path.string());
        return 1;
    }
    generate::SessionOptions options;
    options.chat = true;
    options.format = generate::ChatFormat::DeepseekV4;
    options.thinking = false;         // chat mode, the default of `macinfer chat`
    options.reasoning_effort = "low"; // unused in chat mode, but it must be valid
    options.generate.max_new_tokens = static_cast<int>(max_tokens);
    options.generate.stop_tokens = config->stop_tokens;
    options.generate.sampling = {.temperature = 0.0f, .top_p = 1.0f, .seed = 0};

    const auto start = std::chrono::steady_clock::now();
    int new_tokens = 0;
    double decode_seconds = 0;
    for (std::size_t n = 0; n < questions->size(); ++n) {
        const Question& q = (*questions)[n];
        runner->reset();
        auto result = generate::run_prompt(*tokenizer, runner->step, q.prompt, options);
        if (!result) {
            std::println(stderr, "error: {}: {}", q.id, result.error().describe());
            return 1;
        }
        const auto& stats = result->generation.stats;
        new_tokens += stats.new_tokens;
        decode_seconds += stats.decode_seconds;
        const nlohmann::json row = {
            {"id", q.id},
            {"cache_bonus", cache_bonus},
            {"answer", result->answer},
            {"reasoning", result->reasoning},
            {"prompt_tokens", stats.prompt_tokens},
            {"new_tokens", stats.new_tokens},
            {"prefill_seconds", stats.prefill_seconds},
            {"decode_seconds", stats.decode_seconds},
            {"stop", result->generation.stop == generate::StopReason::StopToken ? "stop token"
                                                                                : "token limit"}};
        out << row.dump() << '\n';
        out.flush();
        std::println(stderr, "{:3d}/{} {:<11} {:4d} tokens, {:5.2f} tokens/s: {}", n + 1,
                     questions->size(), q.id, stats.new_tokens, stats.decode_tokens_per_second(),
                     last_line(result->answer));
    }
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::println(stderr, "{} questions in {:.0f} s; decode {} tokens, {:.2f} tokens/s",
                 questions->size(), wall, new_tokens,
                 decode_seconds > 0
                     ? (new_tokens - static_cast<int>(questions->size())) / decode_seconds
                     : 0.0);
    for (const std::string& note : runner->cache_notes()) {
        std::println(stderr, "{}", note);
    }
    std::println(stderr, "{}", runner->stats());
    return 0;
}
