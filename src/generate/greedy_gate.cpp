#include "generate/greedy_gate.hpp"

#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>

#include "generate/session.hpp"
#include "sampler/sampler.hpp"

namespace macinfer::generate {

GreedyStep top_two(std::span<const float> logits) {
    const std::int32_t best = sampler::argmax(logits);
    std::int32_t second = -1;
    float second_value = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float value = logits[i];
        if (static_cast<std::int32_t>(i) == best || std::isnan(value)) {
            continue;
        }
        if (second < 0 || value > second_value) {
            second = static_cast<std::int32_t>(i);
            second_value = value;
        }
    }
    if (best < 0 || second < 0) {
        // One token, or only NaN values: no second token can win, so there is no tie.
        return {.token = best, .runner_up = best, .gap = std::numeric_limits<float>::infinity()};
    }
    return {.token = best,
            .runner_up = second,
            .gap = logits[static_cast<std::size_t>(best)] - second_value};
}

Result<GreedyCase> record_greedy(const tokenizer::BpeTokenizer& tokenizer, const ModelStep& model,
                                 const GreedyCase& input, int max_new_tokens,
                                 std::span<const std::int32_t> stop_tokens) {
    // Each model call returns the logits that pick the next token, so one call gives one
    // step. The wrapper reads the logits before the sampler does.
    std::vector<GreedyStep> steps;
    const ModelStep recording =
        [&](std::span<const std::int32_t> tokens) -> Result<std::span<const float>> {
        auto logits = model(tokens);
        if (logits) {
            steps.push_back(top_two(*logits));
        }
        return logits;
    };
    SessionOptions options;
    options.chat = true;
    options.reasoning_effort = input.effort;
    options.current_date = input.date;
    options.generate.max_new_tokens = max_new_tokens;
    options.generate.stop_tokens.assign(stop_tokens.begin(), stop_tokens.end());
    options.generate.sampling.temperature = 0.0f;
    auto result = run_prompt(tokenizer, recording, input.prompt, options);
    if (!result) {
        return forward_error(result, std::format("greedy run of \"{}\"", input.name));
    }

    // The sampler and top_two() use the same rule, so they must pick the same tokens.
    const auto& tokens = result->generation.tokens;
    if (tokens.size() != steps.size()) {
        return fail(ErrorCode::InvalidArgument, "\"{}\": {} new tokens but {} model calls",
                    input.name, tokens.size(), steps.size());
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] != steps[i].token) {
            return fail(ErrorCode::InvalidArgument,
                        "\"{}\", token {}: the sampler picked {}, the highest logit is {}",
                        input.name, i, tokens[i], steps[i].token);
        }
    }
    GreedyCase out = input;
    out.prompt_ids = std::move(result->prompt_ids);
    out.steps = std::move(steps);
    return out;
}

GreedyVerdict compare_greedy(const GreedyCase& golden, std::span<const GreedyStep> run,
                             std::size_t count, float near_tie) {
    GreedyVerdict verdict;
    verdict.compared = std::min(count, golden.steps.size());
    for (std::size_t i = 0; i < verdict.compared; ++i) {
        if (i >= run.size()) {
            verdict.message = std::format("the run ended after {} tokens", run.size());
            return verdict;
        }
        const GreedyStep& want = golden.steps[i];
        const std::int32_t got = run[i].token;
        if (got == want.token) {
            ++verdict.matched;
            continue;
        }
        const bool near = want.gap < near_tie && got == want.runner_up;
        verdict.split = near;
        verdict.pass = near;
        verdict.message = std::format(
            "token {}: the run wrote {}, the reference wrote {} with a gap of {} over {}{}", i, got,
            want.token, want.gap, want.runner_up,
            near ? ", a near tie" : std::format(" (near-tie limit {})", near_tie));
        return verdict;
    }
    verdict.pass = true;
    return verdict;
}

namespace {

// A required field of the right type, or a Format error that names the line.
template <class T>
Result<T> field(const nlohmann::json& line, const char* key, std::size_t number,
                const std::filesystem::path& path) {
    const auto it = line.find(key);
    if (it == line.end()) {
        return fail(ErrorCode::Format, "{}, line {}: no \"{}\"", path.string(), number, key);
    }
    try {
        return it->get<T>();
    } catch (const nlohmann::json::exception&) {
        return fail(ErrorCode::Format, "{}, line {}: \"{}\" has the wrong type", path.string(),
                    number, key);
    }
}

} // namespace

Result<std::vector<GreedyCase>> read_greedy_cases(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        return fail(ErrorCode::NotFound, "cannot open {}", path.string());
    }
    std::vector<GreedyCase> cases;
    std::size_t number = 0;
    for (std::string text; std::getline(in, text);) {
        ++number;
        if (text.empty()) {
            continue;
        }
        const auto line = nlohmann::json::parse(text, nullptr, false);
        if (!line.is_object()) {
            return fail(ErrorCode::Format, "{}, line {}: not a JSON object", path.string(), number);
        }
        GreedyCase c;
        auto name = field<std::string>(line, "name", number, path);
        if (!name) {
            return forward_error(name);
        }
        auto prompt = field<std::string>(line, "prompt", number, path);
        if (!prompt) {
            return forward_error(prompt);
        }
        c.name = std::move(*name);
        c.prompt = std::move(*prompt);
        c.effort = line.value("effort", c.effort);
        c.date = line.value("date", c.date);
        // A file of prompts stops here. A golden file has the four lists.
        if (!line.contains("tokens")) {
            cases.push_back(std::move(c));
            continue;
        }
        using Ids = std::vector<std::int32_t>;
        auto ids = field<Ids>(line, "prompt_ids", number, path);
        auto tokens = field<Ids>(line, "tokens", number, path);
        auto runner_up = field<Ids>(line, "runner_up", number, path);
        for (const Result<Ids>* list : {&ids, &tokens, &runner_up}) {
            if (!*list) {
                return forward_error(*list);
            }
        }
        auto gaps = field<std::vector<float>>(line, "gaps", number, path);
        if (!gaps) {
            return forward_error(gaps);
        }
        if (runner_up->size() != tokens->size() || gaps->size() != tokens->size()) {
            return fail(ErrorCode::Format,
                        "{}, line {}: tokens, runner_up and gaps differ in "
                        "length",
                        path.string(), number);
        }
        c.prompt_ids = std::move(*ids);
        for (std::size_t i = 0; i < tokens->size(); ++i) {
            c.steps.push_back({(*tokens)[i], (*runner_up)[i], (*gaps)[i]});
        }
        cases.push_back(std::move(c));
    }
    return cases;
}

Status write_greedy_cases(const std::filesystem::path& path, std::span<const GreedyCase> cases) {
    std::ofstream out(path);
    if (!out) {
        return fail(ErrorCode::Io, "cannot write {}", path.string());
    }
    for (const GreedyCase& c : cases) {
        nlohmann::json tokens = nlohmann::json::array();
        nlohmann::json runner_up = nlohmann::json::array();
        nlohmann::json gaps = nlohmann::json::array();
        for (const GreedyStep& step : c.steps) {
            tokens.push_back(step.token);
            runner_up.push_back(step.runner_up);
            gaps.push_back(step.gap);
        }
        const nlohmann::json line = {{"name", c.name},
                                     {"prompt", c.prompt},
                                     {"effort", c.effort},
                                     {"date", c.date},
                                     {"prompt_ids", c.prompt_ids},
                                     {"tokens", tokens},
                                     {"runner_up", runner_up},
                                     {"gaps", gaps}};
        out << line.dump() << '\n';
    }
    if (!out) {
        return fail(ErrorCode::Io, "cannot write {}", path.string());
    }
    return {};
}

} // namespace macinfer::generate
