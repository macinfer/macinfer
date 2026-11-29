#include "generate/generate.hpp"

#include <algorithm>
#include <array>
#include <chrono>

#include "core/trace.hpp"

namespace macinfer::generate {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

} // namespace

double GenerateStats::prefill_tokens_per_second() const {
    return prefill_seconds > 0 ? prompt_tokens / prefill_seconds : 0.0;
}

double GenerateStats::decode_tokens_per_second() const {
    return decode_seconds > 0 && new_tokens > 1 ? (new_tokens - 1) / decode_seconds : 0.0;
}

Result<GenerateResult> generate(const ModelStep& model, std::span<const std::int32_t> prompt,
                                const GenerateOptions& options, const OnToken& on_token) {
    if (prompt.empty()) {
        return fail(ErrorCode::InvalidArgument, "the prompt has no tokens");
    }
    if (options.max_new_tokens < 0) {
        return fail(ErrorCode::InvalidArgument, "max_new_tokens is {}", options.max_new_tokens);
    }
    GenerateResult result;
    result.stats.prompt_tokens = static_cast<int>(prompt.size());
    if (options.max_new_tokens == 0) {
        return result;
    }
    result.tokens.reserve(static_cast<std::size_t>(options.max_new_tokens));
    sampler::Sampler sampler(options.sampling);

    // The first call reads the whole prompt; each later call reads the one token before it.
    std::span<const std::int32_t> input = prompt;
    std::array<std::int32_t, 1> last{};
    while (true) {
        const auto start = Clock::now();
        auto logits = model(input);
        if (!logits) {
            return forward_error(logits, "model step");
        }
        auto token = [&] {
            const trace::Interval sampling(trace::Phase::Sample);
            return sampler.sample(*logits);
        }();
        if (!token) {
            return forward_error(token, "sampler");
        }
        if (result.tokens.empty()) {
            result.stats.prefill_seconds = seconds_since(start);
        } else {
            result.stats.decode_seconds += seconds_since(start);
        }
        result.tokens.push_back(*token);
        result.stats.new_tokens = static_cast<int>(result.tokens.size());

        if (on_token && !on_token(*token)) {
            result.stop = StopReason::Caller;
            return result;
        }
        if (std::ranges::contains(options.stop_tokens, *token)) {
            result.stop = StopReason::StopToken;
            return result;
        }
        if (result.stats.new_tokens >= options.max_new_tokens) {
            result.stop = StopReason::MaxTokens;
            return result;
        }
        last[0] = *token;
        input = last;
    }
}

} // namespace macinfer::generate
