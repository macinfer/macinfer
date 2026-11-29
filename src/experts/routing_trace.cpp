#include "experts/routing_trace.hpp"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <numeric>

namespace macinfer::experts {

void rank_guesses(std::span<const float> logits, std::vector<int>& ids,
                  std::vector<float>& probabilities) {
    std::vector<int> order(logits.size());
    std::ranges::iota(order, 0);
    const auto k = std::min<std::size_t>(kTraceGuesses, logits.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                      [&](int a, int b) {
                          const float la = logits[static_cast<std::size_t>(a)];
                          const float lb = logits[static_cast<std::size_t>(b)];
                          return la != lb ? la > lb : a < b;
                      });
    const float top = logits[static_cast<std::size_t>(order[0])];
    double total = 0;
    for (const float l : logits) {
        total += std::exp(static_cast<double>(l - top));
    }
    ids.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k));
    probabilities.clear();
    for (const int id : ids) {
        probabilities.push_back(static_cast<float>(
            std::exp(static_cast<double>(logits[static_cast<std::size_t>(id)] - top)) / total));
    }
}

Result<TraceWriter> TraceWriter::create(const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        return fail(ErrorCode::Io, "cannot create the trace {}", path.string());
    }
    return TraceWriter(std::move(out));
}

Status TraceWriter::write(const TokenRouting& token) {
    // Four significant digits are plenty for a probability, and keep the lines short.
    auto rounded = [](const std::vector<std::vector<float>>& rows) {
        nlohmann::json out = nlohmann::json::array();
        for (const auto& row : rows) {
            nlohmann::json values = nlohmann::json::array();
            for (const float p : row) {
                values.push_back(std::round(static_cast<double>(p) * 1e4) / 1e4);
            }
            out.push_back(std::move(values));
        }
        return out;
    };
    nlohmann::json line = {{"token", token.token},
                           {"prefill", token.prefill},
                           {"experts", token.experts},
                           {"guess1", token.guess1},
                           {"guess1_p", rounded(token.guess1_p)},
                           {"guess2", token.guess2},
                           {"guess2_p", rounded(token.guess2_p)}};
    if (!token.router.empty()) {
        line["router"] = token.router;
        line["router_s"] = rounded(token.router_s);
    }
    out_ << line.dump() << '\n';
    out_.flush(); // a run that stops early still leaves every finished token
    if (!out_) {
        return fail(ErrorCode::Io, "cannot write the trace");
    }
    return {};
}

Result<std::vector<TokenRouting>> read_trace(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        return fail(ErrorCode::NotFound, "cannot open the trace {}", path.string());
    }
    std::vector<TokenRouting> tokens;
    std::size_t number = 0;
    for (std::string text; std::getline(in, text);) {
        ++number;
        if (text.empty()) {
            continue;
        }
        try {
            const auto line = nlohmann::json::parse(text);
            TokenRouting token;
            token.token = line.value("token", static_cast<std::int64_t>(tokens.size()));
            token.prefill = line.value("prefill", false);
            token.experts = line.at("experts").get<std::vector<std::vector<int>>>();
            if (line.contains("guess1")) {
                token.guess1 = line.at("guess1").get<std::vector<std::vector<int>>>();
                token.guess1_p = line.at("guess1_p").get<std::vector<std::vector<float>>>();
            }
            if (line.contains("guess2")) {
                token.guess2 = line.at("guess2").get<std::vector<std::vector<int>>>();
                token.guess2_p = line.at("guess2_p").get<std::vector<std::vector<float>>>();
            }
            if (line.contains("router")) {
                token.router = line.at("router").get<std::vector<std::vector<int>>>();
                token.router_s = line.at("router_s").get<std::vector<std::vector<float>>>();
            }
            tokens.push_back(std::move(token));
        } catch (const nlohmann::json::exception& e) {
            return fail(ErrorCode::InvalidArgument, "{} line {}: {}", path.string(), number,
                        e.what());
        }
    }
    return tokens;
}

} // namespace macinfer::experts
