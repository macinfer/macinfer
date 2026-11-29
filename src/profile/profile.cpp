#include "profile/profile.hpp"

#include <algorithm>
#include <format>
#include <nlohmann/json.hpp>
#include <set>

namespace macinfer::profile {
namespace {

using nlohmann::json;

trace::Phase phase_at(std::size_t index) {
    return static_cast<trace::Phase>(index);
}

json cpu_to_json(const trace::PhaseTotals& cpu) {
    json out = json::object();
    for (std::size_t i = 0; i < trace::kPhaseCount; ++i) {
        out[std::string(trace::phase_name(phase_at(i)))] = cpu.seconds[i];
    }
    return out;
}

trace::PhaseTotals cpu_from_json(const json& in) {
    trace::PhaseTotals cpu;
    for (std::size_t i = 0; i < trace::kPhaseCount; ++i) {
        cpu.seconds[i] = in.value(std::string(trace::phase_name(phase_at(i))), 0.0);
    }
    return cpu;
}

} // namespace

Result<Writer> Writer::create(const std::filesystem::path& path, const RunInfo& run) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        return fail(ErrorCode::Io, "cannot create the profile {}", path.string());
    }
    Writer writer(std::move(out), path);
    const json line = {{"kind", "run"},
                       {"model", run.model},
                       {"machine", run.machine},
                       {"ram_gb_per_s", run.ram_gb_per_s},
                       {"ssd_gb_per_s", run.ssd_gb_per_s},
                       {"segments_per_token", run.segments_per_token}};
    if (auto ok = writer.write_line(line.dump()); !ok) {
        return forward_error(ok);
    }
    return writer;
}

Status Writer::write_line(const std::string& line) {
    out_ << line << '\n';
    if (!out_) {
        return fail(ErrorCode::Io, "cannot write the profile {}", path_.string());
    }
    return {};
}

Status Writer::write(const SegmentRow& row) {
    const json line = {{"kind", "segment"},
                       {"token", row.token},
                       {"segment", row.segment},
                       {"layer", row.layer},
                       {"gpu_s", row.gpu_s},
                       {"idle_before_s", row.idle_before_s},
                       {"weight_bytes", row.weight_bytes},
                       {"hits", row.hits},
                       {"misses", row.misses},
                       {"prefetch_hits", row.prefetch_hits},
                       {"expert_wait_s", row.expert_wait_s},
                       {"read_bytes", row.read_bytes},
                       {"kernel_s", row.kernel_s}};
    return write_line(line.dump());
}

Status Writer::write(const TokenRow& row) {
    const json line = {{"kind", "token"},
                       {"token", row.token},
                       {"token_id", row.token_id},
                       {"wall_s", row.wall_s},
                       {"cpu_s", cpu_to_json(row.cpu)}};
    if (auto ok = write_line(line.dump()); !ok) {
        return ok;
    }
    out_.flush();
    return {};
}

Result<Profile> read_profile(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        return fail(ErrorCode::NotFound, "no profile at {}", path.string());
    }
    Profile profile;
    bool has_run = false;
    int number = 0;
    for (std::string text; std::getline(in, text);) {
        ++number;
        if (text.empty()) {
            continue;
        }
        const auto line = json::parse(text, nullptr, false);
        if (line.is_discarded() || !line.is_object()) {
            return fail(ErrorCode::Format, "{} line {}: not a JSON object", path.string(), number);
        }
        try {
            const auto kind = line.at("kind").get<std::string>();
            if (kind == "run") {
                profile.run = {line.at("model").get<std::string>(), line.value("machine", ""),
                               line.at("ram_gb_per_s").get<double>(),
                               line.value("ssd_gb_per_s", 0.0),
                               line.value("segments_per_token", 0)};
                has_run = true;
            } else if (kind == "segment") {
                profile.segments.push_back(
                    {line.at("token").get<std::int64_t>(), line.at("segment").get<int>(),
                     line.at("layer").get<int>(), line.at("gpu_s").get<double>(),
                     line.at("idle_before_s").get<double>(),
                     line.at("weight_bytes").get<std::uint64_t>(), line.value("hits", 0),
                     line.value("misses", 0), line.value("prefetch_hits", 0),
                     line.value("expert_wait_s", 0.0), line.value("read_bytes", std::uint64_t{0}),
                     line.value("kernel_s", std::vector<double>{})});
            } else if (kind == "token") {
                profile.tokens.push_back({line.at("token").get<std::int64_t>(),
                                          line.value("token_id", -1),
                                          line.at("wall_s").get<double>(),
                                          cpu_from_json(line.value("cpu_s", json::object()))});
            } else {
                return fail(ErrorCode::Format, "{} line {}: unknown kind \"{}\"", path.string(),
                            number, kind);
            }
        } catch (const json::exception& e) {
            return fail(ErrorCode::Format, "{} line {}: {}", path.string(), number, e.what());
        }
    }
    if (!has_run) {
        return fail(ErrorCode::Format, "{} has no run line", path.string());
    }
    return profile;
}

Summary summarize(const Profile& profile) {
    Summary summary;
    // When the runner wrote segment rows, only the tokens that have them count. The first
    // token comes out of prefill, which has no segment rows, and its time would distort
    // the per-token terms.
    std::set<std::int64_t> with_segments;
    for (const auto& row : profile.segments) {
        with_segments.insert(row.token);
    }
    const auto counts = [&](const TokenRow& row) {
        return with_segments.empty() || with_segments.contains(row.token);
    };
    summary.tokens = std::ranges::count_if(profile.tokens, counts);
    if (summary.tokens == 0) {
        return summary;
    }
    const auto per_token = [&](double total) {
        return total / static_cast<double>(summary.tokens);
    };

    double gpu = 0;
    double idle = 0;
    double wait = 0;
    std::uint64_t weight_bytes = 0;
    std::uint64_t read_bytes = 0;
    int max_layer = -1;
    for (const auto& row : profile.segments) {
        gpu += row.gpu_s;
        idle += row.idle_before_s;
        wait += row.expert_wait_s;
        weight_bytes += row.weight_bytes;
        read_bytes += row.read_bytes;
        max_layer = std::max(max_layer, row.layer);
    }
    double wall = 0;
    trace::PhaseTotals cpu;
    for (const auto& row : profile.tokens) {
        if (!counts(row)) {
            continue;
        }
        wall += row.wall_s;
        for (std::size_t i = 0; i < trace::kPhaseCount; ++i) {
            cpu.seconds[i] += row.cpu.seconds[i];
        }
    }
    summary.wall_s = per_token(wall);

    const double ram = profile.run.ram_gb_per_s * 1e9;
    const double ssd = profile.run.ssd_gb_per_s * 1e9;
    summary.terms.push_back({"gpu compute", per_token(gpu),
                             ram > 0 ? per_token(static_cast<double>(weight_bytes) / ram) : -1});
    summary.terms.push_back({"expert wait", per_token(wait),
                             ssd > 0 ? per_token(static_cast<double>(read_bytes) / ssd) : -1});
    // GPU idle that the expert wait does not explain: encoding, sampling, the hand-off.
    summary.terms.push_back({"hand-off", per_token(std::max(0.0, idle - wait)), 0.0});
    // The CPU phases, except the expert wait: the "expert wait" term above is the same time.
    for (std::size_t i = 0; i < trace::kPhaseCount; ++i) {
        if (phase_at(i) != trace::Phase::ExpertWait) {
            summary.terms.push_back({std::format("cpu {}", trace::phase_name(phase_at(i))),
                                     per_token(cpu.seconds[i]), -1});
        }
    }
    summary.effective_gb_per_s = gpu > 0 ? static_cast<double>(weight_bytes) / gpu / 1e9 : 0;

    std::vector<int> hits(static_cast<std::size_t>(max_layer + 1), 0);
    std::vector<int> misses(hits.size(), 0);
    for (const auto& row : profile.segments) {
        if (row.layer >= 0) {
            hits[static_cast<std::size_t>(row.layer)] += row.hits;
            misses[static_cast<std::size_t>(row.layer)] += row.misses;
        }
    }
    for (std::size_t l = 0; l < hits.size(); ++l) {
        const int lookups = hits[l] + misses[l];
        summary.miss_rate_by_layer.push_back(
            lookups == 0 ? -1.0 : static_cast<double>(misses[l]) / lookups);
    }
    return summary;
}

std::string format_report(const Profile& profile, const Summary& summary) {
    std::string out =
        std::format("{} on {}, {} tokens, {:.2f} ms per token ({:.1f} tokens/s)\n",
                    profile.run.model, profile.run.machine, summary.tokens, summary.wall_s * 1e3,
                    summary.wall_s > 0 ? 1.0 / summary.wall_s : 0.0);
    out += std::format("{:<18} {:>10} {:>7} {:>10} {:>8}\n", "term", "ms/token", "share",
                       "limit ms", "x limit");
    for (const auto& term : summary.terms) {
        const double share = summary.wall_s > 0 ? 100.0 * term.seconds / summary.wall_s : 0.0;
        std::string limit = "-";
        std::string ratio = "-";
        if (term.limit > 0) {
            limit = std::format("{:.3f}", term.limit * 1e3);
            ratio = std::format("{:.2f}", term.seconds / term.limit);
        } else if (term.limit == 0) {
            limit = "0";
        }
        out += std::format("{:<18} {:>10.3f} {:>6.1f}% {:>10} {:>8}\n", term.name,
                           term.seconds * 1e3, share, limit, ratio);
    }
    out += "The CPU phases run while the GPU is idle or busy, so their shares overlap the "
           "terms above.\n";
    if (profile.run.ram_gb_per_s > 0) {
        out += std::format("GPU compute reached {:.1f} GB/s, {:.0f}% of {:.0f} GB/s\n",
                           summary.effective_gb_per_s,
                           100.0 * summary.effective_gb_per_s / profile.run.ram_gb_per_s,
                           profile.run.ram_gb_per_s);
    } else {
        out += std::format("GPU compute reached {:.1f} GB/s; the RAM bandwidth is unknown\n",
                           summary.effective_gb_per_s);
    }
    std::string rates;
    for (const double rate : summary.miss_rate_by_layer) {
        rates += rate < 0 ? " -" : std::format(" {:.0f}%", 100.0 * rate);
    }
    if (!rates.empty()) {
        out += "miss rate by layer:" + rates + "\n";
    }
    return out;
}

} // namespace macinfer::profile
