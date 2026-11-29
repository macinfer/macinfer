// The profile file and its report (design doc: Profiling: "With --profile out.json the
// engine writes one row per token and layer", and a report that "prints each term with
// its time, its share of the token and its limit").
//
// The file holds JSON lines, one JSON object per line, so a run that stops halfway still
// leaves a readable file. The first line describes the run. Then each token adds one row
// per segment of the decode plan and one row for the whole token:
//
//   {"kind":"run","model":"gpt-oss-20b","ram_gb_per_s":307,"ssd_gb_per_s":4.3,...}
//   {"kind":"segment","token":0,"segment":1,"layer":1,"gpu_s":0.00041,...}
//   {"kind":"token","token":0,"token_id":13225,"wall_s":0.0151,"cpu_s":{"sample":2e-05,...}}
//
// The report compares each term of a token with its limit from the performance model:
//
//   term          measured                                  limit
//   gpu compute   GPU time of the segments (timing log)     weight bytes / RAM bandwidth
//   expert wait   acquire() waiting for reads               read bytes / SSD bandwidth
//   hand-off      GPU idle between segments, minus wait     0
//   CPU phases    trace intervals                           none
//
// The term with the largest gap between its time and its limit is the bottleneck. The
// design doc puts this report in a bench/ script; it is C++ here, so that it shares the
// row types with the engine and has unit tests. `macinfer profile-report` prints it.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/error.hpp"
#include "core/trace.hpp"

namespace macinfer::profile {

struct RunInfo {
    std::string model{};
    std::string machine{};
    double ram_gb_per_s =
        0; // the limit for GPU compute: a spec value or a measurement; 0 if unknown
    double ssd_gb_per_s = 0.0; // the limit for expert reads; 0 when nothing streams
    int segments_per_token = 0;
};

// One segment of one token: its GPU work, and the expert hand-off that follows it.
struct SegmentRow {
    std::int64_t token = 0;
    int segment = 0;
    int layer = -1;                 // the layer resolved in the hand-off after it; -1: logits
    double gpu_s = 0;               // GPU time of the segment
    double idle_before_s = 0;       // GPU idle before it: the hand-off before this segment
    std::uint64_t weight_bytes = 0; // from the decode plan
    int hits = 0;                   // the expert hand-off after this segment
    int misses = 0;
    int prefetch_hits = 0;
    double expert_wait_s = 0;
    std::uint64_t read_bytes = 0;
    std::vector<double> kernel_s{}; // GPU time of each step, with --profile only
};

struct TokenRow {
    std::int64_t token = 0;
    std::int32_t token_id = -1;
    double wall_s = 0;        // from the first commit of the token to its sampled ID
    trace::PhaseTotals cpu{}; // CPU phases during this token
};

struct Profile {
    RunInfo run;
    std::vector<SegmentRow> segments;
    std::vector<TokenRow> tokens;
};

class Writer {
public:
    static Result<Writer> create(const std::filesystem::path& path, const RunInfo& run);
    Status write(const SegmentRow& row);
    // Also flushes the file, so the file is complete up to the last token.
    Status write(const TokenRow& row);

private:
    Writer(std::ofstream out, std::filesystem::path path)
        : out_(std::move(out)), path_(std::move(path)) {}
    Status write_line(const std::string& line);

    std::ofstream out_;
    std::filesystem::path path_;
};

Result<Profile> read_profile(const std::filesystem::path& path);

struct Term {
    std::string name;
    double seconds = 0; // per token
    double limit = -1;  // per token; negative when the model gives no limit
};

struct Summary {
    std::int64_t tokens = 0; // token rows counted: with segment rows, those that have some
    double wall_s = 0;       // per token
    std::vector<Term> terms;
    double effective_gb_per_s = 0;          // weight bytes / GPU time, over the whole run
    std::vector<double> miss_rate_by_layer; // misses / lookups; -1 for a layer with none
};

Summary summarize(const Profile& profile);

// The report as text: one line per term with its time, share and limit.
std::string format_report(const Profile& profile, const Summary& summary);

} // namespace macinfer::profile
