// Tests for the profile file and its report: a file round trip, the terms and limits of the
// summary on known numbers, and the errors of the reader.
#include <gtest/gtest.h>

#include <fstream>

#include "profile/profile.hpp"
#include "test_support.hpp"

namespace macinfer::profile {
namespace {

// Two tokens of three segments: two layers with an expert hand-off, then the logits.
Profile known_profile() {
    Profile profile;
    profile.run = {.model = "test model",
                   .machine = "test Mac",
                   .ram_gb_per_s = 100.0,
                   .ssd_gb_per_s = 5.0,
                   .segments_per_token = 3};
    for (std::int64_t token = 0; token < 2; ++token) {
        profile.segments.push_back({.token = token,
                                    .segment = 0,
                                    .layer = 0,
                                    .gpu_s = 1e-3,
                                    .idle_before_s = 0,
                                    .weight_bytes = 50'000'000,
                                    .hits = 3,
                                    .misses = 1,
                                    .prefetch_hits = 1,
                                    .expert_wait_s = 0.2e-3,
                                    .read_bytes = 13'000'000,
                                    .kernel_s = {0.4e-3, 0.6e-3}});
        profile.segments.push_back({.token = token,
                                    .segment = 1,
                                    .layer = 1,
                                    .gpu_s = 2e-3,
                                    .idle_before_s = 0.5e-3,
                                    .weight_bytes = 100'000'000,
                                    .hits = 4});
        profile.segments.push_back({.token = token,
                                    .segment = 2,
                                    .layer = -1,
                                    .gpu_s = 3e-3,
                                    .idle_before_s = 0.3e-3,
                                    .weight_bytes = 200'000'000});
        trace::PhaseTotals cpu;
        cpu.seconds[static_cast<std::size_t>(trace::Phase::Sample)] = 0.1e-3;
        profile.tokens.push_back({.token = token,
                                  .token_id = static_cast<std::int32_t>(100 + token),
                                  .wall_s = 7e-3,
                                  .cpu = cpu});
    }
    return profile;
}

const Term& term(const Summary& summary, const std::string& name) {
    for (const auto& t : summary.terms) {
        if (t.name == name) {
            return t;
        }
    }
    throw std::runtime_error("no term " + name);
}

TEST(Profile, FileRoundTrip) {
    const test::TempDir dir;
    const auto expected = known_profile();
    {
        auto writer = Writer::create(dir / "profile.jsonl", expected.run);
        ASSERT_TRUE(writer) << writer.error().describe();
        for (std::size_t t = 0; t < 2; ++t) {
            for (std::size_t s = 0; s < 3; ++s) {
                ASSERT_TRUE(writer->write(expected.segments[t * 3 + s]));
            }
            ASSERT_TRUE(writer->write(expected.tokens[t]));
        }
    }
    auto read = read_profile(dir / "profile.jsonl");
    ASSERT_TRUE(read) << read.error().describe();
    EXPECT_EQ(read->run.model, "test model");
    EXPECT_EQ(read->run.segments_per_token, 3);
    ASSERT_EQ(read->segments.size(), 6u);
    ASSERT_EQ(read->tokens.size(), 2u);
    const auto& first = read->segments[0];
    EXPECT_EQ(first.layer, 0);
    EXPECT_DOUBLE_EQ(first.gpu_s, 1e-3);
    EXPECT_EQ(first.weight_bytes, 50'000'000u);
    EXPECT_EQ(first.misses, 1);
    EXPECT_EQ(first.read_bytes, 13'000'000u);
    EXPECT_EQ(first.kernel_s, (std::vector<double>{0.4e-3, 0.6e-3}));
    EXPECT_EQ(read->segments[5].layer, -1);
    EXPECT_EQ(read->tokens[1].token_id, 101);
    EXPECT_DOUBLE_EQ(read->tokens[1].cpu.seconds_of(trace::Phase::Sample), 0.1e-3);
}

TEST(Profile, TermsAndLimits) {
    const auto profile = known_profile();
    const auto summary = summarize(profile);
    EXPECT_EQ(summary.tokens, 2);
    EXPECT_DOUBLE_EQ(summary.wall_s, 7e-3);
    // GPU: 6 ms per token against 350 MB at 100 GB/s = 3.5 ms.
    EXPECT_NEAR(term(summary, "gpu compute").seconds, 6e-3, 1e-12);
    EXPECT_NEAR(term(summary, "gpu compute").limit, 3.5e-3, 1e-12);
    // Expert wait: 0.2 ms against 13 MB at 5 GB/s = 2.6 ms.
    EXPECT_NEAR(term(summary, "expert wait").seconds, 0.2e-3, 1e-12);
    EXPECT_NEAR(term(summary, "expert wait").limit, 2.6e-3, 1e-12);
    // Hand-off: 0.8 ms of GPU idle, of which the expert wait explains 0.2 ms.
    EXPECT_NEAR(term(summary, "hand-off").seconds, 0.6e-3, 1e-12);
    EXPECT_EQ(term(summary, "hand-off").limit, 0.0);
    EXPECT_NEAR(term(summary, "cpu sample").seconds, 0.1e-3, 1e-12);
    EXPECT_LT(term(summary, "cpu sample").limit, 0.0) << "the model gives CPU phases no limit";
    EXPECT_THROW(term(summary, "cpu expert_wait"), std::runtime_error)
        << "the expert wait term already holds that time";
    EXPECT_NEAR(summary.effective_gb_per_s, 0.7 / 0.012, 1e-9);
    EXPECT_EQ(summary.miss_rate_by_layer, (std::vector<double>{0.25, 0.0}));

    const auto report = format_report(profile, summary);
    EXPECT_NE(report.find("test model on test Mac, 2 tokens, 7.00 ms per token"), std::string::npos)
        << report;
    EXPECT_NE(report.find("gpu compute"), std::string::npos);
    EXPECT_NE(report.find("miss rate by layer: 25% 0%"), std::string::npos) << report;
    EXPECT_NE(report.find("of 100 GB/s"), std::string::npos) << report;
}

// A run on a chip with no known RAM bandwidth (ADR-011) gets no compute limit.
TEST(Profile, UnknownRamBandwidthGivesNoComputeLimit) {
    auto profile = known_profile();
    profile.run.ram_gb_per_s = 0;
    const auto summary = summarize(profile);
    EXPECT_LT(term(summary, "gpu compute").limit, 0.0);
    const auto report = format_report(profile, summary);
    EXPECT_NE(report.find("the RAM bandwidth is unknown"), std::string::npos) << report;
    EXPECT_EQ(report.find("inf"), std::string::npos) << report;
}

TEST(Profile, TokensWithoutSegmentsDoNotCount) {
    // A prefill token row with no segments, then the two known tokens as tokens 1 and 2.
    auto profile = known_profile();
    for (auto& row : profile.segments) {
        row.token += 1;
    }
    for (auto& row : profile.tokens) {
        row.token += 1;
    }
    profile.tokens.insert(profile.tokens.begin(), {.token = 0, .token_id = 7, .wall_s = 5.0});
    const auto summary = summarize(profile);
    EXPECT_EQ(summary.tokens, 2);
    EXPECT_DOUBLE_EQ(summary.wall_s, 7e-3) << "the 5 s of prefill stay out";
}

TEST(Profile, NoTokensGiveAnEmptySummary) {
    Profile profile;
    profile.run.model = "empty";
    const auto summary = summarize(profile);
    EXPECT_EQ(summary.tokens, 0);
    EXPECT_TRUE(summary.terms.empty());
}

TEST(Profile, ReaderErrorsNameTheLine) {
    const test::TempDir dir;
    EXPECT_FALSE(read_profile(dir / "missing.jsonl"));
    const auto write = [&](const char* name, const char* text) {
        std::ofstream(dir / name) << text;
        return read_profile(dir / name);
    };
    auto bad_json =
        write("bad.jsonl", "{\"kind\":\"run\",\"model\":\"m\",\"ram_gb_per_s\":1}\nnot json\n");
    ASSERT_FALSE(bad_json);
    EXPECT_NE(bad_json.error().message.find("line 2"), std::string::npos);
    auto unknown = write("unknown.jsonl", "{\"kind\":\"run\",\"model\":\"m\",\"ram_gb_per_s\":1}\n"
                                          "{\"kind\":\"layer\"}\n");
    ASSERT_FALSE(unknown);
    EXPECT_NE(unknown.error().message.find("unknown kind"), std::string::npos);
    auto missing_field =
        write("field.jsonl", "{\"kind\":\"run\",\"model\":\"m\",\"ram_gb_per_s\":1}\n"
                             "{\"kind\":\"token\",\"token\":0}\n");
    ASSERT_FALSE(missing_field) << "a token row needs wall_s";
    EXPECT_FALSE(write("norun.jsonl", "{\"kind\":\"token\",\"token\":0,\"wall_s\":1}\n"));
}

} // namespace
} // namespace macinfer::profile
