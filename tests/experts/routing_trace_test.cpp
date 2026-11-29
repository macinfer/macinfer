// Tests for routing traces (ADR-012): the guess ranking, a write and read round trip, the
// router candidates of the DeepSeek-V4 runner, the short form that milestone 0's traces use,
// and a bad line.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <numeric>

#include "experts/routing_trace.hpp"
#include "test_support.hpp"

namespace macinfer::experts {
namespace {

TEST(RoutingTrace, RankGuessesKeepsTheTopWithSoftmaxProbabilities) {
    // 10 logits: the top 8 come out highest first, the lower index first on the tie.
    const std::vector<float> logits = {0.5f, 3.0f, -1.0f, 2.0f, 2.0f,
                                       0.0f, 1.0f, -2.0f, 4.0f, 0.1f};
    std::vector<int> ids;
    std::vector<float> p;
    rank_guesses(logits, ids, p);
    EXPECT_EQ(ids, (std::vector<int>{8, 1, 3, 4, 6, 0, 9, 5}));
    ASSERT_EQ(p.size(), ids.size());
    double total = 0;
    for (const float l : logits) {
        total += std::exp(static_cast<double>(l));
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        EXPECT_NEAR(p[i], std::exp(logits[static_cast<std::size_t>(ids[i])]) / total, 1e-6);
    }
    EXPECT_FLOAT_EQ(p[2], p[3]) << "the tie keeps equal probabilities";

    rank_guesses(std::vector<float>{1.0f, 2.0f}, ids, p);
    EXPECT_EQ(ids, (std::vector<int>{1, 0})) << "fewer experts than kTraceGuesses";
}

TEST(RoutingTrace, WriteThenRead) {
    const test::TempDir dir;
    TokenRouting first{.token = 0,
                       .prefill = true,
                       .experts = {{1, 2}, {3, 0}},
                       .guess1 = {{}, {3, 1, 0}},
                       .guess1_p = {{}, {0.51234f, 0.25f, 0.125f}},
                       .guess2 = {{}, {}},
                       .guess2_p = {{}, {}}};
    TokenRouting second = first;
    second.token = 1;
    second.prefill = false;
    {
        auto writer = TraceWriter::create(dir / "trace.jsonl");
        ASSERT_TRUE(writer) << writer.error().describe();
        ASSERT_TRUE(writer->write(first));
        ASSERT_TRUE(writer->write(second));
    }
    auto tokens = read_trace(dir / "trace.jsonl");
    ASSERT_TRUE(tokens) << tokens.error().describe();
    ASSERT_EQ(tokens->size(), 2u);
    EXPECT_TRUE((*tokens)[0].prefill);
    EXPECT_FALSE((*tokens)[1].prefill);
    EXPECT_EQ((*tokens)[1].token, 1);
    EXPECT_EQ((*tokens)[0].experts, first.experts);
    EXPECT_EQ((*tokens)[0].guess1, first.guess1);
    EXPECT_FLOAT_EQ((*tokens)[0].guess1_p[1][0], 0.5123f) << "rounded to 4 digits";
}

// The DeepSeek-V4 runner adds the real router's candidates and their scores (ADR-057). A line
// without them reads as before, and they survive a round trip.
TEST(RoutingTrace, RouterCandidatesRoundTrip) {
    const test::TempDir dir;
    TokenRouting with{.token = 3,
                      .experts = {{}, {5, 2}},
                      .guess1 = {{}, {}},
                      .guess1_p = {{}, {}},
                      .guess2 = {{}, {}},
                      .guess2_p = {{}, {}},
                      .router = {{}, {5, 2, 7}},
                      .router_s = {{}, {1.25f, 1.125f, 0.5f}}};
    TokenRouting without = with;
    without.router.clear();
    without.router_s.clear();
    {
        auto writer = TraceWriter::create(dir / "trace.jsonl");
        ASSERT_TRUE(writer) << writer.error().describe();
        ASSERT_TRUE(writer->write(with));
        ASSERT_TRUE(writer->write(without));
    }
    auto tokens = read_trace(dir / "trace.jsonl");
    ASSERT_TRUE(tokens) << tokens.error().describe();
    ASSERT_EQ(tokens->size(), 2U);
    EXPECT_EQ((*tokens)[0].router, with.router);
    EXPECT_EQ((*tokens)[0].router_s, with.router_s);
    EXPECT_TRUE((*tokens)[1].router.empty());
    std::ifstream in(dir / "trace.jsonl");
    std::string first_line;
    std::string second_line;
    std::getline(in, first_line);
    std::getline(in, second_line);
    EXPECT_NE(first_line.find("\"router\""), std::string::npos);
    EXPECT_EQ(second_line.find("\"router\""), std::string::npos) << "no empty field";
}

TEST(RoutingTrace, ReadsTheShortFormAndNamesABadLine) {
    const test::TempDir dir;
    {
        std::ofstream out(dir / "short.jsonl");
        out << R"({"experts": [[0, 1], [2, 3]]})" << "\n\n"
            << R"({"experts": [[1, 0], [3, 2]]})" << "\n";
    }
    auto tokens = read_trace(dir / "short.jsonl");
    ASSERT_TRUE(tokens) << tokens.error().describe();
    ASSERT_EQ(tokens->size(), 2u);
    EXPECT_EQ((*tokens)[1].token, 1) << "the token number counts lines when it is missing";
    EXPECT_TRUE((*tokens)[0].guess1.empty());

    {
        std::ofstream out(dir / "bad.jsonl");
        out << R"({"experts": [[0]]})" << "\n" << R"({"guess1": []})" << "\n";
    }
    auto bad = read_trace(dir / "bad.jsonl");
    ASSERT_FALSE(bad);
    EXPECT_NE(bad.error().describe().find("line 2"), std::string::npos) << bad.error().describe();
    EXPECT_FALSE(read_trace(dir / "missing.jsonl"));
}

} // namespace
} // namespace macinfer::experts
