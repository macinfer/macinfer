// Tests for python_json() (tokenizer/python_json.hpp): the expected strings are what Python 3
// prints for json.dumps(value, ensure_ascii=False) and repr(value).
#include <gtest/gtest.h>

#include <limits>
#include <nlohmann/json.hpp>

#include "tokenizer/python_json.hpp"

namespace macinfer::tokenizer {
namespace {

TEST(PythonJson, FloatsUsePythonsRepr) {
    const std::vector<std::pair<double, std::string>> cases = {
        {0.0, "0.0"},
        {-0.0, "-0.0"},
        {1.0, "1.0"},
        {0.5, "0.5"},
        {0.1, "0.1"},
        {1e-4, "0.0001"},
        {1e-5, "1e-05"},
        {1.5e-7, "1.5e-07"},
        {123.456, "123.456"},
        {1e15, "1000000000000000.0"},
        {1e16, "1e+16"},
        {1.5e16, "1.5e+16"},
        {1e22, "1e+22"},
        {-2.5e-10, "-2.5e-10"},
        {3.141592653589793, "3.141592653589793"},
        {100.0, "100.0"},
        {1e100, "1e+100"},
        {5e-324, "5e-324"},
        {1.7976931348623157e308, "1.7976931348623157e+308"},
        {0.30000000000000004, "0.30000000000000004"},
        {123456789012345.6, "123456789012345.6"},
        {std::numeric_limits<double>::infinity(), "Infinity"},
        {-std::numeric_limits<double>::infinity(), "-Infinity"},
        {std::numeric_limits<double>::quiet_NaN(), "NaN"},
    };
    for (const auto& [value, expected] : cases) {
        EXPECT_EQ(python_float_repr(value), expected) << expected;
    }
}

// Python's separators, the source's key order, and only the quote, the backslash and the
// control characters escaped. DEL (0x7f) and every non-ASCII character stay as they are.
TEST(PythonJson, MatchesJsonDumpsWithoutAsciiEscapes) {
    const auto value = nlohmann::ordered_json::parse(
        R"({"b": 1, "a": [true, null, "x\"y\\z\n\t\u0001\u007fé日😀"],)"
        R"( "e": {}, "l": [], "f": 2.0, "n": -7, "u": 18446744073709551615})");
    EXPECT_EQ(python_json(value),
              "{\"b\": 1, \"a\": [true, null, \"x\\\"y\\\\z\\n\\t\\u0001\x7fé日\U0001F600\"],"
              " \"e\": {}, \"l\": [], \"f\": 2.0, \"n\": -7, \"u\": 18446744073709551615}");
}

TEST(PythonJson, ShortEscapesForTheFiveNamedControlCharacters) {
    EXPECT_EQ(python_json("\b\f\n\r\t\x1f"), R"("\b\f\n\r\t\u001f")");
}

} // namespace
} // namespace macinfer::tokenizer
