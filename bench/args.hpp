// Number parsing for the benchmark flags. atoi and atof turn a typo such as "--slots 1O"
// into a silent 0 or 1; these functions print an error and stop the program instead.
#pragma once

#include <cerrno>
#include <cstdlib>
#include <print>
#include <string>

namespace bench {

inline long long parse_int(const std::string& text, const char* flag) {
    char* end = nullptr;
    errno = 0;
    const long long value = std::strtoll(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        std::println(stderr, "error: {} needs a whole number, got \"{}\"", flag, text);
        std::exit(2);
    }
    return value;
}

inline double parse_double(const std::string& text, const char* flag) {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        std::println(stderr, "error: {} needs a number, got \"{}\"", flag, text);
        std::exit(2);
    }
    return value;
}

} // namespace bench
