#include "tokenizer/python_json.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace macinfer::tokenizer {
namespace {

// Python's json module escapes the quote, the backslash, and the 32 control characters.
// Five of them have a short form. The others become \u00xx with lowercase hex digits.
void append_string(std::string& out, std::string_view text) {
    static constexpr char kHex[] = "0123456789abcdef";
    out += '"';
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (byte < 0x20) {
                out += "\\u00";
                out += kHex[byte >> 4];
                out += kHex[byte & 0xF];
            } else {
                out += c; // a UTF-8 byte stays as it is (ensure_ascii=False)
            }
        }
    }
    out += '"';
}

void append_value(std::string& out, const nlohmann::ordered_json& value) {
    using Type = nlohmann::ordered_json::value_t;
    switch (value.type()) {
    case Type::null:
        out += "null";
        break;
    case Type::boolean:
        out += value.get<bool>() ? "true" : "false";
        break;
    case Type::number_integer:
        out += std::to_string(value.get<std::int64_t>());
        break;
    case Type::number_unsigned:
        out += std::to_string(value.get<std::uint64_t>());
        break;
    case Type::number_float:
        out += python_float_repr(value.get<double>());
        break;
    case Type::string:
        append_string(out, value.get_ref<const std::string&>());
        break;
    case Type::array: {
        out += '[';
        bool first = true;
        for (const auto& item : value) {
            if (!first) {
                out += ", ";
            }
            first = false;
            append_value(out, item);
        }
        out += ']';
        break;
    }
    case Type::object: {
        out += '{';
        bool first = true;
        for (const auto& [key, item] : value.items()) {
            if (!first) {
                out += ", ";
            }
            first = false;
            append_string(out, key);
            out += ": ";
            append_value(out, item);
        }
        out += '}';
        break;
    }
    case Type::binary:
    case Type::discarded:
        out += "null"; // JSON text has neither, so a parsed request never holds them
        break;
    }
}

} // namespace

std::string python_float_repr(double value) {
    if (std::isnan(value)) {
        return "NaN";
    }
    if (std::isinf(value)) {
        return value > 0 ? "Infinity" : "-Infinity";
    }
    // to_chars gives the shortest digits that read back to the same double, in the form
    // d.ddde+XX. Python's repr picks the same digits: both take the shortest string, and
    // among strings of that length the one closest to the value.
    char buffer[64];
    const auto [end, error] =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    std::string_view text(buffer, static_cast<std::size_t>(end - buffer));
    std::string out;
    if (text.front() == '-') {
        out += '-';
        text.remove_prefix(1);
    }
    const auto e = text.find('e');
    std::string digits;
    for (const char c : text.substr(0, e)) {
        if (c != '.') {
            digits += c;
        }
    }
    std::string_view exponent_text = text.substr(e + 1);
    const bool negative_exponent = exponent_text.front() == '-';
    exponent_text.remove_prefix(1); // the sign
    int exponent = 0;
    std::from_chars(exponent_text.data(), exponent_text.data() + exponent_text.size(), exponent);
    if (negative_exponent) {
        exponent = -exponent;
    }
    // The decimal point comes after `point` digits: 1e16 has 17 digits before it, 0.0001 has
    // -3. Python writes fixed notation for -4 < point <= 16, as CPython's
    // format_float_short() decides.
    const int point = exponent + 1;
    const auto count = static_cast<int>(digits.size());
    if (point > -4 && point <= 16) {
        if (point <= 0) {
            out += "0.";
            out.append(static_cast<std::size_t>(-point), '0');
            out += digits;
        } else if (point >= count) {
            out += digits;
            out.append(static_cast<std::size_t>(point - count), '0');
            out += ".0";
        } else {
            out += digits.substr(0, static_cast<std::size_t>(point));
            out += '.';
            out += digits.substr(static_cast<std::size_t>(point));
        }
        return out;
    }
    out += digits.front();
    if (count > 1) {
        out += '.';
        out += digits.substr(1);
    }
    out += exponent < 0 ? "e-" : "e+";
    const int magnitude = std::abs(exponent);
    if (magnitude < 10) {
        out += '0';
    }
    out += std::to_string(magnitude);
    return out;
}

std::string python_json(const nlohmann::ordered_json& value) {
    std::string out;
    append_value(out, value);
    return out;
}

} // namespace macinfer::tokenizer
