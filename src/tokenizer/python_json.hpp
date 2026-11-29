// JSON text exactly as Python's json.dumps(value, ensure_ascii=False) writes it (design doc:
// Repository layout, tokenizer/).
//
// DeepSeek-V4's chat format puts JSON into the prompt: each tool's schema, and each argument
// of a tool call that is not a string. DeepSeek's reference, encoding_dsv4.py, writes that
// JSON with Python's json.dumps. The model learned from that text, and the prompt must match
// it byte for byte, or the tokens differ. Python's output differs from nlohmann's dump() in
// three ways:
//   - Separators: ", " between items and ": " after a key. nlohmann writes "," and ":".
//   - Key order: Python keeps the order of the source. nlohmann::json sorts the keys, so the
//     value must be an nlohmann::ordered_json.
//   - Floats: Python's repr, for example 1e-05 and 1000000000000000.0.
// Strings keep every non-ASCII character as it is. Only the quote, the backslash and the
// control characters below U+0020 are escaped, as Python does.
#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace macinfer::tokenizer {

// The JSON text of the value, as Python's json.dumps(value, ensure_ascii=False) writes it.
std::string python_json(const nlohmann::ordered_json& value);

// A float as Python's repr() writes it: the shortest digits that read back to the same
// value, in fixed notation from 1e-4 up to below 1e16 and in exponent notation outside.
std::string python_float_repr(double value);

} // namespace macinfer::tokenizer
