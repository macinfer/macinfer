// Error handling for the whole engine (design doc: Toolchain, "errors go through std::expected").
//
// A function that can fail returns Result<T>, which is std::expected<T, Error>.
// Expected failures, such as a missing file or a corrupt header, travel as values.
// The caller sees them in the return type and must handle them. Exceptions are not
// used for these failures, because an exception is invisible at the call site.
#pragma once

#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace macinfer {

enum class ErrorCode {
    InvalidArgument, // the caller passed a bad value
    NotFound,        // a file, a tensor or a name does not exist
    Io,              // the operating system reported a read or write failure
    Format,          // a file exists, but its content is not what the engine expects
    Unsupported,     // valid input that this engine does not handle yet
    OutOfMemory,     // an allocation failed or a budget is too small
    Metal,           // a Metal API call failed
    Timeout,         // a wait did not finish in time
};

constexpr std::string_view to_string(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::InvalidArgument:
        return "InvalidArgument";
    case ErrorCode::NotFound:
        return "NotFound";
    case ErrorCode::Io:
        return "Io";
    case ErrorCode::Format:
        return "Format";
    case ErrorCode::Unsupported:
        return "Unsupported";
    case ErrorCode::OutOfMemory:
        return "OutOfMemory";
    case ErrorCode::Metal:
        return "Metal";
    case ErrorCode::Timeout:
        return "Timeout";
    }
    return "Unknown";
}

struct Error {
    ErrorCode code;
    std::string message;

    std::string describe() const { return std::format("{}: {}", to_string(code), message); }
};

template <class T> using Result = std::expected<T, Error>;

// The result type of a function that returns nothing on success.
using Status = Result<void>;

// Builds an error with a formatted message:
//     return fail(ErrorCode::Io, "cannot read {}", path);
template <class... Args>
[[nodiscard]] std::unexpected<Error> fail(ErrorCode code, std::format_string<Args...> fmt,
                                          Args&&... args) {
    return std::unexpected(Error{code, std::format(fmt, std::forward<Args>(args)...)});
}

// Passes the error of one Result on as the error of the caller's Result:
//     auto file = File::open_read(path);
//     if (!file) return forward_error(file);
template <class T> [[nodiscard]] std::unexpected<Error> forward_error(const Result<T>& result) {
    return std::unexpected(result.error());
}

// The same, with context in front of the message, for example a file name.
template <class T>
[[nodiscard]] std::unexpected<Error> forward_error(const Result<T>& result,
                                                   std::string_view context) {
    return std::unexpected(
        Error{result.error().code, std::format("{}: {}", context, result.error().message)});
}

} // namespace macinfer
