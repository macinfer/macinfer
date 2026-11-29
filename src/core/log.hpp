// Logging to stderr with four levels (design doc: Repository layout, core/).
//
// The level comes from the MACINFER_LOG environment variable: debug, info, warn,
// error or off. The default is info. A message below the level costs one atomic
// load, because the check runs before the message is formatted.
#pragma once

#include <format>
#include <string_view>
#include <utility>

namespace macinfer {

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3, Off = 4 };

LogLevel log_level() noexcept;
void set_log_level(LogLevel level) noexcept;

// Writes one line. Safe to call from several threads.
void log_write(LogLevel level, std::string_view message);

template <class... Args> void log(LogLevel level, std::format_string<Args...> fmt, Args&&... args) {
    if (level < log_level()) {
        return;
    }
    log_write(level, std::format(fmt, std::forward<Args>(args)...));
}

template <class... Args> void log_debug(std::format_string<Args...> fmt, Args&&... args) {
    log(LogLevel::Debug, fmt, std::forward<Args>(args)...);
}

template <class... Args> void log_info(std::format_string<Args...> fmt, Args&&... args) {
    log(LogLevel::Info, fmt, std::forward<Args>(args)...);
}

template <class... Args> void log_warn(std::format_string<Args...> fmt, Args&&... args) {
    log(LogLevel::Warn, fmt, std::forward<Args>(args)...);
}

template <class... Args> void log_error(std::format_string<Args...> fmt, Args&&... args) {
    log(LogLevel::Error, fmt, std::forward<Args>(args)...);
}

} // namespace macinfer
