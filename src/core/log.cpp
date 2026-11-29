#include "core/log.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <print>
#include <string>

namespace macinfer {
namespace {

LogLevel level_from_env() {
    const char* value = std::getenv("MACINFER_LOG");
    if (value == nullptr) {
        return LogLevel::Info;
    }
    const std::string_view text(value);
    if (text == "debug") {
        return LogLevel::Debug;
    }
    if (text == "warn") {
        return LogLevel::Warn;
    }
    if (text == "error") {
        return LogLevel::Error;
    }
    if (text == "off") {
        return LogLevel::Off;
    }
    return LogLevel::Info;
}

// A function-local static is initialized once, on first use, in a thread-safe way.
std::atomic<LogLevel>& level_storage() {
    static std::atomic<LogLevel> level{level_from_env()};
    return level;
}

std::string_view level_name(LogLevel level) {
    switch (level) {
    case LogLevel::Debug:
        return "debug";
    case LogLevel::Info:
        return "info";
    case LogLevel::Warn:
        return "warn";
    case LogLevel::Error:
        return "error";
    case LogLevel::Off:
        return "off";
    }
    return "?";
}

} // namespace

LogLevel log_level() noexcept {
    return level_storage().load(std::memory_order_relaxed);
}

void set_log_level(LogLevel level) noexcept {
    level_storage().store(level, std::memory_order_relaxed);
}

void log_write(LogLevel level, std::string_view message) {
    // One lock keeps lines from two threads from mixing.
    static std::mutex mutex;
    const std::scoped_lock lock(mutex);
    std::println(stderr, "[macinfer {}] {}", level_name(level), message);
}

} // namespace macinfer
