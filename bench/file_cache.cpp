// How much of each file the macOS file cache holds, and dropping it (ADR-015). The day-one
// script runs it before each measurement that must read from the SSD.
//
//   bench_file_cache [--drop] <file>...
//
// It prints one line per file: its size and the share of its pages in the cache, after the
// drop when --drop is given. No root is needed: see drop_cached_pages() in core/file_io.hpp.
#include <filesystem>
#include <print>
#include <string>
#include <vector>

#include "core/file_io.hpp"

int main(int argc, char** argv) {
    bool drop = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--drop") {
            drop = true;
        } else {
            paths.push_back(arg);
        }
    }
    if (paths.empty()) {
        std::println(stderr, "usage: bench_file_cache [--drop] <file>...");
        return 2;
    }
    int status = 0;
    for (const auto& path : paths) {
        const auto before = macinfer::cached_fraction(path);
        if (!before) {
            std::println(stderr, "error: {}", before.error().describe());
            status = 1;
            continue;
        }
        std::error_code error;
        const auto bytes = std::filesystem::file_size(path, error);
        if (drop) {
            if (auto ok = macinfer::drop_cached_pages(path); !ok) {
                std::println(stderr, "error: {}", ok.error().describe());
                status = 1;
                continue;
            }
            const auto after = macinfer::cached_fraction(path);
            std::println("{}: {:.2f} GB, {:.1f}% cached, {:.1f}% after the drop", path,
                         static_cast<double>(bytes) / 1e9, 100.0 * *before,
                         100.0 * after.value_or(0));
        } else {
            std::println("{}: {:.2f} GB, {:.1f}% cached", path, static_cast<double>(bytes) / 1e9,
                         100.0 * *before);
        }
    }
    return status;
}
