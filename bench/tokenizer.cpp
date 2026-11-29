// Tokenizer encode speed on one thread (design doc: Repository layout, tokenizer/; Toolchain,
// "Regex" row).
//
//   bench_tokenizer <tokenizer.json> [--runs <n>] [--scan-limit <bytes>]
//                   --set <name> <file>... [--set <name> <file>...]
//
// Each --set is one text set and gets one result line. Each file is one document. A .jsonl
// file is different: the "text" field of each line is a short string, and the strings are
// joined with "\n" into documents of about 64 KiB, so that one call does not time only the
// call overhead.
//
// The program times the pre-split alone and then the whole encode, takes the best of --runs
// runs, and prints MB/s and millions of tokens per second. --scan-limit sets the longest
// piece that BPE merges with a scan instead of a heap (see tokenizer/bpe.hpp). Special-token
// text such as
// "<|start|>" is encoded as ordinary text, as tiktoken's encode_ordinary does.
//
// The checksum line is the same as in competitors/tokenizer_speed.py. Equal checksums mean
// that both programs produced the same token IDs, so their speeds are comparable.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <print>
#include <string>
#include <vector>

#include "args.hpp"
#include "core/file_io.hpp"
#include "tokenizer/bpe.hpp"

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kJsonlDocumentBytes = std::size_t{64} * 1024;

struct TextSet {
    std::string name;
    std::vector<std::string> files;
    std::vector<std::string> documents;
    std::size_t bytes = 0;
};

// Short strings joined into documents of about kJsonlDocumentBytes.
std::vector<std::string> read_jsonl(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::string> documents;
    std::string current;
    bool empty = true;
    std::string line;
    while (std::getline(in, line)) {
        const auto text = nlohmann::json::parse(line).at("text").get<std::string>();
        current += empty ? text : "\n" + text;
        empty = false;
        if (current.size() > kJsonlDocumentBytes) {
            documents.push_back(std::move(current));
            current.clear();
            empty = true;
        }
    }
    if (!empty) {
        documents.push_back(std::move(current));
    }
    return documents;
}

// The same 64-bit checksum as the Python script: s = s * 1000003 + id, modulo 2^64.
std::uint64_t add_to_checksum(std::uint64_t sum, const std::vector<std::int32_t>& ids) {
    for (const auto id : ids) {
        sum = sum * 1'000'003U + static_cast<std::uint32_t>(id);
    }
    return sum;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

} // namespace

int main(int argc, char** argv) {
    using namespace macinfer;
    if (argc < 4) {
        std::println(stderr, "usage: bench_tokenizer <tokenizer.json> [--runs <n>] "
                             "[--scan-limit <bytes>] --set <name> <file>... "
                             "[--set <name> <file>...]");
        return 2;
    }
    int runs = 10;
    std::size_t scan_limit = tokenizer::BpeTokenizer::kDefaultScanLimit;
    std::vector<TextSet> sets;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--runs" && i + 1 < argc) {
            runs = static_cast<int>(bench::parse_int(argv[++i], "--runs"));
        } else if (arg == "--scan-limit" && i + 1 < argc) {
            scan_limit = static_cast<std::size_t>(bench::parse_int(argv[++i], "--scan-limit"));
        } else if (arg == "--set" && i + 1 < argc) {
            sets.emplace_back().name = argv[++i];
        } else if (!sets.empty()) {
            sets.back().files.push_back(arg);
        } else {
            std::println(stderr, "error: {} comes before the first --set", arg);
            return 2;
        }
    }

    auto tokenizer = tokenizer::BpeTokenizer::load(argv[1]);
    if (!tokenizer) {
        std::println(stderr, "error: {}", tokenizer.error().describe());
        return 1;
    }
    tokenizer->set_scan_limit(scan_limit);
    const auto& splitter = tokenizer->pre_splitter();
    std::println("PCRE2 JIT: {}, scan limit {} bytes, best of {} runs, one thread",
                 splitter.jit() ? "on" : "off", scan_limit, runs);

    for (auto& set : sets) {
        for (const auto& file : set.files) {
            if (file.ends_with(".jsonl")) {
                std::ranges::move(read_jsonl(file), std::back_inserter(set.documents));
                continue;
            }
            auto text = read_text_file(file);
            if (!text) {
                std::println(stderr, "error: {}", text.error().describe());
                return 1;
            }
            set.documents.push_back(std::move(*text));
        }
        for (const auto& document : set.documents) {
            set.bytes += document.size();
        }

        double best_split = 1e30;
        double best_encode = 1e30;
        std::size_t tokens = 0;
        std::uint64_t checksum = 0;
        for (int run = 0; run < runs; ++run) {
            auto start = Clock::now();
            for (const auto& document : set.documents) {
                if (auto pieces = splitter.split(document); !pieces) {
                    std::println(stderr, "error: {}", pieces.error().describe());
                    return 1;
                }
            }
            best_split = std::min(best_split, seconds_since(start));

            start = Clock::now();
            tokens = 0;
            checksum = 0;
            for (const auto& document : set.documents) {
                auto ids = tokenizer->encode(document, /*allow_special=*/false);
                if (!ids) {
                    std::println(stderr, "error: {}", ids.error().describe());
                    return 1;
                }
                tokens += ids->size();
                checksum = add_to_checksum(checksum, *ids);
            }
            best_encode = std::min(best_encode, seconds_since(start));
        }
        const auto megabytes = static_cast<double>(set.bytes) / 1e6;
        std::println("{:<8} {:5} docs {:9} bytes {:8} tokens  split {:6.1f} MB/s  encode "
                     "{:5.1f} MB/s  {:5.2f} Mtok/s  checksum {:016x}",
                     set.name, set.documents.size(), set.bytes, tokens, megabytes / best_split,
                     megabytes / best_encode, static_cast<double>(tokens) / 1e6 / best_encode,
                     checksum);
    }
    return 0;
}
