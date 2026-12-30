// A small fake of the Hugging Face Hub on 127.0.0.1, for the tests of `macinfer pull`
// (hub/pull.hpp). It serves one repo with the three routes that pull reads:
//
//   GET /api/models/<repo>/revision/<revision>
//   GET /api/models/<repo>/tree/<commit>?recursive=true   (in pages, with a Link header)
//   GET /<repo>/resolve/<commit>/<path>
//
// Like the real Hub, it answers a request for a large file with a redirect to a storage
// server on another port, which serves the bytes and honors Range headers. Switches let a
// test break things: a token check, wrong bytes, an ignored Range, failed answers.
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace macinfer::test {

class FakeHub {
public:
    static constexpr const char* kRepo = "acme/tiny-model";
    static constexpr const char* kCommit = "0123456789abcdef0123456789abcdef01234567";

    struct File {
        std::string bytes;
        bool large = false; // stored in LFS: a SHA-256 in the list, bytes from the storage
    };

    FakeHub();
    FakeHub(const FakeHub&) = delete;
    FakeHub& operator=(const FakeHub&) = delete;
    ~FakeHub();

    std::string endpoint() const;

    void add_file(const std::string& path, std::string bytes, bool large);
    void set_config(const std::string& model_type);

    // Switches for the tests.
    std::string required_token;        // empty: no token check
    std::size_t page_size = 1000;      // files per page of the file list
    std::atomic<int> failures_left{0}; // storage answers 503 this many times
    std::atomic<bool> ignore_range{false};
    std::atomic<bool> refuse_ranges{false}; // the storage answers a Range request with 416
    bool repeat_first_file = false;         // each later page of the list names it again
    std::atomic<bool> corrupt{false};       // the storage changes the last byte of a file
    std::atomic<std::size_t> cut_after{0};  // above 0: the storage sends only this many bytes

    // What the servers saw.
    int downloads(const std::string& path);
    std::vector<std::string> ranges();
    std::vector<std::string> hub_auth();
    std::vector<std::string> storage_auth();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace macinfer::test
