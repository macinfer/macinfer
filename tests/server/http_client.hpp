// Minimal HTTP client wrapper for server tests (design doc: Architecture; `macinfer serve`).
// Keeps cpp-httplib out of individual server test translation units to speed up test builds.
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace macinfer::test {

using HttpHeaders = std::vector<std::pair<std::string, std::string>>;

struct HttpResponse {
    int status = 0;
    std::string body;
    HttpHeaders headers;

    std::string get_header_value(std::string_view key) const;
};

class HttpClient {
public:
    HttpClient(std::string host, int port);
    ~HttpClient();
    HttpClient(const HttpClient&) = delete;
    HttpClient& operator=(const HttpClient&) = delete;
    HttpClient(HttpClient&&) noexcept;
    HttpClient& operator=(HttpClient&&) noexcept;

    void set_read_timeout(std::chrono::seconds timeout);

    std::optional<HttpResponse> Get(const std::string& path);
    std::optional<HttpResponse> Get(const std::string& path, const HttpHeaders& headers);
    std::optional<HttpResponse> Get(const std::string& path, const HttpHeaders& headers,
                                    std::function<bool(const char*, std::size_t)> receiver);

    std::optional<HttpResponse> Post(const std::string& path, const std::string& body,
                                     const std::string& content_type);
    std::optional<HttpResponse> Post(const std::string& path, const HttpHeaders& headers,
                                     const std::string& body, const std::string& content_type);

    std::optional<HttpResponse> Delete(const std::string& path, const HttpHeaders& headers);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace macinfer::test
