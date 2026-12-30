// Implementation of the minimal HTTP client wrapper for server tests (design doc: Architecture;
// `macinfer serve`). Compiles cpp-httplib once for all server tests.
#include "server/http_client.hpp"

#include <httplib.h>

#include <algorithm>
#include <cctype>

namespace macinfer::test {
namespace {

bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return true;
}

httplib::Headers to_httplib_headers(const HttpHeaders& headers) {
    httplib::Headers out;
    for (const auto& [k, v] : headers) {
        out.emplace(k, v);
    }
    return out;
}

std::optional<HttpResponse> from_result(const httplib::Result& res) {
    if (!res) {
        return std::nullopt;
    }
    HttpResponse out;
    out.status = res->status;
    out.body = res->body;
    out.headers.reserve(res->headers.size());
    for (const auto& [k, v] : res->headers) {
        out.headers.emplace_back(k, v);
    }
    return out;
}

} // namespace

std::string HttpResponse::get_header_value(std::string_view key) const {
    for (const auto& [k, v] : headers) {
        if (ascii_iequals(k, key)) {
            return v;
        }
    }
    return {};
}

struct HttpClient::Impl {
    httplib::Client client;

    Impl(const std::string& host, int port) : client(host, port) {}
};

HttpClient::HttpClient(std::string host, int port) : impl_(std::make_unique<Impl>(host, port)) {}

HttpClient::~HttpClient() = default;
HttpClient::HttpClient(HttpClient&&) noexcept = default;
HttpClient& HttpClient::operator=(HttpClient&&) noexcept = default;

void HttpClient::set_read_timeout(std::chrono::seconds timeout) {
    impl_->client.set_read_timeout(timeout);
}

std::optional<HttpResponse> HttpClient::Get(const std::string& path) {
    return from_result(impl_->client.Get(path));
}

std::optional<HttpResponse> HttpClient::Get(const std::string& path, const HttpHeaders& headers) {
    return from_result(impl_->client.Get(path, to_httplib_headers(headers)));
}

std::optional<HttpResponse>
HttpClient::Get(const std::string& path, const HttpHeaders& headers,
                std::function<bool(const char*, std::size_t)> receiver) {
    return from_result(impl_->client.Get(path, to_httplib_headers(headers), std::move(receiver)));
}

std::optional<HttpResponse> HttpClient::Post(const std::string& path, const std::string& body,
                                             const std::string& content_type) {
    return from_result(impl_->client.Post(path, body, content_type));
}

std::optional<HttpResponse> HttpClient::Post(const std::string& path, const HttpHeaders& headers,
                                             const std::string& body,
                                             const std::string& content_type) {
    return from_result(impl_->client.Post(path, to_httplib_headers(headers), body, content_type));
}

std::optional<HttpResponse> HttpClient::Delete(const std::string& path,
                                               const HttpHeaders& headers) {
    return from_result(impl_->client.Delete(path, to_httplib_headers(headers)));
}

} // namespace macinfer::test
