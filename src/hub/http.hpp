// HTTPS requests for `macinfer pull`, through libcurl (design doc: Model downloads; ADR-087).
//
// libcurl is a part of macOS, so the download adds no library to the build. The server of
// `macinfer serve` uses cpp-httplib, but the HTTPS client of cpp-httplib needs OpenSSL, and
// macOS does not ship OpenSSL.
//
// A request follows redirects, because Hugging Face answers a file request with a redirect
// to its storage. libcurl sends the token only to the host and port of the first URL. A
// redirect to another host, for example the storage, drops the token.
//
// A request with a token goes only over HTTPS, or over plain HTTP to this Mac itself (the
// tests). Anything else is refused before it starts, so a token never crosses the network as
// clear text.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/error.hpp"

namespace macinfer::hub {

// Whether a URL starts with the scheme ("https" for "https://..."), without case.
bool starts_with_scheme(std::string_view url, std::string_view scheme);
bool is_https_url(std::string_view url);
// Whether the host of a URL is 127.0.0.1, localhost or [::1], without case.
bool is_loopback_url(std::string_view url);

struct HttpRequest {
    std::string url;
    // An access token for the Authorization header ("Bearer <token>"). Empty for none.
    std::string token;
    // The first byte to get. Above 0, the request asks for the rest of the file from there
    // (a Range header), so a download can continue after a break.
    std::uint64_t offset = 0;
};

struct HttpResponse {
    long status = 0;
    // The headers of the last response, after all redirects. The names are in lowercase.
    std::vector<std::pair<std::string, std::string>> headers;
    // The body, for http_get(). For http_download(), only the start of the body of an error
    // answer, for the error message.
    std::string body;

    std::optional<std::string> header(std::string_view name) const;
};

// Gets a small answer, for example the JSON of the Hub API, into memory. An answer with an
// HTTP error status is a response, not an error: the caller decides what the status means.
// An error is a failure of the transfer, for example no network or a timeout.
Result<HttpResponse> http_get(const HttpRequest& request);

// Where a download puts the body of a 200 or 206 answer.
class DownloadSink {
public:
    virtual ~DownloadSink() = default;
    // The status and headers arrived, and the body comes next. An error stops the transfer.
    virtual Status begin(const HttpResponse& head) = 0;
    // The next bytes of the body. An error stops the transfer.
    virtual Status write(std::span<const std::byte> bytes) = 0;
};

// Gets a file and streams its body to the sink, without a copy of the whole file in memory.
// Only a 200 or 206 answer reaches the sink. The returned response holds the status, and for
// another status the start of the body. An error is a failure of the transfer, or the first
// error of the sink.
Result<HttpResponse> http_download(const HttpRequest& request, DownloadSink& sink);

} // namespace macinfer::hub
