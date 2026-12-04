// HTTPS requests for `macinfer pull`, through libcurl (hub/http.hpp).
#include "hub/http.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <curl/curl.h>
#include <format>
#include <memory>
#include <mutex>

#include "core/version.hpp"

namespace macinfer::hub {
namespace {

// The most bytes of an error answer that a response keeps for the message.
constexpr std::size_t kErrorBodyBytes = 64 * 1024;
// The most bytes that http_get() keeps. The largest answer that pull reads into memory is a
// model.safetensors.index.json of a few MB.
constexpr std::size_t kMaxTextBytes = 256u << 20;

// libcurl must be set up once per process, before the first handle, and that setup is not
// safe to run on two threads at once.
void init_curl_once() {
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

struct CurlDeleter {
    void operator()(CURL* handle) const noexcept { curl_easy_cleanup(handle); }
};
using CurlHandle = std::unique_ptr<CURL, CurlDeleter>;

// The state of one transfer, which the libcurl callbacks fill.
struct Transfer {
    HttpResponse response;
    DownloadSink* sink = nullptr; // nullptr for http_get()
    std::size_t body_limit = kErrorBodyBytes;
    bool began = false;
    bool to_sink = false;
    std::optional<Error> error; // the first error of the sink or of the size limit
};

std::string lowercase(std::string_view text) {
    std::string out(text);
    std::ranges::transform(out, out.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' ||
                             text.back() == '\n')) {
        text.remove_suffix(1);
    }
    return text;
}

// The status code of a status line such as "HTTP/1.1 206 Partial Content" or "HTTP/2 200".
long status_of(std::string_view line) {
    const auto space = line.find(' ');
    if (space == std::string_view::npos) {
        return 0;
    }
    long status = 0;
    for (const char c : line.substr(space + 1)) {
        if (c < '0' || c > '9') {
            break;
        }
        status = status * 10 + (c - '0');
    }
    return status;
}

// libcurl calls this once for each header line, also for the responses of redirects. A new
// status line starts a new response, so only the status and headers of the last response
// stay. The headers of a response come before its body, so on_body() knows the status.
std::size_t on_header(char* data, std::size_t size, std::size_t count, void* user) {
    auto& transfer = *static_cast<Transfer*>(user);
    const std::string_view line(data, size * count);
    if (line.starts_with("HTTP/")) {
        transfer.response.status = status_of(line);
        transfer.response.headers.clear();
        return line.size();
    }
    const auto colon = line.find(':');
    if (colon != std::string_view::npos) {
        transfer.response.headers.emplace_back(lowercase(trim(line.substr(0, colon))),
                                               std::string(trim(line.substr(colon + 1))));
    }
    return line.size();
}

// libcurl calls this with each part of the body of the last response. A return value other
// than the size stops the transfer with CURLE_WRITE_ERROR.
std::size_t on_body(char* data, std::size_t size, std::size_t count, void* user) {
    auto& transfer = *static_cast<Transfer*>(user);
    const std::size_t bytes = size * count;
    if (!transfer.began) {
        transfer.began = true;
        transfer.to_sink = transfer.sink != nullptr &&
                           (transfer.response.status == 200 || transfer.response.status == 206);
        if (transfer.to_sink) {
            if (auto begun = transfer.sink->begin(transfer.response); !begun) {
                transfer.error = begun.error();
                return 0;
            }
        }
    }
    if (transfer.to_sink) {
        const auto* first = reinterpret_cast<const std::byte*>(data);
        if (auto written = transfer.sink->write({first, bytes}); !written) {
            transfer.error = written.error();
            return 0;
        }
        return bytes;
    }
    if (transfer.response.body.size() + bytes > transfer.body_limit) {
        if (transfer.sink == nullptr) {
            transfer.error =
                Error{ErrorCode::Format,
                      std::format("the answer is larger than {} bytes", transfer.body_limit)};
            return 0;
        }
        // The start of an error answer is enough for the message.
        return bytes;
    }
    transfer.response.body.append(data, bytes);
    return bytes;
}

// The host of a URL, in lowercase: after "://", without a user name, a port or a path. An
// IPv6 host keeps its brackets, for example "[::1]".
std::string host_of(std::string_view url) {
    const auto scheme_end = url.find("://");
    if (scheme_end == std::string_view::npos) {
        return {};
    }
    std::string_view rest = url.substr(scheme_end + 3);
    rest = rest.substr(0, rest.find_first_of("/?#"));
    if (const auto at = rest.rfind('@'); at != std::string_view::npos) {
        rest = rest.substr(at + 1);
    }
    if (rest.starts_with('[')) {
        rest = rest.substr(0, rest.find(']') + 1);
    } else {
        rest = rest.substr(0, rest.find(':'));
    }
    return lowercase(rest);
}

Result<HttpResponse> perform(const HttpRequest& request, DownloadSink* sink) {
    if (!request.token.empty() && !is_https_url(request.url) && !is_loopback_url(request.url)) {
        return fail(ErrorCode::InvalidArgument,
                    "refused to send a token over plain HTTP to {}: use https://", request.url);
    }
    init_curl_once();
    CurlHandle handle(curl_easy_init());
    if (!handle) {
        return fail(ErrorCode::Io, "libcurl could not start a request");
    }
    CURL* curl = handle.get();
    Transfer transfer;
    transfer.sink = sink;
    transfer.body_limit = sink != nullptr ? kErrorBodyBytes : kMaxTextBytes;

    const std::string agent = std::format("macinfer/{}", version());
    const std::string range = std::format("{}-", request.offset);
    // Only HTTPS and HTTP. A redirect from HTTPS must stay on HTTPS. The tests serve plain
    // HTTP on 127.0.0.1.
    const bool secure = is_https_url(request.url);
    curl_easy_setopt(curl, CURLOPT_URL, request.url.c_str());
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "https,http");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, secure ? "https" : "https,http");
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, agent.c_str());
    // Worker threads run transfers, and a signal for a timeout must not reach them.
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    // A transfer that gets less than 1 byte per second for 60 seconds stops, so the caller
    // can try again. A large file has no limit on its total time.
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    if (!request.token.empty()) {
        curl_easy_setopt(curl, CURLOPT_HTTPAUTH, static_cast<long>(CURLAUTH_BEARER));
        curl_easy_setopt(curl, CURLOPT_XOAUTH2_BEARER, request.token.c_str());
    }
    if (request.offset > 0) {
        curl_easy_setopt(curl, CURLOPT_RANGE, range.c_str());
    }
    if (sink == nullptr) {
        // JSON answers can come compressed. A download of weights stays as it is.
        curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
    }
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, on_header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &transfer);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, on_body);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &transfer);

    std::array<char, CURL_ERROR_SIZE> message{};
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, message.data());

    const CURLcode code = curl_easy_perform(curl);
    if (transfer.error) {
        return std::unexpected(*transfer.error);
    }
    if (code != CURLE_OK) {
        const std::string detail = message[0] != '\0' ? message.data() : curl_easy_strerror(code);
        const auto kind = code == CURLE_OPERATION_TIMEDOUT ? ErrorCode::Timeout : ErrorCode::Io;
        return fail(kind, "{}: {}", request.url, detail);
    }
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    transfer.response.status = status;
    // An answer without a body, for example an empty file, never calls on_body(). The sink
    // still hears that the answer began, so it can create an empty file.
    if (sink != nullptr && !transfer.began && (status == 200 || status == 206)) {
        if (auto begun = sink->begin(transfer.response); !begun) {
            return std::unexpected(begun.error());
        }
    }
    return std::move(transfer.response);
}

} // namespace

bool starts_with_scheme(std::string_view url, std::string_view scheme) {
    return url.size() > scheme.size() + 3 && lowercase(url.substr(0, scheme.size())) == scheme &&
           url.substr(scheme.size(), 3) == "://";
}

bool is_https_url(std::string_view url) {
    return starts_with_scheme(url, "https");
}

bool is_loopback_url(std::string_view url) {
    const std::string host = host_of(url);
    return host == "127.0.0.1" || host == "localhost" || host == "[::1]";
}

std::optional<std::string> HttpResponse::header(std::string_view name) const {
    const std::string wanted = lowercase(name);
    for (const auto& [key, value] : headers) {
        if (key == wanted) {
            return value;
        }
    }
    return std::nullopt;
}

Result<HttpResponse> http_get(const HttpRequest& request) {
    return perform(request, nullptr);
}

Result<HttpResponse> http_download(const HttpRequest& request, DownloadSink& sink) {
    return perform(request, &sink);
}

} // namespace macinfer::hub
