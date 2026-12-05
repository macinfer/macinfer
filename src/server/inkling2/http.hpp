// The HTTP side of `macinfer serve` for Inkling-2-Mini (design doc: Architecture; `macinfer
// serve`, milestone 10): routes, checks, and the event stream of each answer. cpp-httplib
// parses HTTP and runs each connection on a thread of its pool.
//
// A request to POST /v1/messages:
//   1. passes the checks: the client is on this Mac, and has the key if the server has one.
//   2. becomes prompt tokens on this thread (answers.hpp). A prompt that does not fit gets 400
//      here, before the answer starts.
//   3. goes to the engine's queue as a job. A full queue gives 529.
//   4. streams: the thread takes the job's updates and writes them as events. While the job
//      waits it writes comment lines, and while the model reads it writes pings, at least
//      every kKeepAlive. Clients drop a stream that stays silent for minutes, and a failed
//      write is how the server learns that a client went away. It then cancels the job.
//
// The control API under /macinfer/v1/ (control.hpp, status.hpp) is for the app that manages
// the server, such as aistudio:
//   GET    /macinfer/v1/status   the status as one JSON object
//   GET    /macinfer/v1/capabilities
//                                the family that this server runs, and every family that
//                                serve runs, with its efforts and defaults (catalog.hpp)
//   GET    /macinfer/v1/events   the status as an event stream: one event at once, then one
//                                at each change
//   POST   /macinfer/v1/cancel   cancels the running request, or the one in the body's
//                                "message_id", running or waiting
//   POST   /macinfer/v1/model    loads a model (202: the load runs, the status shows it)
//   DELETE /macinfer/v1/model    unloads the model and frees its memory
// A request to /v1/messages while a model loads waits for the load. Without a model it gets
// 503.
//
// POST /v1/chat/completions (ADR-089) takes the OpenAI Chat Completions API through the same
// steps: server/openai.hpp reads the request, chat_completions.hpp maps it to the prompt of
// the Messages API, and the job streams as chat.completion.chunk events. Its errors have the
// OpenAI shape. POST /v1/responses (ADR-090) takes the OpenAI Responses API the same way:
// server/responses.hpp reads it into the same request and writes the response events.
// GET /v1/models lists the model with the fields of both APIs (status.hpp).
//
// Checks: the server listens on 127.0.0.1. A web page can still send requests to it from a
// browser on this Mac, so a request with an Origin header is refused, and so is a Host other
// than 127.0.0.1 or localhost (a DNS name that a page points at 127.0.0.1).
//
// This is a copy of server/http.hpp, the DeepSeek-V4 version, so that the two models stay
// apart. The routes and the API are the same, so a client such as aistudio talks to both.
#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>

#include "core/error.hpp"
#include "sampler/sampler.hpp"
#include "server/inkling2/control.hpp"
#include "server/status.hpp"

namespace httplib {
class Server;
}

namespace macinfer::server::inkling2 {

inline constexpr std::chrono::milliseconds kKeepAlive{10'000};

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8740;     // 0: any free port, for tests
    std::string api_key; // empty: no key needed
    std::string model_name = "inkling-2-mini";
    // The family id of this server (catalog.hpp), for the status and GET
    // /macinfer/v1/capabilities.
    std::string family = "inkling-2-mini";
    sampler::SamplerConfig sampling; // the defaults when a request names none
    std::size_t threads = 32;
    std::chrono::milliseconds keep_alive = kKeepAlive;
    // How long a request waits for a model that loads, before it gets 503.
    std::chrono::milliseconds load_wait = std::chrono::minutes(5);
};

class HttpServer {
public:
    HttpServer(ModelHost& host, StatusBoard& status, ServerOptions options);
    ~HttpServer();
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Binds the port. port() then holds the real port.
    Status bind();
    // Serves until stop(). Call bind() first.
    Status listen();
    void stop();
    int port() const { return port_; }

private:
    // What a route asks of a job beyond its request (http.cpp).
    struct JobSettings;

    void routes();
    void control_routes();
    // Makes the prompt tokens under a lease on the model, and puts the job in the engine's
    // queue. The errors: 503 without a model, 400 for a prompt that does not fit, 529 for a
    // full queue.
    std::expected<std::shared_ptr<Job>, ApiError> submit(const MessagesRequest& request,
                                                         const JobSettings& settings);

    ModelHost& host_;
    StatusBoard& status_;
    ServerOptions options_;
    std::unique_ptr<httplib::Server> server_;
    int port_ = 0;
    std::atomic<std::uint64_t> requests_ = 0;
};

} // namespace macinfer::server::inkling2
