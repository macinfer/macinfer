// The HTTP side of the shared server of `macinfer serve` (design doc: Architecture; `macinfer
// serve`): routes, checks, and the event stream of each answer. cpp-httplib parses HTTP and
// runs each connection on a thread of its pool.
//
// A request to POST /v1/messages:
//   1. passes the checks: the client is on this Mac, and has the key if the server has one.
//   2. becomes prompt tokens and an output parser on this thread, through the loaded model's
//      format (format.hpp). A prompt that does not fit, or an effort that the model does not
//      have, gets 400 here, before the answer starts.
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
// Checks: the server listens on 127.0.0.1. A web page can still send requests to it from a
// browser on this Mac, so a request with an Origin header is refused, and so is a Host other
// than 127.0.0.1 or localhost (a DNS name that a page points at 127.0.0.1).
//
// A copy of server/inkling2/http.hpp that asks the format. The routes and the API are those of
// the other servers, so a client talks to all of them.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "core/error.hpp"
#include "sampler/sampler.hpp"
#include "server/shared/control.hpp"
#include "server/status.hpp"

namespace httplib {
class Server;
}

namespace macinfer::server::shared {

inline constexpr std::chrono::milliseconds kKeepAlive{10'000};

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8740;     // 0: any free port, for tests
    std::string api_key; // empty: no key needed
    std::string model_name;
    // The family id of this server (catalog.hpp), for the status and GET
    // /macinfer/v1/capabilities.
    std::string family;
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
    void routes();
    void control_routes();

    ModelHost& host_;
    StatusBoard& status_;
    ServerOptions options_;
    std::unique_ptr<httplib::Server> server_;
    int port_ = 0;
    std::atomic<std::uint64_t> requests_ = 0;
};

} // namespace macinfer::server::shared
