// The process of `macinfer serve` for Inkling-2-Mini (design doc: Architecture; `macinfer
// serve`, milestone 10): it starts the HTTP server and the model host, and stops both on
// Ctrl-C, on SIGTERM, or when its input ends.
//
// The server listens first and loads the model after that, on the host's load thread. So an
// app that starts the server sees the state "loading" in GET /macinfer/v1/status, and a client
// request waits for the load instead of finding no server. Without a model, the server starts
// in the state "unloaded", and POST /macinfer/v1/model loads one.
//
// The input rule is for an app that starts the server as its child (aistudio): the app holds
// a pipe on the server's stdin. When the app quits or crashes, macOS closes the pipe, the
// server reads the end of its input, and it stops. It does not stay in the background and
// hold gigabytes of expert cache.
//
// Signals: Ctrl-C and SIGTERM stop the server cleanly. The model's threads exist before the
// server starts, and macOS gives a signal to any thread that does not block it. So the
// handler only writes a byte to a pipe, which is safe on any thread, and a watcher thread that
// reads the pipe stops the server: it unloads the model (the conversations go to the SSD),
// ends the event streams, and stops the HTTP server. A load cannot stop in the middle, so a
// stop during a load waits for its end. SIGPIPE is ignored: a client that goes away while the
// server writes must not stop the process.
//
// This is a copy of server/serve.hpp, the DeepSeek-V4 version, so that the two models stay
// apart.
#pragma once

#include <functional>
#include <optional>

#include "core/error.hpp"
#include "server/inkling2/control.hpp"
#include "server/inkling2/http.hpp"

namespace macinfer::server::inkling2 {

struct ServeOptions {
    ServerOptions http;
    bool exit_with_stdin = false;
};

// Serves until a stop. `first` is the model to load at the start. Without it, the server
// starts unloaded.
// on_listening gets the port once clients can connect.
Status serve(Loader loader, std::optional<ModelRequest> first, ServeOptions options,
             const std::function<void(int port)>& on_listening);

} // namespace macinfer::server::inkling2
