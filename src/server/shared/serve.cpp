// The process of the shared server (server/shared/serve.hpp; design doc: Architecture;
// `macinfer serve`).
#include "server/shared/serve.hpp"

#include <cerrno>
#include <csignal>
#include <thread>
#include <unistd.h>

namespace macinfer::server::shared {
namespace {

// The write end of the stop pipe, for the signal handler. -1 when no server runs.
volatile std::sig_atomic_t g_shared_stop_fd = -1;

// Runs on whichever thread the signal reaches. write() is safe in a signal handler.
extern "C" void on_shared_stop_signal(int) {
    const int fd = g_shared_stop_fd;
    if (fd >= 0) {
        const char byte = 1;
        (void)write(fd, &byte, 1);
    }
}

// Writes one byte to the stop pipe: the watcher wakes and stops the server.
void request_stop(int fd) {
    const char byte = 1;
    (void)write(fd, &byte, 1);
}

} // namespace

Status serve(Loader loader, std::optional<ModelRequest> first, ServeOptions options,
             const std::function<void(int port)>& on_listening) {
    std::signal(SIGPIPE, SIG_IGN);
    int stop_pipe[2];
    if (pipe(stop_pipe) != 0) {
        return fail(ErrorCode::Io, "cannot make the stop pipe");
    }
    StatusBoard status;
    ModelHost host(std::move(loader), status);
    HttpServer http(host, status, std::move(options.http));
    if (auto bound = http.bind(); !bound) {
        close(stop_pipe[0]);
        close(stop_pipe[1]);
        return bound;
    }

    // Ctrl-C and SIGTERM write to the pipe. The model's threads exist already, and a signal
    // can reach any of them, so the handler does only that, and the watcher does the rest.
    g_shared_stop_fd = stop_pipe[1];
    struct sigaction action{};
    action.sa_handler = on_shared_stop_signal;
    sigemptyset(&action.sa_mask);
    struct sigaction old_int{};
    struct sigaction old_term{};
    sigaction(SIGINT, &action, &old_int);
    sigaction(SIGTERM, &action, &old_term);
    std::jthread watcher([&http, &host, &status, fd = stop_pipe[0]] {
        char byte = 0;
        while (read(fd, &byte, 1) < 0 && errno == EINTR) {
        }
        // First the model: its requests get their error events, and their streams end. Then
        // the event streams, whose threads the HTTP server waits for when it stops.
        host.shutdown();
        status.close();
        http.stop();
    });
    if (options.exit_with_stdin) {
        // read() cannot be cancelled, so this thread is detached. It only writes to the pipe,
        // whose write end stays open until the process ends.
        std::thread([fd = stop_pipe[1]] {
            char buffer[256];
            while (read(STDIN_FILENO, buffer, sizeof(buffer)) > 0) {
            }
            request_stop(fd);
        }).detach();
    }

    on_listening(http.port());
    if (first) {
        // The load starts on the host's thread. Its error, if any, shows in the status.
        (void)host.load(*first);
    }
    const Status listened = http.listen();
    request_stop(stop_pipe[1]); // if listen() ended alone, the watcher still waits
    watcher.join();
    sigaction(SIGINT, &old_int, nullptr);
    sigaction(SIGTERM, &old_term, nullptr);
    g_shared_stop_fd = -1;
    close(stop_pipe[0]); // the write end stays open for a detached stdin thread
    return listened;
}

} // namespace macinfer::server::shared
