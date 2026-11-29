// The loaded model of `macinfer serve` for Inkling-2-Mini, which the control API loads,
// unloads and cancels (design doc: Architecture; `macinfer serve`, milestone 10).
//
// An app such as aistudio manages the server: it frees the memory when the user does not use
// the model, and loads it again with another cache size or another routing. So the server
// holds its model in a session that can go and come back while the process and the port
// stay: the model's runner, its tokenizer, the answers that it wrote and its engine thread.
//
// - load() returns at once and loads on a thread of its own, because a load takes seconds.
//   The status shows "loading" meanwhile. A request that arrives during a load waits for it.
// - unload() returns when the process has released the model's memory. macOS takes the
//   pages back a moment later. The running request gets an error event, the waiting ones
//   too, and the conversations go to the SSD slots first, so they come back with the next
//   load.
// - A request handler holds a Lease while it turns its prompt into tokens and gives the job
//   to the engine. An unload waits until no handler holds one, and then frees the session:
//   no handler can hold a tokenizer that is gone.
//
// The model comes from a Loader that the caller gives (cli/main.cpp opens Inkling-2-Mini).
// So this file knows nothing about a model's files, and the tests load a fake model.
//
// This is a copy of server/control.hpp, the DeepSeek-V4 version, so that the two models stay
// apart. One server process serves one model family. Inkling-2-Mini has no cache-aware
// routing, so a load takes no cache bonus.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>

#include "core/error.hpp"
#include "server/anthropic.hpp"
#include "server/inkling2/answers.hpp"
#include "server/inkling2/engine.hpp"
#include "server/status.hpp"
#include "tokenizer/bpe.hpp"

namespace macinfer::server::inkling2 {

// What POST /macinfer/v1/model asks for. A field that is left out keeps the value of the
// last load, or of the command line.
struct ModelRequest {
    std::filesystem::path path;
    std::optional<double> cache_gb;
    std::optional<std::int64_t> context;
};

// What a loader gives back: the model for the engine, and what the HTTP side needs.
struct LoadedModel {
    EngineModel model;
    EngineOptions engine; // the status field is the host's
    std::shared_ptr<const tokenizer::BpeTokenizer> tokenizer;
    std::filesystem::path path;
    std::string name;
};

using Loader = std::function<Result<LoadedModel>(const ModelRequest& request)>;

// The body of POST /macinfer/v1/model: {"path", "cache_gb", "context"}, each field optional.
// An empty body loads the last model again. Unknown fields are an error, so that a typo does
// not pass in silence. "cache_bonus" is allowed for an app that sends it to every server, but
// only with the value 0, the exact router.
std::expected<ModelRequest, ApiError> parse_model_request(std::string_view body);

class ModelHost {
    struct Session;

public:
    // The model for one request handler. It holds off an unload until it goes.
    class Lease {
    public:
        explicit operator bool() const { return session_ != nullptr; }
        Engine& engine() const;
        const tokenizer::BpeTokenizer& tokenizer() const;
        AnswerMemory& answers() const;

    private:
        friend class ModelHost;
        std::shared_lock<std::shared_mutex> use_;
        Session* session_ = nullptr;
    };

    ModelHost(Loader loader, StatusBoard& status);
    ~ModelHost();
    ModelHost(const ModelHost&) = delete;
    ModelHost& operator=(const ModelHost&) = delete;

    // The loaded model. While a model loads or unloads, waits for the end, at most `wait`.
    // An empty lease: no model.
    Lease acquire(std::chrono::milliseconds wait);

    // Starts to load a model, after an unload of the one that is loaded. Fails at once, with
    // the error for the client, when a load or an unload runs (409), or when the request names
    // no folder and no load came before (400). A failed load shows in the status.
    std::expected<void, ApiError> load(const ModelRequest& request);
    // Unloads the model and returns when its memory is released. Fails while a model loads
    // (409).
    std::expected<void, ApiError> unload();
    // Cancels the request with this message id, running or waiting. An empty id: the running
    // request. False when there is no such request.
    bool cancel(std::string_view message_id);
    // For the stop of the server: waits for a load that runs, unloads, and refuses new loads.
    void shutdown();

private:
    void run_load(ModelRequest request);
    // Takes the session out and frees it. `lock` holds mutex_ and is unlocked meanwhile.
    void unload_locked(std::unique_lock<std::mutex>& lock);

    Loader loader_;
    StatusBoard& status_;

    std::mutex mutex_;
    std::condition_variable changed_;
    std::unique_ptr<Session> session_;
    bool busy_ = false; // a load or an unload runs
    bool shut_down_ = false;
    std::optional<ModelRequest> last_; // the request of the last load

    // Leases hold it shared. An unload holds it alone while it frees the session.
    std::shared_mutex use_;
    std::jthread load_thread_;
};

} // namespace macinfer::server::inkling2
