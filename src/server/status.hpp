// What `macinfer serve` is doing, for GET /macinfer/v1/status and the event stream of GET
// /macinfer/v1/events (design doc: Architecture; `macinfer serve`).
//
// An app that manages the server, such as aistudio, shows this to its user: a new DeepSeek
// Harness session waits about a minute before its first token, and the user must see why.
// Two parts of the server write the status:
//   - the model host (control.hpp) writes the model's phase: loading, loaded, unloading.
//   - the engine thread (engine.hpp) writes what the loaded model does: it reads a prompt
//     (which pass of how many), it generates (how fast), or it waits.
// The state that clients see joins both: "ready", "reading-prompt" and "generating" are the
// activities of a loaded model, the others are phases. So an engine that finishes its last
// job during an unload cannot show "ready" over "unloading".
//
// The board keeps one status and a version number that each change raises. An event stream
// waits for a version newer than the one that it sent last, and then sends the status as it
// is at that moment. So a slow reader skips the steps between and never falls behind.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>

namespace macinfer::server {

// The version of the control API. An app refuses a server whose version it does not know.
inline constexpr int kControlApiVersion = 1;

enum class ModelPhase { Starting, Loading, Loaded, Unloading, Unloaded };
enum class Activity { Idle, ReadingPrompt, Generating };

// The expert cache's counters, read on the engine thread.
struct CacheCounters {
    std::uint64_t bytes = 0; // the cache's size now
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
};

struct ServerStatus {
    ModelPhase phase = ModelPhase::Starting;
    Activity activity = Activity::Idle;

    // The family id of this server (catalog.hpp), such as "deepseek-v4". Every model that the
    // server loads is of this family. The HTTP server sets it when it starts.
    std::string family;

    // The model that is loaded, or that loads.
    std::string model_path;
    std::string model_name;
    std::int64_t model_max_context = 0; // the longest context of its config.json; 0: unknown
    std::int64_t context_window = 0;
    float cache_bonus = 0.0f;   // 0: the exact router
    std::int64_t loaded_at = 0; // Unix seconds when the load ended, for GET /v1/models

    // While a model is loaded.
    std::int64_t context_used = 0; // the tokens that the model's state holds
    std::uint64_t cache_bytes = 0;
    double hit_rate = -1.0; // of the decode steps of the last answer; below 0: none yet
    std::size_t queue_length = 0;

    // The running request.
    std::string request_id;
    std::int64_t input_tokens = 0;  // the prompt tokens that the model reads
    std::int64_t cached_tokens = 0; // the prompt tokens that it reuses
    std::int64_t output_tokens = 0;
    std::size_t pass = 0;   // the piece of the prompt that the model reads now, from 1
    std::size_t passes = 0; // the pieces to read; 0: not known yet
    double tokens_per_second = 0.0;

    std::string error; // why the last load failed
};

// The state name of the control API: starting, loading, ready, reading-prompt, generating,
// unloading or unloaded.
std::string state_name(const ServerStatus& status);

// The JSON object of GET /macinfer/v1/status. Fields that do not apply are left out. The model
// object names the family of the model, its efforts and its default effort.
nlohmann::ordered_json status_json(const ServerStatus& status);
// The body of GET /v1/models: the loaded model, or an empty list. A model that still loads is
// not in the list yet. The body has the fields of Anthropic's list of models and of OpenAI's,
// so the clients of both APIs read it (ADR-089).
nlohmann::ordered_json model_list_json(const ServerStatus& status);
// One event of GET /macinfer/v1/events: "event: status", with the same object.
std::string status_event(const ServerStatus& status);

class StatusBoard {
public:
    ServerStatus snapshot() const;

    // Changes the status and wakes the event streams.
    template <class Change> void update(Change&& change) {
        {
            const std::lock_guard lock(mutex_);
            change(status_);
            ++version_;
        }
        changed_.notify_all();
    }

    // Waits until the status is newer than version `seen`, at most `wait`. Returns the new
    // version and the status, or nothing when the time runs out or the board is closed.
    std::optional<std::pair<std::uint64_t, ServerStatus>> next(std::uint64_t seen,
                                                               std::chrono::milliseconds wait);

    // Ends the event streams: the server stops.
    void close();
    bool closed() const;

private:
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    ServerStatus status_;
    std::uint64_t version_ = 1; // above 0, so a new stream sends the status at once
    bool closed_ = false;
};

} // namespace macinfer::server
