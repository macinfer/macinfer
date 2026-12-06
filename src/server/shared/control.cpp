// The loaded model of the shared server (server/shared/control.hpp; design doc: Architecture;
// `macinfer serve`).
#include "server/shared/control.hpp"

#include <chrono>
#include <format>
#include <nlohmann/json.hpp>

#include "metal/foundation.hpp"
#include "model/family.hpp"

namespace macinfer::server::shared {
namespace {

// A name for the status while the folder loads: the folder's name.
std::string folder_name(const std::filesystem::path& path) {
    const auto name = path.filename();
    return name.empty() ? path.parent_path().filename().string() : name.string();
}

void clear_model(ServerStatus& status) {
    status.activity = Activity::Idle;
    status.model_path.clear();
    status.model_name.clear();
    status.model_max_context = 0;
    status.context_window = 0;
    status.cache_bonus = 0.0f;
    status.context_used = 0;
    status.cache_bytes = 0;
    status.hit_rate = -1.0;
    status.queue_length = 0;
    status.request_id.clear();
    status.pass = 0;
    status.passes = 0;
    status.tokens_per_second = 0.0;
}

ApiError busy_error() {
    return {409, "invalid_request_error",
            "a model loads or unloads now: try again when the state is ready or unloaded"};
}

} // namespace

std::expected<ModelRequest, ApiError> parse_model_request(std::string_view body,
                                                          bool cache_aware_routing) {
    ModelRequest request;
    if (body.find_first_not_of(" \t\r\n") == std::string_view::npos) {
        return request;
    }
    const auto json = nlohmann::json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (!json.is_object()) {
        return std::unexpected(invalid_request("the body must be a JSON object"));
    }
    // A number at least `low`, or an error that names the field.
    const auto number = [](const nlohmann::json& value, const char* name,
                           double low) -> std::expected<double, ApiError> {
        if (!value.is_number() || value.get<double>() < low) {
            return std::unexpected(
                invalid_request(std::format("{} must be a number of at least {}", name, low)));
        }
        return value.get<double>();
    };
    for (const auto& [key, value] : json.items()) {
        if (key == "path") {
            if (!value.is_string() || value.get<std::string>().empty()) {
                return std::unexpected(invalid_request("path must be a folder name"));
            }
            request.path = value.get<std::string>();
        } else if (key == "cache_gb") {
            auto parsed = number(value, key.c_str(), 0);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            request.cache_gb = *parsed;
        } else if (key == "cache_bonus" && cache_aware_routing) {
            auto parsed = number(value, key.c_str(), 0);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            request.cache_bonus = *parsed;
        } else if (key == "cache_bonus") {
            if (!value.is_number() || value.get<double>() != 0.0) {
                return std::unexpected(invalid_request(
                    "cache_bonus: this model has no cache-aware routing, so it must be 0"));
            }
        } else if (key == "context") {
            if (!value.is_number_integer() || value.get<std::int64_t>() < 1) {
                return std::unexpected(invalid_request("context must be a whole number of at "
                                                       "least 1"));
            }
            request.context = value.get<std::int64_t>();
        } else {
            return std::unexpected(invalid_request(
                std::format("unknown field \"{}\": the fields are path, cache_gb{} and context",
                            key, cache_aware_routing ? ", cache_bonus" : "")));
        }
    }
    return request;
}

struct ModelHost::Session {
    std::shared_ptr<const tokenizer::BpeTokenizer> tokenizer;
    std::shared_ptr<const ChatFormat> format;
    AnswerMemory answers;
    std::unique_ptr<Engine> engine; // the last member: it uses the answers
};

Engine& ModelHost::Lease::engine() const {
    return *session_->engine;
}

const tokenizer::BpeTokenizer& ModelHost::Lease::tokenizer() const {
    return *session_->tokenizer;
}

const ChatFormat& ModelHost::Lease::format() const {
    return *session_->format;
}

AnswerMemory& ModelHost::Lease::answers() const {
    return session_->answers;
}

ModelHost::ModelHost(Loader loader, StatusBoard& status)
    : loader_(std::move(loader)), status_(status) {
    status_.update([](ServerStatus& s) {
        s.phase = ModelPhase::Unloaded;
        clear_model(s);
    });
}

ModelHost::~ModelHost() {
    shutdown();
}

ModelHost::Lease ModelHost::acquire(std::chrono::milliseconds wait) {
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, wait, [&] { return !busy_; });
    Lease lease;
    if (busy_ || !session_) {
        return lease;
    }
    // No unload holds use_ now: an unload keeps busy_ set until it lets use_ go.
    lease.use_ = std::shared_lock(use_);
    lease.session_ = session_.get();
    return lease;
}

std::expected<void, ApiError> ModelHost::load(const ModelRequest& request) {
    const std::lock_guard lock(mutex_);
    if (shut_down_) {
        return std::unexpected(overloaded_error("the server stops"));
    }
    if (busy_) {
        return std::unexpected(busy_error());
    }
    ModelRequest full = last_.value_or(ModelRequest{});
    if (!request.path.empty()) {
        full.path = request.path;
    }
    full.cache_gb = request.cache_gb ? request.cache_gb : full.cache_gb;
    full.cache_bonus = request.cache_bonus ? request.cache_bonus : full.cache_bonus;
    full.context = request.context ? request.context : full.context;
    if (full.path.empty()) {
        return std::unexpected(
            invalid_request("no model folder: give \"path\", the folder of a model"));
    }
    busy_ = true;
    const bool replaces = session_ != nullptr;
    status_.update([&](ServerStatus& s) {
        s.phase = replaces ? ModelPhase::Unloading : ModelPhase::Loading;
        s.error.clear();
    });
    // busy_ was false, so the last load thread has ended, or ends without the lock.
    if (load_thread_.joinable()) {
        load_thread_.join();
    }
    load_thread_ = std::jthread([this, full] { run_load(full); });
    return {};
}

void ModelHost::run_load(ModelRequest request) {
    {
        std::unique_lock lock(mutex_);
        if (session_) {
            unload_locked(lock);
        }
        status_.update([&](ServerStatus& s) {
            clear_model(s);
            s.phase = ModelPhase::Loading;
            s.model_path = request.path.string();
            s.model_name = folder_name(request.path);
            s.model_max_context = model_max_context(request.path).value_or(0);
        });
    }
    // The long part, without the lock: acquire() and the status answer meanwhile.
    auto loaded = [&] {
        const metal::ScopedPool pool; // the Metal objects that the load makes
        return loader_(request);
    }();

    std::unique_lock lock(mutex_);
    if (loaded && !shut_down_) {
        auto session = std::make_unique<Session>();
        session->tokenizer = std::move(loaded->tokenizer);
        session->format = std::move(loaded->format);
        status_.update([&](ServerStatus& s) {
            s.model_path = loaded->path.string();
            s.model_name = loaded->name;
            s.context_window = loaded->model.max_context;
            s.cache_bonus = loaded->cache_bonus;
        });
        loaded->engine.status = &status_;
        session->engine = std::make_unique<Engine>(std::move(loaded->model), session->answers,
                                                   std::move(loaded->engine));
        session_ = std::move(session);
        last_ = request;
        status_.update([](ServerStatus& s) {
            s.phase = ModelPhase::Loaded;
            s.loaded_at = std::chrono::duration_cast<std::chrono::seconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count();
        });
    } else {
        const std::string error = loaded ? std::string() : loaded.error().describe();
        status_.update([&](ServerStatus& s) {
            clear_model(s);
            s.phase = ModelPhase::Unloaded;
            s.error = error;
        });
    }
    busy_ = false;
    lock.unlock();
    changed_.notify_all();
}

void ModelHost::unload_locked(std::unique_lock<std::mutex>& lock) {
    std::unique_ptr<Session> session = std::move(session_);
    status_.update([](ServerStatus& s) { s.phase = ModelPhase::Unloading; });
    lock.unlock();
    {
        // Handlers that hold a lease give it back after a few milliseconds of work.
        const std::unique_lock use(use_);
        const metal::ScopedPool pool;
        // The running request and the waiting ones get an error, and the conversations go to
        // the SSD. Then the runner's buffers and the expert cache go back to macOS.
        session->engine->stop(Cancel::Unload);
        session.reset();
    }
    lock.lock();
}

std::expected<void, ApiError> ModelHost::unload() {
    std::unique_lock lock(mutex_);
    if (busy_) {
        return std::unexpected(busy_error());
    }
    if (!session_) {
        return {};
    }
    busy_ = true;
    unload_locked(lock);
    status_.update([](ServerStatus& s) {
        clear_model(s);
        s.phase = ModelPhase::Unloaded;
    });
    busy_ = false;
    lock.unlock();
    changed_.notify_all();
    return {};
}

bool ModelHost::cancel(std::string_view message_id) {
    const Lease lease = acquire(std::chrono::milliseconds(0));
    return lease && lease.engine().cancel(message_id);
}

void ModelHost::shutdown() {
    std::unique_lock lock(mutex_);
    shut_down_ = true;
    // A load cannot stop in the middle: it ends, and run_load() drops what it loaded.
    changed_.wait(lock, [&] { return !busy_; });
    lock.unlock();
    if (load_thread_.joinable()) {
        load_thread_.join();
    }
    lock.lock();
    if (session_) {
        busy_ = true;
        unload_locked(lock);
        status_.update([](ServerStatus& s) {
            clear_model(s);
            s.phase = ModelPhase::Unloaded;
        });
        busy_ = false;
    }
    lock.unlock();
    changed_.notify_all();
}

} // namespace macinfer::server::shared
