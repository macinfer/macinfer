#include "server/status.hpp"

#include <chrono>
#include <format>

#include "core/version.hpp"
#include "server/catalog.hpp"

namespace macinfer::server {

std::string state_name(const ServerStatus& status) {
    switch (status.phase) {
    case ModelPhase::Starting:
        return "starting";
    case ModelPhase::Loading:
        return "loading";
    case ModelPhase::Unloading:
        return "unloading";
    case ModelPhase::Unloaded:
        return "unloaded";
    case ModelPhase::Loaded:
        break;
    }
    switch (status.activity) {
    case Activity::ReadingPrompt:
        return "reading-prompt";
    case Activity::Generating:
        return "generating";
    case Activity::Idle:
        break;
    }
    return "ready";
}

nlohmann::ordered_json status_json(const ServerStatus& status) {
    using Json = nlohmann::ordered_json;
    const std::string state = state_name(status);
    Json out = {{"server_version", macinfer::version()},
                {"control_api_version", kControlApiVersion},
                {"state", state}};
    const bool loaded = status.phase == ModelPhase::Loaded;
    if (loaded || status.phase == ModelPhase::Loading) {
        Json model = {{"path", status.model_path}, {"name", status.model_name}};
        if (const ServedFamily* family = served_family(status.family)) {
            const Json facts = family_json(*family);
            model["family"] = family->id;
            model["default_thinking"] = family->default_thinking;
            model["efforts"] = facts["efforts"];
            model["default_effort"] = facts["default_effort"];
        }
        if (status.model_max_context > 0) {
            model["max_context"] = status.model_max_context;
        }
        out["model"] = std::move(model);
    }
    if (state == "reading-prompt" && status.passes > 0) {
        out["prompt"] = {{"pass", status.pass}, {"passes", status.passes}};
    }
    if (state == "generating" && status.tokens_per_second > 0) {
        out["tokens_per_second"] = status.tokens_per_second;
    }
    if (loaded && !status.request_id.empty()) {
        out["request"] = {{"id", status.request_id},
                          {"input_tokens", status.input_tokens},
                          {"cached_tokens", status.cached_tokens},
                          {"output_tokens", status.output_tokens}};
    }
    out["queue_length"] = loaded ? status.queue_length : 0;
    if (loaded) {
        out["context"] = {{"used_tokens", status.context_used},
                          {"window_tokens", status.context_window}};
        Json cache = {{"size_bytes", status.cache_bytes}};
        if (status.hit_rate >= 0) {
            cache["hit_rate"] = status.hit_rate;
        }
        out["cache"] = std::move(cache);
        out["routing"] = status.cache_bonus > 0 ? "cache-aware" : "exact";
        out["cache_bonus"] = status.cache_bonus;
    }
    if (!status.error.empty()) {
        out["error"] = status.error;
    }
    return out;
}

nlohmann::ordered_json model_list_json(const ServerStatus& status) {
    using Json = nlohmann::ordered_json;
    Json data = Json::array();
    Json first = nullptr;
    if (status.phase == ModelPhase::Loaded && !status.model_name.empty()) {
        // The folder's name, as `macinfer models` lists it. A request may name any model:
        // the server runs the one that it holds. Anthropic's fields come first (type,
        // display_name, created_at), then OpenAI's (object, created, owned_by). Both name the
        // time of the load.
        const std::chrono::sys_seconds loaded{std::chrono::seconds(status.loaded_at)};
        data.push_back({{"type", "model"},
                        {"id", status.model_name},
                        {"display_name", status.model_name},
                        {"created_at", std::format("{:%FT%TZ}", loaded)},
                        {"object", "model"},
                        {"created", status.loaded_at},
                        {"owned_by", "macinfer"}});
        first = status.model_name;
    }
    return {{"object", "list"},
            {"data", std::move(data)},
            {"has_more", false},
            {"first_id", first},
            {"last_id", first}};
}

std::string status_event(const ServerStatus& status) {
    // A path or an error message can hold bytes that are not UTF-8.
    const std::string json =
        status_json(status).dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
    return "event: status\ndata: " + json + "\n\n";
}

ServerStatus StatusBoard::snapshot() const {
    const std::lock_guard lock(mutex_);
    return status_;
}

std::optional<std::pair<std::uint64_t, ServerStatus>>
StatusBoard::next(std::uint64_t seen, std::chrono::milliseconds wait) {
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, wait, [&] { return version_ > seen || closed_; });
    if (version_ <= seen) {
        return std::nullopt;
    }
    return std::pair{version_, status_};
}

void StatusBoard::close() {
    {
        const std::lock_guard lock(mutex_);
        closed_ = true;
    }
    changed_.notify_all();
}

bool StatusBoard::closed() const {
    const std::lock_guard lock(mutex_);
    return closed_;
}

} // namespace macinfer::server
