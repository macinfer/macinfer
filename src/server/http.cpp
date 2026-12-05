#include "server/http.hpp"

#include <httplib.h>

#include <format>
#include <optional>

#include "server/catalog.hpp"
#include "server/chat_completions.hpp"
#include "server/openai.hpp"
#include "server/responses.hpp"

namespace macinfer::server {
namespace {

constexpr std::string_view kChatCompletions = "/v1/chat/completions";
constexpr std::string_view kResponses = "/v1/responses";

void reply_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(error_body(error), "application/json");
}

void reply_openai_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    res.set_content(openai_error_body(error), "application/json");
}

// The Host header of a client on this Mac: 127.0.0.1 or localhost, with the server's port.
bool local_host(const std::string& host, int port) {
    const std::string suffix = ":" + std::to_string(port);
    for (const char* name : {"127.0.0.1", "localhost"}) {
        if (host == std::string(name) + suffix || (port == 80 && host == name)) {
            return true;
        }
    }
    return false;
}

// Applies one update of the engine to the message, and returns the events to send. `ended`
// becomes true at the last one.
std::string apply(MessageStream& stream, const Update& update, bool& ended) {
    switch (update.kind) {
    case Update::Kind::Started:
        return stream.start(update.input_tokens, update.cached_tokens);
    case Update::Kind::Reasoning:
        return stream.reasoning(update.text);
    case Update::Kind::Answer:
        return stream.answer(update.text);
    case Update::Kind::ToolCalls:
        return stream.tool_calls(update.tool_calls);
    case Update::Kind::Finished:
        ended = true;
        return stream.finish(update.stop_reason, update.stop_sequence, update.output_tokens);
    case Update::Kind::Failed:
        ended = true;
        return stream.error(update.error);
    }
    return {};
}

// The same for a Chat Completions answer.
std::string apply(CompletionStream& stream, const Update& update, bool& ended) {
    switch (update.kind) {
    case Update::Kind::Started:
        return stream.start(update.input_tokens, update.cached_tokens);
    case Update::Kind::Reasoning:
        return stream.reasoning(update.text);
    case Update::Kind::Answer:
        return stream.answer(update.text);
    case Update::Kind::ToolCalls:
        return stream.tool_calls(update.tool_calls);
    case Update::Kind::Finished:
        ended = true;
        return stream.finish(update.stop_reason, update.output_tokens);
    case Update::Kind::Failed:
        ended = true;
        return stream.error(update.error);
    }
    return {};
}

// The same for a Responses answer.
std::string apply(ResponseStream& stream, const Update& update, bool& ended) {
    switch (update.kind) {
    case Update::Kind::Started:
        return stream.start(update.input_tokens, update.cached_tokens);
    case Update::Kind::Reasoning:
        return stream.reasoning(update.text);
    case Update::Kind::Answer:
        return stream.answer(update.text);
    case Update::Kind::ToolCalls:
        return stream.tool_calls(update.tool_calls);
    case Update::Kind::Finished:
        ended = true;
        return stream.finish(update.stop_reason, update.output_tokens);
    case Update::Kind::Failed:
        ended = true;
        return stream.error(update.error);
    }
    return {};
}

std::int64_t unix_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace

struct HttpServer::JobSettings {
    std::optional<int> max_tokens;     // nothing: the answer can run to the end of the context
    std::optional<std::uint64_t> seed; // nothing: the server's seed plus the request's number
    ToolChoice tool_choice;
};

std::expected<std::shared_ptr<Job>, ApiError> HttpServer::submit(const MessagesRequest& request,
                                                                 const JobSettings& settings) {
    auto job = std::make_shared<Job>();
    JobRequest& run = job->request;
    // The model, held until the job is in its engine's queue. Then the job's channel carries
    // the rest, and an unload need not wait for this request.
    const ModelHost::Lease model = host_.acquire(options_.load_wait);
    if (!model) {
        const std::string error = status_.snapshot().error;
        return std::unexpected(
            ApiError{503, "api_error",
                     "no model is loaded: POST /macinfer/v1/model loads one" +
                         (error.empty() ? std::string() : "; the last load failed: " + error)});
    }
    auto prompt = prompt_tokens(request, model.tokenizer(), model.answers());
    if (!prompt) {
        return std::unexpected(invalid_request(prompt.error().describe()));
    }
    const auto tokens = static_cast<std::int64_t>(prompt->tokens.size());
    const std::int64_t limit = model.engine().max_context();
    if (tokens >= limit) {
        return std::unexpected(invalid_request(
            std::format("prompt is too long: {} tokens > {} maximum", tokens, limit - 1)));
    }
    run.message_id = new_message_id();
    run.prompt = std::move(prompt->tokens);
    run.base = prompt->base;
    // The answer ends before the context does.
    run.max_new_tokens = static_cast<int>(
        std::min<std::int64_t>(settings.max_tokens.value_or(limit - tokens), limit - tokens));
    run.sampling = options_.sampling;
    if (request.temperature) {
        run.sampling.temperature = static_cast<float>(*request.temperature);
    }
    if (request.top_p) {
        run.sampling.top_p = static_cast<float>(*request.top_p);
    }
    const std::uint64_t number = requests_++;
    run.sampling.seed = settings.seed ? *settings.seed : options_.sampling.seed + number;
    run.thinking = request.chat.thinking;
    run.stop_sequences = request.stop_sequences;
    if (settings.tool_choice.mode == ToolChoice::Mode::Function) {
        auto forced = forced_call_tokens(model.tokenizer(), settings.tool_choice.name);
        if (!forced) {
            return std::unexpected(api_error(forced.error().describe()));
        }
        run.forced_call = std::move(*forced);
    }
    run.tool_calls = settings.tool_choice.mode != ToolChoice::Mode::None;
    if (!model.engine().submit(job)) {
        return std::unexpected(overloaded_error("the server is busy: too many requests wait"));
    }
    return job;
}

HttpServer::HttpServer(ModelHost& host, StatusBoard& status, ServerOptions options)
    : host_(host), status_(status), options_(std::move(options)),
      server_(std::make_unique<httplib::Server>()) {
    // The status names the family of every model that this server loads.
    status_.update([this](ServerStatus& s) { s.family = options_.family; });
    // Each waiting request holds a thread while it streams, so the pool must hold more than
    // the agents that one client runs at the same time.
    server_->new_task_queue = [threads = options_.threads] {
        return new httplib::ThreadPool(threads);
    };
    server_->set_tcp_nodelay(true);
    // On macOS, closing the listening socket does not wake a thread that waits in accept().
    // With an idle interval, the accept loop waits in select() for at most this long, then
    // sees that stop() closed the socket.
    server_->set_idle_interval(std::chrono::milliseconds(200));
    routes();
}

HttpServer::~HttpServer() {
    stop();
}

Status HttpServer::bind() {
    if (options_.port == 0) {
        port_ = server_->bind_to_any_port(options_.host);
        if (port_ <= 0) {
            return fail(ErrorCode::Io, "cannot listen on {}", options_.host);
        }
        return {};
    }
    if (!server_->bind_to_port(options_.host, options_.port)) {
        return fail(ErrorCode::Io, "cannot listen on {}:{}: is the port in use?", options_.host,
                    options_.port);
    }
    port_ = options_.port;
    return {};
}

Status HttpServer::listen() {
    if (!server_->listen_after_bind()) {
        return fail(ErrorCode::Io, "the server on {}:{} stopped with an error", options_.host,
                    port_);
    }
    return {};
}

void HttpServer::stop() {
    if (server_) {
        server_->stop();
    }
}

void HttpServer::routes() {
    server_->set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        using Handler = httplib::Server::HandlerResponse;
        // Each API's clients read the error in their own shape.
        const auto refuse = [&](const ApiError& error) {
            if (req.path == kChatCompletions || req.path == kResponses) {
                reply_openai_error(res, error);
            } else {
                reply_error(res, error);
            }
            return Handler::Handled;
        };
        if (req.has_header("Origin")) {
            return refuse({403, "permission_error",
                           "this server does not answer web pages (the request has an Origin)"});
        }
        if (!local_host(req.get_header_value("Host"), port_)) {
            return refuse({403, "permission_error",
                           "this server answers only requests to 127.0.0.1 or localhost"});
        }
        if (!options_.api_key.empty() && req.get_header_value("x-api-key") != options_.api_key &&
            req.get_header_value("Authorization") != "Bearer " + options_.api_key) {
            return refuse({401, "authentication_error", "a valid API key is required"});
        }
        return Handler::Unhandled;
    });

    server_->Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });

    // The loaded model, or an empty list (status.hpp).
    server_->Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        res.set_content(model_list_json(status_.snapshot())
                            .dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                        "application/json");
    });

    server_->Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        auto request = parse_messages_request(req.body);
        if (!request) {
            return reply_error(res, request.error());
        }
        auto submitted = submit(*request, {.max_tokens = request->max_tokens});
        if (!submitted) {
            return reply_error(res, submitted.error());
        }
        const std::shared_ptr<Job> job = std::move(*submitted);
        auto stream = std::make_shared<MessageStream>(
            job->request.message_id, request->model.empty() ? options_.model_name : request->model);

        if (!request->stream) {
            // The whole answer, then one JSON body.
            bool ended = false;
            while (!ended) {
                auto update = job->updates.pop(std::chrono::hours(1));
                if (!update) {
                    return reply_error(res, api_error("the answer did not finish"));
                }
                if (update->kind == Update::Kind::Failed) {
                    return reply_error(res, update->error);
                }
                (void)apply(*stream, *update, ended);
            }
            res.set_content(stream->message().dump(
                                -1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                            "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        auto started = std::make_shared<bool>(false);
        res.set_chunked_content_provider(
            "text/event-stream",
            [job, stream, started, keep_alive = options_.keep_alive](std::size_t,
                                                                     httplib::DataSink& sink) {
                std::string out;
                bool ended = false;
                if (auto update = job->updates.pop(keep_alive)) {
                    *started = *started || update->kind == Update::Kind::Started;
                    out = apply(*stream, *update, ended);
                } else if (job->updates.closed()) {
                    // The engine stopped without an end: the server shuts down.
                    out = stream->error(api_error("the server stopped"));
                    ended = true;
                } else {
                    // Before message_start a comment, which strict clients skip, then pings.
                    out = *started ? MessageStream::ping() : MessageStream::keepalive();
                }
                if (!out.empty() && !sink.write(out.data(), out.size())) {
                    job->cancel(Cancel::ClientLeft);
                    return false;
                }
                if (ended) {
                    sink.done();
                }
                return true;
            },
            [job](bool success) {
                if (!success) {
                    job->cancel(Cancel::ClientLeft);
                }
            });
    });

    server_->Post(std::string(kChatCompletions), [this](const httplib::Request& req,
                                                        httplib::Response& res) {
        auto chat = parse_chat_request(req.body);
        if (!chat) {
            return reply_openai_error(res, chat.error());
        }
        auto request = chat_messages_request(*chat);
        if (!request) {
            return reply_openai_error(res, request.error());
        }
        auto submitted = submit(
            *request,
            {.max_tokens = chat->max_tokens, .seed = chat->seed, .tool_choice = chat->tool_choice});
        if (!submitted) {
            return reply_openai_error(res, submitted.error());
        }
        const std::shared_ptr<Job> job = std::move(*submitted);
        auto stream = std::make_shared<CompletionStream>(
            job->request.message_id, chat->model.empty() ? options_.model_name : chat->model,
            unix_seconds(), chat->include_usage);

        if (!chat->stream) {
            bool ended = false;
            while (!ended) {
                auto update = job->updates.pop(std::chrono::hours(1));
                if (!update) {
                    return reply_openai_error(res, api_error("the answer did not finish"));
                }
                if (update->kind == Update::Kind::Failed) {
                    return reply_openai_error(res, update->error);
                }
                (void)apply(*stream, *update, ended);
            }
            res.set_content(stream->completion().dump(
                                -1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                            "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [job, stream, keep_alive = options_.keep_alive](std::size_t, httplib::DataSink& sink) {
                std::string out;
                bool ended = false;
                if (auto update = job->updates.pop(keep_alive)) {
                    out = apply(*stream, *update, ended);
                } else if (job->updates.closed()) {
                    // The engine stopped without an end: the server shuts down.
                    out = stream->error(api_error("the server stopped"));
                    ended = true;
                } else {
                    out = CompletionStream::keepalive();
                }
                if (!out.empty() && !sink.write(out.data(), out.size())) {
                    job->cancel(Cancel::ClientLeft);
                    return false;
                }
                if (ended) {
                    sink.done();
                }
                return true;
            },
            [job](bool success) {
                if (!success) {
                    job->cancel(Cancel::ClientLeft);
                }
            });
    });

    // The Responses API reads its request into a ChatRequest, so the model maps it with the
    // code of the Chat Completions route (responses.hpp, ADR-090).
    server_->Post(std::string(kResponses), [this](const httplib::Request& req,
                                                  httplib::Response& res) {
        auto parsed = parse_responses_request(req.body);
        if (!parsed) {
            return reply_openai_error(res, parsed.error());
        }
        const ChatRequest& chat = parsed->chat;
        auto request = chat_messages_request(chat);
        if (!request) {
            return reply_openai_error(res, request.error());
        }
        auto submitted =
            submit(*request, {.max_tokens = chat.max_tokens, .tool_choice = chat.tool_choice});
        if (!submitted) {
            return reply_openai_error(res, submitted.error());
        }
        const std::shared_ptr<Job> job = std::move(*submitted);
        auto stream = std::make_shared<ResponseStream>(
            job->request.message_id, chat.model.empty() ? options_.model_name : chat.model,
            unix_seconds(), *parsed);

        if (!chat.stream) {
            bool ended = false;
            while (!ended) {
                auto update = job->updates.pop(std::chrono::hours(1));
                if (!update) {
                    return reply_openai_error(res, api_error("the answer did not finish"));
                }
                if (update->kind == Update::Kind::Failed) {
                    return reply_openai_error(res, update->error);
                }
                (void)apply(*stream, *update, ended);
            }
            res.set_content(stream->response().dump(
                                -1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                            "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [job, stream, keep_alive = options_.keep_alive](std::size_t, httplib::DataSink& sink) {
                std::string out;
                bool ended = false;
                if (auto update = job->updates.pop(keep_alive)) {
                    out = apply(*stream, *update, ended);
                } else if (job->updates.closed()) {
                    // The engine stopped without an end: the server shuts down.
                    out = stream->error(api_error("the server stopped"));
                    ended = true;
                } else {
                    out = stream->keepalive();
                }
                if (!out.empty() && !sink.write(out.data(), out.size())) {
                    job->cancel(Cancel::ClientLeft);
                    return false;
                }
                if (ended) {
                    sink.done();
                }
                return true;
            },
            [job](bool success) {
                if (!success) {
                    job->cancel(Cancel::ClientLeft);
                }
            });
    });

    control_routes();

    server_->set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.body.empty()) {
            res.set_content(
                error_body({res.status, res.status == 404 ? "not_found_error" : "api_error",
                            res.status == 404 ? "not found" : "error"}),
                "application/json");
        }
    });
}

void HttpServer::control_routes() {
    const auto reply_status = [this](httplib::Response& res, int code) {
        res.status = code;
        res.set_content(status_json(status_.snapshot())
                            .dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                        "application/json");
    };

    server_->Get("/macinfer/v1/status",
                 [reply_status](const httplib::Request&, httplib::Response& res) {
                     reply_status(res, 200);
                 });

    // What this server runs, and every family that serve runs (catalog.hpp).
    server_->Get("/macinfer/v1/capabilities",
                 [this](const httplib::Request&, httplib::Response& res) {
                     res.set_content(capabilities_json(options_.family).dump(), "application/json");
                 });

    server_->Get("/macinfer/v1/events", [this](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        auto seen = std::make_shared<std::uint64_t>(0); // the version that went out last
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, seen, keep_alive = options_.keep_alive](std::size_t, httplib::DataSink& sink) {
                std::string out;
                if (auto next = status_.next(*seen, keep_alive)) {
                    *seen = next->first;
                    out = status_event(next->second);
                } else if (status_.closed()) {
                    sink.done(); // the server stops
                    return true;
                } else {
                    // A comment line: a client that went away shows up as a failed write.
                    out = ": keepalive\n\n";
                }
                return sink.write(out.data(), out.size());
            });
    });

    server_->Post("/macinfer/v1/cancel", [this](const httplib::Request& req,
                                                httplib::Response& res) {
        std::string message_id;
        if (req.body.find_first_not_of(" \t\r\n") != std::string::npos) {
            const auto json = nlohmann::json::parse(req.body, nullptr, false);
            if (!json.is_object() ||
                (json.contains("message_id") && !json["message_id"].is_string())) {
                return reply_error(
                    res, invalid_request(R"(the body must be {} or {"message_id": "msg_..."})"));
            }
            message_id = json.value("message_id", std::string());
        }
        const nlohmann::ordered_json body = {{"cancelled", host_.cancel(message_id)}};
        res.set_content(body.dump(), "application/json");
    });

    server_->Post("/macinfer/v1/model", [this, reply_status](const httplib::Request& req,
                                                             httplib::Response& res) {
        auto request = parse_model_request(req.body);
        if (!request) {
            return reply_error(res, request.error());
        }
        if (auto started = host_.load(*request); !started) {
            return reply_error(res, started.error());
        }
        reply_status(res, 202); // the load runs: the status and the events show its end
    });

    server_->Delete("/macinfer/v1/model",
                    [this, reply_status](const httplib::Request&, httplib::Response& res) {
                        if (auto unloaded = host_.unload(); !unloaded) {
                            return reply_error(res, unloaded.error());
                        }
                        reply_status(res, 200);
                    });
}

} // namespace macinfer::server
