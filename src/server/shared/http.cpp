// The HTTP side of the shared server (server/shared/http.hpp; design doc: Architecture;
// `macinfer serve`).
#include "server/shared/http.hpp"

#include <httplib.h>

#include <format>

#include "server/catalog.hpp"
#include "server/openai.hpp"
#include "server/responses.hpp"

namespace macinfer::server::shared {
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

// Polls a non-streaming job for engine updates and checks whether the client closed the socket.
// Checking both on pop timeouts and at a fixed interval catches drops during prompt prefill and
// during fast token decode.
template <class Stream>
std::optional<ApiError> collect_non_streaming(Job& job, const httplib::Request& req,
                                              Stream& stream) {
    constexpr auto kPoll = std::chrono::milliseconds(500);
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::hours(1);
    auto next_check = start + kPoll;
    bool ended = false;
    while (!ended) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            job.cancel(Cancel::ClientLeft);
            return api_error("the answer did not finish");
        }
        if (now >= next_check) {
            if (req.is_connection_closed()) {
                job.cancel(Cancel::ClientLeft);
                return api_error("the client closed the connection");
            }
            next_check = now + kPoll;
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        const auto wait = std::min(kPoll, std::max(remaining, std::chrono::milliseconds(1)));
        auto update = job.updates.pop(wait);
        if (!update) {
            if (job.updates.closed()) {
                return api_error("the answer did not finish");
            }
            if (req.is_connection_closed()) {
                job.cancel(Cancel::ClientLeft);
                return api_error("the client closed the connection");
            }
            next_check = std::chrono::steady_clock::now() + kPoll;
            continue;
        }
        if (update->kind == Update::Kind::Failed) {
            return update->error;
        }
        (void)apply(stream, *update, ended);
    }
    return std::nullopt;
}

// Waits for the next streaming update in short slices so httplib tests peer liveness quickly
// during queue waits and prompt reads while keeping the configured keep-alive cadence.
template <class Stream, class KeepAliveFn>
void set_sse_provider(httplib::Response& res, std::shared_ptr<Job> job,
                      std::shared_ptr<Stream> stream, std::chrono::milliseconds keep_alive,
                      KeepAliveFn keep_alive_text) {
    res.set_header("Cache-Control", "no-cache");
    const auto slice = std::min(keep_alive, std::chrono::milliseconds(500));
    auto last_write =
        std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
    res.set_chunked_content_provider(
        "text/event-stream",
        [job, stream, keep_alive, slice, last_write,
         keep_alive_text = std::move(keep_alive_text)](std::size_t, httplib::DataSink& sink) {
            std::string out;
            bool ended = false;
            if (auto update = job->updates.pop(slice)) {
                *last_write = std::chrono::steady_clock::now();
                out = apply(*stream, *update, ended);
            } else if (job->updates.closed()) {
                // The engine stopped without an end: the server shuts down.
                out = stream->error(api_error("the server stopped"));
                ended = true;
            } else {
                const auto now = std::chrono::steady_clock::now();
                if (now - *last_write < keep_alive) {
                    // Return true without writing so httplib tests whether the peer is still alive.
                    return true;
                }
                *last_write = now;
                out = keep_alive_text();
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
}

} // namespace

std::expected<HttpServer::Submitted, ApiError>
HttpServer::submit(const RequestMaker& make, std::optional<std::uint64_t> seed) {
    auto job = std::make_shared<Job>();
    JobRequest& run = job->request;
    // The model, held until the job is in its engine's queue. Then the job's channel carries
    // the rest, and an unload need not wait for this request. The request needs the model's
    // format already: a tool reference shows the tool's spec as the format writes it.
    const ModelHost::Lease model = host_.acquire(options_.load_wait);
    if (!model) {
        const std::string error = status_.snapshot().error;
        return std::unexpected(
            ApiError{503, "api_error",
                     "no model is loaded: POST /macinfer/v1/model loads one" +
                         (error.empty() ? std::string() : "; the last load failed: " + error)});
    }
    const ChatFormat& format = model.format();
    auto request = make(format);
    if (!request) {
        return std::unexpected(request.error());
    }
    if (auto checked = format.check(*request); !checked) {
        return std::unexpected(checked.error());
    }
    auto prompt = format.prompt_tokens(*request, model.tokenizer(), model.answers());
    if (!prompt) {
        return std::unexpected(invalid_request(prompt.error().describe()));
    }
    auto parser = format.parser(*request, model.tokenizer());
    if (!parser) {
        return std::unexpected(invalid_request(parser.error().describe()));
    }
    run.parser = std::move(*parser);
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
    const std::int64_t room = limit - tokens;
    run.max_new_tokens = static_cast<int>(
        request->max_tokens > 0 ? std::min<std::int64_t>(request->max_tokens, room) : room);
    run.sampling = options_.sampling;
    if (request->temperature) {
        run.sampling.temperature = static_cast<float>(*request->temperature);
    }
    if (request->top_p) {
        run.sampling.top_p = static_cast<float>(*request->top_p);
    }
    const std::uint64_t number = requests_++;
    run.sampling.seed = seed ? *seed : options_.sampling.seed + number;
    run.tool_calls = request->tool_choice.mode != ToolChoice::Mode::None;
    if (!model.engine().submit(job)) {
        return std::unexpected(overloaded_error("the server is busy: too many requests wait"));
    }
    return Submitted{.job = std::move(job), .request = std::move(*request)};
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
        auto submitted = submit(
            [&](const ChatFormat& format) { return parse_messages_request(req.body, format); },
            std::nullopt);
        if (!submitted) {
            return reply_error(res, submitted.error());
        }
        const std::shared_ptr<Job> job = std::move(submitted->job);
        const MessagesRequest* request = &submitted->request;
        auto stream = std::make_shared<MessageStream>(
            job->request.message_id, request->model.empty() ? options_.model_name : request->model);

        if (!request->stream) {
            // The whole answer, then one JSON body.
            if (auto error = collect_non_streaming(*job, req, *stream)) {
                return reply_error(res, *error);
            }
            res.set_content(stream->message().dump(
                                -1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                            "application/json");
            return;
        }

        auto started = std::make_shared<bool>(false);
        const auto slice = std::min(options_.keep_alive, std::chrono::milliseconds(500));
        auto last_write = std::make_shared<std::chrono::steady_clock::time_point>(
            std::chrono::steady_clock::now());
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [job, stream, started, keep_alive = options_.keep_alive, slice,
             last_write](std::size_t, httplib::DataSink& sink) {
                std::string out;
                bool ended = false;
                if (auto update = job->updates.pop(slice)) {
                    *last_write = std::chrono::steady_clock::now();
                    *started = *started || update->kind == Update::Kind::Started;
                    out = apply(*stream, *update, ended);
                } else if (job->updates.closed()) {
                    // The engine stopped without an end: the server shuts down.
                    out = stream->error(api_error("the server stopped"));
                    ended = true;
                } else {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - *last_write < keep_alive) {
                        return true;
                    }
                    *last_write = now;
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
        auto submitted = submit(
            [&](const ChatFormat& format) { return format.chat_request(*chat); }, chat->seed);
        if (!submitted) {
            return reply_openai_error(res, submitted.error());
        }
        const std::shared_ptr<Job> job = std::move(submitted->job);
        auto stream = std::make_shared<CompletionStream>(
            job->request.message_id, chat->model.empty() ? options_.model_name : chat->model,
            unix_seconds(), chat->include_usage);

        if (!chat->stream) {
            if (auto error = collect_non_streaming(*job, req, *stream)) {
                return reply_openai_error(res, *error);
            }
            res.set_content(stream->completion().dump(
                                -1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                            "application/json");
            return;
        }

        set_sse_provider(res, job, stream, options_.keep_alive,
                         [] { return CompletionStream::keepalive(); });
    });

    // The Responses API reads its request into a ChatRequest, so the format maps it with the
    // code of the Chat Completions route (server/responses.hpp, ADR-090).
    server_->Post(std::string(kResponses), [this](const httplib::Request& req,
                                                  httplib::Response& res) {
        auto parsed = parse_responses_request(req.body);
        if (!parsed) {
            return reply_openai_error(res, parsed.error());
        }
        const ChatRequest& chat = parsed->chat;
        auto submitted = submit([&](const ChatFormat& format) { return format.chat_request(chat); },
                                std::nullopt);
        if (!submitted) {
            return reply_openai_error(res, submitted.error());
        }
        const std::shared_ptr<Job> job = std::move(submitted->job);
        auto stream = std::make_shared<ResponseStream>(
            job->request.message_id, chat.model.empty() ? options_.model_name : chat.model,
            unix_seconds(), *parsed);

        if (!chat.stream) {
            if (auto error = collect_non_streaming(*job, req, *stream)) {
                return reply_openai_error(res, *error);
            }
            res.set_content(stream->response().dump(
                                -1, ' ', false, nlohmann::ordered_json::error_handler_t::replace),
                            "application/json");
            return;
        }

        set_sse_provider(res, job, stream, options_.keep_alive,
                         [stream] { return stream->keepalive(); });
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
        auto request = parse_model_request(req.body, options_.cache_aware_routing);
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

} // namespace macinfer::server::shared
