// Tests for the model host of the shared server of `macinfer serve` (server/shared/control.hpp,
// and the /macinfer/v1/ routes of server/shared/http.hpp), with the scripted fake model, the
// Qwen 4 format and a byte tokenizer with Qwen 4's control tokens. They are copies of
// inkling2_control_test.cpp for the shared server. The status board is shared, so its own tests
// stay in control_test.cpp.
#include <gtest/gtest.h>

#include "server/http_client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <format>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

#include "server/catalog.hpp"
#include "server/qwen4/format.hpp"
#include "server/shared/control.hpp"
#include "server/shared/engine.hpp"
#include "server/shared/http.hpp"
#include "server/shared_fake_model.hpp"
#include "server/status.hpp"
#include "test_support.hpp"
#include "tokenizer/qwen4_byte_tokenizer.hpp"

namespace macinfer::server::shared {
namespace {

using namespace std::chrono_literals;

// Waits until `done` is true, at most 10 s.
template <class Done> bool wait_for(Done done) {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (!done()) {
        if (std::chrono::steady_clock::now() > end) {
            return false;
        }
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

// The model's answer of plain text after a prompt with the effort off: the text and the end
// token.
std::string said(std::string_view text) {
    return std::string(text) + "<|im_end|>";
}

// The routes that need no model, on a server of Qwen 4 that never loads one.
TEST(Qwen4ControlHttp, AnUnloadedServerNamesItsFamilyAndNoModel) {
    StatusBoard status;
    ModelHost host(
        [](const ModelRequest&) -> Result<LoadedModel> {
            return fail(ErrorCode::NotFound, "no model in this test");
        },
        status);
    ServerOptions options;
    options.port = 0;
    options.api_key = "secret";
    options.family = "qwen4";
    HttpServer http(host, status, options);
    EXPECT_EQ(status.snapshot().family, "qwen4");
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const test::HttpHeaders key = {{"x-api-key", "secret"}};

    auto denied = client.Get("/macinfer/v1/capabilities");
    auto capabilities = client.Get("/macinfer/v1/capabilities", key);
    auto models = client.Get("/v1/models", key);
    http.stop();
    ASSERT_TRUE(denied && capabilities && models);
    EXPECT_EQ(denied->status, 401) << "the same key as the status";
    EXPECT_EQ(capabilities->status, 200);
    const auto json = nlohmann::ordered_json::parse(capabilities->body);
    EXPECT_EQ(json, capabilities_json("qwen4"));
    EXPECT_EQ(models->status, 200);
    EXPECT_TRUE(nlohmann::json::parse(models->body)["data"].empty());
}

class Qwen4Control : public ::testing::Test {
protected:
    Qwen4Control() : tokens_(test::qwen4_byte_tokenizer(dir_)), tokenizer_(&tokens_) {}

    std::vector<std::int32_t> encode(std::string_view text) const {
        auto ids = tokenizer_->encode(text, true);
        EXPECT_TRUE(ids);
        return ids ? *ids : std::vector<std::int32_t>{};
    }
    static std::vector<Update> drain(Job& job) {
        std::vector<Update> out;
        while (auto update = job.updates.pop(std::chrono::seconds(10))) {
            out.push_back(std::move(*update));
        }
        return out;
    }
    // The parser of a request with the effort off, for jobs that the tests give the engine.
    std::unique_ptr<OutputParser> parser() const {
        const auto format = qwen4::qwen4_format();
        auto request = parse_messages_request(R"({"max_tokens": 1, "thinking": {"type": "disabled"},
          "messages": [{"role": "user", "content": "x"}]})",
                                              *format);
        EXPECT_TRUE(request);
        auto made = format->parser(*request, *tokenizer_);
        EXPECT_TRUE(made);
        return made ? std::move(*made) : nullptr;
    }

    // A loader for the fake model. Each load counts, and keeps the request that it got.
    Loader loader(FakeModel& fake, std::int64_t max_context = 4096) {
        return [this, &fake, max_context](const ModelRequest& request) -> Result<LoadedModel> {
            ++loads_;
            last_request_ = request;
            if (block_loads_) {
                (void)wait_for([&] { return !block_loads_.load(); });
            }
            if (fail_loads_) {
                return fail(ErrorCode::NotFound, "no weights in {}", request.path.string());
            }
            // A stand-in for the model's memory: it lives as long as the model's functions.
            auto memory = std::make_shared<int>(0);
            memory_ = memory;
            EngineModel model = fake.engine(max_context);
            model.reset = [&fake, memory] { ++fake.resets; };
            return LoadedModel{.model = std::move(model),
                               .tokenizer = {std::shared_ptr<void>(), tokenizer_},
                               .format = qwen4::qwen4_format(),
                               .path = request.path,
                               .name = "fake model"};
        };
    }

    AnswerMemory answers_;
    std::atomic<int> loads_ = 0;
    std::atomic<bool> block_loads_ = false;
    std::atomic<bool> fail_loads_ = false;
    ModelRequest last_request_;
    std::weak_ptr<int> memory_;
    test::TempDir dir_;
    tokenizer::BpeTokenizer tokens_;
    tokenizer::BpeTokenizer* tokenizer_;
};

// While the engine reads a prompt in three pieces, the status names each piece. While it
// writes, it counts the tokens and gives the speed and the cache's hit rate. At the end it
// is ready again, with the tokens that the model holds.
TEST_F(Qwen4Control, TheEngineReportsEachPieceAndToken) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    status.update([](ServerStatus& s) { s.phase = ModelPhase::Loaded; });
    Engine engine(fake.engine(8192), answers_, {.status = &status});
    EXPECT_EQ(state_name(status.snapshot()), "ready");

    std::vector<std::pair<std::size_t, std::size_t>> pieces;
    fake.on_read = [&] {
        const ServerStatus now = status.snapshot();
        EXPECT_EQ(state_name(now), "reading-prompt");
        EXPECT_EQ(now.request_id, "msg_p");
        pieces.emplace_back(now.pass, now.passes);
    };
    std::vector<std::int64_t> counts;
    fake.on_decode = [&] {
        const ServerStatus now = status.snapshot();
        EXPECT_EQ(state_name(now), "generating");
        counts.push_back(now.output_tokens);
    };
    const auto answer = encode(said("one two three four"));
    fake.script(answer);
    auto job = std::make_shared<Job>();
    // 5,000 tokens: pieces of 2,048, 2,048 and 904.
    job->request = {.message_id = "msg_p",
                    .prompt = std::vector<std::int32_t>(5000, 100),
                    .max_new_tokens = 50,
                    .parser = parser()};
    ASSERT_TRUE(engine.submit(job));
    const auto updates = drain(*job);
    ASSERT_FALSE(updates.empty());
    EXPECT_EQ(updates.back().kind, Update::Kind::Finished);

    EXPECT_EQ(pieces, (std::vector<std::pair<std::size_t, std::size_t>>{{1, 3}, {2, 3}, {3, 3}}));
    // Each decode step sees the tokens before it: the status changes before the next step.
    ASSERT_EQ(counts.size(), answer.size() - 1);
    for (std::size_t i = 0; i < counts.size(); ++i) {
        EXPECT_EQ(counts[i], static_cast<std::int64_t>(i + 1));
    }
    ASSERT_TRUE(wait_for([&] { return state_name(status.snapshot()) == "ready"; }));
    const ServerStatus end = status.snapshot();
    EXPECT_TRUE(end.request_id.empty());
    EXPECT_EQ(end.input_tokens, 5000);
    EXPECT_EQ(end.output_tokens, static_cast<std::int64_t>(answer.size()));
    EXPECT_EQ(end.context_used, static_cast<std::int64_t>(5000 + answer.size() - 1));
    EXPECT_DOUBLE_EQ(end.hit_rate, 0.75);
    EXPECT_EQ(end.cache_bytes, 1000U);
    EXPECT_EQ(end.queue_length, 0U);
}

// A cancelled request gets an error event with status 499, which clients do not retry. A
// waiting one leaves the queue at once. The engine goes on with the next request.
TEST_F(Qwen4Control, ACancelledRequestGetsAnError) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    Engine engine(fake.engine(4096), answers_, {.status = &status});
    fake.script(encode(said("a b c d e f g h i j k l m n o p")));
    auto running = std::make_shared<Job>();
    running->request = {
        .message_id = "msg_run", .prompt = {5, 6, 7}, .max_new_tokens = 50, .parser = parser()};
    auto waiting = std::make_shared<Job>();
    waiting->request = {
        .message_id = "msg_wait", .prompt = {5, 6, 8}, .max_new_tokens = 50, .parser = parser()};
    int steps = 0;
    bool cancelled_wrong = true;
    bool cancelled_waiting = false;
    bool cancelled_running = false;
    std::size_t queue_after = 99;
    fake.on_decode = [&] {
        if (++steps == 2) {
            // On the engine thread, while the first request runs: the second one waits.
            EXPECT_TRUE(engine.submit(waiting));
            cancelled_wrong = engine.cancel("msg_other");
            cancelled_waiting = engine.cancel("msg_wait");
            queue_after = status.snapshot().queue_length;
            cancelled_running = engine.cancel("");
        }
    };
    ASSERT_TRUE(engine.submit(running));
    const auto updates = drain(*running);
    EXPECT_FALSE(cancelled_wrong);
    EXPECT_TRUE(cancelled_waiting);
    EXPECT_TRUE(cancelled_running);
    EXPECT_EQ(queue_after, 0U);
    ASSERT_FALSE(updates.empty());
    EXPECT_EQ(updates.back().kind, Update::Kind::Failed);
    EXPECT_EQ(updates.back().error.status, 499);
    EXPECT_NE(updates.back().error.message.find("cancelled"), std::string::npos);
    const auto never_ran = drain(*waiting);
    ASSERT_EQ(never_ran.size(), 1U);
    EXPECT_EQ(never_ran[0].error.status, 499);
    EXPECT_FALSE(engine.cancel("")) << "nothing runs";

    fake.on_decode = {};
    fake.script(encode(said("Ok.")));
    auto next = std::make_shared<Job>();
    next->request = {
        .message_id = "msg_next", .prompt = {5, 9}, .max_new_tokens = 5, .parser = parser()};
    ASSERT_TRUE(engine.submit(next));
    const auto later = drain(*next);
    ASSERT_FALSE(later.empty());
    EXPECT_EQ(later.back().kind, Update::Kind::Finished);
}

// A load runs on its own thread, and the status shows it. A request waits for it. An unload
// frees the model's memory, and an empty request loads the last model again with its values.
TEST_F(Qwen4Control, AModelLoadsAndUnloads) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    ModelHost host(loader(fake), status);
    EXPECT_EQ(state_name(status.snapshot()), "unloaded");
    EXPECT_FALSE(host.acquire(0ms));
    auto no_folder = host.load({});
    ASSERT_FALSE(no_folder);
    EXPECT_EQ(no_folder.error().status, 400);

    block_loads_ = true;
    ASSERT_TRUE(host.load({.path = "/models/fake", .cache_gb = 3}));
    ASSERT_TRUE(wait_for([&] { return loads_ == 1; }));
    ServerStatus now = status.snapshot();
    EXPECT_EQ(state_name(now), "loading");
    EXPECT_EQ(now.model_name, "fake") << "the folder's name while it loads";
    auto again = host.load({.path = "/models/other"});
    ASSERT_FALSE(again);
    EXPECT_EQ(again.error().status, 409);
    auto early = host.unload();
    ASSERT_FALSE(early);
    EXPECT_EQ(early.error().status, 409);
    EXPECT_FALSE(host.acquire(5ms)) << "still loading";

    std::jthread release([&] {
        std::this_thread::sleep_for(20ms);
        block_loads_ = false;
    });
    {
        const auto model = host.acquire(10'000ms);
        ASSERT_TRUE(model) << "the request waits for the load";
        EXPECT_EQ(model.engine().max_context(), 4096);
        fake.script(encode(said("Hi.")));
        auto job = std::make_shared<Job>();
        job->request = {
            .message_id = "msg_l", .prompt = {5, 6}, .max_new_tokens = 5, .parser = parser()};
        ASSERT_TRUE(model.engine().submit(job));
        EXPECT_EQ(drain(*job).back().kind, Update::Kind::Finished);
    }
    // The engine sends the end of an answer first, then takes the checkpoint at its end and
    // shows "ready" (ADR-089). On a busy Mac the status can still show "generating" here.
    for (int i = 0; i < 500 && state_name(status.snapshot()) != "ready"; ++i) {
        std::this_thread::sleep_for(10ms);
    }
    now = status.snapshot();
    EXPECT_EQ(state_name(now), "ready");
    EXPECT_EQ(now.model_name, "fake model");
    EXPECT_EQ(now.model_path, "/models/fake");
    EXPECT_EQ(now.context_window, 4096);
    EXPECT_FLOAT_EQ(now.cache_bonus, 0.0f) << "Qwen 4 routes exactly";

    ASSERT_FALSE(memory_.expired());
    ASSERT_TRUE(host.unload());
    EXPECT_TRUE(memory_.expired()) << "the model's memory is released when unload() returns";
    EXPECT_EQ(state_name(status.snapshot()), "unloaded");
    EXPECT_FALSE(host.acquire(0ms));
    EXPECT_TRUE(host.unload()) << "nothing to unload";

    // Fields that a load leaves out keep their last value.
    ASSERT_TRUE(host.load({.context = 2048}));
    ASSERT_TRUE(host.acquire(10'000ms));
    EXPECT_EQ(loads_, 2);
    EXPECT_EQ(last_request_.path, "/models/fake");
    EXPECT_EQ(last_request_.cache_gb, 3.0);
    EXPECT_EQ(last_request_.context, 2048);
}

// A failed load leaves the server unloaded, with the error in the status. A load during the
// stop of the server ends, and the stop drops what it loaded.
// The status gives the longest context of the folder's config.json from the start of the
// load, and keeps it while the model is loaded.
TEST_F(Qwen4Control, TheStatusGivesTheLongestContextOfTheFolder) {
    macinfer::test::TempDir folder; // text_config.max_position_embeddings 4096
    std::filesystem::copy_file(macinfer::test::fixture("qwen4/small_config.json"),
                               folder / "config.json");
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    ModelHost host(loader(fake), status);
    block_loads_ = true;
    ASSERT_TRUE(host.load({.path = folder.path()}));
    ASSERT_TRUE(wait_for([&] { return loads_ == 1; }));
    EXPECT_EQ(status_json(status.snapshot())["model"]["max_context"], 4096);
    block_loads_ = false;
    ASSERT_TRUE(host.acquire(10'000ms));
    EXPECT_EQ(status_json(status.snapshot())["model"]["max_context"], 4096);
    ASSERT_TRUE(host.unload());
    EXPECT_EQ(status.snapshot().model_max_context, 0) << "an unload clears it";
}

TEST_F(Qwen4Control, AFailedLoadShowsItsError) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    ModelHost host(loader(fake), status);
    fail_loads_ = true;
    ASSERT_TRUE(host.load({.path = "/models/none"}));
    EXPECT_FALSE(host.acquire(10'000ms));
    ServerStatus now = status.snapshot();
    EXPECT_EQ(state_name(now), "unloaded");
    EXPECT_NE(now.error.find("no weights in /models/none"), std::string::npos) << now.error;
    EXPECT_FALSE(status_json(now).contains("model"));

    fail_loads_ = false;
    block_loads_ = true;
    ASSERT_TRUE(host.load({.path = "/models/fake"}));
    EXPECT_TRUE(status.snapshot().error.empty()) << "a new load clears the old error";
    ASSERT_TRUE(wait_for([&] { return loads_ == 2; }));
    std::jthread release([&] {
        std::this_thread::sleep_for(20ms);
        block_loads_ = false;
    });
    host.shutdown();
    EXPECT_TRUE(memory_.expired());
    EXPECT_EQ(state_name(status.snapshot()), "unloaded");
    auto after = host.load({.path = "/models/fake"});
    ASSERT_FALSE(after);
    EXPECT_EQ(after.error().status, 529);
}

// An unload ends the running request with an error event, and the waiting ones too.
TEST_F(Qwen4Control, AnUnloadEndsTheRunningRequest) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    ModelHost host(loader(fake), status);
    ASSERT_TRUE(host.load({.path = "/models/fake"}));
    fake.script(encode(said("a b c d e f g h")));
    auto running = std::make_shared<Job>();
    running->request = {
        .message_id = "msg_a", .prompt = {5, 6}, .max_new_tokens = 50, .parser = parser()};
    auto waiting = std::make_shared<Job>();
    waiting->request = {
        .message_id = "msg_b", .prompt = {5, 7}, .max_new_tokens = 50, .parser = parser()};
    std::atomic<bool> decoding = false;
    fake.on_decode = [&] {
        if (!decoding) {
            decoding = true;
            // Holds the engine in the answer until the unload cancels it.
            EXPECT_TRUE(wait_for([&] { return running->cancelled.load(); }));
        }
    };
    {
        const auto model = host.acquire(10'000ms);
        ASSERT_TRUE(model);
        ASSERT_TRUE(model.engine().submit(running));
        ASSERT_TRUE(model.engine().submit(waiting));
    }
    ASSERT_TRUE(wait_for([&] { return decoding.load(); }));
    ASSERT_TRUE(host.unload());
    for (const auto& job : {running, waiting}) {
        const auto updates = drain(*job);
        ASSERT_FALSE(updates.empty());
        EXPECT_EQ(updates.back().kind, Update::Kind::Failed);
        EXPECT_EQ(updates.back().error.status, 529);
        EXPECT_EQ(updates.back().error.message, "the model was unloaded");
    }
}

// The control API over HTTP: the key, the status, the event stream, cancel, unload and load.
TEST_F(Qwen4Control, ServesTheControlApiOverHttp) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    ModelHost host(loader(fake), status);
    ASSERT_TRUE(host.load({.path = "/models/fake"}));
    ASSERT_TRUE(host.acquire(10'000ms));
    ServerOptions options;
    options.port = 0;
    options.api_key = "secret";
    options.keep_alive = std::chrono::milliseconds(50);
    options.load_wait = std::chrono::milliseconds(10'000);
    options.family = "qwen4";
    HttpServer http(host, status, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });
    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const test::HttpHeaders key = {{"x-api-key", "secret"}};

    auto denied = client.Get("/macinfer/v1/status");
    ASSERT_TRUE(denied);
    EXPECT_EQ(denied->status, 401);
    EXPECT_EQ(nlohmann::json::parse(denied->body)["error"]["type"], "authentication_error");
    auto got = client.Get("/macinfer/v1/status", key);
    ASSERT_TRUE(got);
    EXPECT_EQ(got->status, 200);
    auto json = nlohmann::json::parse(got->body);
    EXPECT_EQ(json["state"], "ready");
    EXPECT_EQ(json["control_api_version"], 1);
    EXPECT_EQ(json["model"]["name"], "fake model");
    EXPECT_EQ(json["model"]["family"], "qwen4");
    EXPECT_EQ(json["model"]["default_effort"], "high");
    auto listed = client.Get("/v1/models", key);
    ASSERT_TRUE(listed);
    EXPECT_EQ(nlohmann::json::parse(listed->body)["data"][0]["id"], "fake model");

    // The event stream, on a second connection.
    std::mutex events_mutex;
    std::string events;
    std::atomic<bool> stop_events = false;
    std::jthread listener([&] {
        test::HttpClient stream("127.0.0.1", http.port());
        stream.set_read_timeout(std::chrono::seconds(10));
        (void)stream.Get("/macinfer/v1/events", key, [&](const char* data, std::size_t size) {
            const std::lock_guard lock(events_mutex);
            events.append(data, size);
            return !stop_events.load();
        });
    });
    const auto events_have = [&](std::string_view text) {
        return wait_for([&] {
            const std::lock_guard lock(events_mutex);
            return events.find(text) != std::string::npos;
        });
    };
    EXPECT_TRUE(events_have(R"("state":"ready")")) << "the first event comes at once";

    // A request that runs until the test cancels it.
    std::atomic<bool> decoding = false;
    std::atomic<bool> release = false;
    fake.on_decode = [&] {
        if (!decoding) {
            decoding = true;
            EXPECT_TRUE(wait_for([&] { return release.load(); }));
        }
    };
    fake.script(encode(said("a b c d e f g h")));
    std::string streamed;
    std::jthread asking([&] {
        test::HttpClient asker("127.0.0.1", http.port());
        asker.set_read_timeout(std::chrono::seconds(10));
        auto res = asker.Post(
            "/v1/messages", key,
            R"({"max_tokens": 50, "stream": true, "messages": [{"role": "user", "content": "Hi"}]})",
            "application/json");
        if (res) {
            streamed = res->body;
        }
    });
    ASSERT_TRUE(wait_for([&] { return decoding.load(); }));
    EXPECT_TRUE(events_have(R"("state":"generating")"));
    auto cancelled = client.Post("/macinfer/v1/cancel", key, "{}", "application/json");
    ASSERT_TRUE(cancelled);
    EXPECT_EQ(nlohmann::json::parse(cancelled->body)["cancelled"], true);
    release = true;
    asking.join();
    EXPECT_NE(streamed.find("event: error"), std::string::npos) << streamed;
    EXPECT_NE(streamed.find("was cancelled"), std::string::npos) << streamed;
    auto nothing = client.Post("/macinfer/v1/cancel", key, "", "application/json");
    ASSERT_TRUE(nothing);
    EXPECT_EQ(nlohmann::json::parse(nothing->body)["cancelled"], false);
    auto bad_cancel =
        client.Post("/macinfer/v1/cancel", key, R"({"message_id": 5})", "application/json");
    ASSERT_TRUE(bad_cancel);
    EXPECT_EQ(bad_cancel->status, 400);

    // Unload: the memory goes, and a request finds no model.
    auto unloaded = client.Delete("/macinfer/v1/model", key);
    ASSERT_TRUE(unloaded);
    EXPECT_EQ(unloaded->status, 200);
    EXPECT_EQ(nlohmann::json::parse(unloaded->body)["state"], "unloaded");
    auto none = client.Get("/v1/models", key);
    ASSERT_TRUE(none);
    EXPECT_TRUE(nlohmann::json::parse(none->body)["data"].empty());
    EXPECT_TRUE(memory_.expired());
    EXPECT_TRUE(events_have(R"("state":"unloaded")"));
    const std::string hi = R"({"max_tokens": 5, "messages": [{"role": "user", "content": "Hi"}]})";
    auto no_model = client.Post("/v1/messages", key, hi, "application/json");
    ASSERT_TRUE(no_model);
    EXPECT_EQ(no_model->status, 503);

    // Load again.
    auto typo = client.Post("/macinfer/v1/model", key, R"({"path": "/models/fake", "cach_gb": 4})",
                            "application/json");
    ASSERT_TRUE(typo);
    EXPECT_EQ(typo->status, 400);
    EXPECT_NE(typo->body.find("cach_gb"), std::string::npos);
    auto bad_value =
        client.Post("/macinfer/v1/model", key, R"({"context": 0})", "application/json");
    ASSERT_TRUE(bad_value);
    EXPECT_EQ(bad_value->status, 400);
    auto bonus =
        client.Post("/macinfer/v1/model", key, R"({"cache_bonus": 0.32})", "application/json");
    ASSERT_TRUE(bonus);
    EXPECT_EQ(bonus->status, 400) << "no cache-aware routing";
    block_loads_ = true; // the load waits, so that the stream shows it
    auto loading = client.Post("/macinfer/v1/model", key, R"({"cache_gb": 4})", "application/json");
    ASSERT_TRUE(loading);
    EXPECT_EQ(loading->status, 202);
    EXPECT_TRUE(events_have(R"("state":"loading")"));
    // A request during the load waits for it.
    fake.on_decode = {};
    fake.script(encode(said("Hello.")));
    int answered = 0;
    std::jthread waiting([&] {
        test::HttpClient asker("127.0.0.1", http.port());
        asker.set_read_timeout(std::chrono::seconds(10));
        auto res = asker.Post("/v1/messages", key, hi, "application/json");
        answered = res ? res->status : -1;
    });
    std::this_thread::sleep_for(50ms);
    block_loads_ = false;
    waiting.join();
    EXPECT_EQ(answered, 200);
    EXPECT_EQ(last_request_.cache_gb, 4.0);
    EXPECT_EQ(last_request_.path, "/models/fake");

    // The stop of the server ends the event stream.
    status.close();
    listener.join();
    http.stop();
}

// Closing the TCP socket on a non-streaming request or a stalled streaming request cancels
// the running job so the engine returns to ready instead of decoding for a vanished client.
TEST_F(Qwen4Control, ClientDisconnectCancelsNonStreamingAndStreamingRequests) {
    FakeModel fake(tokenizer_->vocab_size());
    StatusBoard status;
    ModelHost host(loader(fake, 16384), status);
    ASSERT_TRUE(host.load({.path = "/models/fake"}));
    ASSERT_TRUE(host.acquire(10'000ms));

    ServerOptions options;
    options.port = 0;
    options.api_key = "secret";
    options.family = "qwen4";
    // Long keep-alive proves the streaming route detects a closed peer on its short slice
    // rather than waiting the full keep-alive interval.
    options.keep_alive = std::chrono::seconds(15);
    options.load_wait = std::chrono::milliseconds(10'000);
    HttpServer http(host, status, options);
    ASSERT_TRUE(http.bind());
    std::jthread serving([&] { (void)http.listen(); });

    const auto send_raw = [&](std::string_view path, std::string_view body) -> int {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            return -1;
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<std::uint16_t>(http.port()));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return -1;
        }
        const std::string req = std::format("POST {} HTTP/1.1\r\n"
                                            "Host: 127.0.0.1:{}\r\n"
                                            "x-api-key: secret\r\n"
                                            "Content-Type: application/json\r\n"
                                            "Content-Length: {}\r\n"
                                            "\r\n{}",
                                            path, http.port(), body.size(), body);
        std::size_t sent = 0;
        while (sent < req.size()) {
            const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
            if (n <= 0) {
                ::close(fd);
                return -1;
            }
            sent += static_cast<std::size_t>(n);
        }
        return fd;
    };

    test::HttpClient client("127.0.0.1", http.port());
    client.set_read_timeout(std::chrono::seconds(10));
    const test::HttpHeaders key = {{"x-api-key", "secret"}};

    // 1. Non-streaming client drops while tokens decode every 25 ms (faster than the 500 ms
    // pop timeout). The server must still notice the closed peer and stop early.
    std::atomic<int> decode_steps = 0;
    fake.on_decode = [&] {
        decode_steps.fetch_add(1);
        std::this_thread::sleep_for(25ms);
    };
    std::string long_text;
    for (int i = 0; i < 120; ++i) {
        long_text += "word ";
    }
    fake.script(encode(said(long_text)));

    const int non_stream_fd =
        send_raw("/v1/messages",
                 R"({"max_tokens": 500, "stream": false, "thinking": {"type": "disabled"},
          "messages": [{"role": "user", "content": "Hi"}]})");
    ASSERT_GE(non_stream_fd, 0);
    ASSERT_TRUE(wait_for([&] { return decode_steps.load() >= 2; }));
    ::close(non_stream_fd);

    ASSERT_TRUE(wait_for([&] {
        auto got = client.Get("/macinfer/v1/status", key);
        return got && got->status == 200 && nlohmann::json::parse(got->body)["state"] == "ready";
    }));
    EXPECT_LT(decode_steps.load(), 150) << "decoding stopped after the client closed the socket";

    // A normal non-streaming request after the cancelled one still completes.
    fake.on_decode = {};
    fake.script(encode(said("Still working.")));
    auto normal =
        client.Post("/v1/messages", key,
                    R"({"max_tokens": 40, "stream": false, "thinking": {"type": "disabled"},
          "messages": [{"role": "user", "content": "Ping"}]})",
                    "application/json");
    ASSERT_TRUE(normal);
    EXPECT_EQ(normal->status, 200);
    EXPECT_EQ(nlohmann::json::parse(normal->body)["content"][0]["text"], "Still working.");

    // 2. Streaming client drops during a multi-piece prompt read while keep_alive is 15 s.
    std::atomic<int> read_pieces = 0;
    fake.on_read = [&] {
        read_pieces.fetch_add(1);
        std::this_thread::sleep_for(60ms);
    };
    fake.script(encode(said("Never sent.")));
    const std::string long_prompt(9000, 'a');
    const std::string stream_body =
        nlohmann::json{{"max_tokens", 10},
                       {"stream", true},
                       {"thinking", {{"type", "disabled"}}},
                       {"messages", {{{"role", "user"}, {"content", long_prompt}}}}}
            .dump();
    const auto drop_start = std::chrono::steady_clock::now();
    const int stream_fd = send_raw("/v1/messages", stream_body);
    ASSERT_GE(stream_fd, 0);
    ASSERT_TRUE(wait_for([&] { return read_pieces.load() >= 1; }));
    ::close(stream_fd);

    ASSERT_TRUE(wait_for([&] {
        auto got = client.Get("/macinfer/v1/status", key);
        return got && got->status == 200 && nlohmann::json::parse(got->body)["state"] == "ready";
    }));
    EXPECT_LT(std::chrono::steady_clock::now() - drop_start, 5s)
        << "streaming disconnect noticed well before the 15 s keep-alive";

    status.close();
    http.stop();
}

} // namespace
} // namespace macinfer::server::shared
