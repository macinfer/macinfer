// The engine thread of `macinfer serve` for Inkling-2-Mini: one model, one request at a time
// (design doc: Architecture; `macinfer serve`, milestone 10).
//
// HTTP threads put jobs in a queue, and one engine thread takes them out in order. Only that
// thread touches the model and Metal. For each job it:
//   1. compares the prompt with the tokens that the model read last time. The model's state
//      holds those tokens, so the part that matches needs no reading. If the prompt leaves
//      that path (a retry, a changed last message, a rewritten history), the model goes back
//      to its best checkpoint (generate/prefix_state.hpp). A prompt of another conversation,
//      such as a title request, parks the live one in RAM, and a later prompt brings it back.
//   2. reads the rest in pieces of at most kReadChunk tokens, and checks between them whether
//      the client went away.
//   3. samples tokens and gives each to the Inkling parser, which splits reasoning, answer
//      text and tool calls. The updates go to the job's channel, and the HTTP thread turns
//      them into events. The parser's other text, such as a call's JSON, goes to no client.
//   4. keeps the answer's tokens in the AnswerMemory, so the next request can reuse them.
//
// The engine writes what it does to the status board (status.hpp): the prompt piece that it
// reads, the tokens that it wrote and how fast. A job can stop early for four reasons: its
// client went away, a client of the control API cancelled it, the model unloads, or the
// server stops. Only a client that went away reads no end. The others get an error event, so
// that a client never waits for an answer that does not come.
//
// This is a copy of server/engine.hpp, the DeepSeek-V4 engine, so that the two models stay
// apart. Inkling-2-Mini has no cache-aware routing, so the decode steps use the exact router
// too.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "generate/generate.hpp"
#include "generate/model_state.hpp"
#include "generate/prefix_state.hpp"
#include "generate/state_slots.hpp"
#include "sampler/sampler.hpp"
#include "server/anthropic.hpp"
#include "server/channel.hpp"
#include "server/inkling2/answers.hpp"
#include "server/status.hpp"
#include "tokenizer/bpe.hpp"
#include "tokenizer/chat_format.hpp"

namespace macinfer::server::inkling2 {

// The most prompt tokens that the engine reads in one call: one prompt pass of Inkling-2-Mini
// (GpuRunnerOptions::prompt_pass_tokens).
inline constexpr std::size_t kReadChunk = 2048;

struct EngineModel {
    generate::ModelStep decode;  // one decode token
    generate::ModelState state;  // the read, the position and the state copies
    std::function<void()> reset; // a new sequence at position 0
    std::int64_t max_context = 0;
    // The expert cache's counters for the status, on the engine thread. Empty: no cache.
    std::function<CacheCounters()> cache;
};

struct EngineOptions {
    std::size_t queue_limit = 32; // the jobs that wait at most
    // Each checkpoint holds a copy of the model's rolling state: about 172 MB for
    // Inkling-2-Mini with its bfloat16 caches (ADR-080), against 18 MB for DeepSeek-V4. So the
    // default keeps fewer of them.
    std::size_t max_checkpoints = 3;
    // The RAM that a parked conversation holds at most (generate/prefix_state.hpp). 0: none.
    // It holds the rolling state and 32 KiB of global rows per position.
    std::uint64_t max_park_bytes = std::uint64_t{2048} << 20;
    // The folder of this model's slots on the SSD, and its limit (generate/state_slots.hpp).
    // An empty folder or a limit of 0: no slots.
    std::filesystem::path slot_folder;
    std::uint64_t max_slot_bytes = 0;
    // Lines for the person who runs the server: the slots found at the start, slot errors,
    // malformed tool calls.
    std::function<void(std::string_view)> note;
    // Where the engine writes what it does. It must outlive the engine. Null: nowhere.
    StatusBoard* status = nullptr;
};

struct JobRequest {
    std::string message_id;
    std::vector<std::int32_t> prompt;
    std::size_t base = 0; // the prompt tokens of the tools, the system prompt and the effort
    int max_new_tokens = 1;
    sampler::SamplerConfig sampling;
    std::vector<std::string> stop_sequences;
    // Chat Completions' tool_choice (ADR-089). A named function: the tokens that follow the
    // role token of its call (forced_call_tokens()). The engine writes them in place of the
    // first answer message, so the turn's reasoning stays. None: the answer ends where the
    // model starts a call, and the call goes to no client.
    std::vector<std::int32_t> forced_call;
    bool tool_calls = true;
};

// What the engine reports about a job, in this order: Started, then text and tool calls, then
// Finished or Failed.
struct Update {
    enum class Kind { Started, Reasoning, Answer, ToolCalls, Finished, Failed };
    Kind kind = Kind::Started;
    std::string text;
    std::vector<tokenizer::ToolCall> tool_calls;
    std::int64_t input_tokens = 0;  // Started: the prompt tokens that the model reads
    std::int64_t cached_tokens = 0; // Started: the prompt tokens that it reuses
    std::int64_t output_tokens = 0; // Finished
    std::string stop_reason;        // Finished
    std::string stop_sequence;      // Finished
    ApiError error;                 // Failed
};

// Why a job stopped before its end.
enum class Cancel {
    ClientLeft, // nobody reads the end
    Request,    // POST /macinfer/v1/cancel
    Unload,     // the model unloads
    Shutdown,   // the server stops
};

struct Job {
    JobRequest request;
    std::atomic<bool> cancelled = false;
    std::atomic<Cancel> why = Cancel::ClientLeft; // read it after `cancelled`
    // Engine thread only: Finished or Failed went out.
    bool ended = false;
    Channel<Update> updates;

    void cancel(Cancel reason) {
        why = reason;
        cancelled = true;
    }
};

class Engine {
public:
    Engine(EngineModel model, const tokenizer::BpeTokenizer& tokenizer, AnswerMemory& answers,
           EngineOptions options = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // False when the queue is full or the engine stops.
    bool submit(std::shared_ptr<Job> job);
    // Cancels the job with this message id, running or waiting. An empty id: the running job.
    // False when no such job was found.
    bool cancel(std::string_view message_id);
    // Cancels the running job, fails the waiting ones, and ends the thread. The conversations
    // go to the SSD slots first.
    void stop(Cancel why = Cancel::Shutdown);
    std::int64_t max_context() const { return max_context_; }

private:
    void run(std::stop_token stop);
    void serve(Job& job);
    void fail(Job& job, ApiError error);
    void end(Job& job, Update update);
    void report_slot_error();
    template <class Change> void publish(Change&& change) {
        if (status_ != nullptr) {
            status_->update(std::forward<Change>(change));
        }
    }
    CacheCounters read_cache() const;

    std::int64_t max_context_;
    const tokenizer::BpeTokenizer& tokenizer_;
    AnswerMemory& answers_;
    std::size_t queue_limit_;
    std::function<void(std::string_view)> note_;
    StatusBoard* status_;
    std::function<CacheCounters()> cache_;
    CacheCounters cache_at_answer_; // the counters when the last answer started
    // The format's tokens that tool_choice looks for: <|message_model|>,
    // <|content_thinking|>, <|content_invoke_tool_json|> and <|content_model_end_sampling|>.
    std::int32_t model_id_ = -1;
    std::int32_t thinking_id_ = -1;
    std::int32_t tool_json_id_ = -1;
    std::int32_t end_turn_id_ = -1;
    // The conversations on the SSD, before prefix_, which points at them. Engine thread only.
    std::optional<generate::StateSlots> slots_;
    // The tokens that the model holds, its checkpoints and the parked conversation. Engine
    // thread only.
    generate::PrefixState prefix_;

    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::shared_ptr<Job> running_;
    bool stopping_ = false;
    std::jthread thread_; // the last member: it starts after the others exist
};

} // namespace macinfer::server::inkling2
