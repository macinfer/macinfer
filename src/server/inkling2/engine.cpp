#include "server/inkling2/engine.hpp"

#include <algorithm>
#include <chrono>
#include <format>

#include "metal/foundation.hpp"
#include "tokenizer/inkling2_chat.hpp"
#include "tokenizer/inkling2_parser.hpp"

namespace macinfer::server::inkling2 {
namespace {

// Opens the slots, or runs without them when the folder does not open.
std::optional<generate::StateSlots> open_slots(const EngineOptions& options,
                                               std::int64_t max_context) {
    if (options.slot_folder.empty() || options.max_slot_bytes == 0) {
        return std::nullopt;
    }
    auto slots = generate::StateSlots::open(
        {.folder = options.slot_folder,
         .max_bytes = options.max_slot_bytes,
         .max_positions = static_cast<std::size_t>(std::max<std::int64_t>(max_context, 0))});
    if (!slots) {
        if (options.note) {
            options.note("no saved conversations: " + slots.error().describe());
        }
        return std::nullopt;
    }
    if (options.note) {
        options.note(std::format(
            "{} saved conversations, {:.2f} of {:.2f} GB in {}", slots->slots().size(),
            static_cast<double>(slots->total_bytes()) / 1e9,
            static_cast<double>(options.max_slot_bytes) / 1e9, options.slot_folder.string()));
    }
    return std::move(*slots);
}

// The error that a client of a cancelled job reads.
ApiError cancel_error(Cancel why) {
    switch (why) {
    case Cancel::Request:
        // 499, the status that nginx gives a request that ends before its answer: a 4xx,
        // which clients such as DeepSeek Harness do not retry.
        return {499, "api_error", "the request was cancelled (POST /macinfer/v1/cancel)"};
    case Cancel::Unload:
        return overloaded_error("the model was unloaded");
    case Cancel::Shutdown:
        return overloaded_error("the server stops");
    case Cancel::ClientLeft:
        break;
    }
    return api_error("the client went away");
}

} // namespace

Engine::Engine(EngineModel model, const tokenizer::BpeTokenizer& tokenizer, AnswerMemory& answers,
               EngineOptions options)
    : max_context_(model.max_context), tokenizer_(tokenizer), answers_(answers),
      queue_limit_(options.queue_limit), note_(options.note), status_(options.status),
      cache_(std::move(model.cache)), slots_(open_slots(options, model.max_context)),
      prefix_(std::move(model.decode), std::move(model.state), std::move(model.reset),
              {.max_checkpoints = options.max_checkpoints,
               .read_chunk = kReadChunk,
               .max_park_bytes = options.max_park_bytes,
               .slots = slots_ ? &*slots_ : nullptr}) {
    model_id_ = tokenizer_.token_id(tokenizer::kInkling2Model).value_or(-1);
    thinking_id_ = tokenizer_.token_id(tokenizer::kInkling2Thinking).value_or(-1);
    tool_json_id_ = tokenizer_.token_id(tokenizer::kInkling2ToolJson).value_or(-1);
    end_turn_id_ = tokenizer_.token_id(tokenizer::kInkling2EndTurn).value_or(-1);
    // The engine thread does not run yet, so this thread can read the cache.
    const CacheCounters counters = read_cache();
    publish([&](ServerStatus& status) {
        status.activity = Activity::Idle;
        status.context_used = 0;
        status.cache_bytes = counters.bytes;
        status.hit_rate = -1.0;
        status.queue_length = 0;
        status.request_id.clear();
    });
    thread_ = std::jthread([this](std::stop_token stop) { run(stop); });
}

Engine::~Engine() {
    stop();
}

bool Engine::submit(std::shared_ptr<Job> job) {
    {
        const std::lock_guard lock(mutex_);
        if (stopping_ || queue_.size() >= queue_limit_) {
            return false;
        }
        queue_.push_back(std::move(job));
        // Under the lock, so that a later count never lands before this one.
        publish([n = queue_.size()](ServerStatus& status) { status.queue_length = n; });
    }
    ready_.notify_one();
    return true;
}

bool Engine::cancel(std::string_view message_id) {
    std::shared_ptr<Job> waiting;
    {
        const std::lock_guard lock(mutex_);
        if (running_ && (message_id.empty() || running_->request.message_id == message_id)) {
            running_->cancel(Cancel::Request); // the engine thread sends the error
            return true;
        }
        const auto found = std::ranges::find_if(queue_, [&](const auto& job) {
            return !message_id.empty() && job->request.message_id == message_id;
        });
        if (found == queue_.end()) {
            return false;
        }
        waiting = std::move(*found);
        queue_.erase(found);
        publish([n = queue_.size()](ServerStatus& status) { status.queue_length = n; });
    }
    waiting->updates.push({.kind = Update::Kind::Failed, .error = cancel_error(Cancel::Request)});
    waiting->updates.close();
    return true;
}

void Engine::stop(Cancel why) {
    std::deque<std::shared_ptr<Job>> waiting;
    {
        const std::lock_guard lock(mutex_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
        waiting.swap(queue_);
        if (running_) {
            running_->cancel(why);
        }
        publish([](ServerStatus& status) { status.queue_length = 0; });
    }
    for (const auto& job : waiting) {
        job->updates.push({.kind = Update::Kind::Failed, .error = cancel_error(why)});
        job->updates.close();
    }
    thread_.request_stop();
    ready_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void Engine::run(std::stop_token stop) {
    while (true) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, stop, [&] { return !queue_.empty(); });
            if (stop.stop_requested() || queue_.empty()) {
                break;
            }
            job = std::move(queue_.front());
            queue_.pop_front();
            running_ = job;
            publish([&](ServerStatus& status) {
                status.queue_length = queue_.size();
                status.activity = Activity::ReadingPrompt;
                status.request_id = job->request.message_id;
                status.input_tokens = 0;
                status.cached_tokens = 0;
                status.output_tokens = 0;
                status.pass = 0;
                status.passes = 0;
                status.tokens_per_second = 0.0;
            });
        }
        if (!job->cancelled) {
            const metal::ScopedPool pool; // the Metal objects of one request
            serve(*job);
        }
        {
            const std::lock_guard lock(mutex_);
            running_.reset();
        }
        // A job that stopped early without an end gets one, unless nobody reads it.
        if (job->cancelled && !job->ended && job->why != Cancel::ClientLeft) {
            job->updates.push({.kind = Update::Kind::Failed, .error = cancel_error(job->why)});
        }
        job->updates.close();
        report_slot_error();
        const CacheCounters counters = read_cache();
        publish([&](ServerStatus& status) {
            status.activity = Activity::Idle;
            status.request_id.clear();
            status.context_used = static_cast<std::int64_t>(prefix_.tokens().size());
            status.cache_bytes = counters.bytes;
            status.pass = 0;
            status.passes = 0;
            status.tokens_per_second = 0.0;
        });
    }
    // The conversations go to the SSD for the next run. No job runs, so the model is idle.
    prefix_.save_all();
    report_slot_error();
}

void Engine::report_slot_error() {
    if (auto error = prefix_.take_slot_error(); !error.empty() && note_) {
        note_(error);
    }
}

CacheCounters Engine::read_cache() const {
    return cache_ ? cache_() : CacheCounters{};
}

void Engine::fail(Job& job, ApiError error) {
    // A failed read or decode can leave the state half written, and logits that the sampler
    // refuses can come from a bad state: only a reset is safe.
    prefix_.reset();
    end(job, {.kind = Update::Kind::Failed, .error = std::move(error)});
}

void Engine::end(Job& job, Update update) {
    job.ended = true;
    job.updates.push(std::move(update));
}

void Engine::serve(Job& job) {
    const JobRequest& request = job.request;
    const std::span<const std::int32_t> prompt(request.prompt);

    // 1. The part of the prompt that the model holds already, or that a checkpoint holds.
    auto start = prefix_.start(prompt);
    if (!start) {
        return fail(job,
                    api_error("going back to a checkpoint failed: " + start.error().describe()));
    }
    const auto input_tokens = static_cast<std::int64_t>(prompt.size() - start->reused);
    job.updates.push({.kind = Update::Kind::Started,
                      .input_tokens = input_tokens,
                      .cached_tokens = static_cast<std::int64_t>(start->reused)});
    const std::size_t to_read = start->logits.empty() ? prompt.size() - start->reused : 0;
    publish([&](ServerStatus& status) {
        status.input_tokens = input_tokens;
        status.cached_tokens = static_cast<std::int64_t>(start->reused);
        status.passes = (to_read + kReadChunk - 1) / kReadChunk;
        status.context_used = static_cast<std::int64_t>(start->reused);
    });

    // 2. The rest of the prompt, a piece at a time, unless a checkpoint has its last logits.
    std::span<const float> logits = start->logits;
    if (logits.empty()) {
        // read_prompt() asks before each piece, so the count of questions is the piece that
        // the model reads next.
        std::size_t pass = 0;
        const auto next_piece = [&] {
            if (job.cancelled) {
                return true;
            }
            ++pass;
            publish([&](ServerStatus& status) {
                status.pass = pass;
                status.context_used = static_cast<std::int64_t>(prefix_.tokens().size());
            });
            return false;
        };
        auto read = prefix_.read_prompt(prompt, request.base, next_piece);
        if (!read) {
            return fail(job, api_error("reading the prompt failed: " + read.error().describe()));
        }
        if (read->empty()) {
            return; // cancelled: the state holds what it read
        }
        logits = *read;
    }

    // 3. The answer.
    using Parser = tokenizer::Inkling2Parser;
    auto parser = Parser::create(tokenizer_, {.stop_sequences = request.stop_sequences});
    if (!parser) {
        return fail(job, api_error(parser.error().describe()));
    }
    // The text of a call's message (its name and JSON) is the part Other: the calls go out
    // whole at their end.
    const auto send = [&](const Parser::Step& step) {
        if (!step.text.empty() && step.part != Parser::Part::Other) {
            job.updates.push({.kind = step.part == Parser::Part::Reasoning ? Update::Kind::Reasoning
                                                                           : Update::Kind::Answer,
                              .text = step.text});
        }
        if (!step.tool_calls.empty()) {
            job.updates.push({.kind = Update::Kind::ToolCalls, .tool_calls = step.tool_calls});
        }
    };
    sampler::Sampler sampler(request.sampling);
    cache_at_answer_ = read_cache();
    const auto answer_start = std::chrono::steady_clock::now();
    publish([&](ServerStatus& status) {
        status.activity = Activity::Generating;
        status.pass = 0;
        status.passes = 0;
        status.context_used = static_cast<std::int64_t>(prompt.size());
    });
    // The tokens so far, the speed of the decode steps before them, and the hit rate of their
    // experts.
    const auto progress = [&](std::size_t tokens, std::size_t decoded) {
        const CacheCounters now = read_cache();
        const std::uint64_t hits = now.hits - cache_at_answer_.hits;
        const std::uint64_t uses = hits + (now.misses - cache_at_answer_.misses);
        const std::chrono::duration<double> elapsed =
            std::chrono::steady_clock::now() - answer_start;
        publish([&](ServerStatus& status) {
            status.output_tokens = static_cast<std::int64_t>(tokens);
            if (decoded > 0 && elapsed.count() > 0) {
                status.tokens_per_second = static_cast<double>(decoded) / elapsed.count();
            }
            status.context_used = static_cast<std::int64_t>(prefix_.tokens().size());
            status.cache_bytes = now.bytes;
            if (uses > 0) {
                status.hit_rate = static_cast<double>(hits) / static_cast<double>(uses);
            }
        });
    };
    std::vector<std::int32_t> generated;
    std::string stop_reason = "max_tokens";
    std::string stop_sequence;
    bool done = false;
    // A named function of tool_choice. The model writes its reasoning message first. Where it
    // then picks the content token of another message, the call's name and the start of its
    // JSON go in instead, after the role token that it wrote. A turn that would end without a
    // call gets the role token too. Forced tokens take the place of sampled ones.
    std::deque<std::int32_t> forced;
    bool force_open = !request.forced_call.empty();
    // tool_choice none: the answer stopped where the model started a call.
    bool call_cut = false;
    for (int n = 0; n < request.max_new_tokens && !job.cancelled; ++n) {
        std::int32_t token = 0;
        if (!forced.empty()) {
            token = forced.front();
            forced.pop_front();
        } else {
            auto sampled = sampler.sample(logits);
            if (!sampled) {
                return fail(job, api_error(sampled.error().describe()));
            }
            token = *sampled;
            if (force_open) {
                const bool after_role = !generated.empty() && generated.back() == model_id_ &&
                                        parser->place() == Parser::Place::InHeader;
                if (after_role && token != thinking_id_) {
                    forced.assign(request.forced_call.begin(), request.forced_call.end());
                } else if (parser->place() == Parser::Place::BetweenMessages &&
                           token == end_turn_id_) {
                    forced.push_back(model_id_);
                    forced.insert(forced.end(), request.forced_call.begin(),
                                  request.forced_call.end());
                }
                if (!forced.empty()) {
                    force_open = false;
                    token = forced.front();
                    forced.pop_front();
                }
            }
        }
        generated.push_back(token);
        auto step = parser->push(token);
        if (!step) {
            return fail(job, api_error(step.error().describe()));
        }
        send(*step);
        progress(generated.size(), generated.size() - 1);
        if (!request.tool_calls && token == tool_json_id_) {
            // A call's name and JSON are the part Other, so no part of it reached the client.
            done = true;
            call_cut = true;
            stop_reason = "end_turn";
            break;
        }
        if (step->done) {
            done = true;
            stop_reason = !step->stop_sequence.empty()    ? "stop_sequence"
                          : !parser->tool_calls().empty() ? "tool_use"
                                                          : "end_turn";
            stop_sequence = step->stop_sequence;
            break;
        }
        // The last token of the answer is not read: the next request reads it first.
        if (n + 1 == request.max_new_tokens ||
            static_cast<std::int64_t>(prefix_.tokens().size()) + 1 >= max_context_) {
            break;
        }
        auto decoded = prefix_.decode(token);
        if (!decoded) {
            return fail(job, api_error("decoding failed: " + decoded.error().describe()));
        }
        logits = *decoded;
    }
    if (job.cancelled) {
        return; // run() sends the end, if anybody reads it
    }
    if (!done) {
        send(parser->finish());
    }
    if (parser->malformed_tool_calls() && note_) {
        note_(std::format("{}: the model wrote a tool call that is not valid JSON; the client "
                          "does not see it",
                          request.message_id));
    }
    const Update finished{.kind = Update::Kind::Finished,
                          .output_tokens = static_cast<std::int64_t>(generated.size()),
                          .stop_reason = stop_reason,
                          .stop_sequence = stop_sequence};

    // 4. The answer's tokens, as the client's copy of it renders: a turn that stopped early
    // gets the tokens that close it in the template's form (Inkling2Parser::closing_tokens).
    // An answer cut at a stop sequence is not kept: the client's copy lacks the sequence that
    // the model wrote. Nor is an answer cut where a call started (tool_choice none). The
    // tokens go into the answer memory before the end goes out: a client can send its next
    // request as soon as it reads the end, and that request must find them (ADR-089).
    const bool keep = stop_sequence.empty() && !call_cut;
    if (keep) {
        std::vector<std::int32_t> body = std::move(generated);
        if (!done) {
            const auto closing = parser->closing_tokens();
            body.insert(body.end(), closing.begin(), closing.end());
        }
        tokenizer::ChatMessage turn{.role = tokenizer::ChatMessage::Role::Assistant,
                                    .content = parser->answer(),
                                    .thinking = parser->reasoning(),
                                    .tool_calls = parser->tool_calls()};
        TokenHash prompt_hash;
        prompt_hash.add(request.prompt);
        answers_.remember(request.message_id, canonical_answer(turn), std::move(body),
                          visible_answer(turn), prompt_hash.value());
    }
    end(job, finished);
    // A kept answer also gets a checkpoint at its end, where the client's next message
    // starts. The next job waits for this one, so the copy can follow the end.
    if (keep && prefix_.tokens().size() > prompt.size()) {
        prefix_.checkpoint();
    }
}

} // namespace macinfer::server::inkling2
