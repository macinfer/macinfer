#include "model/gpt_oss/cpu_runner.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <format>
#include <numeric>

#include "cpu/ops.hpp"
#include "model/gpt_oss/loaded_model.hpp"

namespace macinfer::gpt_oss {

Result<std::unique_ptr<CpuRunner>> CpuRunner::open(const metal::Device& device,
                                                   const std::filesystem::path& model_dir,
                                                   const CpuRunnerOptions& options) {
    // A pass of the prompt never needs more positions than the KV cache holds.
    const std::int64_t chunk =
        std::max<std::int64_t>(1, std::min(options.prefill_chunk, options.max_context));
    // One step of slots stays out of prefetch's reach, so a guess never takes a slot that
    // the next acquire() needs.
    auto model = load_model(device, model_dir,
                            {.repacked = options.repacked,
                             .max_context = options.max_context,
                             .max_chunk = chunk,
                             .expert_cache_bytes = options.expert_cache_bytes,
                             .prefetch_reserve_steps = 1,
                             .plan = {.prefetch_guess = options.prefetch}});
    if (!model) {
        return forward_error(model);
    }
    // One acquisition holds as many experts as the cache has slots, minus the reserve that
    // prefetch keeps: guesses that still load can hold the others. A pass whose tokens chose
    // more experts in a layer takes them in batches.
    const std::size_t slots = model->store->pool().num_slots();
    const auto reserve = static_cast<std::size_t>(model->config.experts_per_token);
    const std::size_t max_acquire = std::max(reserve, slots > reserve ? slots - reserve : 1);
    std::unique_ptr<CpuRunner> runner(
        new CpuRunner(std::move(model->config), std::move(model->plan), std::move(model->rope),
                      std::move(model->weights), std::move(model->store), std::move(model->kv),
                      static_cast<std::size_t>(chunk)));
    runner->max_acquire_ = max_acquire;
    runner->profile_ = options.profile;
    if (!options.trace.empty()) {
        auto writer = experts::TraceWriter::create(options.trace);
        if (!writer) {
            return forward_error(writer);
        }
        runner->trace_.emplace(std::move(*writer));
    }
    if (options.prefetch) {
        runner->prefetcher_ = std::make_unique<experts::Prefetcher>(
            *runner->store_, runner->config_.num_layers,
            // As many guesses as a token uses: 8 read 3.5 times the bytes of no prefetch
            // and decoded 28% slower; 4 decoded 19% faster (ADR-006).
            options.prefetch_guesses > 0 ? options.prefetch_guesses
                                         : runner->config_.experts_per_token);
    }
    return runner;
}

CpuRunner::CpuRunner(GptOssConfig config, ForwardPlan plan, Rope rope, WeightStore weights,
                     std::unique_ptr<experts::ExpertStore> store, KvCache kv, std::size_t max_chunk)
    : config_(std::move(config)), plan_(std::move(plan)), rope_(std::move(rope)),
      weights_(std::move(weights)), store_(std::move(store)), kv_(std::move(kv)),
      max_chunk_(max_chunk) {
    for (const auto& activation : plan_.activations) {
        if (activation.dtype == DType::F32) {
            Buffer buffer;
            buffer.width = static_cast<std::size_t>(activation.elements);
            buffer.per_token = activation.per_token;
            buffer.values.assign(buffer.width * (activation.per_token ? max_chunk_ : 1), 0.0f);
            buffers_[activation.name] = std::move(buffer);
        }
    }
    const auto k = static_cast<std::size_t>(config_.experts_per_token);
    expert_ids_.resize(max_chunk_ * k);
    expert_weights_.resize(max_chunk_ * k);
    last_experts_.resize(k);
    expert_position_.assign(static_cast<std::size_t>(config_.num_experts), -1);
    cos_.resize(rope_.inv_freq.size());
    sin_.resize(rope_.inv_freq.size());
    down_.resize(max_chunk_ * k * static_cast<std::size_t>(config_.hidden_size));
}

std::span<float> CpuRunner::rows(const std::string& name, std::size_t first, std::size_t count) {
    Buffer& buffer = buffers_.at(name);
    if (!buffer.per_token) {
        return buffer.values;
    }
    return std::span(buffer.values).subspan(first * buffer.width, count * buffer.width);
}

const std::uint16_t* CpuRunner::bf16_weight(const std::string& name, std::size_t* rows,
                                            std::size_t* cols) const {
    const WeightTensor* tensor = weights_.find(name);
    if (tensor == nullptr || tensor->dtype != DType::BF16) {
        return nullptr;
    }
    if (rows != nullptr) {
        *rows = static_cast<std::size_t>(tensor->shape.front());
    }
    if (cols != nullptr) {
        *cols = tensor->shape.size() > 1 ? static_cast<std::size_t>(tensor->shape[1]) : 1;
    }
    return reinterpret_cast<const std::uint16_t*>(tensor->bytes().data());
}

namespace {

bool is_bf16_product(Op op) {
    return op == Op::Linear || op == Op::Router || op == Op::RouterGuess;
}

// The output head: the steps after the last layer, final norm and lm_head.
bool is_head(const Step& step) {
    return step.layer < 0 && step.op != Op::Embed;
}

} // namespace

std::pair<std::size_t, std::size_t> CpuRunner::token_range(const Step& step) const {
    if (is_head(step)) {
        return {pass_tokens_ - 1, pass_tokens_}; // only the last token's logits are needed
    }
    return {0, pass_tokens_};
}

Status CpuRunner::hand_off(int layer) {
    // The experts that the pass's tokens chose, each once, in order of first use. For one
    // token that is the router's order.
    const auto k = static_cast<std::size_t>(config_.experts_per_token);
    for (const int expert : layer_experts_) {
        expert_position_[static_cast<std::size_t>(expert)] = -1;
    }
    layer_experts_.clear();
    expert_uses_.clear();
    for (std::size_t use = 0; use < pass_tokens_ * k; ++use) {
        const int expert = expert_ids_[use];
        int& position = expert_position_[static_cast<std::size_t>(expert)];
        if (position < 0) {
            position = static_cast<int>(layer_experts_.size());
            layer_experts_.push_back(expert);
            expert_uses_.emplace_back();
        }
        expert_uses_[static_cast<std::size_t>(position)].push_back(use);
    }
    batch_begin_ = 0;
    if (auto ok = begin_batch(layer); !ok) {
        return ok;
    }
    if (prefetcher_ && pass_tokens_ == 1) {
        prefetcher_->on_real_choice(layer, std::span(expert_ids_).first(k));
    }
    return {};
}

Status CpuRunner::begin_batch(int layer) {
    // The CPU finishes each batch before the next acquisition, so every earlier use is
    // done. The acquisition returns at once: the expert block waits for what still loads.
    ++uses_;
    const std::size_t count = std::min(max_acquire_, layer_experts_.size() - batch_begin_);
    auto acquisition =
        store_->begin_acquire(layer, std::span(layer_experts_).subspan(batch_begin_, count), uses_,
                              uses_ - 1, &last_acquire_);
    if (!acquisition) {
        return forward_error(acquisition, std::format("layer {} experts", layer));
    }
    acquisition_ = std::move(*acquisition);
    return {};
}

Result<cpu::Bf16Product> CpuRunner::bf16_product(const Step& step, std::size_t* cols) {
    std::size_t out_rows = 0;
    const auto* weight = bf16_weight(step.weights[0], &out_rows, cols);
    if (weight == nullptr) {
        return fail(ErrorCode::NotFound, "{}: no BF16 tensor {}", step.label, step.weights[0]);
    }
    if (width(step.inputs[0]) != *cols || width(step.outputs[0]) != out_rows) {
        return fail(ErrorCode::InvalidArgument,
                    "{}: a [{}][{}] weight between buffers of {} and {}", step.label, out_rows,
                    *cols, width(step.inputs[0]), width(step.outputs[0]));
    }
    const auto [first, end] = token_range(step);
    cpu::Bf16Product product{.w = weight,
                             .bias = {},
                             .x = rows(step.inputs[0], first, end - first),
                             .y = rows(step.outputs[0], first, end - first)};
    if (step.weights.size() > 1) {
        const auto* bias = bf16_weight(step.weights[1]);
        if (bias == nullptr) {
            return fail(ErrorCode::NotFound, "{}: no BF16 tensor {}", step.label, step.weights[1]);
        }
        product.bias = {bias, out_rows};
    }
    return product;
}

Status CpuRunner::after_bf16_product(const Step& step) {
    const auto k = static_cast<std::size_t>(config_.experts_per_token);
    if (step.op == Op::Router) {
        for (std::size_t t = 0; t < pass_tokens_; ++t) {
            const auto ids = std::span(expert_ids_).subspan(t * k, k);
            cpu::top_k_softmax(row(step.outputs[0], t), ids,
                               std::span(expert_weights_).subspan(t * k, k));
            if (trace_ && t < routings_.size()) {
                routings_[t].experts[static_cast<std::size_t>(step.layer)].assign(ids.begin(),
                                                                                  ids.end());
            }
        }
        std::ranges::copy(std::span(expert_ids_).subspan((pass_tokens_ - 1) * k, k),
                          last_experts_.begin());
    } else if (step.op == Op::RouterGuess) {
        const int next = step.layer + 1;
        if (prefetcher_ && pass_tokens_ == 1) {
            prefetcher_->on_early_scores(next, row(step.outputs[0], 0), uses_);
        }
        if (trace_ && routings_.size() == pass_tokens_) {
            const auto l = static_cast<std::size_t>(next);
            for (std::size_t t = 0; t < pass_tokens_; ++t) {
                experts::rank_guesses(row(step.outputs[0], t), routings_[t].guess1[l],
                                      routings_[t].guess1_p[l]);
                if (next + 1 < config_.num_layers) {
                    if (auto ok = trace_second_guess(step, next + 1, t); !ok) {
                        return ok;
                    }
                }
            }
        }
    }
    return {};
}

Status CpuRunner::trace_second_guess(const Step& guess_step, int layer, std::size_t t) {
    std::size_t out_rows = 0;
    std::size_t cols = 0;
    const auto weight_name = layer_tensor(layer, "mlp.router.weight");
    const auto bias_name = layer_tensor(layer, "mlp.router.bias");
    const auto* weight = bf16_weight(weight_name, &out_rows, &cols);
    const auto* bias = bf16_weight(bias_name);
    if (weight == nullptr || bias == nullptr) {
        return fail(ErrorCode::NotFound, "trace: no router weights for layer {}", layer);
    }
    trace_logits_.resize(out_rows);
    cpu::matvec_bf16(weight, out_rows, cols, row(guess_step.inputs[0], t), {bias, out_rows},
                     trace_logits_);
    const auto l = static_cast<std::size_t>(layer);
    experts::rank_guesses(trace_logits_, routings_[t].guess2[l], routings_[t].guess2_p[l]);
    return {};
}

Result<std::size_t> CpuRunner::run_steps(std::span<const Step> steps) {
    const Step& head = steps.front();
    if (head.op == Op::ExpertGateUp && steps.size() >= 3 && steps[1].op == Op::SwiGlu &&
        steps[2].op == Op::ExpertDown) {
        if (auto ok = run_expert_block(steps[0], steps[1], steps[2]); !ok) {
            return forward_error(ok);
        }
        return 3;
    }
    if (head.op == Op::RouterGuess && !guess_needed()) {
        return 1; // nothing reads its scores in this pass
    }
    if (!is_bf16_product(head.op)) {
        if (auto ok = run_step(head); !ok) {
            return forward_error(ok);
        }
        return 1;
    }
    // A group: consecutive BF16 products that read the same input and do not write it, so
    // that no product of the group reads what another one writes. In gpt-oss these are
    // q, k and v, and a layer's router with the guess for the next layer.
    const std::string& input = head.inputs[0];
    std::vector<cpu::Bf16Product> products;
    std::size_t cols = 0;
    for (const Step& step : steps) {
        if (!is_bf16_product(step.op) || step.inputs[0] != input ||
            (step.outputs[0] == input && !products.empty()) || is_head(step) != is_head(head) ||
            (step.op == Op::RouterGuess && !guess_needed())) {
            break;
        }
        std::size_t step_cols = 0;
        auto product = bf16_product(step, &step_cols);
        if (!product) {
            return forward_error(product);
        }
        if (!products.empty() && step_cols != cols) {
            break;
        }
        cols = step_cols;
        products.push_back(*product);
        if (step.outputs[0] == input) {
            break; // it overwrites the shared input: nothing after it may join
        }
    }
    const auto [first, end] = token_range(head);
    cpu::matmul_bf16(products, cols, end - first);
    for (std::size_t i = 0; i < products.size(); ++i) {
        if (auto ok = after_bf16_product(steps[i]); !ok) {
            return forward_error(ok);
        }
    }
    return products.size();
}

Status CpuRunner::run_step(const Step& step) {
    const auto missing = [&](const std::string& name) {
        return fail(ErrorCode::NotFound, "{}: no BF16 tensor {}", step.label, name);
    };
    const int heads = config_.num_heads;
    const int kv_heads = config_.num_kv_heads;
    const auto dim = static_cast<std::size_t>(config_.head_dim);
    const auto [first, end] = token_range(step);

    switch (step.op) {
    case Op::Embed: {
        std::size_t vocab = 0;
        std::size_t cols = 0;
        const auto* table = bf16_weight(step.weights[0], &vocab, &cols);
        if (table == nullptr) {
            return missing(step.weights[0]);
        }
        for (std::size_t t = first; t < end; ++t) {
            const std::int32_t token = pass_ids_[t];
            if (token < 0 || static_cast<std::size_t>(token) >= vocab) {
                return fail(ErrorCode::InvalidArgument, "token {} is outside the embedding", token);
            }
            const auto residual = row(step.outputs[0], t);
            const std::uint16_t* from = table + static_cast<std::size_t>(token) * cols;
            for (std::size_t c = 0; c < cols; ++c) {
                residual[c] = std::bit_cast<float>(static_cast<std::uint32_t>(from[c]) << 16);
            }
        }
        return {};
    }
    case Op::RmsNorm: {
        const auto* weight = bf16_weight(step.weights[0]);
        if (weight == nullptr) {
            return missing(step.weights[0]);
        }
        for (std::size_t t = first; t < end; ++t) {
            const auto in = row(step.inputs[0], t);
            cpu::rms_norm(in, {weight, in.size()}, config_.rms_norm_eps, row(step.outputs[0], t));
        }
        return {};
    }
    case Op::Linear:
    case Op::Router:
    case Op::RouterGuess: {
        if (step.op == Op::RouterGuess && !guess_needed()) {
            return {};
        }
        std::size_t cols = 0;
        auto product = bf16_product(step, &cols);
        if (!product) {
            return forward_error(product);
        }
        cpu::matmul_bf16(std::span(&*product, 1), cols, end - first);
        return after_bf16_product(step);
    }
    case Op::Rope: {
        for (std::size_t t = first; t < end; ++t) {
            rope_.cos_sin(pass_start_ + static_cast<std::int64_t>(t), cos_, sin_);
            const auto q = row(step.inputs[0], t);
            const auto k = row(step.inputs[1], t);
            for (int h = 0; h < heads; ++h) {
                Rope::rotate({q.data() + static_cast<std::size_t>(h) * dim, dim}, cos_, sin_);
            }
            for (int h = 0; h < kv_heads; ++h) {
                Rope::rotate({k.data() + static_cast<std::size_t>(h) * dim, dim}, cos_, sin_);
            }
        }
        return {};
    }
    case Op::KvWrite: {
        const auto bytes = kv_.row_bytes(step.layer);
        for (std::size_t t = first; t < end; ++t) {
            const std::int64_t position = pass_start_ + static_cast<std::int64_t>(t);
            std::memcpy(kv_.keys(step.layer, position), row(step.inputs[0], t).data(), bytes);
            std::memcpy(kv_.values(step.layer, position), row(step.inputs[1], t).data(), bytes);
        }
        return {};
    }
    case Op::Attention: {
        const auto* sinks = bf16_weight(step.weights[0]);
        if (sinks == nullptr) {
            return missing(step.weights[0]);
        }
        // Each token sees the positions up to its own: the pass wrote all its keys before.
        for (std::size_t t = first; t < end; ++t) {
            const std::int64_t position = pass_start_ + static_cast<std::int64_t>(t);
            keys_.clear();
            values_.clear();
            for (std::int64_t p = kv_.first_visible(step.layer, position); p <= position; ++p) {
                keys_.push_back(reinterpret_cast<const float*>(kv_.keys(step.layer, p)));
                values_.push_back(reinterpret_cast<const float*>(kv_.values(step.layer, p)));
            }
            cpu::attention(row(step.inputs[0], t), keys_, values_,
                           {sinks, static_cast<std::size_t>(heads)}, heads, kv_heads,
                           config_.head_dim, row(step.outputs[0], t));
        }
        return {};
    }
    case Op::Add: {
        const auto sum = rows(step.outputs[0], first, end - first);
        const auto other = rows(step.inputs[1], first, end - first);
        for (std::size_t i = 0; i < sum.size(); ++i) {
            sum[i] += other[i];
        }
        return {};
    }
    case Op::ExpertGateUp:
    case Op::SwiGlu:
    case Op::ExpertDown:
        return fail(ErrorCode::Unsupported, "{}: the expert steps run as one block", step.label);
    }
    return fail(ErrorCode::Unsupported, "{}: unknown op", step.label);
}

Status CpuRunner::run_expert_block(const Step& gate_up, const Step& swiglu, const Step& down) {
    while (true) {
        // First the experts that are in RAM, then each group that arrives: the CPU computes
        // while the SSD reads (ADR-013).
        std::vector<std::size_t> ready;
        for (std::size_t p = 0; p < acquisition_.loading.size(); ++p) {
            if (!acquisition_.loading[p]) {
                ready.push_back(p);
            }
        }
        while (true) {
            if (!ready.empty()) {
                if (auto ok = expert_products(gate_up, ready, true); !ok) {
                    return ok;
                }
                expert_swiglu(swiglu, ready);
                if (auto ok = expert_products(down, ready, false); !ok) {
                    return ok;
                }
            }
            if (acquisition_.done()) {
                break;
            }
            double waited = 0;
            auto more = store_->wait_any(acquisition_, &waited);
            if (!more) {
                return forward_error(more);
            }
            segment_wait_s_ += waited;
            ready = std::move(*more);
        }
        batch_begin_ += acquisition_.experts.size();
        if (batch_begin_ >= layer_experts_.size()) {
            break;
        }
        // The pass's tokens chose more experts than the cache holds at once.
        if (auto ok = begin_batch(gate_up.layer); !ok) {
            return ok;
        }
    }
    sum_experts(down);
    return {};
}

Status CpuRunner::expert_products(const Step& step, std::span<const std::size_t> positions,
                                  bool gate_up) {
    const auto& layer = store_->index().layers[static_cast<std::size_t>(step.layer)];
    const auto* blocks = layer.find_part(gate_up ? "gate_up_proj_blocks" : "down_proj_blocks");
    const auto* scales = layer.find_part(gate_up ? "gate_up_proj_scales" : "down_proj_scales");
    const auto* bias = layer.find_part(gate_up ? "gate_up_proj_bias" : "down_proj_bias");
    if (blocks == nullptr || scales == nullptr || bias == nullptr) {
        return fail(ErrorCode::NotFound, "{}: an expert part is missing", step.label);
    }
    // One expert's matrix is [rows][cols]: gate_up maps hidden to 2 x intermediate, down maps
    // intermediate back to hidden.
    const auto hidden = static_cast<std::size_t>(config_.hidden_size);
    const auto inter = static_cast<std::size_t>(config_.intermediate_size);
    const auto k = static_cast<std::size_t>(config_.experts_per_token);
    const std::size_t out_rows = gate_up ? 2 * inter : hidden;
    const std::size_t cols = gate_up ? hidden : inter;
    // One product per expert, for each (token, rank) pair that chose it, all in one
    // parallel loop (ADR-007, ADR-016).
    std::size_t pairs = 0;
    for (const std::size_t p : positions) {
        pairs += expert_uses_[batch_begin_ + p].size();
    }
    x_rows_.resize(pairs);
    y_rows_.resize(pairs);
    std::vector<cpu::Mxfp4Tokens> products;
    products.reserve(positions.size());
    std::size_t at = 0;
    for (const std::size_t p : positions) {
        const auto& uses = expert_uses_[batch_begin_ + p];
        for (std::size_t i = 0; i < uses.size(); ++i) {
            const std::size_t t = uses[i] / k;
            const std::size_t rank = uses[i] % k;
            if (gate_up) {
                x_rows_[at + i] = row(step.inputs[0], t).data();
                y_rows_[at + i] = row(step.outputs[0], t).data() + rank * out_rows;
            } else {
                x_rows_[at + i] = row(step.inputs[0], t).data() + rank * cols;
                y_rows_[at + i] = down_.data() + uses[i] * out_rows;
            }
        }
        const std::byte* record = store_->pool().data(acquisition_.slots[p]);
        products.push_back(
            {.blocks = reinterpret_cast<const std::uint8_t*>(record + blocks->offset),
             .scales = reinterpret_cast<const std::uint8_t*>(record + scales->offset),
             .bias = {reinterpret_cast<const std::uint16_t*>(record + bias->offset), out_rows},
             .x = std::span<const float* const>(x_rows_.data() + at, uses.size()),
             .y = std::span<float* const>(y_rows_.data() + at, uses.size())});
        at += uses.size();
    }
    cpu::matmul_mxfp4(products, out_rows, cols);
    return {};
}

void CpuRunner::expert_swiglu(const Step& step, std::span<const std::size_t> positions) {
    const auto inter = static_cast<std::size_t>(config_.intermediate_size);
    const auto k = static_cast<std::size_t>(config_.experts_per_token);
    for (const std::size_t p : positions) {
        for (const std::size_t use : expert_uses_[batch_begin_ + p]) {
            const std::size_t t = use / k;
            const std::size_t rank = use % k;
            cpu::swiglu({row(step.inputs[0], t).data() + rank * 2 * inter, 2 * inter},
                        config_.swiglu_alpha, config_.swiglu_limit,
                        {row(step.outputs[0], t).data() + rank * inter, inter});
        }
    }
}

void CpuRunner::sum_experts(const Step& down_step) {
    const auto hidden = static_cast<std::size_t>(config_.hidden_size);
    const auto k = static_cast<std::size_t>(config_.experts_per_token);
    for (std::size_t t = 0; t < pass_tokens_; ++t) {
        const auto out = row(down_step.outputs[0], t);
        std::ranges::fill(out, 0.0f);
        for (std::size_t rank = 0; rank < k; ++rank) {
            const float weight = expert_weights_[t * k + rank];
            const float* down = down_.data() + (t * k + rank) * hidden;
            for (std::size_t i = 0; i < hidden; ++i) {
                out[i] += weight * down[i];
            }
        }
    }
}

Result<std::span<const float>> CpuRunner::step(std::span<const std::int32_t> tokens) {
    if (tokens.empty()) {
        return fail(ErrorCode::InvalidArgument, "no tokens to read");
    }
    // A generated token comes alone. A prompt goes in passes of up to max_chunk_ tokens.
    const bool decoding = tokens.size() == 1;
    if (decoding) {
        ++decode_steps_;
    }
    for (std::size_t begin = 0; begin < tokens.size(); begin += max_chunk_) {
        const std::size_t count = std::min(max_chunk_, tokens.size() - begin);
        if (auto ok = run_pass(tokens.subspan(begin, count), decoding); !ok) {
            return forward_error(ok);
        }
    }
    return std::span<const float>(rows("logits", 0, 1));
}

Status CpuRunner::run_pass(std::span<const std::int32_t> tokens, bool decoding) {
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point from, Clock::time_point to) {
        return std::chrono::duration<double>(to - from).count();
    };
    if (auto room = kv_.check_append(static_cast<std::int64_t>(tokens.size())); !room) {
        return room;
    }
    pass_ids_ = tokens;
    pass_tokens_ = tokens.size();
    pass_start_ = kv_.length();
    routings_.clear();
    if (trace_) {
        const auto layers = static_cast<std::size_t>(config_.num_layers);
        for (std::size_t t = 0; t < pass_tokens_; ++t) {
            experts::TokenRouting routing{.token = pass_start_ + static_cast<std::int64_t>(t),
                                          .prefill = !decoding};
            routing.experts.resize(layers);
            routing.guess1.resize(layers);
            routing.guess1_p.resize(layers);
            routing.guess2.resize(layers);
            routing.guess2_p.resize(layers);
            routings_.push_back(std::move(routing));
        }
    }
    // Profile rows only for one-token steps: decode, not prefill.
    const bool profiling = profile_ != nullptr && decoding;
    std::vector<profile::SegmentRow> profile_rows;
    double handoff_before = 0;
    for (std::size_t s = 0; s < plan_.segments.size(); ++s) {
        const auto& segment = plan_.segments[s];
        const auto start = Clock::now();
        segment_wait_s_ = 0;
        for (std::size_t i = 0; i < segment.steps.size();) {
            auto ran = run_steps(std::span(segment.steps).subspan(i));
            if (!ran) {
                return forward_error(ran);
            }
            i += *ran;
        }
        const auto computed = Clock::now();
        last_acquire_ = {};
        if (segment.handoff == Handoff::RouterChoice) {
            if (auto ok = hand_off(segment.handoff_layer); !ok) {
                return ok;
            }
        }
        if (profiling) {
            std::uint64_t bytes = 0;
            for (const auto& step : segment.steps) {
                bytes += step.weight_bytes;
            }
            profile_rows.push_back({.token = decode_steps_,
                                    .segment = static_cast<int>(s),
                                    .layer = segment.handoff_layer,
                                    .gpu_s = seconds(start, computed) - segment_wait_s_,
                                    .idle_before_s = handoff_before,
                                    .weight_bytes = bytes,
                                    .hits = last_acquire_.hits,
                                    .misses = last_acquire_.misses,
                                    .prefetch_hits = last_acquire_.prefetch_hits,
                                    .expert_wait_s = last_acquire_.wait_seconds,
                                    .read_bytes = last_acquire_.read_bytes});
            handoff_before = seconds(computed, Clock::now());
            // This segment began with the expert block of the layer that the previous
            // segment handed off: its wait belongs to that row (ADR-013).
            if (profile_rows.size() >= 2) {
                profile_rows[profile_rows.size() - 2].expert_wait_s += segment_wait_s_;
            }
        }
    }
    if (auto ok = kv_.advance(static_cast<std::int64_t>(pass_tokens_)); !ok) {
        return ok;
    }
    // The cache policy counts a pass as one token: each expert that the pass's tokens
    // chose in a layer gets one use, and the scores halve every halving_period passes
    // (ADR-016). For decode, a pass is a token.
    store_->end_token();
    if (trace_) {
        for (const auto& routing : routings_) {
            if (auto ok = trace_->write(routing); !ok) {
                return ok;
            }
        }
    }
    for (const auto& row : profile_rows) {
        if (auto ok = profile_->write(row); !ok) {
            return ok;
        }
    }
    return {};
}

Status CpuRunner::run_layer(int layer, std::span<float> hidden, std::int64_t position) {
    if (layer < 0 || layer >= config_.num_layers || position != kv_.length()) {
        return fail(ErrorCode::InvalidArgument, "layer {} at position {}; the next position is {}",
                    layer, position, kv_.length());
    }
    pass_ids_ = {};
    pass_tokens_ = 1;
    pass_start_ = position;
    routings_.clear();
    std::ranges::copy(hidden, row("residual", 0).begin());
    // Layer L's attention block ends segment L; its expert block starts segment L + 1.
    const auto run_layer_steps = [&](const Segment& segment) -> Status {
        std::vector<Step> steps;
        for (const auto& step : segment.steps) {
            if (step.layer == layer && step.op != Op::RouterGuess) {
                steps.push_back(step);
            }
        }
        for (std::size_t i = 0; i < steps.size();) {
            auto ran = run_steps(std::span(steps).subspan(i));
            if (!ran) {
                return forward_error(ran);
            }
            i += *ran;
        }
        return {};
    };
    const auto l = static_cast<std::size_t>(layer);
    if (auto ok = run_layer_steps(plan_.segments[l]); !ok) {
        return ok;
    }
    if (auto ok = hand_off(layer); !ok) {
        return ok;
    }
    if (auto ok = run_layer_steps(plan_.segments[l + 1]); !ok) {
        return ok;
    }
    std::ranges::copy(row("residual", 0), hidden.begin());
    return kv_.advance(1);
}

Status CpuRunner::run_head(std::span<const float> hidden, std::span<float> logits) {
    const auto residual = row("residual", 0);
    const auto out = rows("logits", 0, 1);
    if (hidden.size() != residual.size() || logits.size() != out.size()) {
        return fail(ErrorCode::InvalidArgument,
                    "run_head: {} hidden values and {} logits, the model has {} and {}",
                    hidden.size(), logits.size(), residual.size(), out.size());
    }
    pass_ids_ = {};
    pass_tokens_ = 1;
    routings_.clear();
    std::ranges::copy(hidden, residual.begin());
    // The last segment ends with the head: the steps that belong to no layer.
    std::vector<Step> head;
    for (const auto& step : plan_.segments.back().steps) {
        if (is_head(step)) {
            head.push_back(step);
        }
    }
    for (std::size_t i = 0; i < head.size();) {
        auto ran = run_steps(std::span(head).subspan(i));
        if (!ran) {
            return forward_error(ran);
        }
        i += *ran;
    }
    std::ranges::copy(out, logits.begin());
    return {};
}

void CpuRunner::reset() {
    kv_.reset();
}

} // namespace macinfer::gpt_oss
