// The Inkling-2-Mini configuration, read from config.json (design doc: Models and weight
// formats). Milestone 10 builds the Inkling 2 port on it (ADR-037, ADR-066).
//
// The release's config.json keeps the text model's keys in "text_config", with Thinking
// Machines' names, for example "local_layer_ids" and "loop_config". When transformers
// loads the file, it renames some of them. This parser reads the release's names.
//
// An Inkling 2 layer attends to a window of recent tokens or to all tokens. Each layer has
// a mixture of experts with no shared expert. A group of layers in the middle runs several
// times per token ("the loop"). Groups of layers_per_block layers form the blocks of the
// block residuals.
//
// For example, Inkling-2-Mini has 24 layers with hidden size 2304. It has 24 query heads
// and 8 key-value heads of 128 values, and 128 experts with 8 active per token. Layers 6
// to 17 run three times.
#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include "core/error.hpp"

namespace macinfer::inkling2 {

// The attention of a layer.
enum class AttentionKind {
    // Attention to the last sliding_window tokens, the current token included.
    Window,
    // Attention to all tokens. The keys and values get convolution taps that depend on the
    // token, and the queries grow with the log of the position.
    Global,
};

// The layers [start, end) run `passes` times for each token. Each pass after the first
// starts again from the state before `start`, and gates of rank gate_rank mix in messages
// from the pass before.
struct LoopConfig {
    int start = 0;
    int end = 0;
    int passes = 1;
    int gate_rank = 0;

    int layers() const { return end - start; }
};

struct Inkling2Config {
    int hidden_size = 0;
    int num_layers = 0;
    // The embedding and the output head have vocab_size rows. Only the first
    // unpadded_vocab_size rows of the head are tokens: the rest are zero padding.
    int vocab_size = 0;
    int unpadded_vocab_size = 0;
    int max_position_embeddings = 0;
    int eos_token_id = 0;
    float rms_norm_eps = 1e-6f;

    // Attention. Both kinds have the same head shapes.
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int sliding_window = 0;
    // One entry per layer, from local_layer_ids.
    std::vector<AttentionKind> attention_kinds;
    // The relative-position bias: rel_dim values per head, mixed into one bias for each
    // distance below rel_extent. Window layers use their window as the extent instead.
    int rel_dim = 0;
    int rel_extent = 0;
    // The length limits of the query and key heads and of the relative states.
    float qk_clip = 0.0f;
    float rel_clip = 0.0f;
    // Global layers multiply the queries and the relative states by
    // 1 + log_scaling_alpha * log(max((position + 1) / log_scaling_floor, 1)).
    int log_scaling_floor = 0;
    float log_scaling_alpha = 0.0f;
    // The taps of every short causal convolution: on the keys, the values, and after the
    // attention and the experts.
    int conv_kernel_size = 0;

    // Block residuals: groups of layers_per_block layers.
    int layers_per_block = 0;

    // Experts. The router weights of a token's experts sum to 1, then route_scale
    // multiplies them. The activation softcaps its gate and up inputs.
    int num_experts = 0;
    int experts_per_token = 0;
    int moe_intermediate_size = 0;
    float gate_softcap = 0.0f;
    float up_softcap = 0.0f;
    float route_scale = 1.0f;

    float final_logit_softcap = 0.0f;

    // transformers keeps the KV cache in the model's dtype: the length limits end with
    // .to(dtype) before cache.update(). config.json gives bfloat16 for the published
    // checkpoint, and the small test model has none, so float32. With true, the CPU reference
    // rounds its keys and values to bfloat16 (ADR-080). The GPU runner always keeps bfloat16.
    bool bf16_kv_cache = false;

    LoopConfig loop;

    AttentionKind attention(int layer) const;
    // The relative-position extent of a layer.
    int rel_extent_of(int layer) const;
    bool looped(int layer) const { return layer >= loop.start && layer < loop.end; }
    // A layer that starts a block: its input becomes a block of the residuals.
    bool block_boundary(int layer) const { return layer % layers_per_block == 0; }
    // The layer runs of one token: every layer once, and the loop layers once more for each
    // extra pass. 48 for Inkling-2-Mini.
    int layer_runs() const { return num_layers + (loop.passes - 1) * loop.layers(); }

    static Result<Inkling2Config> parse(std::string_view json);
    static Result<Inkling2Config> load(const std::filesystem::path& config_json);
};

} // namespace macinfer::inkling2
