// The one-time repack (design doc: Expert streaming, "On-disk layout"; milestone 2 exit
// test: each repacked expert block is byte-identical to its source).
//
// It reads a checkpoint and writes three files into the output folder:
//   experts.bin and experts.json   the expert weights, one record per expert
//                                  (see expert_file.hpp)
//   fixed.safetensors              every other tensor, unchanged. The engine loads it
//                                  once at startup and keeps it in RAM.
// The repack only moves bytes. It never converts or re-quantizes a value, so the engine
// computes with the exact weights that the model authors released.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/safetensors.hpp"

namespace macinfer::experts {

// Which checkpoint tensors hold expert weights. A record has the parts of part_names, in
// that order. Checkpoints store them in one of two ways, and a spec sets exactly one of
// the two name functions:
//   tensor_name          one tensor per layer and part, for all experts, with the expert as
//                        the first dimension (gpt-oss: mlp.experts.gate_up_proj_blocks)
//   expert_tensor_name   one tensor per layer, expert and part (DeepSeek-V4:
//                        layers.2.ffn.experts.17.w1.weight). All experts of a layer must
//                        have the same dtype and shape for a part.
struct RepackSpec {
    int num_layers = 0;
    int num_experts = 0;
    // Which layer indices hold routed experts, in strictly increasing order. Empty packs every
    // layer from 0 to num_layers - 1. Models with dense layers before their MoE layers (such as
    // GLM-5.3-Flash) list only the MoE layers here so dense MLP weights stay in fixed.safetensors.
    std::vector<int> expert_layers;
    std::vector<std::string> part_names;
    std::function<std::string(int layer, std::string_view part)> tensor_name;
    std::function<std::string(int layer, int expert, std::string_view part)> expert_tensor_name;
    // Tensors that the engine does not use. They go into neither output file. Empty: none.
    std::function<bool(std::string_view name)> leave_out;
};

struct RepackStats {
    std::uint64_t expert_bytes = 0;  // payload bytes copied into experts.bin
    std::uint64_t padding_bytes = 0; // alignment bytes in experts.bin
    std::uint64_t fixed_bytes = 0;   // bytes in the data part of fixed.safetensors
    std::size_t fixed_tensors = 0;
    std::size_t left_out_tensors = 0; // tensors that leave_out() kept out of both files
    std::uint64_t slot_size = 0;
};

using Progress = std::function<void(std::string_view message)>;

Result<RepackStats> repack(const Checkpoint& checkpoint, const RepackSpec& spec,
                           const std::filesystem::path& out_dir, const Progress& progress = {});

// Reads the output again and compares every byte with the checkpoint: each part of each
// expert record, and each tensor of fixed.safetensors. The padding must be zero.
Status verify_repack(const Checkpoint& checkpoint, const RepackSpec& spec,
                     const std::filesystem::path& out_dir, const Progress& progress = {});

// True when `out_dir` holds what a runner needs from a repack: an experts.json that reads as
// an expert index, and fixed.safetensors. The runners and `macinfer models` share this check.
// It does not compare the files with the checkpoint, as verify_repack() does.
bool is_repacked(const std::filesystem::path& out_dir);

} // namespace macinfer::experts
