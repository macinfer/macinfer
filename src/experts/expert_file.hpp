// The expert-major weight file and its index (design doc: Expert streaming, "On-disk layout").
//
// A checkpoint stores each weight of a layer's experts as one tensor, with the expert as
// the first dimension: gate_up_proj_blocks has shape [32, 5760, 90, 16]. Loading one
// expert from it takes six reads in six places. The repack tool rewrites the experts so
// that each expert is one contiguous record with all its parts, and one read loads it.
//
//   experts.bin   the records. Each record starts at a multiple of 16 KiB, the page size
//                 of Apple silicon, so a pread with F_NOCACHE can go straight into a
//                 page-aligned slot of the pool.
//   experts.json  the index: for each layer, the parts inside a record and the file
//                 offset of each expert's record.
//
// Inside a record each part starts at a multiple of 4 KiB, so a kernel can bind any part
// with an aligned GPU address.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "core/tensor_view.hpp"

namespace macinfer::experts {

inline constexpr std::uint64_t kRecordAlignment = std::uint64_t{16} * 1024;
inline constexpr std::uint64_t kPartAlignment = std::uint64_t{4} * 1024;

constexpr std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

struct ExpertPart {
    std::string name; // for example "gate_up_proj_blocks"
    DType dtype = DType::U8;
    std::vector<std::int64_t> shape; // one expert's slice, without the expert dimension
    std::uint64_t offset = 0;        // byte offset inside the record
    std::uint64_t size = 0;          // bytes
};

struct ExpertLayer {
    int layer = 0;
    int num_experts = 0;
    std::uint64_t record_size = 0; // bytes per expert, a multiple of kRecordAlignment
    std::vector<ExpertPart> parts;
    std::vector<std::uint64_t> offsets; // file offset of each expert's record

    const ExpertPart* find_part(std::string_view name) const;
};

struct ExpertIndex {
    std::string data_file = "experts.bin";
    std::vector<ExpertLayer> layers;

    // The largest record of any layer: every slot of the pool has this size.
    std::uint64_t slot_size() const;
    // The size of experts.bin.
    std::uint64_t total_bytes() const;
};

// Places parts and records. Fills offset in each part, record_size, and offsets, so that
// layer after layer and expert after expert follow each other in the file.
void layout_experts(std::vector<ExpertLayer>& layers);

Result<ExpertIndex> read_expert_index(const std::filesystem::path& json_path);
Status write_expert_index(const std::filesystem::path& json_path, const ExpertIndex& index);

} // namespace macinfer::experts
