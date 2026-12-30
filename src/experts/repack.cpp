#include "experts/repack.hpp"

#include <algorithm>
#include <format>
#include <set>

#include "experts/expert_file.hpp"

namespace macinfer::experts {
namespace {

constexpr std::size_t kCompareChunk = std::size_t{16} * 1024 * 1024;

// Where the bytes of one part of one expert are in the checkpoint.
struct Source {
    Checkpoint::Entry entry;
    std::uint64_t offset = 0; // inside the tensor's data
    std::uint64_t size = 0;
};

struct Plan {
    ExpertIndex index;
    std::vector<std::vector<std::vector<Source>>> sources; // [layer][expert][part]
    std::set<std::string, std::less<>> expert_names;       // every tensor that holds expert bytes
};

// Finds the checkpoint bytes of every part of every expert and builds the layout.
Result<Plan> plan(const Checkpoint& checkpoint, const RepackSpec& spec) {
    if ((spec.expert_layers.empty() && spec.num_layers <= 0) || spec.num_experts <= 0 ||
        spec.part_names.empty() || !spec.tensor_name == !spec.expert_tensor_name) {
        return fail(ErrorCode::InvalidArgument,
                    "repack spec is incomplete or sets both tensor name functions");
    }
    std::vector<int> layer_ids;
    if (spec.expert_layers.empty()) {
        layer_ids.reserve(static_cast<std::size_t>(spec.num_layers));
        for (int l = 0; l < spec.num_layers; ++l) {
            layer_ids.push_back(l);
        }
    } else {
        for (std::size_t i = 0; i < spec.expert_layers.size(); ++i) {
            const int l = spec.expert_layers[i];
            if (l < 0 || (spec.num_layers > 0 && l >= spec.num_layers) ||
                (i > 0 && l <= spec.expert_layers[i - 1])) {
                return fail(ErrorCode::InvalidArgument,
                            "repack spec expert_layers must be valid and strictly increasing");
            }
        }
        layer_ids = spec.expert_layers;
    }
    const auto experts = static_cast<std::size_t>(spec.num_experts);
    Plan result;
    result.sources.resize(layer_ids.size());
    for (std::size_t idx = 0; idx < layer_ids.size(); ++idx) {
        const int l = layer_ids[idx];
        auto& sources = result.sources[idx];
        sources.assign(experts, std::vector<Source>(spec.part_names.size()));
        ExpertLayer layer;
        layer.layer = l;
        layer.num_experts = spec.num_experts;
        for (std::size_t p = 0; p < spec.part_names.size(); ++p) {
            const std::string& part_name = spec.part_names[p];
            ExpertPart part;
            part.name = part_name;
            if (spec.tensor_name) {
                const auto name = spec.tensor_name(l, part_name);
                const auto entry = checkpoint.find(name);
                if (!entry) {
                    return fail(ErrorCode::NotFound, "expert tensor {} is not in the checkpoint",
                                name);
                }
                const TensorInfo& tensor = *entry->tensor;
                if (tensor.shape.empty() || tensor.shape[0] != spec.num_experts) {
                    return fail(ErrorCode::Format, "{}: the first dimension must be {} experts",
                                name, spec.num_experts);
                }
                part.dtype = tensor.dtype;
                part.shape.assign(tensor.shape.begin() + 1, tensor.shape.end());
                part.size = tensor.size / experts;
                for (std::size_t e = 0; e < experts; ++e) {
                    sources[e][p] = Source{*entry, e * part.size, part.size};
                }
                result.expert_names.insert(name);
            } else {
                for (int e = 0; e < spec.num_experts; ++e) {
                    const auto name = spec.expert_tensor_name(l, e, part_name);
                    const auto entry = checkpoint.find(name);
                    if (!entry) {
                        return fail(ErrorCode::NotFound,
                                    "expert tensor {} is not in the checkpoint", name);
                    }
                    const TensorInfo& tensor = *entry->tensor;
                    if (e == 0) {
                        part.dtype = tensor.dtype;
                        part.shape = tensor.shape;
                        part.size = tensor.size;
                    } else if (tensor.dtype != part.dtype || tensor.shape != part.shape) {
                        return fail(ErrorCode::Format,
                                    "{}: another dtype or shape than the same part of expert 0",
                                    name);
                    }
                    sources[static_cast<std::size_t>(e)][p] = Source{*entry, 0, tensor.size};
                    result.expert_names.insert(name);
                }
            }
            layer.parts.push_back(std::move(part));
        }
        result.index.layers.push_back(std::move(layer));
    }
    layout_experts(result.index.layers);
    return result;
}

// The tensors of fixed.safetensors: all but the expert tensors and the left-out ones.
bool is_fixed(const Plan& plan, const RepackSpec& spec, std::string_view name) {
    return !plan.expert_names.contains(name) && !(spec.leave_out && spec.leave_out(name));
}

} // namespace

Result<RepackStats> repack(const Checkpoint& checkpoint, const RepackSpec& spec,
                           const std::filesystem::path& out_dir, const Progress& progress) {
    auto planned = plan(checkpoint, spec);
    if (!planned) {
        return forward_error(planned);
    }
    const ExpertIndex& index = planned->index;
    std::error_code fs_error;
    std::filesystem::create_directories(out_dir, fs_error);
    if (fs_error) {
        return fail(ErrorCode::Io, "cannot create {}: {}", out_dir.string(), fs_error.message());
    }

    RepackStats stats;
    stats.slot_size = index.slot_size();

    // experts.bin: one record per expert, built in memory and written with one call.
    const auto data_path = out_dir / index.data_file;
    auto temp_path = data_path;
    temp_path += ".tmp";
    {
        auto out = File::create(temp_path);
        if (!out) {
            return forward_error(out);
        }
        std::vector<std::byte> record;
        for (std::size_t l = 0; l < index.layers.size(); ++l) {
            const ExpertLayer& layer = index.layers[l];
            record.assign(layer.record_size, std::byte{0});
            for (int e = 0; e < layer.num_experts; ++e) {
                std::ranges::fill(record, std::byte{0});
                for (std::size_t p = 0; p < layer.parts.size(); ++p) {
                    const Source& source = planned->sources[l][static_cast<std::size_t>(e)][p];
                    const std::span<std::byte> target(record.data() + layer.parts[p].offset,
                                                      source.size);
                    if (auto read =
                            source.entry.file->read(*source.entry.tensor, source.offset, target);
                        !read) {
                        return forward_error(read);
                    }
                    stats.expert_bytes += source.size;
                }
                if (auto written =
                        out->write_exact(layer.offsets[static_cast<std::size_t>(e)], record);
                    !written) {
                    return forward_error(written);
                }
            }
            if (progress) {
                progress(std::format("experts: layer {} of {}", l + 1, index.layers.size()));
            }
        }
        if (auto synced = out->sync(); !synced) {
            return forward_error(synced);
        }
    }
    stats.padding_bytes = index.total_bytes() - stats.expert_bytes;
    std::filesystem::rename(temp_path, data_path, fs_error);
    if (fs_error) {
        return fail(ErrorCode::Io, "rename {}: {}", temp_path.string(), fs_error.message());
    }

    // fixed.safetensors: every tensor that is not an expert part and not left out, in name
    // order.
    std::vector<TensorSource> fixed;
    for (const auto& entry : checkpoint.entries()) {
        if (is_fixed(*planned, spec, entry.tensor->name)) {
            fixed.push_back(tensor_from_file(entry.tensor->name, *entry.file, *entry.tensor));
            stats.fixed_bytes += entry.tensor->size;
        } else if (!planned->expert_names.contains(entry.tensor->name)) {
            stats.left_out_tensors += 1;
        }
    }
    stats.fixed_tensors = fixed.size();
    if (progress) {
        progress(std::format("fixed weights: {} tensors", fixed.size()));
    }
    if (auto written = write_safetensors(out_dir / "fixed.safetensors", fixed,
                                         {{"producer", "macinfer-repack"}});
        !written) {
        return forward_error(written);
    }

    // The index goes last: its presence means that the other two files are complete.
    if (auto written = write_expert_index(out_dir / "experts.json", index); !written) {
        return forward_error(written);
    }
    return stats;
}

Status verify_repack(const Checkpoint& checkpoint, const RepackSpec& spec,
                     const std::filesystem::path& out_dir, const Progress& progress) {
    auto planned = plan(checkpoint, spec);
    if (!planned) {
        return forward_error(planned);
    }
    const ExpertIndex& expected_index = planned->index;
    auto index = read_expert_index(out_dir / "experts.json");
    if (!index) {
        return forward_error(index);
    }
    if (index->layers.size() != expected_index.layers.size() ||
        index->total_bytes() != expected_index.total_bytes()) {
        return fail(ErrorCode::Format, "experts.json does not match the checkpoint layout");
    }
    auto data = File::open_read(out_dir / index->data_file);
    if (!data) {
        return forward_error(data);
    }
    auto data_size = data->size();
    if (!data_size || *data_size != index->total_bytes()) {
        return fail(ErrorCode::Format, "{} has the wrong size", index->data_file);
    }

    std::vector<std::byte> record;
    std::vector<std::byte> source_bytes;
    for (std::size_t l = 0; l < index->layers.size(); ++l) {
        const ExpertLayer& layer = index->layers[l];
        const ExpertLayer& expected_layer = expected_index.layers[l];
        if (layer.layer != expected_layer.layer ||
            layer.num_experts != expected_layer.num_experts ||
            layer.parts.size() != expected_layer.parts.size()) {
            return fail(ErrorCode::Format, "experts.json layer entry {} does not match the spec",
                        l);
        }
        // Build the sorted padding gaps once per layer so each expert scans only the
        // uncovered bytes instead of allocating a per-byte bitmap over the whole record.
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        ranges.reserve(layer.parts.size());
        for (const ExpertPart& part : layer.parts) {
            if (part.offset > layer.record_size || part.size > layer.record_size - part.offset) {
                return fail(ErrorCode::Format, "layer {} part {} ends after its record",
                            layer.layer, part.name);
            }
            ranges.emplace_back(part.offset, part.offset + part.size);
        }
        std::ranges::sort(ranges);
        std::vector<std::pair<std::uint64_t, std::uint64_t>> gaps;
        std::uint64_t cursor = 0;
        for (const auto& [begin, end] : ranges) {
            if (begin < cursor) {
                return fail(ErrorCode::Format, "layer {} has overlapping parts in experts.json",
                            layer.layer);
            }
            if (begin > cursor) {
                gaps.emplace_back(cursor, begin);
            }
            cursor = end;
        }
        if (cursor < layer.record_size) {
            gaps.emplace_back(cursor, layer.record_size);
        }

        record.resize(layer.record_size);
        for (int e = 0; e < layer.num_experts; ++e) {
            if (auto read = data->read_exact(layer.offsets[static_cast<std::size_t>(e)], record);
                !read) {
                return forward_error(read);
            }
            for (std::size_t p = 0; p < layer.parts.size(); ++p) {
                const ExpertPart& part = layer.parts[p];
                const Source& source = planned->sources[l][static_cast<std::size_t>(e)][p];
                if (part.size != source.size) {
                    return fail(ErrorCode::Format, "layer {} part {} has another size", layer.layer,
                                part.name);
                }
                source_bytes.resize(source.size);
                if (auto read =
                        source.entry.file->read(*source.entry.tensor, source.offset, source_bytes);
                    !read) {
                    return forward_error(read);
                }
                if (!std::equal(source_bytes.begin(), source_bytes.end(),
                                record.begin() + static_cast<std::ptrdiff_t>(part.offset))) {
                    return fail(ErrorCode::Format, "layer {} expert {} part {} differs from {}",
                                layer.layer, e, part.name, source.entry.tensor->name);
                }
            }
            for (const auto& [gap_begin, gap_end] : gaps) {
                const auto first = record.begin() + static_cast<std::ptrdiff_t>(gap_begin);
                const auto last = record.begin() + static_cast<std::ptrdiff_t>(gap_end);
                if (!std::all_of(first, last, [](std::byte b) { return b == std::byte{0}; })) {
                    const auto non_zero =
                        std::find_if(first, last, [](std::byte b) { return b != std::byte{0}; });
                    const auto pos = static_cast<std::size_t>(non_zero - record.begin());
                    return fail(ErrorCode::Format, "layer {} expert {}: padding byte {} is not 0",
                                layer.layer, e, pos);
                }
            }
        }
        if (progress) {
            progress(std::format("verified experts: layer {} of {}", l + 1, index->layers.size()));
        }
    }

    // fixed.safetensors must hold exactly the fixed tensors, byte for byte.
    auto fixed = SafetensorsFile::open(out_dir / "fixed.safetensors");
    if (!fixed) {
        return forward_error(fixed);
    }
    std::size_t expected_fixed = 0;
    std::vector<std::byte> a(kCompareChunk);
    std::vector<std::byte> b(kCompareChunk);
    for (const auto& entry : checkpoint.entries()) {
        if (!is_fixed(*planned, spec, entry.tensor->name)) {
            continue;
        }
        expected_fixed += 1;
        const TensorInfo* copy = fixed->find(entry.tensor->name);
        if (copy == nullptr || copy->size != entry.tensor->size ||
            copy->dtype != entry.tensor->dtype || copy->shape != entry.tensor->shape) {
            return fail(ErrorCode::Format, "fixed.safetensors: {} is missing or has another shape",
                        entry.tensor->name);
        }
        for (std::uint64_t done = 0; done < copy->size;) {
            const auto n =
                static_cast<std::size_t>(std::min<std::uint64_t>(kCompareChunk, copy->size - done));
            const std::span<std::byte> sa(a.data(), n);
            const std::span<std::byte> sb(b.data(), n);
            if (auto read = entry.file->read(*entry.tensor, done, sa); !read) {
                return forward_error(read);
            }
            if (auto read = fixed->read(*copy, done, sb); !read) {
                return forward_error(read);
            }
            if (!std::equal(sa.begin(), sa.end(), sb.begin())) {
                return fail(ErrorCode::Format, "fixed.safetensors: {} differs near byte {}",
                            entry.tensor->name, done);
            }
            done += n;
        }
    }
    if (fixed->tensors().size() != expected_fixed) {
        return fail(ErrorCode::Format, "fixed.safetensors has {} tensors, expected {}",
                    fixed->tensors().size(), expected_fixed);
    }
    if (progress) {
        progress(std::format("verified fixed weights: {} tensors", expected_fixed));
    }
    return {};
}

bool is_repacked(const std::filesystem::path& out_dir) {
    std::error_code error;
    return read_expert_index(out_dir / "experts.json").has_value() &&
           std::filesystem::exists(out_dir / "fixed.safetensors", error);
}

} // namespace macinfer::experts
