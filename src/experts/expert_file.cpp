#include "experts/expert_file.hpp"

#include <algorithm>
#include <nlohmann/json.hpp>

#include "core/file_io.hpp"

namespace macinfer::experts {

const ExpertPart* ExpertLayer::find_part(std::string_view name) const {
    for (const auto& part : parts) {
        if (part.name == name) {
            return &part;
        }
    }
    return nullptr;
}

std::uint64_t ExpertIndex::slot_size() const {
    std::uint64_t size = 0;
    for (const auto& layer : layers) {
        size = std::max(size, layer.record_size);
    }
    return size;
}

std::uint64_t ExpertIndex::total_bytes() const {
    std::uint64_t end = 0;
    for (const auto& layer : layers) {
        for (const auto offset : layer.offsets) {
            end = std::max(end, offset + layer.record_size);
        }
    }
    return end;
}

void layout_experts(std::vector<ExpertLayer>& layers) {
    std::uint64_t file_offset = 0;
    for (auto& layer : layers) {
        std::uint64_t record = 0;
        for (auto& part : layer.parts) {
            part.offset = record;
            record = align_up(record + part.size, kPartAlignment);
        }
        layer.record_size = align_up(record, kRecordAlignment);
        layer.offsets.clear();
        for (int e = 0; e < layer.num_experts; ++e) {
            layer.offsets.push_back(file_offset);
            file_offset += layer.record_size;
        }
    }
}

Result<ExpertIndex> read_expert_index(const std::filesystem::path& json_path) {
    auto text = read_text_file(json_path);
    if (!text) {
        return forward_error(text);
    }
    const auto root = nlohmann::json::parse(*text, nullptr, false);
    if (root.is_discarded() || root.value("format", "") != "macinfer-experts" ||
        root.value("version", 0) != 1) {
        return fail(ErrorCode::Format, "{} is not a version 1 macinfer expert index",
                    json_path.string());
    }
    ExpertIndex index;
    index.data_file = root.value("data_file", "experts.bin");
    for (const auto& item : root["layers"]) {
        ExpertLayer layer;
        layer.layer = item["layer"].get<int>();
        layer.num_experts = item["num_experts"].get<int>();
        layer.record_size = item["record_size"].get<std::uint64_t>();
        layer.offsets = item["offsets"].get<std::vector<std::uint64_t>>();
        for (const auto& part_item : item["parts"]) {
            ExpertPart part;
            part.name = part_item["name"].get<std::string>();
            const auto dtype = dtype_from_name(part_item["dtype"].get<std::string>());
            if (!dtype) {
                return fail(ErrorCode::Format, "{}: unknown dtype in part {}", json_path.string(),
                            part.name);
            }
            part.dtype = *dtype;
            part.shape = part_item["shape"].get<std::vector<std::int64_t>>();
            part.offset = part_item["offset"].get<std::uint64_t>();
            part.size = part_item["size"].get<std::uint64_t>();
            if (part.offset + part.size > layer.record_size) {
                return fail(ErrorCode::Format, "{}: part {} of layer {} ends after its record",
                            json_path.string(), part.name, layer.layer);
            }
            layer.parts.push_back(std::move(part));
        }
        if (static_cast<int>(layer.offsets.size()) != layer.num_experts ||
            layer.record_size % kRecordAlignment != 0) {
            return fail(ErrorCode::Format, "{}: layer {} has a bad record table",
                        json_path.string(), layer.layer);
        }
        for (const auto offset : layer.offsets) {
            if (offset % kRecordAlignment != 0) {
                return fail(ErrorCode::Format, "{}: record offset {} is not aligned",
                            json_path.string(), offset);
            }
        }
        index.layers.push_back(std::move(layer));
    }
    return index;
}

Status write_expert_index(const std::filesystem::path& json_path, const ExpertIndex& index) {
    nlohmann::ordered_json root;
    root["format"] = "macinfer-experts";
    root["version"] = 1;
    root["data_file"] = index.data_file;
    root["record_alignment"] = kRecordAlignment;
    root["part_alignment"] = kPartAlignment;
    root["slot_size"] = index.slot_size();
    root["layers"] = nlohmann::ordered_json::array();
    for (const auto& layer : index.layers) {
        nlohmann::ordered_json item;
        item["layer"] = layer.layer;
        item["num_experts"] = layer.num_experts;
        item["record_size"] = layer.record_size;
        item["parts"] = nlohmann::ordered_json::array();
        for (const auto& part : layer.parts) {
            item["parts"].push_back({{"name", part.name},
                                     {"dtype", std::string(dtype_name(part.dtype))},
                                     {"shape", part.shape},
                                     {"offset", part.offset},
                                     {"size", part.size}});
        }
        item["offsets"] = layer.offsets;
        root["layers"].push_back(std::move(item));
    }
    return write_text_file(json_path, root.dump(1) + "\n");
}

} // namespace macinfer::experts
