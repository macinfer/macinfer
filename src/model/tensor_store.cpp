#include "model/tensor_store.hpp"

#include <format>

#include "core/quant.hpp"

namespace macinfer {

TensorLookup lookup_in(const Checkpoint& checkpoint) {
    return [&checkpoint](std::string_view name) { return checkpoint.find(name); };
}

TensorLookup lookup_in(const SafetensorsFile& file) {
    return [&file](std::string_view name) -> std::optional<Checkpoint::Entry> {
        const TensorInfo* tensor = file.find(name);
        if (tensor == nullptr) {
            return std::nullopt;
        }
        return Checkpoint::Entry{.file = &file, .tensor = tensor};
    };
}

Result<std::span<const std::byte>> FileMaps::tensor_bytes(const Checkpoint::Entry& entry) {
    const std::filesystem::path& path = entry.file->path();
    auto found = maps_.find(path);
    if (found == maps_.end()) {
        auto mapped = MappedFile::map(path);
        if (!mapped) {
            return forward_error(mapped);
        }
        found = maps_.emplace(path, std::move(*mapped)).first;
    }
    const auto file = found->second.bytes();
    const TensorInfo& tensor = *entry.tensor;
    if (tensor.offset + tensor.size > file.size()) {
        return fail(ErrorCode::Format, "{}: tensor {} ends past the end of the file", path.string(),
                    tensor.name);
    }
    return file.subspan(tensor.offset, tensor.size);
}

std::uint64_t TensorBuffers::size_bytes() const {
    std::uint64_t total = 0;
    for (const auto& b : bytes) {
        total += b.size();
    }
    for (const auto& f : floats) {
        total += f.size() * sizeof(float);
    }
    for (const auto& i : ints) {
        total += i.size() * sizeof(std::int64_t);
    }
    return total;
}

std::span<const std::uint8_t> TensorReader::bytes(const std::string& name, DType dtype,
                                                  const std::vector<std::int64_t>& shape) {
    const auto entry = find(name, {dtype}, shape);
    if (!entry) {
        return {};
    }
    if (maps_ != nullptr) {
        auto mapped = maps_->tensor_bytes(*entry);
        if (!mapped) {
            error_ = mapped.error();
            return {};
        }
        return {reinterpret_cast<const std::uint8_t*>(mapped->data()), mapped->size()};
    }
    auto& buffer = buffers_.bytes.emplace_back(entry->tensor->size);
    read(*entry, std::as_writable_bytes(std::span(buffer)));
    return buffer;
}

std::span<const float> TensorReader::floats(const std::string& name,
                                            const std::vector<std::int64_t>& shape) {
    const auto entry = find(name, {DType::BF16, DType::F32}, shape);
    if (!entry) {
        return {};
    }
    const std::uint64_t count = entry->tensor->size / (entry->tensor->dtype == DType::F32 ? 4 : 2);
    auto& values = buffers_.floats.emplace_back(count);
    if (entry->tensor->dtype == DType::F32) {
        read(*entry, std::as_writable_bytes(std::span(values)));
    } else {
        std::vector<std::uint16_t> bits(count);
        read(*entry, std::as_writable_bytes(std::span(bits)));
        for (std::size_t i = 0; i < count; ++i) {
            values[i] = bf16_to_float(bits[i]);
        }
    }
    return values;
}

std::span<const std::int64_t> TensorReader::ints(const std::string& name,
                                                 const std::vector<std::int64_t>& shape) {
    const auto entry = find(name, {DType::I64}, shape);
    if (!entry) {
        return {};
    }
    auto& values = buffers_.ints.emplace_back(entry->tensor->size / 8);
    read(*entry, std::as_writable_bytes(std::span(values)));
    return values;
}

std::optional<DType> TensorReader::dtype(const std::string& name) const {
    const auto entry = lookup_(prefix_ + name);
    if (!entry) {
        return std::nullopt;
    }
    return entry->tensor->dtype;
}

std::optional<Checkpoint::Entry> TensorReader::find(const std::string& name,
                                                    std::initializer_list<DType> dtypes,
                                                    const std::vector<std::int64_t>& shape) {
    if (error_) {
        return std::nullopt;
    }
    const std::string full = prefix_ + name;
    auto entry = lookup_(full);
    if (!entry) {
        error_ = Error{ErrorCode::NotFound, std::format("the checkpoint has no tensor {}", full)};
        return std::nullopt;
    }
    bool dtype_ok = false;
    for (const DType dtype : dtypes) {
        dtype_ok = dtype_ok || entry->tensor->dtype == dtype;
    }
    if (!dtype_ok || entry->tensor->shape != shape) {
        error_ = Error{ErrorCode::Format, std::format("{}: unexpected dtype {} or shape", full,
                                                      dtype_name(entry->tensor->dtype))};
        return std::nullopt;
    }
    return entry;
}

void TensorReader::read(const Checkpoint::Entry& entry, std::span<std::byte> out) {
    if (auto status = entry.file->read(*entry.tensor, 0, out); !status) {
        error_ = status.error();
    }
}

} // namespace macinfer
