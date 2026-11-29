#include "model/weights.hpp"

#include <algorithm>
#include <format>

#include "core/safetensors.hpp"

namespace macinfer {
namespace {

std::uint64_t align(std::uint64_t value, std::uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::string shape_text(const std::vector<std::int64_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        text += std::format("{}{}", i == 0 ? "" : ", ", shape[i]);
    }
    return text + "]";
}

} // namespace

Result<WeightStore> WeightStore::load(const metal::Device& device,
                                      const std::filesystem::path& path,
                                      std::uint64_t max_buffer_bytes) {
    auto file = SafetensorsFile::open(path);
    if (!file) {
        return forward_error(file);
    }
    // The weights stay in RAM, so a second copy in the OS file cache would only waste it.
    if (auto status = file->file().set_no_cache(true); !status) {
        return forward_error(status);
    }
    std::uint64_t limit = device.get()->maxBufferLength();
    if (max_buffer_bytes > 0) {
        limit = std::min(limit, max_buffer_bytes);
    }

    // Pack tensors in file order into buffers of at most `limit` bytes. A tensor never
    // crosses two buffers, so each one has a single GPU address.
    struct Placement {
        const TensorInfo* tensor;
        std::size_t buffer;
        std::uint64_t offset;
    };
    std::vector<Placement> placements;
    std::vector<std::uint64_t> buffer_sizes{0};
    for (const auto& tensor : file->tensors()) {
        if (tensor.size > limit) {
            return fail(ErrorCode::OutOfMemory, "tensor {} has {} bytes, above the buffer limit {}",
                        tensor.name, tensor.size, limit);
        }
        std::uint64_t offset = align(buffer_sizes.back(), kAlignment);
        if (offset + tensor.size > limit) {
            buffer_sizes.push_back(0);
            offset = 0;
        }
        placements.push_back({&tensor, buffer_sizes.size() - 1, offset});
        buffer_sizes.back() = offset + tensor.size;
    }

    auto residency = metal::ResidencySet::create(device, "fixed weights");
    if (!residency) {
        return forward_error(residency);
    }
    WeightStore store(std::move(*residency));
    for (std::size_t i = 0; i < buffer_sizes.size(); ++i) {
        if (buffer_sizes[i] == 0) {
            continue;
        }
        auto buffer = device.new_shared_buffer(static_cast<std::size_t>(buffer_sizes[i]),
                                               std::format("fixed weights {}", i));
        if (!buffer) {
            return forward_error(buffer);
        }
        store.residency_.add(buffer->get());
        store.buffers_.push_back(std::move(*buffer));
    }

    for (const auto& placement : placements) {
        const TensorInfo& tensor = *placement.tensor;
        WeightTensor weight{tensor.name,      tensor.dtype,
                            tensor.shape,     store.buffers_[placement.buffer].get(),
                            placement.offset, tensor.size};
        auto* target = static_cast<std::byte*>(weight.buffer->contents()) + weight.offset;
        if (auto read = file->read(tensor, 0, {target, static_cast<std::size_t>(tensor.size)});
            !read) {
            return forward_error(read);
        }
        store.total_bytes_ += tensor.size;
        store.tensors_.emplace(tensor.name, std::move(weight));
    }
    store.residency_.commit();
    store.residency_.request_residency();
    return store;
}

const WeightTensor* WeightStore::find(std::string_view name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

Result<const WeightTensor*> WeightStore::require(std::string_view name, DType dtype,
                                                 const std::vector<std::int64_t>& shape) const {
    const WeightTensor* tensor = find(name);
    if (tensor == nullptr) {
        return fail(ErrorCode::NotFound, "weight {} is missing", name);
    }
    if (tensor->dtype != dtype || tensor->shape != shape) {
        return fail(ErrorCode::Format, "weight {} is {} {}, expected {} {}", name,
                    dtype_name(tensor->dtype), shape_text(tensor->shape), dtype_name(dtype),
                    shape_text(shape));
    }
    return tensor;
}

} // namespace macinfer
