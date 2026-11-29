#include "metal/timestamps.hpp"

#include <cstring>

#include "metal/foundation.hpp"

namespace macinfer::metal {

Result<TimestampHeap> TimestampHeap::create(const Device& device, std::size_t count,
                                            std::string_view label) {
    if (count == 0) {
        return fail(ErrorCode::InvalidArgument, "a timestamp heap needs at least one entry");
    }
    const ScopedPool pool;
    MTL::Device* gpu = device.get();
    auto descriptor = NS::TransferPtr(MTL4::CounterHeapDescriptor::alloc()->init());
    descriptor->setType(MTL4::CounterHeapTypeTimestamp);
    descriptor->setCount(count);
    NS::Error* error = nullptr;
    auto heap = NS::TransferPtr(gpu->newCounterHeap(descriptor.get(), &error));
    if (!heap) {
        return fail(ErrorCode::Metal, "cannot create a timestamp heap of {} entries: {}", count,
                    error_text(error));
    }
    heap->setLabel(to_ns_string(label).get());
    const std::size_t entry_bytes = gpu->sizeOfCounterHeapEntry(MTL4::CounterHeapTypeTimestamp);
    if (entry_bytes < sizeof(MTL4::TimestampHeapEntry)) {
        return fail(ErrorCode::Unsupported, "timestamp heap entries of {} bytes", entry_bytes);
    }
    const auto frequency = static_cast<double>(gpu->queryTimestampFrequency());
    if (frequency <= 0) {
        return fail(ErrorCode::Unsupported, "the GPU reports no timestamp frequency");
    }
    TimestampHeap timestamps(std::move(heap), count, entry_bytes, frequency);
    timestamps.invalidate(0, count); // a new heap has no defined contents
    return timestamps;
}

void TimestampHeap::write(MTL4::ComputeCommandEncoder* encoder, std::size_t index,
                          bool precise) const {
    encoder->writeTimestamp(precise ? MTL4::TimestampGranularityPrecise
                                    : MTL4::TimestampGranularityRelaxed,
                            heap_.get(), index);
}

void TimestampHeap::write(MTL4::CommandBuffer* buffer, std::size_t index) const {
    buffer->writeTimestampIntoHeap(heap_.get(), index);
}

std::vector<std::optional<double>> TimestampHeap::resolve(std::size_t first,
                                                          std::size_t count) const {
    std::vector<std::optional<double>> seconds(count);
    if (count == 0 || first + count > count_) {
        return seconds;
    }
    const ScopedPool pool; // the resolved NSData is autoreleased
    const NS::Data* data = heap_->resolveCounterRange(NS::Range::Make(first, count));
    if (data == nullptr || data->length() < count * entry_bytes_) {
        return seconds;
    }
    const auto* bytes = static_cast<const std::byte*>(data->bytes());
    for (std::size_t i = 0; i < count; ++i) {
        MTL4::TimestampHeapEntry entry{};
        std::memcpy(&entry, bytes + i * entry_bytes_, sizeof entry);
        // Metal resolves an entry that nothing wrote since invalidation to 0.
        if (entry.timestamp != 0) {
            seconds[i] = static_cast<double>(entry.timestamp) / ticks_per_second_;
        }
    }
    return seconds;
}

void TimestampHeap::invalidate(std::size_t first, std::size_t count) const {
    if (count > 0 && first + count <= count_) {
        heap_->invalidateCounterRange(NS::Range::Make(first, count));
    }
}

} // namespace macinfer::metal
