#include "metal/residency.hpp"

#include "metal/foundation.hpp"

namespace macinfer::metal {

Result<ResidencySet> ResidencySet::create(const Device& device, std::string_view label,
                                          std::size_t initial_capacity) {
    const ScopedPool pool;
    auto descriptor = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
    descriptor->setLabel(to_ns_string(label).get());
    descriptor->setInitialCapacity(initial_capacity);
    NS::Error* error = nullptr;
    auto set = NS::TransferPtr(device.get()->newResidencySet(descriptor.get(), &error));
    if (!set) {
        return fail(ErrorCode::Metal, "residency set {}: {}", label, error_text(error));
    }
    return ResidencySet(std::move(set));
}

} // namespace macinfer::metal
