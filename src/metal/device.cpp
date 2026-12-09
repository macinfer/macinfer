#include "metal/device.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include "metal/foundation.hpp"

namespace macinfer::metal {
namespace {

// Metal does not report the GPU core count. The GPU driver's entry in the I/O registry
// (class AGXAccelerator) holds it as "gpu-core-count", the number that System Information
// shows. Returns 0 when the entry or the property is missing.
int gpu_core_count() {
    io_iterator_t services = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"),
                                     &services) != KERN_SUCCESS) {
        return 0;
    }
    int cores = 0;
    for (io_object_t service = IOIteratorNext(services); service != IO_OBJECT_NULL;
         service = IOIteratorNext(services)) {
        if (cores == 0) {
            if (CFTypeRef value = IORegistryEntryCreateCFProperty(service, CFSTR("gpu-core-count"),
                                                                  kCFAllocatorDefault, 0)) {
                if (CFGetTypeID(value) == CFNumberGetTypeID()) {
                    CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberIntType, &cores);
                }
                CFRelease(value);
            }
        }
        IOObjectRelease(service);
    }
    IOObjectRelease(services);
    return cores;
}

} // namespace

Result<Device> Device::create_default() {
    // CreateSystemDefaultDevice follows the "create" naming rule, so the caller owns it.
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device) {
        return fail(ErrorCode::Metal, "no Metal device");
    }
    if (!device->supportsFamily(MTL::GPUFamilyMetal4)) {
        return fail(ErrorCode::Unsupported, "{} does not support Metal 4",
                    to_std_string(device->name()));
    }
    return Device(std::move(device));
}

DeviceInfo Device::info() const {
    DeviceInfo info;
    info.name = to_std_string(device_->name());
    info.unified_memory = device_->hasUnifiedMemory();
    info.supports_metal4 = device_->supportsFamily(MTL::GPUFamilyMetal4);
    info.recommended_max_working_set = device_->recommendedMaxWorkingSetSize();
    info.max_buffer_length = device_->maxBufferLength();
    info.current_allocated = device_->currentAllocatedSize();
    info.gpu_cores = gpu_core_count();
    return info;
}

Result<NS::SharedPtr<MTL::Buffer>> Device::new_shared_buffer(std::size_t bytes,
                                                             std::string_view label) const {
    if (bytes == 0) {
        return fail(ErrorCode::InvalidArgument, "buffer {} has size 0", label);
    }
    if (bytes > device_->maxBufferLength()) {
        return fail(ErrorCode::OutOfMemory, "buffer {} needs {} bytes, the limit is {}", label,
                    bytes, device_->maxBufferLength());
    }
    // Hazard tracking off: in Metal 4 the engine orders GPU work itself with barriers and
    // the timeline event, so Metal does not need to track each buffer.
    const auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked;
    auto buffer = NS::TransferPtr(device_->newBuffer(bytes, options));
    if (!buffer) {
        return fail(ErrorCode::OutOfMemory, "cannot allocate buffer {} of {} bytes", label, bytes);
    }
    buffer->setLabel(to_ns_string(label).get());
    return buffer;
}

Result<NS::SharedPtr<MTL::Buffer>> Device::new_shared_buffer_no_copy(const void* pointer,
                                                                     std::size_t bytes,
                                                                     std::string_view label) const {
    if (pointer == nullptr || bytes == 0) {
        return fail(ErrorCode::InvalidArgument, "no-copy buffer {} is empty", label);
    }
    if (bytes > device_->maxBufferLength()) {
        return fail(ErrorCode::OutOfMemory, "buffer {} needs {} bytes, the limit is {}", label,
                    bytes, device_->maxBufferLength());
    }
    const auto options = MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked;
    auto buffer = NS::TransferPtr(device_->newBuffer(pointer, bytes, options, nullptr));
    if (!buffer) {
        return fail(ErrorCode::Metal, "cannot wrap {} bytes for no-copy buffer {}", bytes, label);
    }
    buffer->setLabel(to_ns_string(label).get());
    return buffer;
}

} // namespace macinfer::metal
