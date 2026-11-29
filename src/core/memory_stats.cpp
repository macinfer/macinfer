#include "core/memory_stats.hpp"

#include <mach/mach.h>
#include <sys/sysctl.h>

namespace macinfer {

Result<MemoryCounters> read_memory_counters() {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const kern_return_t status = host_statistics64(mach_host_self(), HOST_VM_INFO64,
                                                   reinterpret_cast<host_info64_t>(&vm), &count);
    if (status != KERN_SUCCESS) {
        return fail(ErrorCode::Unsupported, "host_statistics64 failed with code {}", status);
    }
    vm_size_t page_size = 0;
    if (host_page_size(mach_host_self(), &page_size) != KERN_SUCCESS) {
        return fail(ErrorCode::Unsupported, "host_page_size failed");
    }
    MemoryCounters counters{.page_size = page_size,
                            .swapins = vm.swapins,
                            .swapouts = vm.swapouts,
                            .free_pages = vm.free_count,
                            .wired_pages = vm.wire_count,
                            .compressed = vm.compressor_page_count};
    // The level that macOS sends to apps with its memory warnings. It has no header; the
    // name is stable since macOS 10.9. When it fails, the level stays unknown.
    int level = 0;
    std::size_t size = sizeof(level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0) == 0) {
        counters.pressure_level = level;
    }
    return counters;
}

} // namespace macinfer
