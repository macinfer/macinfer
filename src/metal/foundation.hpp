// Small bridges between C++ types and Foundation types (design doc: Toolchain, metal-cpp).
//
// metal-cpp objects follow Objective-C reference counting. A method whose name starts
// with "new", "alloc" or "copy" returns an object that the caller owns; NS::TransferPtr
// takes that ownership into an NS::SharedPtr, which releases it at the end. Other
// methods return objects that the caller does not own: some are kept alive by their
// parent object, and some are "autoreleased", which means an autorelease pool frees
// them later. ScopedPool creates such a pool for one C++ scope.
#pragma once

#include <Foundation/Foundation.hpp>
#include <string>
#include <string_view>

namespace macinfer::metal {

// An NSString that this code owns.
NS::SharedPtr<NS::String> to_ns_string(std::string_view text);

std::string to_std_string(const NS::String* text);

// The localized description of an NSError, or "unknown error" for a null pointer.
std::string error_text(const NS::Error* error);

// Host time in seconds: mach_absolute_time() in seconds, the clock in which Metal reports
// GPU start and end times (MTL4CommitFeedback) and the clock of CACurrentMediaTime().
double host_time_seconds();

// Frees the autoreleased objects of one scope when the scope ends.
class ScopedPool {
public:
    ScopedPool() : pool_(NS::AutoreleasePool::alloc()->init()) {}
    ScopedPool(const ScopedPool&) = delete;
    ScopedPool& operator=(const ScopedPool&) = delete;
    ~ScopedPool() { pool_->release(); }

private:
    NS::AutoreleasePool* pool_;
};

} // namespace macinfer::metal
