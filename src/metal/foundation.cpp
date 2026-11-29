#include "metal/foundation.hpp"

#include <mach/mach_time.h>

namespace macinfer::metal {

NS::SharedPtr<NS::String> to_ns_string(std::string_view text) {
    // init copies the bytes, so the temporary std::string can go away after the call.
    const std::string copy(text);
    return NS::TransferPtr(NS::String::alloc()->init(copy.c_str(), NS::UTF8StringEncoding));
}

// Short NSStrings are Objective-C "tagged pointers": the characters sit inside the pointer
// value itself, so the pointer is not aligned like a real object. objc_msgSend handles
// them, but a C++ member call on such a pointer fails the sanitizer's alignment check. The
// attribute turns off that one check, in this one function.
__attribute__((no_sanitize("alignment"))) std::string to_std_string(const NS::String* text) {
    if (text == nullptr) {
        return {};
    }
    const char* utf8 = text->utf8String();
    return utf8 == nullptr ? std::string() : std::string(utf8);
}

std::string error_text(const NS::Error* error) {
    if (error == nullptr) {
        return "unknown error";
    }
    return to_std_string(error->localizedDescription());
}

double host_time_seconds() {
    // mach_absolute_time() counts ticks; the timebase turns them into nanoseconds. On Apple
    // silicon one tick is 125/3 ns, so the ratio is not 1.
    static const mach_timebase_info_data_t timebase = [] {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    const auto ticks = static_cast<double>(mach_absolute_time());
    return ticks * timebase.numer / timebase.denom * 1e-9;
}

} // namespace macinfer::metal
