// Version of the engine.
#pragma once

#include <string_view>

namespace macinfer {

// Returns the version that CMake sets from project(MacInfer VERSION ...).
std::string_view version() noexcept;

} // namespace macinfer
