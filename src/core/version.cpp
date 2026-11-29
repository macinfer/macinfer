#include "core/version.hpp"

namespace macinfer {

std::string_view version() noexcept {
    return MACINFER_VERSION;
}

} // namespace macinfer
