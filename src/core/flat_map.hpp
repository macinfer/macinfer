// Contiguous sorted map backed by C++23 std::flat_map when the SDK provides it (design doc:
// Kernels, host dispatch caches).
//
// Small read-mostly lookup tables built at load (pipelines, scratch buffer addresses, barrier IDs)
// stay in two contiguous sorted vectors with zero per-node heap allocations and L1 cache locality.
// Older toolchains without <flat_map> fall back to std::map with the same transparent comparator.
#pragma once

#include <functional>
#include <version>

#if defined(__cpp_lib_flat_map) && __cpp_lib_flat_map >= 202207L
#include <flat_map>
#else
#include <map>
#endif

namespace macinfer {

#if defined(__cpp_lib_flat_map) && __cpp_lib_flat_map >= 202207L
template <class Key, class Value, class Compare = std::less<>>
using FlatMap = std::flat_map<Key, Value, Compare>;
#else
template <class Key, class Value, class Compare = std::less<>>
using FlatMap = std::map<Key, Value, Compare>;
#endif

} // namespace macinfer
