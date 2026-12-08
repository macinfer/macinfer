// Compute pipelines, built once and kept (design doc: Kernels).
//
// The kernels come from one engine.metallib that the build makes. A .metallib holds the
// kernels in Apple's intermediate form. Building a pipeline turns one kernel into machine
// code for this GPU, which takes milliseconds, so the cache builds each pipeline once, on
// first use or in precompile(), and keeps it for the life of the engine.
#pragma once

#include <Metal/Metal.hpp>
#include <bit>
#include <compare>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/error.hpp"
#include "metal/device.hpp"

namespace macinfer::metal {

// One Metal function_constant binding: its index in the shader, its Metal data type, and
// its 32-bit value bits (bool, uint32_t, int32_t, or float).
struct FunctionConstant {
    std::uint32_t index = 0;
    MTL::DataType type = MTL::DataTypeNone;
    std::uint32_t bits = 0;

    static constexpr FunctionConstant from_bool(std::uint32_t index, bool value) noexcept {
        return {.index = index, .type = MTL::DataTypeBool, .bits = value ? 1u : 0u};
    }
    static constexpr FunctionConstant from_uint(std::uint32_t index, std::uint32_t value) noexcept {
        return {.index = index, .type = MTL::DataTypeUInt, .bits = value};
    }
    static constexpr FunctionConstant from_int(std::uint32_t index, std::int32_t value) noexcept {
        return {
            .index = index, .type = MTL::DataTypeInt, .bits = std::bit_cast<std::uint32_t>(value)};
    }
    static constexpr FunctionConstant from_float(std::uint32_t index, float value) noexcept {
        return {.index = index,
                .type = MTL::DataTypeFloat,
                .bits = std::bit_cast<std::uint32_t>(value)};
    }

    auto operator<=>(const FunctionConstant&) const = default;
};

class PipelineCache {
public:
    // Loads a .metallib file, normally MACINFER_METALLIB_PATH from the build.
    static Result<PipelineCache> load_metallib(const Device& device,
                                               const std::filesystem::path& path);

    // Uses a library that is already loaded. The tests pass a library that they compile
    // from source, because the machine that runs them may have no offline Metal compiler.
    static Result<PipelineCache> from_library(const Device& device,
                                              NS::SharedPtr<MTL::Library> library);

    // The pipeline for one kernel function. The cache keeps ownership.
    Result<MTL::ComputePipelineState*> get(std::string_view function_name);

    // The specialized pipeline for one kernel function with compile-time function constants.
    // Pass constants in increasing index order.
    Result<MTL::ComputePipelineState*> get(std::string_view function_name,
                                           std::span<const FunctionConstant> constants);

    // Builds every named pipeline now, so the first token does not pay for it.
    Status precompile(std::span<const std::string> function_names);

    // The kernel functions in the library.
    std::vector<std::string> function_names() const;
    std::size_t size() const { return pipelines_.size(); }

private:
    struct CacheKey {
        std::string name;
        std::vector<FunctionConstant> constants;
    };

    struct CacheKeyView {
        std::string_view name;
        std::span<const FunctionConstant> constants;
    };

    struct CacheKeyHash {
        using is_transparent = void;

        static std::size_t hash_key(std::string_view name,
                                    std::span<const FunctionConstant> constants) noexcept {
            std::size_t h = std::hash<std::string_view>{}(name);
            for (const FunctionConstant& c : constants) {
                h ^=
                    static_cast<std::size_t>(c.index) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= static_cast<std::size_t>(c.type) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                h ^= static_cast<std::size_t>(c.bits) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            }
            return h;
        }

        std::size_t operator()(const CacheKey& k) const noexcept {
            return hash_key(k.name, k.constants);
        }
        std::size_t operator()(const CacheKeyView& k) const noexcept {
            return hash_key(k.name, k.constants);
        }
    };

    struct CacheKeyEqual {
        using is_transparent = void;

        static bool equal(std::string_view a_name, std::span<const FunctionConstant> a_consts,
                          std::string_view b_name,
                          std::span<const FunctionConstant> b_consts) noexcept {
            if (a_name != b_name || a_consts.size() != b_consts.size()) {
                return false;
            }
            for (std::size_t i = 0; i < a_consts.size(); ++i) {
                if (a_consts[i] != b_consts[i]) {
                    return false;
                }
            }
            return true;
        }

        bool operator()(const CacheKey& a, const CacheKey& b) const noexcept {
            return equal(a.name, a.constants, b.name, b.constants);
        }
        bool operator()(const CacheKey& a, const CacheKeyView& b) const noexcept {
            return equal(a.name, a.constants, b.name, b.constants);
        }
        bool operator()(const CacheKeyView& a, const CacheKey& b) const noexcept {
            return equal(a.name, a.constants, b.name, b.constants);
        }
    };

    PipelineCache(NS::SharedPtr<MTL::Library> library, NS::SharedPtr<MTL4::Compiler> compiler)
        : library_(std::move(library)), compiler_(std::move(compiler)) {}

    NS::SharedPtr<MTL::Library> library_;
    NS::SharedPtr<MTL4::Compiler> compiler_;
    std::unordered_map<CacheKey, NS::SharedPtr<MTL::ComputePipelineState>, CacheKeyHash,
                       CacheKeyEqual>
        pipelines_;
};

} // namespace macinfer::metal
