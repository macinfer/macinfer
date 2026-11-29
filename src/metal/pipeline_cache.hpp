// Compute pipelines, built once and kept (design doc: Kernels).
//
// The kernels come from one engine.metallib that the build makes. A .metallib holds the
// kernels in Apple's intermediate form. Building a pipeline turns one kernel into machine
// code for this GPU, which takes milliseconds, so the cache builds each pipeline once, on
// first use or in precompile(), and keeps it for the life of the engine.
#pragma once

#include <Metal/Metal.hpp>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/error.hpp"
#include "metal/device.hpp"

namespace macinfer::metal {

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

    // Builds every named pipeline now, so the first token does not pay for it.
    Status precompile(std::span<const std::string> function_names);

    // The kernel functions in the library.
    std::vector<std::string> function_names() const;
    std::size_t size() const { return pipelines_.size(); }

private:
    PipelineCache(NS::SharedPtr<MTL::Library> library, NS::SharedPtr<MTL4::Compiler> compiler)
        : library_(std::move(library)), compiler_(std::move(compiler)) {}

    NS::SharedPtr<MTL::Library> library_;
    NS::SharedPtr<MTL4::Compiler> compiler_;
    std::map<std::string, NS::SharedPtr<MTL::ComputePipelineState>, std::less<>> pipelines_;
};

} // namespace macinfer::metal
