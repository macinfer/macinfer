#include "metal/pipeline_cache.hpp"

#include <algorithm>

#include "metal/foundation.hpp"

namespace macinfer::metal {
namespace {

Result<NS::SharedPtr<MTL4::Compiler>> new_compiler(const Device& device) {
    auto descriptor = NS::TransferPtr(MTL4::CompilerDescriptor::alloc()->init());
    descriptor->setLabel(to_ns_string("macinfer pipelines").get());
    NS::Error* error = nullptr;
    auto compiler = NS::TransferPtr(device.get()->newCompiler(descriptor.get(), &error));
    if (!compiler) {
        return fail(ErrorCode::Metal, "cannot create the Metal 4 compiler: {}", error_text(error));
    }
    return compiler;
}

} // namespace

Result<PipelineCache> PipelineCache::load_metallib(const Device& device,
                                                   const std::filesystem::path& path) {
    std::error_code fs_error;
    if (!std::filesystem::exists(path, fs_error)) {
        return fail(ErrorCode::NotFound,
                    "{} does not exist. Build the kernels with full Xcode installed.",
                    path.string());
    }
    const ScopedPool pool;
    const auto url = NS::URL::fileURLWithPath(to_ns_string(path.string()).get());
    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(device.get()->newLibrary(url, &error));
    if (!library) {
        return fail(ErrorCode::Metal, "cannot load {}: {}", path.string(), error_text(error));
    }
    return from_library(device, std::move(library));
}

Result<PipelineCache> PipelineCache::from_library(const Device& device,
                                                  NS::SharedPtr<MTL::Library> library) {
    if (!library) {
        return fail(ErrorCode::InvalidArgument, "library is null");
    }
    const ScopedPool pool;
    auto compiler = new_compiler(device);
    if (!compiler) {
        return forward_error(compiler);
    }
    return PipelineCache(std::move(library), std::move(*compiler));
}

Result<MTL::ComputePipelineState*> PipelineCache::get(std::string_view function_name) {
    return get(function_name, {});
}

Result<MTL::ComputePipelineState*> PipelineCache::get(std::string_view function_name,
                                                      std::span<const FunctionConstant> constants) {
    const CacheKeyView view{function_name, constants};
    if (const auto it = pipelines_.find(view); it != pipelines_.end()) {
        return it->second.get();
    }
    const auto names = function_names();
    if (std::ranges::find(names, function_name) == names.end()) {
        return fail(ErrorCode::NotFound, "kernel {} is not in the library", function_name);
    }

    const ScopedPool pool;
    auto function = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
    function->setLibrary(library_.get());
    function->setName(to_ns_string(function_name).get());

    auto descriptor = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
    auto values = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    for (const FunctionConstant& c : constants) {
        if (c.type == MTL::DataTypeBool) {
            const bool flag = c.bits != 0;
            values->setConstantValue(&flag, MTL::DataTypeBool, c.index);
        } else {
            values->setConstantValue(&c.bits, c.type, c.index);
        }
    }
    auto specialized = NS::TransferPtr(MTL4::SpecializedFunctionDescriptor::alloc()->init());
    specialized->setFunctionDescriptor(function.get());
    specialized->setConstantValues(values.get());
    descriptor->setComputeFunctionDescriptor(specialized.get());

    NS::Error* error = nullptr;
    auto pipeline =
        NS::TransferPtr(compiler_->newComputePipelineState(descriptor.get(), nullptr, &error));
    if (!pipeline) {
        return fail(ErrorCode::Metal, "cannot build pipeline {}: {}", function_name,
                    error_text(error));
    }
    auto* raw = pipeline.get();
    CacheKey key{.name = std::string(function_name),
                 .constants = std::vector<FunctionConstant>(constants.begin(), constants.end())};
    pipelines_.emplace(std::move(key), std::move(pipeline));
    return raw;
}

Status PipelineCache::precompile(std::span<const std::string> function_names) {
    for (const auto& name : function_names) {
        if (auto pipeline = get(name); !pipeline) {
            return forward_error(pipeline);
        }
    }
    return {};
}

std::vector<std::string> PipelineCache::function_names() const {
    const ScopedPool pool;
    std::vector<std::string> names;
    const NS::Array* array = library_->functionNames();
    for (NS::UInteger i = 0; array != nullptr && i < array->count(); ++i) {
        names.push_back(to_std_string(array->object<NS::String>(i)));
    }
    return names;
}

} // namespace macinfer::metal
