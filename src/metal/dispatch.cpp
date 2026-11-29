#include "metal/dispatch.hpp"

#include "metal/foundation.hpp"

namespace macinfer::metal {

Result<ParamArena> ParamArena::create(const Device& device, std::size_t bytes,
                                      std::string_view label) {
    auto buffer = device.new_shared_buffer(bytes, label);
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    return ParamArena(std::move(*buffer));
}

Result<NS::SharedPtr<MTL4::ArgumentTable>> new_argument_table(const Device& device) {
    auto descriptor = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
    descriptor->setMaxBufferBindCount(kMaxBindings);
    NS::Error* error = nullptr;
    auto table = NS::TransferPtr(device.get()->newArgumentTable(descriptor.get(), &error));
    if (!table) {
        return fail(ErrorCode::Metal, "cannot create an argument table: {}", error_text(error));
    }
    return table;
}

void dispatch(MTL4::ComputeCommandEncoder* encoder, MTL4::ArgumentTable* table,
              MTL::ComputePipelineState* pipeline, std::initializer_list<MTL::GPUAddress> args,
              std::size_t groups, std::size_t threads) {
    dispatch(encoder, table, pipeline, args, MTL::Size(groups, 1, 1), threads);
}

void dispatch(MTL4::ComputeCommandEncoder* encoder, MTL4::ArgumentTable* table,
              MTL::ComputePipelineState* pipeline, std::initializer_list<MTL::GPUAddress> args,
              MTL::Size groups, std::size_t threads) {
    dispatch(encoder, table, pipeline, std::span(args.begin(), args.size()), groups, threads);
}

void dispatch(MTL4::ComputeCommandEncoder* encoder, MTL4::ArgumentTable* table,
              MTL::ComputePipelineState* pipeline, std::span<const MTL::GPUAddress> args,
              MTL::Size groups, std::size_t threads) {
    NS::UInteger slot = 0;
    for (const MTL::GPUAddress address : args) {
        table->setAddress(address, slot++);
    }
    encoder->setComputePipelineState(pipeline);
    encoder->setArgumentTable(table);
    encoder->dispatchThreadgroups(groups, MTL::Size(threads, 1, 1));
}

void barrier(MTL4::ComputeCommandEncoder* encoder) {
    // Dispatch stage to dispatch stage, inside the encoder. Device visibility makes the
    // writes of the earlier dispatches visible to the reads of the later ones.
    encoder->barrierAfterEncoderStages(MTL::StageDispatch, MTL::StageDispatch,
                                       MTL4::VisibilityOptionDevice);
}

} // namespace macinfer::metal
