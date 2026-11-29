#include "metal/calibrate.hpp"

#include <chrono>
#include <cstring>
#include <future>
#include <memory>

#include "metal/foundation.hpp"

namespace macinfer::metal {

std::uint32_t wrapping_word_sum(const void* data, std::size_t bytes) {
    const auto* words = static_cast<const std::uint32_t*>(data);
    std::uint32_t sum = 0; // unsigned addition wraps, as on the GPU
    for (std::size_t i = 0; i < bytes / sizeof(std::uint32_t); ++i) {
        sum += words[i];
    }
    return sum;
}

Result<ReadCalibrator> ReadCalibrator::create(const Device& device, PipelineCache& pipelines,
                                              CommandQueue& queue, std::uint32_t max_threadgroups) {
    if (max_threadgroups == 0) {
        return fail(ErrorCode::InvalidArgument, "the calibration needs at least one threadgroup");
    }
    auto pipeline = pipelines.get("calibrate_read");
    if (!pipeline) {
        return std::unexpected(pipeline.error());
    }
    if ((*pipeline)->maxTotalThreadsPerThreadgroup() < kThreadsPerGroup) {
        return fail(ErrorCode::Unsupported, "calibrate_read allows only {} threads per group",
                    (*pipeline)->maxTotalThreadsPerThreadgroup());
    }
    // One partial sum per SIMD group. Apple GPUs run 32 threads per SIMD group, but the
    // buffer takes the width from the pipeline, so a narrower GPU still fits.
    const std::size_t simd_width = (*pipeline)->threadExecutionWidth();
    const std::size_t partials = std::size_t{max_threadgroups} * kThreadsPerGroup / simd_width;
    auto partial = device.new_shared_buffer(partials * sizeof(std::uint32_t), "calibrate partial");
    auto count = device.new_shared_buffer(sizeof(std::uint32_t), "calibrate count");
    if (!partial || !count) {
        return std::unexpected(!partial ? partial.error() : count.error());
    }
    auto residency = ResidencySet::create(device, "calibrate", 2);
    if (!residency) {
        return std::unexpected(residency.error());
    }
    residency->add(partial->get());
    residency->add(count->get());
    residency->commit();
    queue.add_residency_set(*residency);

    // Metal 4 binds buffers through an argument table: slot i holds the GPU address of
    // [[buffer(i)]]. Slot 0, the data, changes with each run.
    auto descriptor = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
    descriptor->setMaxBufferBindCount(3);
    NS::Error* error = nullptr;
    auto table = NS::TransferPtr(device.get()->newArgumentTable(descriptor.get(), &error));
    if (!table) {
        return fail(ErrorCode::Metal, "cannot create the argument table: {}", error_text(error));
    }
    table->setAddress((*partial)->gpuAddress(), 1);
    table->setAddress((*count)->gpuAddress(), 2);
    return ReadCalibrator(*pipeline, std::move(table), std::move(*partial), std::move(*count),
                          std::move(*residency), max_threadgroups);
}

Result<ReadRun> ReadCalibrator::run(CommandQueue& queue, const MTL::Buffer& data,
                                    std::uint64_t bytes, std::uint32_t threadgroups) {
    const std::uint64_t words = bytes / 16;
    const std::uint64_t threads = std::uint64_t{threadgroups} * kThreadsPerGroup;
    if (bytes == 0 || bytes % 16 != 0 || bytes > data.length()) {
        return fail(ErrorCode::InvalidArgument,
                    "the calibration reads a multiple of 16 bytes within the buffer, got {}",
                    bytes);
    }
    if (threadgroups == 0 || threadgroups > max_threadgroups_) {
        return fail(ErrorCode::InvalidArgument, "{} threadgroups, the calibrator allows 1 to {}",
                    threadgroups, max_threadgroups_);
    }
    // The kernel counts in 32-bit indices, and the last step of a thread adds the grid
    // size to an index below count. Both must stay below 2^32 (64 GiB of data).
    if (words + threads >= (std::uint64_t{1} << 32)) {
        return fail(ErrorCode::InvalidArgument, "{} bytes is too large for one calibration run",
                    bytes);
    }
    const auto count = static_cast<std::uint32_t>(words);
    std::memcpy(count_->contents(), &count, sizeof count);
    table_->setAddress(data.gpuAddress(), 0);

    auto list = queue.begin("calibrate_read");
    if (!list) {
        return std::unexpected(list.error());
    }
    auto* encoder = list->compute();
    encoder->setComputePipelineState(pipeline_);
    encoder->setArgumentTable(table_.get());
    encoder->dispatchThreadgroups(MTL::Size(threadgroups, 1, 1), MTL::Size(kThreadsPerGroup, 1, 1));

    // The GPU times come from the commit feedback, which runs on a Metal thread.
    auto timing = std::make_shared<std::promise<GpuTiming>>();
    auto done = timing->get_future();
    queue.submit(*list, [timing](const GpuTiming& t) { timing->set_value(t); });
    if (done.wait_for(std::chrono::seconds(60)) != std::future_status::ready) {
        return fail(ErrorCode::Timeout, "calibrate_read did not finish in 60 s");
    }
    const GpuTiming result = done.get();
    if (result.error) {
        return std::unexpected(*result.error);
    }

    const std::size_t partials =
        std::size_t{threadgroups} * kThreadsPerGroup / pipeline_->threadExecutionWidth();
    return ReadRun{.gpu_seconds = result.gpu_seconds(),
                   .sum =
                       wrapping_word_sum(partial_->contents(), partials * sizeof(std::uint32_t))};
}

} // namespace macinfer::metal
