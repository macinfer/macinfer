// Tests for the Metal host side: device, residency sets, the Metal 4 queue with its timeline,
// and the pipeline cache. They run on the real GPU.
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/foundation.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"
#include "metal/timestamps.hpp"

namespace macinfer::metal {
namespace {

Device make_device() {
    auto device = Device::create_default();
    if (!device) {
        ADD_FAILURE() << device.error().describe();
        std::abort();
    }
    return std::move(*device);
}

TEST(MetalDevice, ReportsUnifiedMemoryAndLimits) {
    const auto device = make_device();
    const auto info = device.info();
    EXPECT_FALSE(info.name.empty());
    EXPECT_TRUE(info.unified_memory);
    EXPECT_TRUE(info.supports_metal4);
    EXPECT_GT(info.recommended_max_working_set, 1ull << 30);
    EXPECT_GT(info.max_buffer_length, 1ull << 30);
    EXPECT_GT(info.gpu_cores, 0) << "the I/O registry has the GPU core count on Apple silicon";
}

TEST(MetalDevice, SharedBufferIsZeroedAndWritable) {
    const ScopedPool pool;
    const auto device = make_device();
    auto buffer = device.new_shared_buffer(4096, "test buffer");
    ASSERT_TRUE(buffer) << buffer.error().describe();
    auto* bytes = static_cast<unsigned char*>((*buffer)->contents());
    EXPECT_EQ(std::accumulate(bytes, bytes + 4096, 0), 0);
    bytes[10] = 42;
    EXPECT_EQ(bytes[10], 42);
    EXPECT_NE((*buffer)->gpuAddress(), 0u);
    EXPECT_FALSE(device.new_shared_buffer(0, "empty"));
}

TEST(MetalQueue, CopyThroughTheTimeline) {
    const ScopedPool pool;
    const auto device = make_device();
    constexpr std::size_t kBytes = 1 << 20;
    auto source = device.new_shared_buffer(kBytes, "source");
    auto target = device.new_shared_buffer(kBytes, "target");
    ASSERT_TRUE(source && target);
    auto* src = static_cast<unsigned char*>((*source)->contents());
    for (std::size_t i = 0; i < kBytes; ++i) {
        src[i] = static_cast<unsigned char>(i * 7);
    }

    auto residency = ResidencySet::create(device, "test set");
    ASSERT_TRUE(residency) << residency.error().describe();
    residency->add(source->get());
    residency->add(target->get());
    residency->commit();
    EXPECT_EQ(residency->allocation_count(), 2u);

    auto queue = CommandQueue::create(device, "test queue");
    ASSERT_TRUE(queue) << queue.error().describe();
    queue->add_residency_set(*residency);

    auto list = queue->begin("copy");
    ASSERT_TRUE(list) << list.error().describe();
    list->compute()->copyFromBuffer(source->get(), 0, target->get(), 0, kBytes);

    std::atomic<bool> handler_ran{false};
    GpuTiming seen;
    const auto value = queue->submit(*list, [&](const GpuTiming& timing) {
        seen = timing;
        handler_ran = true;
    });
    EXPECT_EQ(value, 1u);
    ASSERT_TRUE(queue->wait(value));
    EXPECT_GE(queue->completed_value(), value);
    EXPECT_EQ(std::memcmp(src, (*target)->contents(), kBytes), 0);

    // The feedback handler runs shortly after the GPU finishes. Give it a moment.
    for (int i = 0; i < 1000 && !handler_ran; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(handler_ran);
    EXPECT_FALSE(seen.error);
    EXPECT_EQ(seen.value, value);
    EXPECT_GT(seen.gpu_start_s, 0.0);
    EXPECT_GE(seen.gpu_end_s, seen.gpu_start_s);
}

TEST(MetalQueue, RingReusesAllocatorsAfterTheGpuFinishes) {
    const ScopedPool pool;
    const auto device = make_device();
    auto a = device.new_shared_buffer(4096, "a");
    auto b = device.new_shared_buffer(4096, "b");
    ASSERT_TRUE(a && b);
    auto residency = ResidencySet::create(device, "ring set");
    ASSERT_TRUE(residency);
    residency->add(a->get());
    residency->add(b->get());
    residency->commit();

    // Two slots and twenty submits: begin() must wait for the GPU and reuse each slot.
    auto queue = CommandQueue::create(device, "ring", 2);
    ASSERT_TRUE(queue);
    queue->add_residency_set(*residency);
    std::uint64_t last = 0;
    for (int i = 0; i < 20; ++i) {
        static_cast<unsigned char*>((*a)->contents())[0] = static_cast<unsigned char>(i);
        auto list = queue->begin("ring copy");
        ASSERT_TRUE(list) << list.error().describe();
        list->compute()->copyFromBuffer(a->get(), 0, b->get(), 0, 4096);
        const auto value = queue->submit(*list);
        EXPECT_EQ(value, last + 1);
        last = value;
    }
    ASSERT_TRUE(queue->wait(last));
    EXPECT_EQ(queue->last_submitted_value(), 20u);
    for (int i = 0; i < 1000 && queue->stats().completed < 20; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto stats = queue->stats();
    EXPECT_EQ(stats.submits, 20u);
    EXPECT_EQ(stats.completed, 20u);
    EXPECT_EQ(stats.errors, 0u);
    EXPECT_GT(stats.gpu_busy_s, 0.0);
}

TEST(MetalQueue, TimingLogInTimelineOrderWithTagsAndIdleGaps) {
    const ScopedPool pool;
    const auto device = make_device();
    constexpr std::size_t kBytes = 16 << 20; // long enough to give the GPU real work
    auto a = device.new_shared_buffer(kBytes, "a");
    auto b = device.new_shared_buffer(kBytes, "b");
    ASSERT_TRUE(a && b);
    auto residency = ResidencySet::create(device, "log set");
    ASSERT_TRUE(residency);
    residency->add(a->get());
    residency->add(b->get());
    residency->commit();
    auto queue = CommandQueue::create(device, "log", 3);
    ASSERT_TRUE(queue);
    queue->add_residency_set(*residency);

    std::uint64_t last = 0;
    for (std::int64_t tag = 10; tag < 16; ++tag) {
        auto list = queue->begin("logged copy", tag);
        ASSERT_TRUE(list);
        list->compute()->copyFromBuffer(a->get(), 0, b->get(), 0, kBytes);
        last = queue->submit(*list);
        if (tag == 12) {
            // A pause on the CPU between two submits shows as GPU idle time.
            ASSERT_TRUE(queue->wait(last));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    ASSERT_TRUE(queue->wait(last));
    std::vector<GpuTiming> log;
    for (int i = 0; i < 1000 && log.size() < 6; ++i) {
        auto more = queue->drain_timings();
        log.insert(log.end(), more.begin(), more.end());
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(log.size(), 6u);
    double idle = 0;
    for (std::size_t i = 0; i < log.size(); ++i) {
        const auto& t = log[i];
        EXPECT_EQ(t.value, i + 1) << "timeline order";
        EXPECT_EQ(t.tag, static_cast<std::int64_t>(10 + i));
        EXPECT_FALSE(t.error);
        EXPECT_GT(t.gpu_seconds(), 0.0);
        // The CPU commits before the GPU starts, on the same clock.
        EXPECT_LE(t.cpu_commit_s, t.gpu_start_s + 1e-3);
        EXPECT_GT(t.gpu_start_s - t.cpu_commit_s, -1e-3);
        EXPECT_LT(t.gpu_start_s - t.cpu_commit_s, 1.0);
        EXPECT_GE(t.idle_before_s, 0.0);
        idle += t.idle_before_s;
    }
    EXPECT_EQ(log[0].idle_before_s, 0.0) << "nothing came before the first submit";
    EXPECT_GE(log[3].idle_before_s, 0.015) << "the 20 ms pause before the fourth submit";
    EXPECT_NEAR(queue->stats().gpu_idle_s, idle, 1e-9);
    EXPECT_TRUE(queue->drain_timings().empty()) << "drained entries do not come back";
    EXPECT_NEAR(host_time_seconds(), log.back().gpu_end_s, 1.0);
}

// Right after wait(), the feedback of the last submit can still be on its way.
// drain_timings_through() waits for it, so every round gets all its timings at once. A
// value that no submit reaches returns after the timeout with what the log holds.
TEST(MetalQueue, DrainThroughAValueWaitsForItsTiming) {
    const ScopedPool pool;
    const auto device = make_device();
    constexpr std::size_t kBytes = 1 << 20;
    auto a = device.new_shared_buffer(kBytes, "a");
    auto b = device.new_shared_buffer(kBytes, "b");
    ASSERT_TRUE(a && b);
    auto residency = ResidencySet::create(device, "drain set");
    ASSERT_TRUE(residency);
    residency->add(a->get());
    residency->add(b->get());
    residency->commit();
    auto queue = CommandQueue::create(device, "drain", 3);
    ASSERT_TRUE(queue);
    queue->add_residency_set(*residency);

    std::uint64_t last = 0;
    for (int round = 0; round < 50; ++round) {
        for (int i = 0; i < 3; ++i) {
            auto list = queue->begin("drained copy", round);
            ASSERT_TRUE(list);
            list->compute()->copyFromBuffer(a->get(), 0, b->get(), 0, kBytes);
            last = queue->submit(*list);
        }
        ASSERT_TRUE(queue->wait_polling(last, std::chrono::microseconds(200)));
        const auto log = queue->drain_timings_through(last);
        ASSERT_EQ(log.size(), 3u) << "round " << round;
        EXPECT_EQ(log.back().value, last);
    }

    const auto start = std::chrono::steady_clock::now();
    EXPECT_TRUE(queue->drain_timings_through(last + 1, std::chrono::milliseconds(20)).empty());
    EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(20));
}

// A kernel compiled from source in the test only. The engine itself loads engine.metallib.
constexpr const char* kAddKernel = R"(
#include <metal_stdlib>
using namespace metal;
kernel void add(device const float* a [[buffer(0)]],
                device const float* b [[buffer(1)]],
                device float* c [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    c[i] = a[i] + b[i];
}
)";

NS::SharedPtr<MTL::Library> compile_source(const Device& device, const char* source) {
    auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setLanguageVersion(MTL::LanguageVersion4_0);
    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(
        device.get()->newLibrary(to_ns_string(source).get(), options.get(), &error));
    EXPECT_TRUE(library) << error_text(error);
    return library;
}

TEST(MetalPipelines, BuildOnceAndDispatchThroughAnArgumentTable) {
    const ScopedPool pool;
    const auto device = make_device();
    auto cache = PipelineCache::from_library(device, compile_source(device, kAddKernel));
    ASSERT_TRUE(cache) << cache.error().describe();
    EXPECT_EQ(cache->function_names(), std::vector<std::string>{"add"});

    auto pipeline = cache->get("add");
    ASSERT_TRUE(pipeline) << pipeline.error().describe();
    auto again = cache->get("add");
    ASSERT_TRUE(again);
    EXPECT_EQ(*pipeline, *again) << "the second get must return the cached pipeline";
    EXPECT_EQ(cache->size(), 1u);
    auto missing = cache->get("subtract");
    ASSERT_FALSE(missing);
    EXPECT_EQ(missing.error().code, ErrorCode::NotFound);

    constexpr std::size_t kCount = 4096;
    auto a = device.new_shared_buffer(kCount * sizeof(float), "a");
    auto b = device.new_shared_buffer(kCount * sizeof(float), "b");
    auto c = device.new_shared_buffer(kCount * sizeof(float), "c");
    ASSERT_TRUE(a && b && c);
    auto* fa = static_cast<float*>((*a)->contents());
    auto* fb = static_cast<float*>((*b)->contents());
    for (std::size_t i = 0; i < kCount; ++i) {
        fa[i] = static_cast<float>(i);
        fb[i] = 0.5f * static_cast<float>(i);
    }
    auto residency = ResidencySet::create(device, "add set");
    ASSERT_TRUE(residency);
    residency->add(a->get());
    residency->add(b->get());
    residency->add(c->get());
    residency->commit();

    // Metal 4 binds buffers through an argument table: each binding slot holds a GPU address.
    auto table_descriptor = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
    table_descriptor->setMaxBufferBindCount(3);
    NS::Error* error = nullptr;
    auto table = NS::TransferPtr(device.get()->newArgumentTable(table_descriptor.get(), &error));
    ASSERT_TRUE(table) << error_text(error);
    table->setAddress((*a)->gpuAddress(), 0);
    table->setAddress((*b)->gpuAddress(), 1);
    table->setAddress((*c)->gpuAddress(), 2);

    auto queue = CommandQueue::create(device, "add queue");
    ASSERT_TRUE(queue);
    queue->add_residency_set(*residency);
    auto list = queue->begin("add");
    ASSERT_TRUE(list);
    auto* encoder = list->compute();
    encoder->setComputePipelineState(*pipeline);
    encoder->setArgumentTable(table.get());
    encoder->dispatchThreads(MTL::Size(kCount, 1, 1), MTL::Size(64, 1, 1));
    ASSERT_TRUE(queue->wait(queue->submit(*list)));

    const auto* fc = static_cast<const float*>((*c)->contents());
    for (std::size_t i = 0; i < kCount; ++i) {
        ASSERT_EQ(fc[i], 1.5f * static_cast<float>(i)) << "index " << i;
    }
}

TEST(MetalTimestamps, TimeEachKernelInsideOneEncoder) {
    const ScopedPool pool;
    const auto device = make_device();
    auto cache = PipelineCache::from_library(device, compile_source(device, kAddKernel));
    ASSERT_TRUE(cache);
    auto pipeline = cache->get("add");
    ASSERT_TRUE(pipeline);

    // Two dispatches of c = a + b: 1,024 elements, then 16 Mi elements (192 MiB of traffic).
    constexpr std::size_t kSmall = 1024;
    constexpr std::size_t kLarge = std::size_t{16} << 20;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers;
    auto residency = ResidencySet::create(device, "timestamp set");
    ASSERT_TRUE(residency);
    for (const char* name : {"a", "b", "c"}) {
        auto buffer = device.new_shared_buffer(kLarge * sizeof(float), name);
        ASSERT_TRUE(buffer);
        residency->add(buffer->get());
        buffers.push_back(std::move(*buffer));
    }
    residency->commit();
    auto table_descriptor = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
    table_descriptor->setMaxBufferBindCount(3);
    NS::Error* error = nullptr;
    auto table = NS::TransferPtr(device.get()->newArgumentTable(table_descriptor.get(), &error));
    ASSERT_TRUE(table) << error_text(error);
    for (std::size_t i = 0; i < 3; ++i) {
        table->setAddress(buffers[i]->gpuAddress(), i);
    }
    auto queue = CommandQueue::create(device, "timestamps");
    ASSERT_TRUE(queue);
    queue->add_residency_set(*residency);

    auto heap = TimestampHeap::create(device, 4, "kernel times");
    ASSERT_TRUE(heap) << heap.error().describe();
    EXPECT_EQ(heap->size(), 4u);
    EXPECT_GT(heap->ticks_per_second(), 1e6);

    // Entry 0 before the work, 1 after the small kernel, 2 after the large one. Entry 3
    // stays unwritten.
    auto list = queue->begin("timed kernels");
    ASSERT_TRUE(list);
    heap->write(list->buffer(), 0);
    auto* encoder = list->compute();
    encoder->setComputePipelineState(*pipeline);
    encoder->setArgumentTable(table.get());
    encoder->dispatchThreads(MTL::Size(kSmall, 1, 1), MTL::Size(256, 1, 1));
    heap->write(encoder, 1);
    encoder->dispatchThreads(MTL::Size(kLarge, 1, 1), MTL::Size(256, 1, 1));
    heap->write(encoder, 2);
    ASSERT_TRUE(queue->wait(queue->submit(*list)));

    const auto times = heap->resolve(0, 4);
    ASSERT_EQ(times.size(), 4u);
    ASSERT_TRUE(times[0] && times[1] && times[2]) << "three entries were written";
    EXPECT_FALSE(times[3]) << "entry 3 was never written";
    const double small_kernel = *times[1] - *times[0];
    const double large_kernel = *times[2] - *times[1];
    EXPECT_GE(small_kernel, 0.0);
    EXPECT_GT(large_kernel, small_kernel) << "16 Mi elements take longer than 1,024";
    EXPECT_LT(*times[2] - *times[0], 1.0);

    // The kernel times fit inside the GPU time of the whole command buffer.
    std::vector<GpuTiming> log;
    for (int i = 0; i < 1000 && log.empty(); ++i) {
        log = queue->drain_timings();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(log.size(), 1u);
    EXPECT_LE(*times[2] - *times[0], log[0].gpu_seconds() + 1e-4);

    heap->invalidate(0, 4);
    for (const auto& time : heap->resolve(0, 4)) {
        EXPECT_FALSE(time) << "invalidate() empties every entry";
    }
    EXPECT_FALSE(TimestampHeap::create(device, 0, "empty"));
}

TEST(MetalPipelines, MissingMetallibIsNotFound) {
    const auto device = make_device();
    auto cache = PipelineCache::load_metallib(device, "/nonexistent/engine.metallib");
    ASSERT_FALSE(cache);
    EXPECT_EQ(cache.error().code, ErrorCode::NotFound);
}

constexpr const char* kSpecializedKernel = R"(
#include <metal_stdlib>
using namespace metal;
constant uint kScale [[function_constant(0)]];
constant bool kHasScale = is_function_constant_defined(kScale);
constant bool kAddOne [[function_constant(1)]];
constant bool kHasAddOne = is_function_constant_defined(kAddOne);
kernel void scale_add(device const uint* in [[buffer(0)]],
                      device uint* out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    const uint s = kHasScale ? kScale : 1u;
    const uint bias = (kHasAddOne && kAddOne) ? 1u : 0u;
    out[i] = in[i] * s + bias;
}
)";

TEST(MetalPipelines, SpecializesWithFunctionConstantsAndCachesVariants) {
    const ScopedPool pool;
    const auto device = make_device();
    auto cache = PipelineCache::from_library(device, compile_source(device, kSpecializedKernel));
    ASSERT_TRUE(cache) << cache.error().describe();

    const auto plain = cache->get("scale_add");
    ASSERT_TRUE(plain) << plain.error().describe();

    const std::array c1 = {FunctionConstant::from_uint(0, 3u),
                           FunctionConstant::from_bool(1, true)};
    const std::array c2 = {FunctionConstant::from_uint(0, 5u),
                           FunctionConstant::from_bool(1, false)};
    const auto spec1 = cache->get("scale_add", c1);
    const auto spec1_again = cache->get("scale_add", c1);
    const auto spec2 = cache->get("scale_add", c2);
    ASSERT_TRUE(spec1) << spec1.error().describe();
    ASSERT_TRUE(spec1_again) << spec1_again.error().describe();
    ASSERT_TRUE(spec2) << spec2.error().describe();
    EXPECT_EQ(*spec1, *spec1_again);
    EXPECT_NE(*plain, *spec1);
    EXPECT_NE(*spec1, *spec2);
    EXPECT_EQ(cache->size(), 3u);

    auto in_buf = device.new_shared_buffer(4 * sizeof(std::uint32_t), "in");
    auto out_buf = device.new_shared_buffer(4 * sizeof(std::uint32_t), "out");
    ASSERT_TRUE(in_buf && out_buf);
    auto* in = static_cast<std::uint32_t*>((*in_buf)->contents());
    for (std::uint32_t i = 0; i < 4; ++i) {
        in[i] = i + 2;
    }

    auto residency = ResidencySet::create(device, "spec set");
    ASSERT_TRUE(residency);
    residency->add(in_buf->get());
    residency->add(out_buf->get());
    residency->commit();

    auto table_descriptor = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
    table_descriptor->setMaxBufferBindCount(2);
    NS::Error* error = nullptr;
    auto table = NS::TransferPtr(device.get()->newArgumentTable(table_descriptor.get(), &error));
    ASSERT_TRUE(table) << error_text(error);
    table->setAddress((*in_buf)->gpuAddress(), 0);
    table->setAddress((*out_buf)->gpuAddress(), 1);

    auto queue = CommandQueue::create(device, "spec queue");
    ASSERT_TRUE(queue);
    queue->add_residency_set(*residency);

    const auto run = [&](MTL::ComputePipelineState* pipe) {
        auto list = queue->begin("spec");
        ASSERT_TRUE(list);
        auto* encoder = list->compute();
        encoder->setComputePipelineState(pipe);
        encoder->setArgumentTable(table.get());
        encoder->dispatchThreads(MTL::Size(4, 1, 1), MTL::Size(4, 1, 1));
        ASSERT_TRUE(queue->wait(queue->submit(*list)));
    };

    const auto* out = static_cast<const std::uint32_t*>((*out_buf)->contents());
    run(*plain);
    EXPECT_EQ(out[0], 2u);
    EXPECT_EQ(out[3], 5u);

    run(*spec1);
    EXPECT_EQ(out[0], 7u);  // 2 * 3 + 1
    EXPECT_EQ(out[3], 16u); // 5 * 3 + 1

    run(*spec2);
    EXPECT_EQ(out[0], 10u); // 2 * 5 + 0
    EXPECT_EQ(out[3], 25u); // 5 * 5 + 0
}

} // namespace
} // namespace macinfer::metal
