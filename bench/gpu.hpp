// The GPU setup that the kernel benchmarks share (bench_matvec, bench_matmul; design doc:
// Kernels): the device, the kernels of engine.metallib, one queue, a parameter arena, an
// argument table and a residency set. run() times one command buffer on the GPU's clock.
//
// A benchmark has nothing to recover from, so every failure here prints a message and ends
// the program.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <future>
#include <memory>
#include <print>
#include <string>
#include <vector>

#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"

namespace bench {

namespace metal = macinfer::metal;

struct Gpu {
    metal::Device device;
    metal::PipelineCache pipelines;
    metal::CommandQueue queue;
    metal::ParamArena params;
    NS::SharedPtr<MTL4::ArgumentTable> table;
    metal::ResidencySet residency;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers;

    // The GPU with the kernels of `metallib`. name labels the queue and the buffers.
    static Gpu create(const std::string& name, const std::string& metallib) {
        auto device = metal::Device::create_default();
        if (!device) {
            fail(device.error().describe());
        }
        auto pipelines = metal::PipelineCache::load_metallib(*device, metallib);
        auto queue = metal::CommandQueue::create(*device, name);
        auto params = metal::ParamArena::create(*device, 4096, name + " params");
        auto table = metal::new_argument_table(*device);
        auto residency = metal::ResidencySet::create(*device, name, 256);
        if (!pipelines || !queue || !params || !table || !residency) {
            fail("cannot set up the GPU (is engine.metallib built?)");
        }
        Gpu gpu{std::move(*device),
                std::move(*pipelines),
                std::move(*queue),
                std::move(*params),
                std::move(*table),
                std::move(*residency),
                {}};
        gpu.residency.add(gpu.params.buffer());
        gpu.residency.commit();
        gpu.queue.add_residency_set(gpu.residency);
        return gpu;
    }

    [[noreturn]] static void fail(const std::string& message) {
        std::println(stderr, "error: {}", message);
        std::exit(1);
    }

    // A new shared buffer. It becomes resident at the next residency.commit().
    MTL::Buffer* buffer(std::size_t bytes) {
        auto made = device.new_shared_buffer(bytes, "benchmark");
        if (!made) {
            fail(made.error().describe());
        }
        buffers.push_back(std::move(*made));
        residency.add(buffers.back().get());
        return buffers.back().get();
    }

    MTL::ComputePipelineState* pipeline(const std::string& name) {
        auto found = pipelines.get(name);
        if (!found) {
            fail(found.error().describe());
        }
        return *found;
    }

    // Runs encode() in one command buffer and returns its GPU seconds.
    template <class Encode> double run(const Encode& encode) {
        params.reset();
        auto list = queue.begin("benchmark");
        if (!list) {
            fail(list.error().describe());
        }
        encode(list->compute());
        auto timing = std::make_shared<std::promise<metal::GpuTiming>>();
        auto done = timing->get_future();
        queue.submit(*list, [timing](const metal::GpuTiming& t) { timing->set_value(t); });
        const auto result = done.get();
        if (result.error) {
            fail(result.error->describe());
        }
        return result.gpu_seconds();
    }

    MTL::GPUAddress param(const auto& value) {
        auto address = params.push(value);
        if (!address) {
            fail(address.error().describe());
        }
        return *address;
    }
};

// Random bytes, for weights of a format in which every bit pattern is a valid value, such
// as FP4 codes.
inline void fill_random(MTL::Buffer* b, std::uint32_t seed) {
    auto* bytes = static_cast<std::uint8_t*>(b->contents());
    std::uint32_t state = 2'463'534'242u + seed;
    for (std::size_t i = 0; i < b->length(); ++i) {
        state ^= state << 13u; // xorshift32: fast, and good enough for test data
        state ^= state >> 17u;
        state ^= state << 5u;
        bytes[i] = static_cast<std::uint8_t>(state);
    }
}

} // namespace bench
