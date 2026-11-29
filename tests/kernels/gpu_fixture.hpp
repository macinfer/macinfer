// A GPU for the kernel tests: the device, engine.metallib, one queue, a residency set, a
// parameter arena and an argument table. A test makes its buffers with buffer(), encodes
// its dispatches in run(), and compares the results with the CPU reference (cpu/ops).
//
// The kernels need the offline Metal compiler. Without engine.metallib every kernel test
// is skipped.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "metal/command_queue.hpp"
#include "metal/device.hpp"
#include "metal/dispatch.hpp"
#include "metal/foundation.hpp"
#include "metal/pipeline_cache.hpp"
#include "metal/residency.hpp"

namespace macinfer::test {

class GpuFixture : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(MACINFER_METALLIB_PATH)) {
            GTEST_SKIP() << "no " << MACINFER_METALLIB_PATH
                         << ": the build found no Metal compiler";
        }
        auto device = metal::Device::create_default();
        ASSERT_TRUE(device) << device.error().describe();
        device_.emplace(std::move(*device));
        auto pipelines = metal::PipelineCache::load_metallib(*device_, MACINFER_METALLIB_PATH);
        ASSERT_TRUE(pipelines) << pipelines.error().describe();
        pipelines_.emplace(std::move(*pipelines));
        auto queue = metal::CommandQueue::create(*device_, "kernel test");
        ASSERT_TRUE(queue) << queue.error().describe();
        queue_.emplace(std::move(*queue));
        auto residency = metal::ResidencySet::create(*device_, "kernel test");
        ASSERT_TRUE(residency) << residency.error().describe();
        residency_.emplace(std::move(*residency));
        auto params = metal::ParamArena::create(*device_, 1 << 16, "kernel test params");
        ASSERT_TRUE(params) << params.error().describe();
        params_.emplace(std::move(*params));
        auto table = metal::new_argument_table(*device_);
        ASSERT_TRUE(table) << table.error().describe();
        table_ = std::move(*table);
        residency_->add(params_->buffer());
        residency_->commit();
        queue_->add_residency_set(*residency_);
    }

    // A zeroed shared buffer that the GPU can read and write.
    MTL::Buffer* buffer(std::size_t bytes) {
        auto made = device_->new_shared_buffer(bytes, "kernel test buffer");
        EXPECT_TRUE(made) << made.error().describe();
        buffers_.push_back(std::move(*made));
        residency_->add(buffers_.back().get());
        residency_->commit();
        return buffers_.back().get();
    }

    template <class T> std::span<T> view(MTL::Buffer* b) {
        return {static_cast<T*>(b->contents()), b->length() / sizeof(T)};
    }

    // A buffer that holds a copy of values. An empty vector still gets a buffer of one value,
    // so that its address can be bound.
    template <class T> MTL::Buffer* upload(const std::vector<T>& values) {
        auto* b = buffer(std::max<std::size_t>(values.size(), 1) * sizeof(T));
        std::ranges::copy(values, view<T>(b).begin());
        return b;
    }

    MTL::ComputePipelineState* pipeline(const std::string& name) {
        auto found = pipelines_->get(name);
        EXPECT_TRUE(found) << found.error().describe();
        return found ? *found : nullptr;
    }

    template <class T> MTL::GPUAddress param(const T& value) {
        auto address = params_->push(value);
        EXPECT_TRUE(address) << address.error().describe();
        return address ? *address : 0;
    }

    // Encodes with `encode`, submits, and waits for the GPU.
    void
    run(const std::function<void(MTL4::ComputeCommandEncoder*, MTL4::ArgumentTable*)>& encode) {
        auto list = queue_->begin("kernel test");
        ASSERT_TRUE(list) << list.error().describe();
        encode(list->compute(), table_.get());
        ASSERT_TRUE(queue_->wait(queue_->submit(*list))) << "the GPU did not finish in time";
        params_->reset();
    }

    const metal::ScopedPool pool_;
    std::optional<metal::Device> device_;
    std::optional<metal::PipelineCache> pipelines_;
    std::optional<metal::CommandQueue> queue_;
    std::optional<metal::ResidencySet> residency_;
    std::optional<metal::ParamArena> params_;
    NS::SharedPtr<MTL4::ArgumentTable> table_;
    std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
};

// The difference that float32 sums in another order can make, for terms whose absolute
// values add up to `magnitude`. The GPU and the CPU add the same terms in different orders,
// so their results differ by a few units in the last place of the magnitude, not of the
// result. A result near zero can still differ in its own leading digits.
inline double sum_tolerance(double magnitude) {
    return 1e-5 * magnitude + 1e-30;
}

} // namespace macinfer::test
