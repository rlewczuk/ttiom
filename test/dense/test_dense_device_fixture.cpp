// SPDX-License-Identifier: Apache-2.0

// The fixture of DENSE's device tests (device_fixture.hpp).

#include <doctest/doctest.h>
#include <sched.h>

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "device_fixture.hpp"

using ttiom::test::dense::device;

namespace {

const ttnn::MeshDevice* first_device = nullptr;

void check_same_device() {
    const ttnn::MeshDevice* d = &device();
    if (first_device == nullptr) {
        first_device = d;
    }
    CHECK(d == first_device);
}

cpu_set_t caller_mask() {
    cpu_set_t set;
    REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
    return set;
}

}  // namespace

TEST_CASE("device() opens the device with two CQs and leaves the caller's mask") {
    const cpu_set_t before = caller_mask();
    check_same_device();
    const cpu_set_t after = caller_mask();
    CHECK(CPU_EQUAL(&before, &after));

    CHECK(device().num_hw_cqs() == 2);
    const auto grid = device().compute_with_storage_grid_size();
    MESSAGE("compute grid ", grid.x, "x", grid.y);
}

TEST_CASE("device() returns the same device in a second test case") { check_same_device(); }

TEST_CASE("an op runs, and a trace of it replays with new inputs") {
    ttnn::MeshDevice* mesh = &device();
    constexpr std::uint32_t rows = 32;
    constexpr std::uint32_t cols = 64;
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape(std::array<std::uint32_t, 2>{rows, cols}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    // Small integers are exact in BFLOAT16, so sums compare exactly.
    auto values = [&](int mod, float offset) {
        std::vector<float> v(std::size_t{rows} * cols);
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<float>(static_cast<int>(i) % mod) + offset;
        }
        return v;
    };
    auto check_sum = [](const std::vector<float>& got, const std::vector<float>& a, const std::vector<float>& b) {
        REQUIRE(got.size() == a.size());
        int wrong = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            wrong += got[i] != a[i] + b[i] ? 1 : 0;
        }
        CHECK(wrong == 0);
    };

    const auto a0 = values(17, 0.0f);
    const auto b0 = values(5, -2.0f);
    ttnn::Tensor a = ttnn::Tensor::from_vector(a0, spec, mesh);
    ttnn::Tensor b = ttnn::Tensor::from_vector(b0, spec, mesh);
    ttnn::Tensor out = ttnn::create_device_tensor(spec, mesh);
    auto op = [&] { ttnn::add(a, b, std::nullopt, std::nullopt, out); };

    op();
    check_sum(out.to_vector<float>(), a0, b0);

    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    op();
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));

    const auto a1 = values(13, 1.0f);
    const auto b1 = values(7, -3.0f);
    ttnn::copy_to_device(ttnn::Tensor::from_vector(a1, spec), a, ttnn::QueueId(0));
    ttnn::copy_to_device(ttnn::Tensor::from_vector(b1, spec), b, ttnn::QueueId(0));
    ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
    check_sum(out.to_vector<float>(), a1, b1);

    ttnn::operations::trace::release_trace(mesh, trace);
}
