// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>

namespace ttiom::test::dense {

// The allocation check of docs/architecture.md § 4.3. Each helper runs step(), then waits for CQ0 (Finish), so
// step's transients are freed before it measures.

struct AllocTotals {
    std::size_t dram, l1;  // allocator()->get_statistics(...).total_allocated_bytes
};
AllocTotals alloc_totals(ttnn::MeshDevice&);

// The DRAM and L1 totals before and after step(); prints both, after label when one is given.
std::pair<AllocTotals, AllocTotals> allocation_around(
    ttnn::MeshDevice&, const std::function<void()>& step, std::string_view label = {});

// CHECKs that the DRAM and L1 totals are equal around step(); prints both.
void expect_no_allocation(ttnn::MeshDevice&, const std::function<void()>& step);

struct GraphPeak {
    int buffer_allocations;  // ttnn::graph nodes of type buffer_allocate
    long long dram_peak_bytes, dram_allocated_bytes;
    std::size_t l1_peak_bytes;
};
// step() under ttnn::graph::ScopedGraphCapture(RunMode::NORMAL): the ops run for real.
GraphPeak graph_peak(ttnn::MeshDevice&, const std::function<void()>& step);

struct AliveBuffer {
    std::string op;    // the ops open at its allocation, outermost first, joined by " > "
    std::string type;  // "DRAM" or "L1"
    std::size_t size, address;
};
// The buffers that step() allocated under ttnn::graph::ScopedGraphCapture(RunMode::NORMAL) and had not freed by its
// end (after Finish): e.g. the kernel binaries of a program step() compiled. Prints each.
std::vector<AliveBuffer> graph_alive(ttnn::MeshDevice&, const std::function<void()>& step);

inline constexpr std::size_t transient_reserve_bytes = std::size_t{600} << 20;  // cache.reserve_mib default

// A capture is open on CQ0. Hooks call it during open too.
bool capturing(ttnn::MeshDevice&);

}  // namespace ttiom::test::dense
