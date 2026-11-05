// SPDX-License-Identifier: Apache-2.0

#include "alloc_check.hpp"

#include <doctest/doctest.h>

#include <iostream>
#include <string>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/graph/graph_consts.hpp>
#include <ttnn/graph/graph_processor.hpp>
#include <ttnn/graph/graph_trace_utils.hpp>

namespace ttiom::test::dense {

namespace {

void finish(ttnn::MeshDevice& device) { tt::tt_metal::distributed::Finish(device.mesh_command_queue(0)); }

}  // namespace

AllocTotals alloc_totals(ttnn::MeshDevice& device) {
    using tt::tt_metal::BufferType;
    const auto& allocator = device.allocator();
    return {
        .dram = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes,
        .l1 = allocator->get_statistics(BufferType::L1).total_allocated_bytes};
}

std::pair<AllocTotals, AllocTotals> allocation_around(
    ttnn::MeshDevice& device, const std::function<void()>& step, std::string_view label) {
    const AllocTotals before = alloc_totals(device);
    step();
    finish(device);
    const AllocTotals after = alloc_totals(device);
    std::clog << "alloc check" << (label.empty() ? "" : ", ") << label << ": dram " << before.dram << " -> "
              << after.dram << " B, l1 " << before.l1 << " -> " << after.l1 << " B\n";
    return {before, after};
}

void expect_no_allocation(ttnn::MeshDevice& device, const std::function<void()>& step) {
    const auto [before, after] = allocation_around(device, step);
    CHECK(after.dram == before.dram);
    CHECK(after.l1 == before.l1);
}

GraphPeak graph_peak(ttnn::MeshDevice& device, const std::function<void()>& step) {
    namespace graph = ttnn::graph;
    nlohmann::json trace;
    {
        graph::ScopedGraphCapture capture(graph::GraphProcessor::RunMode::NORMAL);
        step();
        finish(device);
        trace = capture.end_graph_capture();
    }
    GraphPeak peak{};
    for (const auto& node : trace) {
        if (node.contains(graph::kNodeType) && node[graph::kNodeType] == graph::kNodeBufferAllocate) {
            ++peak.buffer_allocations;
        }
    }
    const graph::DRAMUsage dram = graph::extract_dram_usage(trace);
    peak.dram_peak_bytes = dram.peak;
    peak.dram_allocated_bytes = dram.total_allocations;
    peak.l1_peak_bytes = graph::extract_peak_L1_memory_usage(trace);
    return peak;
}

bool capturing(ttnn::MeshDevice& device) { return device.mesh_command_queue(0).trace_id().has_value(); }

}  // namespace ttiom::test::dense
