// SPDX-License-Identifier: Apache-2.0

#include "dense/memory_report.hpp"

#include <format>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/mesh_device.hpp>

namespace ttiom::dense {

namespace {

using tt::tt_metal::BufferType;

// The allocator's statistics are per bank; interleaved buffers spread evenly over the banks.
std::size_t bytes(ttnn::MeshDevice& device, BufferType type, std::size_t tt::tt_metal::Statistics::* field) {
    const auto& allocator = device.allocator();
    return std::size_t{allocator->get_num_banks(type)} * (allocator->get_statistics(type).*field);
}

void line(std::ostream& out, const std::string& name, std::size_t bytes) {
    out << std::format(
        "dense memory: {:<14} {:>14} B {:>11.1f} MiB\n", name, bytes, static_cast<double>(bytes) / 1048576.0);
}

}  // namespace

void MemoryReport::print(std::ostream& out) const {
    line(out, "weights", weights);
    line(out, "kv", kv);
    line(out, "kv_tile", kv_tile);
    line(out, "kv_session", kv_session);
    line(out, "kv_shared", kv_shared);
    line(out, "activations", activations);
    line(out, "sweep_store", sweep_store);
    for (const auto& [name, bytes] : hooks) {
        line(out, "hook " + name, bytes);
    }
    line(out, "trace_region", trace_region);
    line(out, "free_dram", free_dram);
}

std::size_t allocated_bytes(ttnn::MeshDevice& device) {
    using tt::tt_metal::Statistics;
    return bytes(device, BufferType::DRAM, &Statistics::total_allocated_bytes) +
           bytes(device, BufferType::L1, &Statistics::total_allocated_bytes);
}

std::size_t trace_region_bytes(ttnn::MeshDevice& device) {
    const auto& allocator = device.allocator();
    return std::size_t{allocator->get_num_banks(BufferType::TRACE)} * allocator->get_bank_size(BufferType::TRACE);
}

std::size_t free_dram_bytes(ttnn::MeshDevice& device) {
    return bytes(device, BufferType::DRAM, &tt::tt_metal::Statistics::total_free_bytes);
}

}  // namespace ttiom::dense
