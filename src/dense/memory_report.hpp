// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>

namespace ttiom::dense {

// What LayerStack::open allocated, by class: DRAM + L1 allocated bytes taken around each step of the open.
struct MemoryReport {
    std::size_t weights = 0, kv = 0, activations = 0, trace_region = 0, free_dram = 0;
    std::vector<std::pair<std::string, std::size_t>> hooks;  // "engram", "moe"
    void print(std::ostream&) const;                         // one line per class, in bytes and MiB
};

std::size_t allocated_bytes(ttnn::MeshDevice&);     // DRAM + L1 total_allocated_bytes, over all banks
std::size_t trace_region_bytes(ttnn::MeshDevice&);  // the trace region the device was opened with
std::size_t free_dram_bytes(ttnn::MeshDevice&);

}  // namespace ttiom::dense
