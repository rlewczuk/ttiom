// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::dense {

// What LayerStack::open allocated, by class: DRAM + L1 allocated bytes taken around each step of the open.
struct MemoryReport {
    std::size_t weights = 0, kv = 0, activations = 0, trace_region = 0, free_dram = 0;
    std::vector<std::pair<std::string, std::size_t>> hooks;  // "engram", "moe"
    void print(std::ostream&) const;                         // one line per class, in bytes and MiB
};

}  // namespace ttiom::dense
