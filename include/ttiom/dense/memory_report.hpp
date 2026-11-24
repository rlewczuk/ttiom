// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::dense {

// What LayerStack::open allocated, by class: DRAM + L1 allocated bytes taken around each step of the open.
// kv: every KV byte but the index keys' TILE copies, kv_tile; kv_session: one Session's bytes, computed from the
// layout (docs/architecture.md § 8.2.1); kv_shared: the rest of kv_all() (the chunk ring, the step and copy buffers,
// the TILE copies' zero rows, the bank rounding). sweep_store: the Prefill Sweep's extra per-chunk tensor sets
// (docs/architecture.md § 4.4), 0 without sweeps.
struct MemoryReport {
    std::size_t weights = 0, kv = 0, kv_tile = 0, kv_session = 0, kv_shared = 0, activations = 0, sweep_store = 0,
                trace_region = 0, free_dram = 0;
    std::vector<std::pair<std::string, std::size_t>> hooks;  // "engram", "moe"
    std::size_t kv_all() const { return kv + kv_tile; }
    void print(std::ostream&) const;  // one line per class, in bytes and MiB
};

}  // namespace ttiom::dense
