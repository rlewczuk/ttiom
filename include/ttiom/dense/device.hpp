// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include <ttnn/device.hpp>

namespace ttiom::dense {

struct DeviceConfig {
    int device_id = 0;
    // device.trace_region_mib: the smallest 16 MiB multiple >= 1.5 x the 81 captures' 98.0 MiB (DENSE/STACK)
    std::size_t trace_region_bytes = std::size_t{160} << 20;
    int command_queues = 2;  // CQ0 compute, CQ1 Promotions
    std::size_t l1_small_bytes = 0;
    std::vector<int> metal_thread_cpus;  // threads.aux_cpus, "18-31"
};

// Opens the MeshDevice with the caller's CPU mask set to metal_thread_cpus, restored after.
// Every thread tt-metal creates in the open inherits that mask (docs/architecture.md § 1.3);
// an empty list leaves the caller's mask.
// The handle closes the device when its last copy goes; free every tensor first.
std::shared_ptr<ttnn::MeshDevice> open_device(const DeviceConfig&);

// Sets the CPU mask of every thread of the process except the caller.
void move_other_threads(std::span<const int> cpus);

}  // namespace ttiom::dense
