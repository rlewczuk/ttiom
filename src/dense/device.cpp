// SPDX-License-Identifier: Apache-2.0

#include "ttiom/dense/device.hpp"

#include "dense/cpu_mask.hpp"

namespace ttiom::dense {

std::shared_ptr<ttnn::MeshDevice> open_device(const DeviceConfig& config) {
    // Every thread the open creates inherits the caller's mask (docs/architecture.md § 2).
    const detail::ScopedCallerCpus metal_threads(config.metal_thread_cpus);
    // Default dispatch: worker cores on this card (ETH dispatch aborts, § 1.3). The program
    // cache is on by default, and ~MeshDevice closes the device.
    return ttnn::open_mesh_device(
        config.device_id,
        config.l1_small_bytes,
        config.trace_region_bytes,
        static_cast<std::size_t>(config.command_queues));
}

}  // namespace ttiom::dense
