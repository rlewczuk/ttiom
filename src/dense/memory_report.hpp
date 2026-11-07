// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include <ttnn/device.hpp>

#include "ttiom/dense/memory_report.hpp"

namespace ttiom::dense {

std::size_t allocated_bytes(ttnn::MeshDevice&);     // DRAM + L1 total_allocated_bytes, over all banks
std::size_t trace_region_bytes(ttnn::MeshDevice&);  // the trace region the device was opened with
std::size_t free_dram_bytes(ttnn::MeshDevice&);

}  // namespace ttiom::dense
