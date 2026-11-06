// SPDX-License-Identifier: Apache-2.0

#pragma once

// ttnn::scatter is exported by _ttnncpp.so, but its header is not installed (docs/architecture.md § Open issues,
// TTMETAL-DEV-HEADERS). The declaration of ttnn/cpp/ttnn/operations/data_movement/scatter/scatter.hpp at the
// installed commit; drop this file once the header ships.

#include <cstdint>
#include <optional>
#include <string>

#include <ttnn/types.hpp>

namespace ttnn {

Tensor scatter(
    const Tensor& input_tensor,
    const int32_t& dim,
    const Tensor& index_tensor,
    const Tensor& source_tensor,
    const std::optional<tt::tt_metal::MemoryConfig>& output_memory_config = std::nullopt,
    const std::optional<std::string>& opt_reduction_string = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grid = std::nullopt);

}  // namespace ttnn
