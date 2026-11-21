// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"

namespace ttiom::host::detail {

// What ColdExpertFfn reads: the metadata (block_count, expert_used_count,
// swiglu_clamp_exp), each layer's stacked expert tensors, experts[3 * layer + Matrix],
// and each tensor's first byte, data[i] for experts[i]. Tests build it over synthetic
// buffers or Host Pack records.
struct ExpertSource {
    const gguf::Reader* metadata = nullptr;
    std::vector<IstaExperts> experts;
    std::vector<const std::byte*> data;
};

}  // namespace ttiom::host::detail
