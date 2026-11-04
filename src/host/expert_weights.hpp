// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"

namespace ttiom::host::detail {

// What ColdExpertFfn reads from IstaGguf: the metadata (block_count,
// expert_used_count, swiglu_clamp_exp) and each layer's stacked expert tensors,
// experts[3 * layer + Matrix]. Tests build it over synthetic buffers.
struct ExpertSource {
    const gguf::Reader* metadata = nullptr;
    std::vector<IstaExperts> experts;
};

}  // namespace ttiom::host::detail
