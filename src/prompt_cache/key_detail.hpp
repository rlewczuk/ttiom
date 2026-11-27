// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string_view>

#include "ttiom/prompt_cache/key.hpp"

namespace ttiom::prompt_cache {

// H128(canonical(base) ‖ u32 LE length of tag ‖ tag ‖ u32 LE n): another key derived from base, for an
// anonymous Entry whose prompt id is already taken.
Key derive_key(Key base, std::string_view tag, std::uint32_t n);

}  // namespace ttiom::prompt_cache
