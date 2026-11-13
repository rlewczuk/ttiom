// SPDX-License-Identifier: Apache-2.0

// Test-only views of a Lookup (LOOKUP and PATH tests): when the last begin issued each layer's reads and on which
// pool, and the CPU mask each reader thread had after pinning.

#pragma once

#include <sched.h>

#include <array>
#include <chrono>
#include <vector>

#include "ttiom/engram/lookup.hpp"

namespace ttiom::engram {

namespace detail {
struct LookupAccess {
    static std::array<std::chrono::steady_clock::time_point, kTables> issued(const Lookup&);
    static std::vector<cpu_set_t> reader_masks(const Lookup&);
    static Path last_path(const Lookup&);
};
}  // namespace detail

namespace testing {
// The steady_clock time the last begin queued the reads of layer index 0 (layer 1) and 1 (layer 14).
inline std::array<std::chrono::steady_clock::time_point, kTables> issued(const Lookup& l) {
    return detail::LookupAccess::issued(l);
}
// sched_getaffinity of each reader thread after pinning: the decode readers, then the batch readers.
inline std::vector<cpu_set_t> reader_masks(const Lookup& l) { return detail::LookupAccess::reader_masks(l); }
// The reader pool the last begin issued its reads on.
inline Path last_path(const Lookup& l) { return detail::LookupAccess::last_path(l); }
}  // namespace testing

}  // namespace ttiom::engram
