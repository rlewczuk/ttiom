// SPDX-License-Identifier: Apache-2.0

// The choice of copy (docs/architecture.md § 10.4; 005-SSD-STREAMING/HOST-TIER/REPLICAS spec § Choice): the drive
// for one whole read or one part, from each drive's queued bytes, rate and flags. Internal and pure; the host tests
// include it.

#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "ttiom/reader/reader.hpp"

namespace ttiom::reader::detail {

struct Candidate {                                    // one per Reader drive, in drive order
    bool holds = false, avoid = false;                // holds a used copy; avoid: never set (SHARED-LINK not adopted)
    std::array<std::uint64_t, kPriorities> queued{};  // this drive's unstarted bytes per Priority
    double rate_bps = 0;                              // measured; 0: unrated
};

// (Σ queued[q] over q <= p, plus bytes) ÷ rate, in seconds; an unrated drive's rate is fallback_bps.
double expected_s(const Candidate&, Priority p, std::uint64_t bytes, double fallback_bps);

// The drive for one whole read or one part; -1 if none holds. Avoided drives are skipped while a holder that is not
// avoided remains. round_robin: the holders left in turn, rr (the pack's counter) advanced once per call; else the
// lowest expected_s, a tie to the lower index, the fallback rate being the mean rate of the rated Candidates (1 if
// none is rated).
int choose(std::span<const Candidate>, bool round_robin, Priority, std::uint64_t bytes, std::uint64_t& rr);

}  // namespace ttiom::reader::detail
