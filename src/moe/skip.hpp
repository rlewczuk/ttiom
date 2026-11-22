// SPDX-License-Identifier: Apache-2.0

// The opt-in skip rule of one decode or score row (005-SSD-STREAMING/OFFLINE-SKIP, docs/architecture.md § 10.6
// step 5.2): which low-mass picks of Cold Experts are not computed, the resident stand-ins for them, and the weights
// the computed picks run at. Pure: MoeStep classifies the picks and applies the result.

#pragma once

#include <cstdint>
#include <span>

#include "ttiom/moe/moe_step.hpp"

namespace ttiom::moe {

// A pick's or alternate's tier as the rule sees it. An alternate that cannot run without a read or a side effect
// (Offline, loading, lingering) is `offline`: in every candidate class, so never a stand-in.
enum class PickClass : std::uint8_t { hot, resident, offline };

struct SkipRule {  // one layer's rule, from SkipConfig
    SkipCandidates candidates = SkipCandidates::off;
    double threshold = 0.0;    // mass below it is skipped; 0: off
    double mass_budget = 0.0;  // 0: off
    int min_keep = 2;
    bool renormalize = false;
    bool substitute = false;
};

// Layer `layer`'s rule (its threshold from the resolved per-layer array).
SkipRule rule_of(const SkipConfig&, int layer);

// The row's result, k entries each (k = the row's picks).
struct SkipOut {
    std::span<std::uint8_t> skipped;   // 1: pick j is not computed
    std::span<std::int32_t> stand_in;  // the index into the alternates of pick j's stand-in, or -1
    std::span<float> weight;           // pick j's computed weight: its own (not skipped) or its stand-in's, else 0
};

// weights, classes: the row's k picks in router order. alternate_weights, alternate_classes: the router's next
// ranks (k + 1 ...) in order, with their weights over the picks' denominator; empty without substitution. Returns
// how many picks were skipped.
int skip_row(
    const SkipRule&,
    std::span<const float> weights,
    std::span<const PickClass> classes,
    std::span<const float> alternate_weights,
    std::span<const PickClass> alternate_classes,
    const SkipOut& out);

}  // namespace ttiom::moe
