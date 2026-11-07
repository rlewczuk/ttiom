// SPDX-License-Identifier: Apache-2.0
//
// The Device add checks (ADD acceptance § Device add), shared by engram_device and engram_full.

#pragma once

#include "fixture.hpp"
#include "selection.hpp"

namespace ttiom::test::engram {

inline constexpr double kKvRelL2 = 5e-3;   // key and value vs engram.kv
inline constexpr double kGateAbs = 5e-3;   // gates vs engram.gate
inline constexpr double kInPcc = 0.99999;  // the streams after the add vs `in`
inline constexpr double kInRelL2 = 3e-3;

// Block `layer` (1 or 14) under PerLayer on golden `set` over `schedule`: golden engram.in in, GoldenSource's rows;
// key, value and gate read after each add at `layer`, and the probe `in`, against the golden engram.kv, engram.gate
// and `in` from schedule.compare_from, per step shape. Prints each shape's metrics.
void check_device_add(
    Engram&, const ttiom::test::dense::Golden& set, int layer, const ttiom::test::dense::Schedule& schedule);

}  // namespace ttiom::test::engram
