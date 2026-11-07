// SPDX-License-Identifier: Apache-2.0
//
// The Device add checks (ADD acceptance § Device add), shared by engram_device and engram_full.

#pragma once

#include <cstdint>
#include <functional>
#include <utility>

#include "fixture.hpp"
#include "selection.hpp"
#include "ttiom/dense/step.hpp"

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

// What check_device_add needs of a stack whose Engram hook is `stage`, over any RowSource.
struct AddRig {
    ttiom::dense::LayerStack& stack;
    ttiom::test::dense::RefMoeHook& ref_moe;
    ttiom::test::dense::RefEngramHook& ref_engram;  // spare, for PerLayer
    ttiom::engram::EngramStage& stage;
    std::function<std::pair<std::int64_t, int>()> last_step;       // the current step's first position and rows
    std::function<void(const ttiom::dense::Step&)> before_step{};  // PerLayer::before_step, optional
};
// As above, with the rows `stage`'s source gives; the caller has set it up for `set`.
void check_device_add(
    const AddRig&, const ttiom::test::dense::Golden& set, int layer, const ttiom::test::dense::Schedule& schedule);

}  // namespace ttiom::test::engram
