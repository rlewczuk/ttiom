// SPDX-License-Identifier: Apache-2.0
//
// The 40-layer stack of the opt-in model benchmarks (engram_bench, segment_profile): Config{} by default, real
// weights, a zero MoE hook and the Model Directory's Engram File, or the zero Engram hook.

#pragma once

#include <memory>
#include <optional>
#include <string>

#include "stack_hooks.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::dense {

// $TTIOM_MODEL_DIR, or exit 77 (ctest's skip) while it holds no manifest.json.
const ttiom::ModelDir& model_dir();

// "1-min load <l>, io full avg60 <p>": /proc/loadavg's first field and /proc/pressure/io's full avg60.
std::string machine_state();

// Opened on the device fixture's device; the stack goes before its hooks. `moe`: a ZeroMoeHook, or one derived from it.
// `zero_engram`: ZeroEngramHook instead of the real Engram (which takes no per-row steps yet); `engram` is then empty.
struct ModelStack {
    explicit ModelStack(
        const ttiom::ModelDir& dir,
        std::unique_ptr<ZeroMoeHook> moe = std::make_unique<ZeroMoeHook>(),
        const ttiom::dense::Config& config = {},
        bool zero_engram = false);

    std::unique_ptr<ZeroMoeHook> moe;
    std::optional<ttiom::engram::EngramStage> engram;
    ZeroEngramHook zero_engram;
    std::unique_ptr<ttiom::dense::LayerStack> stack;
};

}  // namespace ttiom::test::dense
