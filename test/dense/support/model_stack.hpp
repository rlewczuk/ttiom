// SPDX-License-Identifier: Apache-2.0
//
// The 40-layer stack of the opt-in model benchmarks (engram_bench, segment_profile): Config{}, real weights, a zero MoE
// hook and the Model Directory's Engram File.

#pragma once

#include <memory>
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
struct ModelStack {
    explicit ModelStack(const ttiom::ModelDir& dir, std::unique_ptr<ZeroMoeHook> moe = std::make_unique<ZeroMoeHook>());

    std::unique_ptr<ZeroMoeHook> moe;
    ttiom::engram::EngramStage engram;
    std::unique_ptr<ttiom::dense::LayerStack> stack;
};

}  // namespace ttiom::test::dense
