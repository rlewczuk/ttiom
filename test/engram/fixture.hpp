// SPDX-License-Identifier: Apache-2.0
//
// engram_device's shared state (ADD spec § Tests): one LayerStack per binary, opened on the first engram() with the
// weights of layers {1, 14} only, an EngramStage over a SwitchSource (GoldenSource by default) as its Engram hook,
// and a StampMoeHook over a PaddingMoeHook over RefMoeHook as its MoE hook. Every case starts with an EngramCase,
// which hands the stack back in its default state; no case closes or reopens the stack.

#pragma once

#include "golden.hpp"
#include "golden_source.hpp"
#include "padding_hooks.hpp"
#include "ref_hooks.hpp"
#include "stamp_moe_hook.hpp"
#include "switch_source.hpp"
#include "transients.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engram/engram.hpp"

namespace ttiom::test::engram {

struct Engram {
    ttiom::dense::LayerStack& stack;
    ttiom::test::dense::RefMoeHook& ref_moe;
    ttiom::test::dense::RefEngramHook& ref_engram;  // spare: the drivers' use(golden) only; the stack has the stage
    ttiom::test::dense::PaddingMoeHook& moe;
    StampMoeHook& stamp;  // the MoE hook open got
    GoldenSource& golden_rows;
    SwitchSource& source;
    ttiom::engram::EngramStage& stage;  // the Engram hook open got
    const ttiom::test::dense::Golden& s2;
    const ttiom::test::dense::Golden& c1;
    const ttiom::test::dense::AllocationLog& allocations;  // every allocation since before the open
};

// Opened on the first call, once per binary, printing its time and the memory report's engram bytes. The binary
// exits 77 before any case while $TTIOM_MODEL_DIR holds no manifest.json.
Engram& engram();
double engram_open_seconds();  // the open's time; engram() first

// Block 1's attention reads the lagged pre-mix that block 0's FFN writes; with block 0 an identity stage here it holds
// whatever the last real block (14) left, so a run would depend on the one before it. Sets it to the one-hot: before
// each whole-stack run whose results are compared.
void reset_pre_mix(ttiom::dense::LayerStack&);

// RAII: construct at the top of every case. The destructor restores the default state: set_eager(nullptr),
// set_replay(true), set_point_sink(nullptr), ref_moe.only_layers(std::nullopt), moe.clear(), testing::on_add unset,
// source back to golden_rows, reset(). Cases call use() on the golden hooks and golden_rows for their set.
class EngramCase {
public:
    EngramCase();
    ~EngramCase();
    EngramCase(const EngramCase&) = delete;
    EngramCase& operator=(const EngramCase&) = delete;
    Engram& operator*() { return engram_; }
    Engram* operator->() { return &engram_; }

private:
    Engram& engram_;
};

}  // namespace ttiom::test::engram
