// SPDX-License-Identifier: Apache-2.0
//
// FFN's device checks, shared by dense_blocks (ffn.cpp, one layer) and dense_ffn_full (ffn_full.cpp, more layers and
// sets): the router, the Shared Expert, Shared + routed and the MoE hook's input (FFN spec § Testing,
// acceptance.md).

#pragma once

#include <span>
#include <string>
#include <vector>

#include "block_checks.hpp"
#include "fixture.hpp"
#include "selection.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::test::dense {

// golden_run's PerLayer run at `layer` on each schedule (block_checks.hpp; shared with HC's check_hc_golden), golden
// ffn.x overriding x and the golden routed output injected; per Schedule::shape_at bucket of the positions from
// compare_from on: router.scores against a host double reference (rel. L2 <= 1e-3), router.picks as sets modulo exact
// ties of the device's scores + bias (untied rows <= max(2, 1 %), each gap <= 1e-3), router.weights matched by id on
// the rows whose sets agree (rel. L2 <= 1e-3), MoeInput::x_host bitwise and MoeInput::rows, shared.out (rel. L2 <=
// 2e-2) and ffn.out (<= 1e-2). Prints each bucket's numbers, with REF's `chain` beside the Chunk bucket's.
void check_golden(Blocks&, const Golden&, int layer, std::span<const Schedule>);

// Each step (from s2's tokens) runs eagerly twice, with zero junk and with junk in the padding rows of
// moe.junk(R) and engram.junk(R); at every layer of `layers` the valid rows of staging, x_fp8, shared_out and
// ffn_out, and on_route's picks, weights and x_host, are bitwise equal between the runs, and the padded tensors'
// padding rows differ, so the junk got there.
void check_padding(Blocks&, std::span<const ttiom::dense::Step>, std::span<const int> layers);
// Each step (from s2's tokens, golden routed.out injected at every layer) runs eagerly; at every layer of `layers`,
// ffn_out's valid rows equal bf16_rne(float(moe_out) + float(shared_out)) of the device's own inputs bitwise, and
// some fp32 moe_out values have nonzero low 13 mantissa bits, so a TF32 read of moe_out would show.
void check_shared_plus_routed(Blocks&, std::span<const ttiom::dense::Step>, std::span<const int> layers);
// Decode (1 valid row) and a Score Window (16) at R = 32, then the 200-row chunk, padded to 2,048 rows, on g's
// tokens; each from position 0, so both runs of a step start from the same state.
std::vector<ttiom::dense::Step> padding_steps(const Golden& g);
// The stack's real layers from 1 on: the junk enters the streams at layer 1 (the Engram add).
std::vector<int> padding_layers(const Blocks&);

}  // namespace ttiom::test::dense
