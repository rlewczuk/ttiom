// SPDX-License-Identifier: Apache-2.0
//
// HC's device checks, shared by dense_blocks (hc.cpp) and dense_hc_full (hc_full.cpp): the hyper-connections and the
// block norms against golden values, and the lagged pre-mix between real blocks (HC spec § Testing, acceptance.md).

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <ttnn/device.hpp>

#include "fixture.hpp"
#include "selection.hpp"

namespace ttiom::test::dense {

// golden_run's PerLayer run at `layer` on each schedule (block_checks.hpp; shared with FFN's check_golden), golden
// attn.out and ffn.out injected; per Schedule::shape_at bucket of the positions from compare_from on: attn.mix.* (rel.
// L2 <= 1e-3), attn.x, attn.stream (against Golden::post_attn_streams), ffn.mix.*, ffn.x and out (<= 5e-3), and the
// fp32 statistic: per row, the least-squares scale between attn.x and a host double RMSNorm of hc_pre(in, golden
// attn.pre_mix) is within 5e-4 of 1, `in` the streams the block read (golden `in`, PerLayer's override; at an Engram
// layer, golden engram.in plus the golden contribution in fp32, which golden `in` holds rounded to bf16). Prints each
// bucket's numbers and the largest scale deviation; with `ref_out`, REF's per-layer `out` beside the Chunk bucket's.
void check_hc_golden(Blocks&, const Golden&, int layer, std::span<const Schedule>, bool ref_out = false);

// One eager 32-row Prefill step from 0 on s2, every layer running, only layer 0's `in` overridden: layer 0's attn.x
// (made with the one-hot) is within 5e-3 of golden, the probe attn.pre_mix at 0 is [1,0,0,0] in every row, and the
// probe attn.pre_mix at L+1 equals ffn.mix.pre at L bitwise for each L of `from`.
void check_hc_lag(Blocks&, std::span<const int> from);

// hc::rms_scale (row_sum's page view) at W = 20,480 and 5,120 on `rows` rows, against today's composite before
// row_sum (ttnn::sum over the last dimension), replicated here: rel. L2 <= 2e-7, the sums differing only in their
// order. Row r is golden `in` row r % 32 of layer 1, every other value scaled by √2 (all 24 significand bits), and
// the whole row by 1 + r / 1024, so that a wrong row mapping shows.
void check_rms_scale(const Golden&, ttnn::MeshDevice&, std::uint32_t rows);

}  // namespace ttiom::test::dense
