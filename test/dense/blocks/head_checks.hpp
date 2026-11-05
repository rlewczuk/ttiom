// SPDX-License-Identifier: Apache-2.0
//
// HEAD's golden check, shared by dense_blocks (head.cpp, s2) and dense_head_full (head_full.cpp, s2 and c1): the final
// hc_pre, norm, logits and greedy argmax against golden values (HEAD spec § Testing, acceptance.md).

#pragma once

#include <span>

#include "fixture.hpp"
#include "selection.hpp"

namespace ttiom::test::dense {

// Eager, only_layer(39), golden `out` and `ffn.mix.pre` of layer 39 injected, on each schedule's steps from to_steps
// with Logits::All on every step of the 32-row shape and Last on chunks. The top points final.x, final.norm, logits
// and argmax are probed at every row at R = 32 and at a chunk's last row; per Schedule::shape_at bucket of the
// positions from compare_from on where the set holds logits: final.x, final.norm and logits rel. L2 <= 5e-3, mean
// KL(golden || device) <= 1e-3, top-1 disagreements <= max(1, 1 %) rows, argmax = the host argmax of the probed logits
// on every row, and logits() equal to the probe bitwise. Prints each bucket's numbers; with `ref_logits`, REF's
// `per-layer` logits KL and top-1 beside them.
void check_head_golden(Blocks&, const Golden&, std::span<const Schedule>, bool ref_logits = false);

}  // namespace ttiom::test::dense
