# SPDX-License-Identifier: Apache-2.0
"""The derived point routed.out (GOLDEN-EXTRA spec § The set l1-inject): MoE.forward's sum, on random data and on the
golden set model/real/s2."""

import os

import pytest
import torch
from safetensors import safe_open

from ttiom_golden import capture


def _moe_forward_sum(each: torch.Tensor, picks: torch.Tensor, n_experts: int) -> torch.Tensor:
    """model.py L894-901's routed sum, its loop copied: y = zeros; for each expert in ascending id, y[idx] += out."""
    y = torch.zeros(each.size(0), each.size(-1), dtype=torch.float32)
    for i in range(n_experts):
        idx, top = torch.where(picks == i)
        y[idx] += each[idx, top]
    return y


def test_routed_out_is_moe_forwards_sum_in_ascending_expert_id_bitwise():
    g = torch.Generator().manual_seed(0)
    t, k, n, dim = 300, 6, 32, 64
    picks = torch.stack([torch.randperm(n, generator=g)[:k] for _ in range(t)])
    scale = 2.0 ** torch.randint(-12, 12, (t, k, 1), generator=g)  # spread magnitudes: the order shows
    each = (torch.randn(t, k, dim, generator=g) * scale).bfloat16()

    expected = _moe_forward_sum(each, picks, n)
    pick_order = torch.zeros(t, dim)
    for j in range(k):
        pick_order += each[:, j]

    assert not torch.equal(pick_order, expected)  # the test can tell the orders apart
    assert torch.equal(capture.routed_out(each, picks), expected)
    assert torch.equal(capture.routed_out(each[None], picks[None])[0], expected)  # leading dims


def _s2(call: str, layer: int) -> dict[str, torch.Tensor]:
    path = os.path.join(os.environ["TTIOM_DATA_DIR"], "refdata/model/real/s2", call, f"L{layer:02d}.safetensors")
    with safe_open(path, "pt") as f:
        return {n: f.get_tensor(n) for n in ("routed.each", "router.picks", "shared.out", "ffn.out")}


@pytest.mark.skipif(not os.environ.get("TTIOM_DATA_DIR"), reason="needs TTIOM_DATA_DIR")
def test_routed_out_and_shared_out_give_s2s_ffn_out_at_every_layer_in_the_prefill_and_decode():
    for call in ["prefill", *(f"decode/{k:02d}" for k in range(4))]:
        for layer in range(40):
            v = _s2(call, layer)
            routed = capture.routed_out(v["routed.each"], v["router.picks"])
            capture.check_routed_out(routed, v["shared.out"], v["ffn.out"], f"s2 {call} L{layer}")
    corrupt = v["shared.out"].clone()
    corrupt[0, 0] = corrupt[0, 0] * 2 + 1
    with pytest.raises(AssertionError, match="routed.out"):
        capture.check_routed_out(routed, corrupt, v["ffn.out"], "corrupt")


def test_the_routed_out_check_compares_the_rows_all_three_hold():
    g = torch.Generator().manual_seed(1)
    routed, shared = torch.randn(40, 8, generator=g), torch.randn(40, 8, generator=g).bfloat16()
    ffn = (routed + shared).bfloat16()

    capture.check_routed_out(routed, shared[-8:], ffn[-16:], "tails")
    ffn[0] += 1  # outside the 8 rows all three hold
    capture.check_routed_out(routed, shared[-8:], ffn, "tails")
    ffn[-1, 0] += 1
    with pytest.raises(AssertionError, match="1 of 64"):
        capture.check_routed_out(routed, shared[-8:], ffn, "tails")
