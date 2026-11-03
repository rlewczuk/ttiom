# SPDX-License-Identifier: Apache-2.0
"""The committed fixture that test/dense/test_dense_testkit*.cpp read: the expected values of TESTKIT's C++ metrics,
golden readers and derived points, computed here from ttiom.ref.golden, numpy and safetensors, never by the C++.

- metric.*: rel_l2, max_abs and pcc of metric_inputs(), and kl of kl_inputs(), as float64 stored as int64 bits. The
  inputs are integer formulas that both languages evaluate exactly; the C++ test writes them once more.
- golden.*: slices of the golden sets in their own dtypes (positions in the names' comments below).
- derived.*: routed_out (s2 prefill L0, positions 0-1) and hc_post (the attention streams of s2 L1 at position 201).

Regenerate: uv run --project python python python/tests/ref/dense_testkit_expected.py \
    test/data/dense_testkit_expected.safetensors
"""

import sys

import numpy
import torch
from safetensors import safe_open

from ttiom.ref import golden, model
from ttiom.ref.dump import write

N_METRIC = 4096
KL_ROWS, VOCAB = 4, 129280


def metric_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """(a, golden) fp32 [4096]: golden = k / 64, a = (2k + m) / 128."""
    i = torch.arange(N_METRIC, dtype=torch.int64)
    k = (i * 37 + 11) % 1024 - 512
    m = (i * 13 + 5) % 61 - 30
    return ((2 * k + m).double() / 128).float(), (k.double() / 64).float()


def kl_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """(golden, other) fp32 [4, 129280] logits in [-16, 16): row r, column i."""
    r = torch.arange(KL_ROWS, dtype=torch.int64).unsqueeze(1)
    i = torch.arange(VOCAB, dtype=torch.int64).unsqueeze(0)
    g = (i * (2 * r + 3) + 7 * r) % 1024 - 512
    o = (i * (5 * r + 7) + 3) % 1024 - 512
    return (g.double() / 32).float(), (o.double() / 32).float()


def _bits(x: float | list[float]) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float64).view(torch.int64)


def _metrics() -> dict[str, torch.Tensor]:
    a, g = metric_inputs()
    gl, ol = kl_inputs()
    return {
        "metric.rel_l2": _bits([golden.rel_l2(a, g)]),
        "metric.max_abs": _bits([golden.max_abs(a, g)]),
        "metric.pcc": _bits([float(numpy.corrcoef(a.double().numpy(), g.double().numpy())[0, 1])]),
        "metric.kl": _bits(golden.kl(gl, ol).tolist()),
    }


def _slice(set: str, phase: str, layer: int, point: str, first: int, count: int, step: int | None = None):
    """Rows [first, first + count) of a point, read as a safetensors row slice (c1 and l1-inject files are 0.75-2.9
    GB, too large for golden.load)."""
    path = golden._file(golden.golden_prompt(set)["path"], phase, layer, step)
    with safe_open(str(path), framework="pt") as f:
        return f.get_slice(point)[first : first + count]


def _routed_out(each: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
    """tools/golden/src/ttiom_golden/capture.py routed_out (another uv project): +0, then each pick's output added in
    ascending expert id, in fp32."""
    order = picks.argsort(dim=-1)
    each = each.gather(-2, order.unsqueeze(-1).expand_as(each))
    out = torch.zeros(*each.shape[:-2], each.size(-1), dtype=torch.float32)
    for j in range(each.size(-2)):
        out += each[..., j, :]
    return out


def _golden() -> dict[str, torch.Tensor]:
    s2_l20_d3 = golden.load("s2", "decode", 20, step=3)
    l1_l0 = golden._file(golden.golden_prompt("l1-inject")["path"], "prefill", 0, None)
    with safe_open(str(l1_l0), framework="pt") as f:
        assert f.metadata()["first_pos.out"] == "15976", f.metadata()
    return {
        "golden.s2.L2.out": golden.load("s2", "prefill", 2)["out"][198:200],  # positions 198-199
        "golden.s2.L20.indexer.score": s2_l20_d3["indexer.score"],  # position 203 (decode step 3)
        "golden.c1.L20.attn.topk": _slice("c1", "prefill", 20, "attn.topk", 1998, 2),  # positions 1998-1999
        "golden.c1.L20.router.picks": _slice("c1", "prefill", 20, "router.picks", 1998, 2),
        "golden.c1.L39.ffn.x": _slice("c1", "decode", 39, "ffn.x", 0, 1, step=31),  # position 2031
        "golden.s2.L14.cache.kv_state": golden.load("s2", "prefill", 14)["cache.kv_state"],
        # l1-inject L0: `out` starts at 15976 (row 0), `routed.out` at 0
        "golden.l1-inject.L0.out": _slice("l1-inject", "prefill", 0, "out", 0, 1),  # position 15976
        "golden.l1-inject.L0.routed.out": _slice("l1-inject", "prefill", 0, "routed.out", 16999, 1),
    }


def _derived() -> dict[str, torch.Tensor]:
    l0 = golden.load("s2", "prefill", 0)
    l1 = golden.load("s2", "decode", 1, step=1)  # position 201
    b = [l1[name].unsqueeze(0) for name in ("attn.out", "in", "attn.mix.post", "attn.mix.comb")]  # B added
    return {
        "derived.routed_out": _routed_out(l0["routed.each"][0:2], l0["router.picks"][0:2]),
        "derived.hc_post": model.hc_post(*b).squeeze(0),
    }


def tensors() -> dict[str, torch.Tensor]:
    return _metrics() | _golden() | _derived()


METADATA = {"fixture": "dense_testkit_expected"}


def main(path) -> None:
    write(path, tensors(), METADATA)


if __name__ == "__main__":
    main(sys.argv[1])
