# SPDX-License-Identifier: Apache-2.0
"""REF's kernels against the golden kernel sets of kernel.py on the RTX 5090 (docs/REFDATA.md § Kernel sets).

Fails, rather than skips, when a set or case is missing. Run with -s for the per-case table: identical %, max ulp
(bf16 outputs), rel. L2 and max abs, REF against the golden output.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ctest rounding_device (reads
$TTIOM_DATA_DIR/ref/rounding and the golden rounding set).
"""

import functools

import pytest
import torch

from ttiom.ref import golden, kernels, rounding

pytestmark = [pytest.mark.long, pytest.mark.needs("TTIOM_DATA_DIR")]

E8M0 = torch.float8_e8m0fnu
ROUNDING = {"fp8_e8m0_32": ("fp8_e8m0", 32), "fp4_e8m0_32": ("fp4_e8m0", 32), "fp4_e4m3_16": ("fp4_e4m3", 16)}
GEMM = [
    f"{kernel}_m{m}_n{n}_k{k}"
    for kernel in ("fp8_gemm", "fp4_gemm")
    for n, k in ((256, 5120), (5120, 2304))
    for m in (1, 32, 77, 300)
]
SPARSE_ATTN = ["n900_topk640", "n4096_topk640", "n300_topk128"]
SINKHORN = ["rows1024"]

_ROWS: list[tuple[str, str, float, int | None, float, float]] = []


@pytest.fixture(scope="module", autouse=True)
def table():
    yield
    if _ROWS:
        print(f"\n{'case':<32} {'tensor':<6} {'identical %':>12} {'max ulp':>8} {'rel. L2':>10} {'max abs':>10}")
        for case, name, identical, ulp, rel, mabs in _ROWS:
            ulp_s = "-" if ulp is None else str(ulp)
            print(f"{case:<32} {name:<6} {identical * 100:>12.4f} {ulp_s:>8} {rel:>10.3e} {mabs:>10.3e}")


def _golden(set_name: str, case: str) -> dict[str, torch.Tensor]:
    path = golden.refdata_dir() / "kernels" / set_name / f"{case}.safetensors"
    if not path.is_file():
        pytest.fail(f"{path} is missing: capture it with scripts/golden kernels (docs/REFDATA.md)")
    return golden.read(path)[0]


def _measure(case: str, name: str, ref: torch.Tensor, gold: torch.Tensor) -> dict[str, float]:
    m = {
        "identical": golden.identical_fraction(ref, gold),
        "ulp": golden.ulp_distance(ref, gold).max().item() if gold.dtype == torch.bfloat16 else None,
        "rel_l2": golden.rel_l2(ref, gold),
        "max_abs": golden.max_abs(ref, gold),
    }
    _ROWS.append((case, name, m["identical"], m["ulp"], m["rel_l2"], m["max_abs"]))
    return m


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("case", ROUNDING)
def test_rounding_is_bitwise_equal(case):
    g = _golden("rounding", case)
    variant, block = ROUNDING[case]

    y, scale, code = getattr(rounding, variant)(g["x"], block)

    _measure(f"rounding/{case}", "y", y, g["y"])
    assert torch.equal(_bits(y), _bits(g["y"])), "values"
    assert torch.equal(_bits(scale), _bits(g["scale"])), "scales"
    assert torch.equal(code, g["code"]), "codes"


@functools.cache
def _gemm(case: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(REF's c, the golden c) of a GEMM case."""
    g = _golden("gemm", case)
    gemm = kernels.fp8_gemm if case.startswith("fp8") else kernels.fp4_gemm
    return gemm(g["a"], g["a_s"], g["b"], g["b_s"], E8M0, 32), g["c"]


@pytest.mark.parametrize("case", GEMM)
def test_gemm_rel_l2_is_below_1e_4(case):
    c, gold = _gemm(case)

    m = _measure(f"gemm/{case}", "c", c, gold)
    assert m["rel_l2"] <= 1e-4, m


@pytest.mark.parametrize("kernel", ["fp8_gemm", "fp4_gemm"])
def test_gemm_outputs_of_all_cases_of_a_kernel_are_at_least_99_9_percent_identical(kernel):
    # Pooled: one differing output is 0.39 % of an M = 1, N = 256 case (the user's decision, spec § Measurement).
    pairs = [_gemm(case) for case in GEMM if case.startswith(kernel)]

    identical = golden.identical_fraction(
        torch.cat([c.flatten() for c, _ in pairs]), torch.cat([gold.flatten() for _, gold in pairs])
    )
    print(
        f"\n{kernel}: {identical:.4%} of {sum(c.numel() for c, _ in pairs)} outputs identical over {len(pairs)} cases"
    )
    assert identical >= 0.999, identical


@pytest.mark.parametrize("case", SINKHORN)
def test_hc_split_sinkhorn_is_within_1e_6(case):
    g = _golden("sinkhorn", case)

    outputs = kernels.hc_split_sinkhorn(g["mixes"], g["hc_scale"], g["hc_base"], 4, 20, 1e-6)

    for name, ref in zip(("pre", "post", "comb"), outputs, strict=True):
        m = _measure(f"sinkhorn/{case}", name, ref, g[name])
        assert m["max_abs"] <= 1e-6, (name, m)


@pytest.mark.parametrize("case", SPARSE_ATTN)
def test_sparse_attn_is_99_percent_identical_and_rel_l2_below_2e_4(case):
    g = _golden("sparse_attn", case)

    o = kernels.sparse_attn(g["q"], g["kv"], g["attn_sink"], g["topk_idxs"], 512**-0.5)

    m = _measure(f"sparse_attn/{case}", "o", o, g["o"])
    assert m["identical"] >= 0.99 and m["rel_l2"] <= 2e-4, m
