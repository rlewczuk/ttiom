# SPDX-License-Identifier: Apache-2.0
# Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ctest rounding_device (reads
# $TTIOM_DATA_DIR/ref/rounding and the golden rounding set).
import numpy as np
import pytest
import torch

from ttiom.ref import rounding

from . import numpy_ref as ref

pytestmark = pytest.mark.long

FUNCTIONS = {"fp8_e8m0": 32, "fp4_e8m0": 32, "fp4_e4m3": 16}


def _run(name: str, x: torch.Tensor):
    """(y, scale, code) of rounding.<name> and of the reference, as numpy arrays of bits."""
    y, scale, code = getattr(rounding, name)(x)
    assert (y.dtype, scale.dtype, code.dtype) == (torch.bfloat16, torch.float32, torch.uint8)
    assert y.shape == code.shape == x.shape
    assert scale.shape == (*x.shape[:-1], x.shape[-1] // FUNCTIONS[name])
    ry, rscale, rcode = getattr(ref, name)(x.float().numpy())
    got = (y.view(torch.int16).numpy(), scale.numpy().view(np.uint32), code.numpy())
    expected = (ry.view(np.int16), rscale.view(np.uint32), rcode)
    return got, expected


def assert_matches_reference(name: str, x: torch.Tensor):
    """Values (sign of zero included), scales and codes all match bit for bit."""
    got, expected = _run(name, x)
    for part, g, e in zip(("y", "scale", "code"), got, expected, strict=True):
        bad = np.flatnonzero(g != e)
        assert bad.size == 0, f"{name}: {bad.size} {part} differ, first at flat index {bad[:5]}"


def _block(block: int, *values: float) -> torch.Tensor:
    """One block of bf16: the given values, then zeros."""
    x = torch.zeros(block, dtype=torch.bfloat16)
    x[: len(values)] = torch.tensor(values, dtype=torch.float32)
    return x


# Worked by hand from kernel.py's formulas: (function, block values, scale, code of the first value, its y).
HAND = [
    # amax 448: p = 448 * fp32(1/448) = 1 exactly, so s = 1; 448 is E4M3 0x7E.
    ("fp8_e8m0", (448.0,), 1.0, 0x7E, 448.0),
    # s = 1; 1.5 * 2^-9 lies halfway between the E4M3 subnormals 1 * 2^-9 and 2 * 2^-9: even mantissa 2.
    ("fp8_e8m0", (1.5 * 2**-9, 448.0), 1.0, 0x02, 2**-8),
    # amax 6: p = 6 * fp32(1/6) = 1, s = 1; 2.5 lies halfway between E2M1 2 (code 4) and 3 (code 5): even code 4.
    ("fp4_e8m0", (2.5, 6.0), 1.0, 0x4, 2.0),
    # amax 6.375: amax / 6 = 1.0625 lies halfway between E4M3 1 and 1.125: even, s = 1; 6.375 clamps to 6 (code 7).
    ("fp4_e4m3", (6.375,), 1.0, 0x7, 6.0),
    # A negative value that rounds to zero keeps its sign in the code: amax 448, s = 1, -2^-11 -> E4M3 -0 (0x80).
    ("fp8_e8m0", (-(2**-11), 448.0), 1.0, 0x80, -0.0),
    # All zeros: amax floors at 6 * 2^-9, s = E4M3(2^-9) = 2^-9; codes 0.
    ("fp4_e4m3", (0.0,), 2**-9, 0x0, 0.0),
]


@pytest.mark.parametrize(("name", "values", "scale", "code", "y"), HAND)
def test_hand_worked_blocks(name, values, scale, code, y):
    x = _block(FUNCTIONS[name], *values)
    for impl in (rounding, ref):
        gy, gscale, gcode = getattr(impl, name)(x if impl is rounding else x.float().numpy())
        assert float(gscale[0]) == scale, impl.__name__
        assert int(gcode[0]) == code, impl.__name__
        assert float(gy[0]) == y and np.signbit(float(gy[0])) == np.signbit(y), impl.__name__


@pytest.mark.parametrize("name", FUNCTIONS)
def test_random_values_match_the_reference(name):
    gen = torch.Generator().manual_seed(7)
    magnitude = torch.exp2(torch.rand(64, 512, generator=gen) * 40 - 20)
    sign = torch.randint(0, 2, (64, 512), generator=gen) * 2 - 1
    assert_matches_reference(name, (magnitude * sign).bfloat16())


@pytest.mark.parametrize("name", FUNCTIONS)
def test_leading_dims_and_block_size_are_kept(name):
    x = torch.randn(2, 3, 128, generator=torch.Generator().manual_seed(3)).bfloat16()
    y, scale, code = getattr(rounding, name)(x, 64)
    assert y.shape == code.shape == (2, 3, 128)
    assert scale.shape == (2, 3, 2)
    ry, rscale, rcode = getattr(ref, name)(x.float().numpy(), 64)
    np.testing.assert_array_equal(scale.numpy(), rscale)
    np.testing.assert_array_equal(code.numpy(), rcode)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_input_must_be_bf16(name):
    with pytest.raises(TypeError):
        getattr(rounding, name)(torch.zeros(4, 64))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_last_dim_must_be_a_multiple_of_the_block(name):
    with pytest.raises(ValueError):
        getattr(rounding, name)(torch.zeros(4, FUNCTIONS[name] + 8, dtype=torch.bfloat16))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_cases_with_2_to_the_22_random_values_match_the_reference(name):
    x = rounding.cases(name, 2**22)
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == 512
    assert_matches_reference(name, x)


_E4M3_GRID = ref.e4m3(np.arange(0x7F))  # the 127 non-negative finite values, ascending
_E2M1_GRID = ref.e2m1(np.arange(8))


def _at_midpoint(v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """|v| lies exactly halfway between two neighbours of the grid."""
    a = np.abs(v.astype(np.float64))
    i = np.clip(np.searchsorted(grid, a), 1, len(grid) - 1)
    return (a > grid[0]) & (a < grid[-1]) & (a == (grid[i - 1] + grid[i]) / 2)


def _is_pow2(p: np.ndarray) -> np.ndarray:
    return (p.view(np.uint32) & 0x7FFFFF) == 0


def _bf16_neighbour(v: np.ndarray, step: int) -> np.ndarray:
    """The bf16 value one ulp away from the positive bf16 value v (as fp32)."""
    bits = (v.view(np.uint32) >> 16).astype(np.int64) + step
    return (bits.astype(np.uint32) << 16).view(np.float32)


_INV = {"fp8_e8m0": np.float32(1 / 448), "fp4_e8m0": np.float32(1 / 6)}


def _product(name: str, amax: np.ndarray) -> np.ndarray:
    return amax * _INV[name] if name in _INV else amax / np.float32(6)


def edge_kinds(name: str, x: torch.Tensor) -> dict[str, bool]:
    """Which edge-case kinds of acceptance.md occur in x, judged on the reference's intermediate values."""
    xs = x.float().numpy()
    st = ref.steps(name, xs)
    xb = xs.reshape(st.q.shape)
    floor = ref.FLOOR[name]
    unfloored = st.amax >= floor
    zero = (xb == 0).all(axis=-1)
    grid = _E4M3_GRID if name == "fp8_e8m0" else _E2M1_GRID
    decoded = np.abs(st.code.astype(np.float64))
    tie = _at_midpoint(st.q, grid)
    codes = st.code.view(np.uint8)
    negative_zero_code = 0x80 if name == "fp8_e8m0" else 0x8
    # Where the scale changes: amax / 6 on an E4M3 midpoint for the E4M3 scale, a power-of-two product otherwise.
    boundary = (lambda p: _at_midpoint(p, _E4M3_GRID)) if name == "fp4_e4m3" else _is_pow2
    kinds = {
        "all-zero block": (zero & ~np.signbit(xb).any(axis=-1)).any(),
        "all -0 block": (zero & np.signbit(xb).all(axis=-1)).any(),
        "power-of-two product": (unfloored & _is_pow2(st.p)).any(),
        "amax one ulp above": (unfloored & boundary(_product(name, _bf16_neighbour(st.amax, -1)))).any(),
        "amax one ulp below": (unfloored & boundary(_product(name, _bf16_neighbour(st.amax, +1)))).any(),
        "amax below the floor": ((st.amax > 0) & (st.amax < floor)).any(),
        "tie rounding up": (tie & (decoded > np.abs(st.q))).any(),
        "tie rounding down": (tie & (decoded < np.abs(st.q))).any(),
        "negative value to -0": ((xb < 0) & (codes == negative_zero_code)).any(),
    }
    nonzero = np.where(xb != 0, np.abs(xb), np.inf).min(axis=-1)
    kinds["mixed zero block"] = (zero & np.signbit(xb).any(axis=-1) & ~np.signbit(xb).all(axis=-1)).any()
    kinds["magnitudes >= 2^20 apart"] = (np.abs(xb).max(axis=-1) >= nonzero * 2.0**20).any()
    # The unclamped x / s. With a power-of-two scale it never passes the grid maximum (plan.md § Decisions), so the
    # blocks that reach it stand for the kind there.
    over = np.abs(xb.astype(np.float64)) / st.s[..., None]
    kinds["value saturates after scaling"] = (over > grid[-1] if name == "fp4_e4m3" else over >= grid[-1]).any()
    midpoints = (grid[:-1] + grid[1:]) / 2
    kinds["tie at every grid midpoint"] = np.isin(midpoints, np.abs(st.q[tie].astype(np.float64))).all()
    if name == "fp8_e8m0":
        # fp32(1e-4) is not a bf16 value: its bf16 neighbours stand for it.
        kinds["amax at the floor"] = np.isin((0x38D1, 0x38D2), st.amax.view(np.uint32) >> 16).all()
        kinds["E4M3 subnormal result"] = (((codes & 0x78) == 0) & ((codes & 0x07) != 0)).any()
    else:
        kinds["amax at the floor"] = (st.amax == floor).any()
    if name == "fp4_e4m3":
        kinds["scale saturates at 448"] = (st.p >= 448).any()
        kinds["amax / 6 on an E4M3 tie"] = _at_midpoint(st.p, _E4M3_GRID).any()
        kinds["E4M3 subnormal scale"] = (st.s < 2.0**-6).any()
    return kinds


def all_cases(name: str) -> torch.Tensor:
    """The edge blocks of cases() and extra_cases(), with a few random rows of each."""
    return torch.cat([rounding.cases(name, 0), rounding.extra_cases(name, 512)])


@pytest.mark.parametrize("name", FUNCTIONS)
def test_cases_and_extra_cases_cover_every_edge_kind(name):
    kinds = edge_kinds(name, all_cases(name))
    assert [kind for kind, present in kinds.items() if not present] == []


@pytest.mark.parametrize("name", FUNCTIONS)
def test_edge_kinds_are_absent_from_blocks_of_ones(name):
    # The predicates are not vacuous. Worked by hand: s = 2^-8 (fp8_e8m0), 2^-2 (fp4_e8m0) or E4M3(1/6) = 0.171875
    # (fp4_e4m3), so x / s = 256, 4 or 5.82: no tie, no floor, no power-of-two product, no saturation.
    kinds = edge_kinds(name, torch.ones(1, 512, dtype=torch.bfloat16))
    assert [kind for kind, present in kinds.items() if present] == []


@pytest.mark.parametrize("name", FUNCTIONS)
def test_cases_put_edge_blocks_first_then_random_values(name):
    edge_rows = rounding.cases(name, 0).shape[0]
    x = rounding.cases(name, 3 * 512, seed=5)

    assert x.shape == (edge_rows + 3, 512)
    assert torch.equal(x[:edge_rows], rounding.cases(name, 0))
    magnitude = x[edge_rows:].float().abs()
    assert (magnitude >= 2.0**-40).all() and (magnitude <= 2.0**40).all()
    assert (x[edge_rows:] < 0).any() and (x[edge_rows:] > 0).any()


def test_cases_are_reproducible_by_seed():
    assert torch.equal(rounding.cases("fp8_e8m0", 1024, seed=1), rounding.cases("fp8_e8m0", 1024, seed=1))
    assert not torch.equal(rounding.cases("fp8_e8m0", 1024, seed=1), rounding.cases("fp8_e8m0", 1024, seed=2))


@pytest.mark.parametrize("default", [torch.bfloat16, torch.float64])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_cases_do_not_depend_on_the_default_dtype(name, default):
    expected = rounding.cases(name, 512)
    saved = torch.get_default_dtype()
    torch.set_default_dtype(default)  # DeepSeek's generate.py runs under a bf16 default
    try:
        got = rounding.cases(name, 512)
    finally:
        torch.set_default_dtype(saved)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


def test_cases_reject_an_unknown_name_or_a_partial_row():
    with pytest.raises(ValueError):
        rounding.cases("fp8_e4m3", 512)
    with pytest.raises(ValueError):
        rounding.cases("fp8_e8m0", 100)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_extra_cases_hold_zero_blocks_then_mixed_blocks_then_normal_and_log_uniform_values(name):
    n = 4 * 512
    x = rounding.extra_cases(name, n, seed=3)
    zero_rows = rounding.extra_cases(name, 0).shape[0]
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape == (zero_rows + 3 * n // 512, 512)
    assert torch.equal(x[:zero_rows], rounding.extra_cases(name, 0))
    block = FUNCTIONS[name]
    mixed, normal, wide = (x[zero_rows:].float().flatten()[i * n : (i + 1) * n] for i in range(3))
    # every block mixes magnitudes 2^20 to 2^40 apart, inside the bf16 normal range
    m = mixed.abs().view(-1, block)
    assert (m.max(dim=-1).values >= m.min(dim=-1).values * 2.0**20).all()
    assert (m.max(dim=-1).values < m.min(dim=-1).values * 2.0**42).all()
    assert (m >= 2.0**-126).all() and (mixed < 0).any() and (mixed > 0).any()
    # standard normal values
    assert abs(normal.mean()) < 0.1 and 0.9 < normal.std() < 1.1
    # log-uniform magnitudes over the bf16 normal range, finite
    magnitude = wide.abs()
    assert (magnitude >= 2.0**-126).all() and torch.isfinite(wide).all()
    assert (magnitude < 2.0**-100).any() and (magnitude > 2.0**100).any() and (wide < 0).any()


def test_extra_cases_put_amax_one_ulp_either_side_of_every_e4m3_scale_boundary():
    # The E4M3 scale RNE(amax / 6) changes where amax / 6 is an E4M3 midpoint; the 125 midpoints from 1.5 * 2^-9
    # up lie above the floor 6 * 2^-9, and 6 times each is a bf16 value.
    st = ref.steps("fp4_e4m3", rounding.extra_cases("fp4_e4m3", 0).float().numpy())
    amax = set((st.amax.view(np.uint32) >> 16).ravel().tolist())
    boundaries = (6 * ((_E4M3_GRID[:-1] + _E4M3_GRID[1:]) / 2)[1:]).astype(np.float32)
    assert len(boundaries) == 125 and not (boundaries.view(np.uint32) & 0xFFFF).any()
    bits = (boundaries.view(np.uint32) >> 16).tolist()
    assert [b for b in bits if b - 1 not in amax or b + 1 not in amax] == []


def test_extra_cases_are_reproducible_by_seed():
    assert torch.equal(rounding.extra_cases("fp4_e4m3", 1024, 1), rounding.extra_cases("fp4_e4m3", 1024, 1))
    assert not torch.equal(rounding.extra_cases("fp4_e4m3", 1024, 1), rounding.extra_cases("fp4_e4m3", 1024, 2))


@pytest.mark.parametrize("default", [torch.bfloat16, torch.float64])
def test_extra_cases_do_not_depend_on_the_default_dtype(default):
    expected = rounding.extra_cases("fp8_e8m0", 1024)
    saved = torch.get_default_dtype()
    torch.set_default_dtype(default)
    try:
        got = rounding.extra_cases("fp8_e8m0", 1024)
    finally:
        torch.set_default_dtype(saved)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


# Blocks near the bf16 maximum round to Inf, in REF as in kernel.py.
@pytest.mark.filterwarnings("ignore:overflow encountered in cast")
@pytest.mark.parametrize("name", FUNCTIONS)
def test_extra_cases_with_2_to_the_18_random_values_match_the_reference(name):
    assert_matches_reference(name, rounding.extra_cases(name, 2**18))


def test_extra_cases_reject_an_unknown_name_or_a_partial_row():
    with pytest.raises(ValueError):
        rounding.extra_cases("fp8_e4m3", 512)
    with pytest.raises(ValueError):
        rounding.extra_cases("fp8_e8m0", 100)
