# SPDX-License-Identifier: Apache-2.0
# Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ref/test_dump.py (Model runs the kernels); device
# ops are tested against the golden kernel sets.
import functools
import inspect

import numpy as np
import pytest
import torch

from ttiom.ref import golden, kernels, quant, rounding

from . import numpy_ref as ref
from .deepseek_src import kernel_signature

pytestmark = pytest.mark.long


def _x(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).bfloat16()


def _e8m0_bytes(scale: torch.Tensor) -> np.ndarray:
    """The E8M0 byte of a power-of-two fp32 scale 2^k: k + 127."""
    return (np.log2(scale.double().numpy()).astype(np.int64) + 127).astype(np.uint8)


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
@pytest.mark.parametrize(
    "name", ["act_quant", "fp4_act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn", "hc_split_sinkhorn"]
)
def test_signature_equals_kernel_py(name):
    params = inspect.signature(getattr(kernels, name)).parameters.values()
    assert [(p.name, p.default) for p in params] == kernel_signature(name)


def test_act_quant_with_model_py_arguments_returns_fp8_e8m0_codes_and_exponent_bytes():
    x = _x(3, 5, 256)
    _, scale, code = rounding.fp8_e8m0(x, 32)

    y, s = kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)

    assert (y.dtype, s.dtype) == (torch.float8_e4m3fn, torch.float8_e8m0fnu)
    assert y.shape == (3, 5, 256) and s.shape == (3, 5, 8)
    assert torch.equal(y.view(torch.uint8), code)
    np.testing.assert_array_equal(s.view(torch.uint8).numpy(), _e8m0_bytes(scale))


def test_act_quant_with_fp32_scales_returns_the_scales_as_they_are():
    x = _x(4, 256)
    _, scale, _ = rounding.fp8_e8m0(x, 128)

    _, s = kernels.act_quant(x, 128, "ue8m0")

    assert s.dtype == torch.float32 and torch.equal(s, scale)


def test_act_quant_in_place_leaves_fp8_e8m0_values_in_x():
    x = _x(2, 7, 512)
    y, _, _ = rounding.fp8_e8m0(x, 32)

    out = kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, True)

    assert out is x
    assert torch.equal(x.view(torch.int16), y.view(torch.int16))


def test_act_quant_needs_rounded_scales():
    with pytest.raises(NotImplementedError):
        kernels.act_quant(_x(2, 128), 128)


def test_act_quant_keeps_kernel_py_assert_on_the_block():
    with pytest.raises(AssertionError):
        kernels.act_quant(_x(2, 96), 64, "ue8m0")


@pytest.mark.parametrize(
    ("block", "scale_dtype", "reference"),
    [(32, torch.float8_e8m0fnu, rounding.fp4_e8m0), (16, torch.float8_e4m3fn, rounding.fp4_e4m3)],
)
def test_fp4_act_quant_in_place_leaves_the_rounded_values_in_x(block, scale_dtype, reference):
    x = _x(2, 3, 32, 128)
    y, _, _ = reference(x, block)

    out = kernels.fp4_act_quant(x, block, True, scale_dtype=scale_dtype)

    assert out is x
    assert torch.equal(x.view(torch.int16), y.view(torch.int16))


def test_fp4_act_quant_returns_codes_packed_low_nibble_first_and_e8m0_scales():
    x = _x(3, 128)
    _, scale, code = rounding.fp4_e8m0(x, 32)

    packed, s = kernels.fp4_act_quant(x, 32)

    assert (packed.dtype, s.dtype) == (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu)
    assert packed.shape == (3, 64) and s.shape == (3, 4)
    expected = (code[:, 0::2] | (code[:, 1::2] << 4)).numpy()
    np.testing.assert_array_equal(packed.view(torch.uint8).numpy(), expected)
    np.testing.assert_array_equal(s.view(torch.uint8).numpy(), _e8m0_bytes(scale))


def test_fp4_act_quant_with_e4m3_scales_returns_them_as_e4m3():
    x = _x(3, 128)
    _, scale, _ = rounding.fp4_e4m3(x, 16)

    _, s = kernels.fp4_act_quant(x, 16, scale_dtype=torch.float8_e4m3fn)

    assert s.dtype == torch.float8_e4m3fn
    assert torch.equal(s.float(), scale)


def test_fp4_act_quant_keeps_kernel_py_assert_on_the_scale_dtype():
    with pytest.raises(AssertionError):
        kernels.fp4_act_quant(_x(2, 64), 32, scale_dtype=torch.float32)


def test_wrappers_installed_on_rounding_see_every_call(monkeypatch):
    calls = []
    for name in ("fp8_e8m0", "fp4_e8m0", "fp4_e4m3"):
        original = getattr(rounding, name)

        def record(x, block, _name=name, _original=original):
            calls.append((_name, block))
            return _original(x, block)

        monkeypatch.setattr(rounding, name, record)

    kernels.act_quant(_x(2, 64), 32, "ue8m0", torch.float8_e8m0fnu)
    kernels.act_quant(_x(2, 64), 32, "ue8m0", torch.float8_e8m0fnu, True)
    kernels.fp4_act_quant(_x(2, 64), 32, True)
    kernels.fp4_act_quant(_x(2, 64), 16, True, scale_dtype=torch.float8_e4m3fn)
    kernels.fp4_act_quant(_x(2, 64), 32)

    assert calls == [("fp8_e8m0", 32), ("fp8_e8m0", 32), ("fp4_e8m0", 32), ("fp4_e4m3", 16), ("fp4_e8m0", 32)]


GEMM_M = (1, 32, 77)
GEMM_N, GEMM_K = 256, 5120
_FINITE_E4M3 = np.setdiff1d(np.arange(256), [0x7F, 0xFF]).astype(np.uint8)


def _bf16_ordinal(bits: np.ndarray) -> np.ndarray:
    """bf16 bit patterns as integers ordered like their values, so a difference of 1 is one ulp."""
    bits = bits.astype(np.int64) & 0xFFFF
    return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)


class GemmCase:
    """Activations from act_quant(x, 32, "ue8m0", float8_e8m0fnu) as model.py makes them, and their rounded y."""

    def __init__(self, m: int, seed: int):
        self.gen = np.random.default_rng(seed)
        x = _x(m, GEMM_K, seed=seed)
        self.a, self.a_s = kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
        self.y = kernels.act_quant(x.clone(), 32, "ue8m0", torch.float8_e8m0fnu, True)

    def exponents(self, *shape: int) -> torch.Tensor:
        return torch.from_numpy(self.gen.integers(117, 125, size=shape, dtype=np.uint8)).view(torch.float8_e8m0fnu)

    def reference(self, b_values: np.ndarray, b_scale: np.ndarray) -> np.ndarray:
        a = ref.e4m3(self.a.view(torch.uint8).numpy())
        a_scale = ref.e8m0(self.a_s.view(torch.uint8).numpy())
        return ref.block_gemm(a, a_scale, b_values, b_scale).view(np.int16)


def _assert_close_to_reference(got: list[np.ndarray], expected: list[np.ndarray]):
    """>= 99.9 % of the bf16 outputs identical over all shapes together, all within 1 ulp."""
    g, e = np.concatenate([x.ravel() for x in got]), np.concatenate([x.ravel() for x in expected])
    ulps = np.abs(_bf16_ordinal(g) - _bf16_ordinal(e))
    identical = (ulps == 0).mean()
    print(f"{identical:.4%} of {ulps.size} bf16 outputs identical")
    assert identical >= 0.999, f"{identical:.5%} identical"
    assert ulps.max() <= 1


def test_float32_matmul_precision_is_highest():
    assert torch.get_float32_matmul_precision() == "highest"


def test_fp8_gemm_matches_the_float64_block_definition():
    got, expected = [], []
    for seed, m in enumerate(GEMM_M):
        case = GemmCase(m, seed)
        codes = case.gen.choice(_FINITE_E4M3, size=(GEMM_N, GEMM_K))
        b = torch.from_numpy(codes).view(torch.float8_e4m3fn)
        b_s = case.exponents(GEMM_N // 32, GEMM_K // 32)

        c = kernels.fp8_gemm(case.a, case.a_s, b, b_s, torch.float8_e8m0fnu, block_size=32)

        assert c.dtype == torch.bfloat16 and c.shape == (m, GEMM_N)
        b_scale = ref.e8m0(b_s.view(torch.uint8).numpy())[np.arange(GEMM_N) // 32]
        got.append(c.view(torch.int16).numpy())
        expected.append(case.reference(ref.e4m3(codes), b_scale))
        assert torch.equal(c.view(torch.int16), kernels.matmul(case.y, quant.dequant_fp8(b, b_s)).view(torch.int16))
    _assert_close_to_reference(got, expected)


def test_fp4_gemm_matches_the_float64_block_definition():
    got, expected = [], []
    for seed, m in enumerate(GEMM_M):
        case = GemmCase(m, 10 + seed)
        packed = case.gen.integers(0, 256, size=(GEMM_N, GEMM_K // 2), dtype=np.uint8)
        b = torch.from_numpy(packed).view(torch.float4_e2m1fn_x2)
        b_s = case.exponents(GEMM_N, GEMM_K // 32)

        c = kernels.fp4_gemm(case.a, case.a_s, b, b_s, torch.float8_e8m0fnu, act_block_size=32)

        assert c.dtype == torch.bfloat16 and c.shape == (m, GEMM_N)
        nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(GEMM_N, GEMM_K)  # low nibble first
        got.append(c.view(torch.int16).numpy())
        expected.append(case.reference(ref.e2m1(nibbles), ref.e8m0(b_s.view(torch.uint8).numpy())))
        assert torch.equal(c.view(torch.int16), kernels.matmul(case.y, quant.dequant_fp4(b, b_s)).view(torch.int16))
    _assert_close_to_reference(got, expected)


def test_gemms_keep_leading_dims_and_accept_fp32_scales():
    x = _x(2, 3, 256)
    a, a_s = kernels.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu)
    a_f32 = kernels.act_quant(x, 32, "ue8m0")[1]
    gen = torch.Generator().manual_seed(1)
    b8 = torch.randint(0, 0x7E, (64, 256), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn)
    b8_s = torch.full((2, 8), 120, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    b4 = torch.randint(0, 256, (64, 128), generator=gen, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    b4_s = torch.full((64, 8), 121, dtype=torch.uint8).view(torch.float8_e8m0fnu)

    c8 = kernels.fp8_gemm(a, a_s, b8, b8_s, torch.float8_e8m0fnu, 32)
    c4 = kernels.fp4_gemm(a, a_s, b4, b4_s, torch.float8_e8m0fnu, 32)

    assert c8.shape == c4.shape == (2, 3, 64)
    assert torch.equal(kernels.fp8_gemm(a, a_f32, b8, quant.e8m0_to_float(b8_s), block_size=32), c8)
    assert torch.equal(kernels.fp4_gemm(a, a_f32, b4, quant.e8m0_to_float(b4_s), act_block_size=32), c4)


def test_gemms_keep_kernel_py_asserts_on_the_scale_shapes():
    a, a_s = kernels.act_quant(_x(4, 256), 32, "ue8m0", torch.float8_e8m0fnu)
    b8 = torch.zeros(64, 256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    b4 = torch.zeros(64, 128, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    with pytest.raises(AssertionError):
        kernels.fp8_gemm(a, a_s, b8, torch.zeros(2, 4, dtype=torch.float8_e8m0fnu), block_size=32)
    with pytest.raises(AssertionError):
        kernels.fp4_gemm(a, a_s, b4, torch.zeros(64, 4, dtype=torch.float8_e8m0fnu), act_block_size=32)


def test_matmul_takes_bf16_operands_to_a_bf16_product():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.bfloat16)

    c = kernels.matmul(a, b)

    assert c.dtype == torch.bfloat16
    assert c.tolist() == [[1.0, 2.0, 3.0], [3.0, 4.0, 7.0]]


def test_matmul_rounds_fp32_operands_once_after_the_fp32_sum():
    # (1 + 2^-8) + 2^-8 = 1 + 2^-7 in fp32, a bf16 value. Rounding 1 + 2^-8 to bf16 first (a tie, to even: 1)
    # would give 1 + 2^-8, another tie, rounded to 1.
    a = torch.ones(1, 1, 2)
    b = torch.tensor([[1 + 2**-8, 2**-8]])

    c = kernels.matmul(a, b)

    assert c.dtype == torch.bfloat16 and c.shape == (1, 1, 1)
    assert c.item() == 1 + 2**-7


ATTN = {"b": 2, "m": 4, "h": 64, "d": 512, "k": 640, "n": 1024}


def _bf16_numpy(t: torch.Tensor) -> np.ndarray:
    return t.float().numpy()


class AttnCase:
    """q and kv ~ N(0, 1) in bf16; about 20 % of the indices -1, and one row of only -1; sink values near the row
    maxima of the scores, so the sink takes a visible share of the denominator."""

    def __init__(self, seed: int = 0):
        b, m, h, d, k, n = (ATTN[c] for c in "bmhdkn")
        gen = torch.Generator().manual_seed(seed)
        self.q = torch.randn(b, m, h, d, generator=gen).bfloat16()
        self.kv = torch.randn(b, n, d, generator=gen).bfloat16()
        idx = torch.stack([torch.randperm(n, generator=gen)[:k] for _ in range(b * m)]).view(b, m, k)
        idx[torch.rand(b, m, k, generator=gen) < 0.2] = -1
        idx[1, 2] = -1
        self.idx = idx.int()
        self.scale = d**-0.5
        self.sink = torch.from_numpy(self._row_maxima() + np.random.default_rng(seed).standard_normal(h)).float()

    def _row_maxima(self) -> np.ndarray:
        q, kv = _bf16_numpy(self.q).astype(np.float64), _bf16_numpy(self.kv).astype(np.float64)
        maxima = []
        for i in range(ATTN["b"]):
            for j in range(ATTN["m"]):
                valid = self.idx[i, j][self.idx[i, j] != -1].numpy()
                if len(valid):
                    maxima.append((q[i, j] @ kv[i, valid].T * self.scale).max(axis=-1))
        return np.mean(maxima, axis=0)

    def run(self, q=None, idx=None):
        q = self.q if q is None else q
        idx = self.idx if idx is None else idx
        return kernels.sparse_attn(q, self.kv, self.sink, idx, self.scale)

    def _args(self):
        return _bf16_numpy(self.q), _bf16_numpy(self.kv), self.sink.numpy(), self.idx.numpy(), self.scale

    def reference(self, round_p: bool = False) -> np.ndarray:
        return ref.sparse_attn(*self._args(), round_p=round_p)

    @functools.cached_property
    def tiled_reference(self) -> torch.Tensor:
        """The float64 tiled reference, rounded fp64 -> fp32 -> bf16 like the kernel's output."""
        return _as_bf16(ref.sparse_attn_online(*self._args()))


def _as_bf16(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x.astype(np.float32)).bfloat16()


@pytest.fixture(scope="module")
def attn():
    return AttnCase()


def test_sparse_attn_matches_a_float64_softmax_with_the_sink(attn):
    o = attn.run()

    assert o.dtype == torch.bfloat16 and o.shape == attn.q.shape
    expected = attn.reference()
    rel_l2 = np.linalg.norm(o.double().numpy() - expected) / np.linalg.norm(expected)
    assert rel_l2 <= 3e-3


def test_sparse_attn_matches_the_tiled_float64_reference(attn):
    o = attn.run()

    want = attn.tiled_reference
    assert golden.identical_fraction(o, want) >= 0.99
    assert golden.rel_l2(o, want) <= 1e-4


@pytest.mark.parametrize("round_p", [False, True], ids=["p_not_rounded", "p_rounded_against_the_row_max"])
def test_the_tiled_reference_tells_apart_where_p_is_rounded(attn, round_p):
    # A plain softmax differs from the kernel only in where P is rounded; the 1e-4 bound above must see it.
    wrong = _as_bf16(attn.reference(round_p=round_p))

    assert golden.rel_l2(wrong, attn.tiled_reference) > 5e-4


def test_sparse_attn_gives_exact_zeros_for_a_row_of_only_minus_one(attn):
    o = attn.run()

    assert (attn.idx[1, 2] == -1).all()
    assert torch.equal(o[1, 2].view(torch.int16), torch.zeros_like(o[1, 2].view(torch.int16)))


def test_sparse_attn_rows_do_not_depend_on_the_query_chunk(attn):
    full = attn.run()

    for lo, hi in ((0, 2), (2, 3), (3, 4)):
        part = attn.run(attn.q[:, lo:hi], attn.idx[:, lo:hi])
        assert torch.equal(part.view(torch.int16), full[:, lo:hi].view(torch.int16))


@pytest.mark.parametrize("bad", [ATTN["n"], -2])
def test_sparse_attn_rejects_an_index_outside_minus_one_to_n(attn, bad):
    idx = attn.idx.clone()
    idx[0, 1, 5] = bad
    with pytest.raises(IndexError):
        attn.run(idx=idx)


def test_hc_split_sinkhorn_matches_float64():
    b, s, hc = 2, 16, 4
    gen = torch.Generator().manual_seed(4)
    mixes = torch.randn(b, s, (2 + hc) * hc, generator=gen)
    hc_scale = torch.rand(3, generator=gen) * 2
    hc_base = torch.randn((2 + hc) * hc, generator=gen)

    pre, post, comb = kernels.hc_split_sinkhorn(mixes, hc_scale, hc_base, hc, 20, 1e-6)

    assert (pre.shape, post.shape, comb.shape) == ((b, s, hc), (b, s, hc), (b, s, hc, hc))
    assert pre.dtype == post.dtype == comb.dtype == torch.float32
    expected = ref.hc_split_sinkhorn(mixes.numpy(), hc_scale.numpy(), hc_base.numpy(), hc, 20, 1e-6)
    for got, want in zip((pre, post, comb), expected, strict=True):
        assert np.abs(got.double().numpy() - want).max() <= 1e-6
