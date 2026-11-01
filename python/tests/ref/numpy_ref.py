# SPDX-License-Identifier: Apache-2.0
"""The test reference: kernel.py's formulas transcribed in float64/float32 numpy.

It imports nothing from ttiom.ref and shares no code with its sources; the format casts come from ml_dtypes.
"""

from typing import NamedTuple

import ml_dtypes
import numpy as np


def e4m3(codes: np.ndarray) -> np.ndarray:
    """E4M3 bytes as float64."""
    return np.asarray(codes, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float64)


def e2m1(nibbles: np.ndarray) -> np.ndarray:
    """E2M1 codes (one per byte, low 4 bits) as float64."""
    return np.asarray(nibbles, dtype=np.uint8).view(ml_dtypes.float4_e2m1fn).astype(np.float64)


def e8m0(exponents: np.ndarray) -> np.ndarray:
    """E8M0 bytes as float64: 2^(e - 127), 255 is NaN."""
    return np.asarray(exponents, dtype=np.uint8).view(ml_dtypes.float8_e8m0fnu).astype(np.float64)


# kernel.py L40-204. Python floats in kernel.py become fp32 constants in tilelang.
BLOCK = {"fp8_e8m0": 32, "fp4_e8m0": 32, "fp4_e4m3": 16}
FLOOR = {"fp8_e8m0": np.float32(1e-4), "fp4_e8m0": np.float32(6 * 2.0**-126), "fp4_e4m3": np.float32(6 * 2.0**-9)}
_F32_INV448 = np.float32(1 / 448)
_F32_INV6 = np.float32(1 / 6)


class Steps(NamedTuple):
    amax: np.ndarray  # fp32 [..., blocks]: the block maximum before the floor
    p: np.ndarray  # fp32 [..., blocks]: amax * fp32(1/448) or amax * fp32(1/6), or amax / 6 for fp4_e4m3
    s: np.ndarray  # float64 [..., blocks]: the scale
    q: np.ndarray  # [..., blocks, block]: x / s clamped, before the cast
    code: np.ndarray  # ml_dtypes float8_e4m3fn or float4_e2m1fn [..., blocks, block]


def _pow2_at_least(p: np.ndarray) -> np.ndarray:
    """2^ceil(log2 p) in float64 for positive normal fp32 p (the floors keep p normal)."""
    assert (p >= np.float32(2.0**-126)).all()
    mantissa, exponent = np.frexp(p.astype(np.float64))  # p = mantissa * 2^exponent, mantissa in [0.5, 1)
    return np.ldexp(1.0, np.where(mantissa == 0.5, exponent - 1, exponent))


def steps(name: str, x: np.ndarray, block: int | None = None) -> Steps:
    """The intermediate values of rounding x (exact bf16 values, [..., N]) by the function name."""
    block = block or BLOCK[name]
    x = np.asarray(x, dtype=np.float32)
    xb = x.reshape(*x.shape[:-1], x.shape[-1] // block, block)
    amax = np.abs(xb).max(axis=-1)
    floored = np.maximum(amax, FLOOR[name])
    if name == "fp8_e8m0":
        p = floored * _F32_INV448  # fp32 product
        s = _pow2_at_least(p)
        q = np.clip(xb / s[..., None], -448, 448)  # exact: s is a power of two
        code = q.astype(ml_dtypes.float8_e4m3fn)
    elif name == "fp4_e8m0":
        p = floored * _F32_INV6  # fp32 product
        s = _pow2_at_least(p)
        q = np.clip(xb / s[..., None], -6, 6)  # exact: s is a power of two
        code = q.astype(ml_dtypes.float4_e2m1fn)
    else:
        p = floored / np.float32(6)  # fp32 division
        s = np.minimum(p, np.float32(448)).astype(ml_dtypes.float8_e4m3fn).astype(np.float64)  # satfinite
        q = np.clip(xb / s.astype(np.float32)[..., None], np.float32(-6), np.float32(6))  # fp32 division
        assert q.dtype == np.float32
        code = q.astype(ml_dtypes.float4_e2m1fn)
    assert p.dtype == np.float32
    return Steps(amax, p, s, q, code)


def _round(name: str, x: np.ndarray, block: int | None):
    st = steps(name, x, block)
    y = (st.code.astype(np.float64) * st.s[..., None]).astype(ml_dtypes.bfloat16)  # exact
    shape = np.shape(x)
    return y.reshape(shape), st.s.astype(np.float32), st.code.view(np.uint8).reshape(shape)


def fp8_e8m0(x: np.ndarray, block: int = 32):
    """(y bf16, scale fp32, E4M3 code u8) of kernel.py's act_quant with round_scale."""
    return _round("fp8_e8m0", x, block)


def fp4_e8m0(x: np.ndarray, block: int = 32):
    """(y bf16, scale fp32, E2M1 code u8) of kernel.py's fp4_act_quant with E8M0 scales."""
    return _round("fp4_e8m0", x, block)


def fp4_e4m3(x: np.ndarray, block: int = 16):
    """(y bf16, scale fp32, E2M1 code u8) of kernel.py's fp4_act_quant with E4M3 scales."""
    return _round("fp4_e4m3", x, block)


def block_gemm(a: np.ndarray, a_scale: np.ndarray, b: np.ndarray, b_scale: np.ndarray, block: int = 32) -> np.ndarray:
    """kernel.py L252-269 (fp8_gemm) and L535-553 (fp4_gemm) in float64, rounded to fp32 then bf16 as the kernel's
    fp32 accumulator is: C[m, n] = sum over K blocks kb of (a[m, kb] . b[n, kb]) * a_scale[m, kb] * b_scale[n, kb].

    a [M, K] and b [N, K] are decoded codes; a_scale [M, K / block] and b_scale [N, K / block] (per row of b)."""
    m, k = a.shape
    n = b.shape[0]
    a_blocks = a.reshape(m, k // block, block).transpose(1, 0, 2)  # [kb, M, block]
    b_blocks = b.reshape(n, k // block, block).transpose(1, 2, 0)  # [kb, block, N]
    partial = np.matmul(a_blocks, b_blocks)  # [kb, M, N]
    c = (partial * a_scale.T[:, :, None] * b_scale.T[:, None, :]).sum(axis=0)
    return c.astype(np.float32).astype(ml_dtypes.bfloat16)


def _bf16(x: np.ndarray) -> np.ndarray:
    return x.astype(ml_dtypes.bfloat16).astype(np.float64)


def sparse_attn(
    q: np.ndarray, kv: np.ndarray, sink: np.ndarray, idx: np.ndarray, scale: float, round_p: bool = False
) -> np.ndarray:
    """kernel.py L310-403 in float64, row by row: softmax over the valid indices (-1 skips one) with exp(sink - max)
    in the denominator. q [b, m, h, d], kv [b, n, d], sink [h], idx [b, m, k]; a row with no valid index gives 0.
    round_p rounds P, taken against the row maximum, to bf16 before P.V; the denominator sums the unrounded P."""
    b, m, h, d = q.shape
    out = np.zeros((b, m, h, d))
    for i in range(b):
        for j in range(m):
            keys = kv[i, idx[i, j][idx[i, j] != -1]].astype(np.float64)  # [k, d]
            if len(keys) == 0:
                continue
            s = q[i, j].astype(np.float64) @ keys.T * scale  # [h, k]
            top = s.max(axis=-1, keepdims=True)
            p = np.exp(s - top)
            numerator = (_bf16(p) if round_p else p) @ keys
            out[i, j] = numerator / (p.sum(axis=-1, keepdims=True) + np.exp(sink.astype(np.float64)[:, None] - top))
    return out


def sparse_attn_online(
    q: np.ndarray, kv: np.ndarray, sink: np.ndarray, idx: np.ndarray, scale: float, block: int = 64
) -> np.ndarray:
    """kernel.py L350-388 in float64, row by row: the online softmax over tiles of `block` indices (top-k padded
    with -1), with a running maximum from -1e30, and P rounded to bf16 against the running maximum before P.V.
    Arguments and the zero row as sparse_attn."""
    b, m, h, d = q.shape
    k = idx.shape[-1]
    idx = np.concatenate([idx, np.full((b, m, -k % block), -1, dtype=idx.dtype)], axis=-1)
    out = np.zeros((b, m, h, d))
    for i in range(b):
        for j in range(m):
            if (idx[i, j] == -1).all():
                continue
            top, total, acc = np.full(h, -1e30), np.zeros(h), np.zeros((h, d))
            for t in range(0, idx.shape[-1], block):
                tile = idx[i, j, t : t + block]
                keys = np.where((tile != -1)[:, None], kv[i, tile].astype(np.float64), 0.0)  # [block, d]
                s = np.where(tile != -1, q[i, j].astype(np.float64) @ keys.T, -np.inf) * scale  # [h, block]
                prev, top = top, np.maximum(top, s.max(axis=-1))
                alpha = np.exp(prev - top)
                p = np.exp(s - top[:, None])
                total = total * alpha + p.sum(axis=-1)
                acc = acc * alpha[:, None] + _bf16(p) @ keys
            out[i, j] = acc / (total + np.exp(sink.astype(np.float64) - top))[:, None]
    return out


def hc_split_sinkhorn(mixes: np.ndarray, hc_scale: np.ndarray, hc_base: np.ndarray, hc: int, iters: int, eps: float):
    """kernel.py L426-460 in float64: (pre [..., hc], post [..., hc], comb [..., hc, hc])."""
    x = mixes.astype(np.float64)
    scale, base = hc_scale.astype(np.float64), hc_base.astype(np.float64)
    sigmoid = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    pre = sigmoid(x[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * sigmoid(x[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (x[..., 2 * hc :] * scale[2] + base[2 * hc :]).reshape(*x.shape[:-1], hc, hc)
    comb = np.exp(comb - comb.max(axis=-1, keepdims=True))
    comb = comb / comb.sum(axis=-1, keepdims=True) + eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    return pre, post, comb


def dequant_fp8(codes: np.ndarray, scale_bytes: np.ndarray, block: tuple[int, int]) -> np.ndarray:
    """E4M3 bytes [r, c] times E8M0 scale bytes per block [ceil(r/br), ceil(c/bc)], as float64 [r, c]."""
    (br, bc), (r, c) = block, codes.shape
    scale = np.repeat(np.repeat(e8m0(scale_bytes), br, axis=0), bc, axis=1)[:r, :c]
    return e4m3(codes) * scale


def dequant_fp4(packed: np.ndarray, scale_bytes: np.ndarray, table) -> np.ndarray:
    """Packed E2M1 bytes [r, c/2], low nibble first, through `table` (16 floats), times E8M0 scale bytes per 32 along
    c [r, c/32], as float64 [r, c]."""
    nibbles = np.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(packed.shape[0], -1)
    return np.asarray(table, dtype=np.float64)[nibbles] * np.repeat(e8m0(scale_bytes), 32, axis=1)
