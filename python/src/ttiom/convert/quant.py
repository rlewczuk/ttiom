# SPDX-License-Identifier: Apache-2.0
"""numpy decoders of the checkpoint's FP8 (E4M3), FP4 (E2M1) and E8M0 bytes to float32, bit-exact with
ttiom.ref.quant (torch). Each format is a 256-entry table built from its bit layout and applied by indexing."""

import numpy as np


def _e4m3_table() -> np.ndarray:
    """Sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 is subnormal; 0x7F and 0xFF are NaN."""
    code = np.arange(256)
    sign = np.where(code & 0x80, -1.0, 1.0)
    exp, man = (code >> 3) & 0x0F, code & 0x07
    value = np.where(exp == 0, np.ldexp(man / 8, -6), np.ldexp(1 + man / 8, exp - 7))
    table = (sign * value).astype(np.float32)
    table[[0x7F, 0xFF]] = np.nan
    return table


def _e8m0_table() -> np.ndarray:
    """Byte e is 2^(e - 127), exact in fp32 (e = 0 is the subnormal 2^-127); 0xFF is NaN."""
    return np.append(np.ldexp(1.0, np.arange(255) - 127), np.nan).astype(np.float32)


# convert.py L13-15: E2M1 codes 0-15; code 8 decodes to +0 (plan.md decision 1).
_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)

E4M3 = _e4m3_table()
E8M0 = _e8m0_table()
FP4 = np.stack([_E2M1[np.arange(256) & 0x0F], _E2M1[np.arange(256) >> 4]], axis=-1)  # [byte] -> (low, high nibble)


def _bytes(x: np.ndarray) -> np.ndarray:
    if x.dtype not in (np.uint8, np.int8):
        raise TypeError(f"expected uint8 or int8 codes, got {x.dtype}")
    return x.view(np.uint8)


def e4m3_to_f32(x: np.ndarray) -> np.ndarray:
    return E4M3[_bytes(x)]


def e8m0_to_f32(x: np.ndarray) -> np.ndarray:
    return E8M0[_bytes(x)]


def fp4_to_f32(x: np.ndarray) -> np.ndarray:
    """[..., K/2] packed bytes -> [..., K], low nibble first."""
    b = _bytes(x)
    return FP4[b].reshape(*b.shape[:-1], -1)


def _expand_scale(scale: np.ndarray, shape: tuple[int, ...], block: tuple[int, int]) -> np.ndarray:
    """E8M0 block scales [..., ceil(R/br), ceil(C/bc)] as fp32 [..., R, C], the partial last blocks cropped."""
    (br, bc), (r, c) = block, shape[-2:]
    want = (*shape[:-2], -(-r // br), -(-c // bc))
    s = e8m0_to_f32(scale)
    if s.shape != want:
        raise ValueError(f"scale shape {s.shape} does not match {shape} in blocks of {block}: expected {want}")
    return s.repeat(br, axis=-2).repeat(bc, axis=-1)[..., :r, :c]


def dequant_fp8(w: np.ndarray, scale: np.ndarray, block: tuple[int, int] = (32, 32)) -> np.ndarray:
    """w [..., R, C] E4M3 times its E8M0 scale per block [..., ceil(R/br), ceil(C/bc)] -> fp32 [..., R, C]."""
    v = e4m3_to_f32(w)
    return v * _expand_scale(scale, v.shape, block)


def dequant_fp4(w: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """w [..., R, C/2] packed E2M1 times its E8M0 scale per 32 along C [..., R, C/32] -> fp32 [..., R, C]."""
    v = fp4_to_f32(w)
    return v * _expand_scale(scale[..., None, :], v[..., None, :].shape, (1, 32))[..., 0, :]
