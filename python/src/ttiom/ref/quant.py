# SPDX-License-Identifier: Apache-2.0
# Port of DeepSeek-V4.1-Flash-1017 inference/convert.py, MIT,
#   sha256 035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76.
# Adapts TileKernels tile_kernels/torch/cast.py (c1cf914a82e6901c679445f872051ce44ac2cc63), MIT.
# See THIRD_PARTY_NOTICES.md.
"""Exact decoding of the checkpoint's FP8 (E4M3), FP4 (E2M1) and E8M0 formats."""

import torch

# convert.py L13-15: E2M1 codes 0-15; code 8 decodes to +0.
FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32
)


def _bytes(x: torch.Tensor, allowed: tuple[torch.dtype, ...]) -> torch.Tensor:
    if x.dtype not in allowed:
        raise TypeError(f"expected one of {allowed}, got {x.dtype}")
    return x.view(torch.uint8)


def unpack_fp4(p: torch.Tensor) -> torch.Tensor:
    """[..., K/2] packed E2M1 (int8, u8 or float4_e2m1fn_x2) -> fp32 [..., K], low nibble first (convert.py L31-34)."""
    b = _bytes(p, (torch.uint8, torch.int8, torch.float4_e2m1fn_x2))
    codes = torch.stack([b & 0x0F, b >> 4], dim=-1).flatten(-2)
    return FP4_TABLE[codes.long()]


def pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    """u8 E2M1 codes [..., K] -> u8 [..., K/2], the inverse of unpack_fp4: low nibble first."""
    if codes.dtype != torch.uint8:
        raise TypeError(f"expected uint8 codes, got {codes.dtype}")
    if (codes > 0x0F).any():
        raise ValueError("E2M1 codes must be below 16")
    pairs = codes.unflatten(-1, (-1, 2))
    return pairs[..., 0] | (pairs[..., 1] << 4)


def e8m0_to_float(s: torch.Tensor) -> torch.Tensor:
    """E8M0 (float8_e8m0fnu or u8) -> fp32, exact: byte e -> 2^(e - 127), 255 -> NaN."""
    return _bytes(s, (torch.uint8, torch.float8_e8m0fnu)).view(torch.float8_e8m0fnu).float()


def e4m3_to_float(x: torch.Tensor) -> torch.Tensor:
    """E4M3 (float8_e4m3fn, u8 or int8) -> fp32, exact."""
    return _bytes(x, (torch.uint8, torch.int8, torch.float8_e4m3fn)).view(torch.float8_e4m3fn).float()


def _scale_to_float(s: torch.Tensor) -> torch.Tensor:
    """A block scale as fp32: E8M0 (float8_e8m0fnu or u8) decoded, fp32 as is."""
    return s if s.dtype == torch.float32 else e8m0_to_float(s)


def _expand_scale(s: torch.Tensor, shape: torch.Size, block: tuple[int, int]) -> torch.Tensor:
    """Block scales [..., ceil(R/br), ceil(C/bc)] as fp32 [..., R, C], the partial last blocks cropped."""
    (br, bc), (r, c) = block, shape[-2:]
    if s.shape != (*shape[:-2], -(-r // br), -(-c // bc)):
        raise ValueError(f"scale shape {tuple(s.shape)} does not match {tuple(shape)} in blocks of {block}")
    s = _scale_to_float(s)
    return s.repeat_interleave(br, dim=-2).repeat_interleave(bc, dim=-1)[..., :r, :c]


def _dequant_fp8_float(w: torch.Tensor, scale: torch.Tensor, block: tuple[int, int] = (32, 32)) -> torch.Tensor:
    v = e4m3_to_float(w)
    return v * _expand_scale(scale, v.shape, block)


def _dequant_fp4_float(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    v = unpack_fp4(w)
    return v * _expand_scale(scale.unsqueeze(-2), v.unsqueeze(-2).shape, (1, 32)).squeeze(-2)


def dequant_fp8(w: torch.Tensor, scale: torch.Tensor, block: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """w [..., R, C] E4M3 times its E8M0 scale per block [..., ceil(R/br), ceil(C/bc)] -> bf16, exact."""
    return _dequant_fp8_float(w, scale, block).bfloat16()


def dequant_fp4(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """w [..., R, C/2] packed E2M1 times its E8M0 scale per 32 along C [..., R, ceil(C/32)] -> bf16 [..., R, C].

    Exact, like dequant_fp8.
    """
    return _dequant_fp4_float(w, scale).bfloat16()
