# SPDX-License-Identifier: Apache-2.0
# Port of DeepSeek-V4.1-Flash-1017 inference/kernel.py, MIT,
#   sha256 1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455.
# Adapts TileKernels tile_kernels/torch/cast.py (c1cf914a82e6901c679445f872051ce44ac2cc63), MIT.
# See THIRD_PARTY_NOTICES.md.
"""The official activation rounding of kernel.py's act_quant and fp4_act_quant, in IEEE fp32.

Each function takes bf16 x [..., N] and returns (y, scale, code): the rounded values y = code * scale in bf16
(exact), the fp32 scale per block [..., N / block], and the u8 code [..., N] (E4M3 byte, or E2M1 nibble in the
low 4 bits). This is the definition that 002-ENGINE/ROUNDING matches bit for bit. NaN and Inf inputs are undefined.
"""

import torch

# kernel.py's Python float constants become fp32 in tilelang.
_INV448 = torch.tensor(1 / 448, dtype=torch.float32)
_INV6 = torch.tensor(1 / 6, dtype=torch.float32)
_FLOOR_FP8_E8M0 = torch.tensor(1e-4, dtype=torch.float32)
_FLOOR_FP4_E8M0 = torch.tensor(6 * 2**-126, dtype=torch.float32)
_FLOOR_FP4_E4M3 = torch.tensor(6 * 2**-9, dtype=torch.float32)
_SIX = torch.tensor(6.0, dtype=torch.float32)
_E4M3_MAX = 448.0
_E2M1_MAX = 6.0
# E2M1 code -> value; code 8 is -0 (convert.py's table has +0 there), so y keeps the sign of zero.
_E2M1_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32
)


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """bf16 [..., N] -> fp32 [..., N / block, block]."""
    if x.dtype != torch.bfloat16:
        raise TypeError(f"expected a bfloat16 input, got {x.dtype}")
    if x.shape[-1] % block != 0:
        raise ValueError(f"last dimension {x.shape[-1]} is not a multiple of the block {block}")
    return x.float().unflatten(-1, (-1, block))


def _amax(xb: torch.Tensor, floor: torch.Tensor) -> torch.Tensor:
    return torch.maximum(xb.abs().amax(dim=-1), floor)


def _pow2_ceil(p: torch.Tensor) -> torch.Tensor:
    """fast_pow2(fast_log2_ceil(p)) of kernel.py L22-33 on fp32 bits: a subnormal p gives 2^-126."""
    bits = p.view(torch.int32)
    k = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((k + 127) << 23).view(torch.float32)


def _e4m3_codes(q: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes of clamped fp32 q, rounded to nearest even with the sign of zero kept (TileKernels cast.py
    L268-270). The clamp keeps torch's cast away from overflow, whose result has changed across versions."""
    return q.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def _e2m1_codes(q: torch.Tensor) -> torch.Tensor:
    """E2M1 nibbles of fp32 q, round to nearest even, sign bit 8 (TileKernels cast.py L316-325
    convert_to_e2m1_bits, which also clamps at 6)."""
    # Assumption (unverifiable without CUDA): tilelang's FP4 cast rounds to nearest even. TileKernels' tests
    # match their tilelang FP4 casts bit for bit against this function.
    magnitude = torch.nan_to_num(q.abs(), nan=_E2M1_MAX, posinf=_E2M1_MAX).clamp(max=_E2M1_MAX)
    code = torch.where(
        magnitude < 2,
        (magnitude * 2).round(),
        torch.where(magnitude < 4, magnitude.round() + 2, (magnitude * 0.5).round() + 4),
    ).to(torch.uint8)
    return code | (torch.signbit(q).to(torch.uint8) * 8)


def _quotient(xb: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    # Assumption (unverifiable without CUDA): x / s is IEEE fp32 division. Exact for power-of-two scales.
    return xb / s.unsqueeze(-1)


def _result(xshape: torch.Size, values: torch.Tensor, s: torch.Tensor, code: torch.Tensor):
    y = (values * s.unsqueeze(-1)).bfloat16()  # exact: a code times its scale fits bf16
    return y.reshape(xshape), s, code.reshape(xshape)


def fp8_e8m0(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """act_quant with scale_fmt (kernel.py L40-124): amax >= 1e-4, s = 2^ceil(log2(amax * fp32(1/448))),
    code = E4M3(clamp(x / s, +-448))."""
    xb = _blocks(x, block)
    s = _pow2_ceil(_amax(xb, _FLOOR_FP8_E8M0) * _INV448)
    code = _e4m3_codes(_quotient(xb, s))
    return _result(x.shape, code.view(torch.float8_e4m3fn).float(), s, code)


def fp4_e8m0(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp4_act_quant with E8M0 scales (kernel.py L127-204): amax >= 6 * 2^-126,
    s = 2^ceil(log2(amax * fp32(1/6))), code = E2M1(clamp(x / s, +-6))."""
    xb = _blocks(x, block)
    s = _pow2_ceil(_amax(xb, _FLOOR_FP4_E8M0) * _INV6)
    code = _e2m1_codes(_quotient(xb, s))
    return _result(x.shape, _E2M1_VALUES[code.long()], s, code)


def fp4_e4m3(x: torch.Tensor, block: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp4_act_quant with E4M3 scales (kernel.py L127-204): amax >= 6 * 2^-9, s = E4M3(amax / 6),
    code = E2M1(clamp(x / s, +-6))."""
    xb = _blocks(x, block)
    # Assumption (unverifiable without CUDA): the E4M3 conversion of the scale saturates at 448, as CUDA's
    # __nv_fp8_e4m3 does (satfinite). TileKernels' tests state that tilelang's FP8 cast saturates.
    s = _e4m3_codes(_amax(xb, _FLOOR_FP4_E4M3) / _SIX).view(torch.float8_e4m3fn).float()
    code = _e2m1_codes(_quotient(xb, s))
    return _result(x.shape, _E2M1_VALUES[code.long()], s, code)


# rounding.cases: the edge cases of the Issue's acceptance.md, then random values. No source builds such cases.
_BLOCK = {"fp8_e8m0": 32, "fp4_e8m0": 32, "fp4_e4m3": 16}
_ROW = 512
_E4M3_GRID = torch.arange(0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()  # 0 ... 448, ascending
_E2M1_GRID = _E2M1_VALUES[:8]
_BF16_MAX = torch.finfo(torch.bfloat16).max
# The edge blocks name their dtype: torch's default dtype (bf16 under DeepSeek's generate.py) must not change them.
_F32 = torch.float32


def _midpoints(grid: torch.Tensor) -> torch.Tensor:
    return (grid[:-1] + grid[1:]) / 2


def _signed(v: torch.Tensor) -> torch.Tensor:
    return torch.cat([v, -v])


def _ulp_neighbours(v: torch.Tensor) -> torch.Tensor:
    """The bf16 values one ulp below and one ulp above the positive bf16 values v."""
    bits = v.bfloat16().view(torch.int16)
    return torch.cat([(bits - 1).view(torch.bfloat16), (bits + 1).view(torch.bfloat16)]).float()


def _amax_blocks(amax: torch.Tensor, block: int) -> torch.Tensor:
    """One block per amax value a: +-a (alternating), then a times fixed fractions in [-1, 1], in bf16."""
    a = amax.float().unsqueeze(-1)
    sign = 1 - 2 * (torch.arange(len(amax)) % 2).unsqueeze(-1)
    fill = (a * torch.linspace(-1, 1, block - 1, dtype=_F32)).bfloat16().float()  # |fill| <= a
    return torch.cat([a * sign, fill], dim=-1)


def _value_blocks(amax: float, values: torch.Tensor, block: int) -> torch.Tensor:
    """Blocks of amax followed by block - 1 of the values each (|values| < amax), zero-padded."""
    n = -(-len(values) // (block - 1))
    padded = torch.zeros(n * (block - 1), dtype=_F32)
    padded[: len(values)] = values
    return torch.cat([torch.full((n, 1), amax, dtype=_F32), padded.view(n, block - 1)], dim=-1)


def _edge_blocks(name: str) -> torch.Tensor:
    """fp32 [blocks, block] of exact bf16 values."""
    block = _BLOCK[name]
    blocks = [torch.zeros(1, block, dtype=_F32), torch.full((1, block), -0.0, dtype=_F32)]
    pow2 = torch.exp2
    if name == "fp8_e8m0":
        # amax * fp32(1/448) is exactly 2^k for amax = 448 * 2^k; amax >= 1e-4 from k = -22.
        products = 448 * pow2(torch.arange(-22.0, 120.0, dtype=_F32))
        # fp32(1e-4) is not a bf16 value: its bf16 neighbours 0x38D1 (below) and 0x38D2 (above) stand for it.
        floor = torch.tensor([0x38D1, 0x38D2], dtype=torch.int16).view(torch.bfloat16).float()
        below = torch.tensor([2**-20, 3 * 2**-130, 2**-133], dtype=_F32)
        for s in (1.0, 2.0**-20, 2.0**60):  # E4M3 ties at s * midpoint, both directions, both signs
            blocks.append(_value_blocks(448 * s, _signed(_midpoints(_E4M3_GRID)) * s, block))
        # s = 1: E4M3 subnormal results, and negative values that round to -0.
        negative = torch.tensor([-(2**-11), -(2**-12), -(2**-20)], dtype=_F32)
        small = torch.cat([_signed(torch.arange(1.0, 17.0, dtype=_F32) * 2**-10), negative])
        blocks.append(_value_blocks(448.0, small, block))
        others = torch.cat([floor, below])
    elif name == "fp4_e8m0":
        # amax * fp32(1/6) = 2^k; 6 * 2^-126 is the floor
        products = 6 * pow2(torch.arange(-126.0, 126.0, dtype=_F32))
        for s in (1.0, 2.0**-100, 2.0**100):  # E2M1 ties
            blocks.append(_value_blocks(6 * s, _signed(_midpoints(_E2M1_GRID)) * s, block))
        blocks.append(_value_blocks(6.0, torch.tensor([-0.1, -0.25, -(2**-20)], dtype=_F32), block))  # negative to -0
        # the floor and below it
        others = torch.tensor([6 * 2**-126, 3 * 2**-126, 2**-130, 2**-133], dtype=_F32)
    else:
        # amax / 6 = 2^k up to 256; 6 * 2^-9 is the floor
        products = 6 * pow2(torch.arange(-9.0, 9.0, dtype=_F32))
        # E2M1 ties at s * midpoint, for power-of-two and other E4M3 scales s = amax / 6.
        for s in (1.0, 1.125, 0.8125, 104.0):
            blocks.append(_value_blocks(6 * s, _signed(_midpoints(_E2M1_GRID)) * s, block))
        blocks.append(_value_blocks(6.0, torch.tensor([-0.1, -0.25], dtype=_F32), block))  # negative to -0
        others = torch.cat(
            [
                torch.tensor([6 * 2**-9, 3 * 2**-9, 2**-20, 2**-133], dtype=_F32),  # the floor and below it
                # amax / 6 >= 448: the scale saturates
                torch.tensor([2688.0, 2704.0, 4096.0, 1e4, 1e20, _BF16_MAX], dtype=_F32),
                6 * _midpoints(_E4M3_GRID)[1:],  # amax / 6 on an E4M3 tie, from 1.5 * 2^-9 up
            ]
        )
    amax = torch.cat([products, _ulp_neighbours(products), others]).bfloat16()
    return torch.cat([_amax_blocks(amax, block), *blocks]).bfloat16().float()


def cases(name: str, n_random: int, seed: int = 0) -> torch.Tensor:
    """bf16 [rows, 512] inputs for the rounding function name: the edge-case blocks first (whole blocks of its
    size, the last edge row padded with zeros), then n_random random values with random sign and magnitude
    log-uniform in [2^-40, 2^40]."""
    if name not in _BLOCK:
        raise ValueError(f"unknown rounding function {name!r}; known: {', '.join(_BLOCK)}")
    if n_random < 0 or n_random % _ROW != 0:
        raise ValueError(f"n_random must be a non-negative multiple of {_ROW}, got {n_random}")
    edge = _edge_blocks(name).flatten()
    edge = torch.cat([edge, torch.zeros(-len(edge) % _ROW, dtype=_F32)])
    gen = torch.Generator().manual_seed(seed)
    sign = torch.randint(0, 2, (n_random,), generator=gen, dtype=torch.float64) * 2 - 1
    magnitude = torch.exp2(torch.rand(n_random, generator=gen, dtype=torch.float64) * 80 - 40)
    return torch.cat([edge.bfloat16(), (sign * magnitude).bfloat16()]).view(-1, _ROW).contiguous()


def _zero_blocks(block: int) -> torch.Tensor:
    """Blocks of +0 and -0 mixed: alternating, +0 first then -0, -0 first then +0."""
    i = torch.arange(block)
    sign = torch.stack([i % 2 == 1, i > 0, i == 0])  # True: -0
    return torch.where(sign, torch.tensor(-0.0, dtype=_F32), torch.tensor(0.0, dtype=_F32))


def extra_cases(name: str, n_random: int, seed: int = 0) -> torch.Tensor:
    """bf16 [rows, 512] inputs that cases() lacks, for the rounding function name: edge blocks (blocks mixing +0
    and -0; for fp4_e4m3, amax one bf16 ulp either side of each E4M3 scale boundary), padded with +0 to whole
    rows, then three runs of n_random values each: blocks mixing magnitudes 2^21 to 2^40 apart, standard normal
    values, and magnitudes log-uniform over the bf16 normal range, with random signs."""
    if name not in _BLOCK:
        raise ValueError(f"unknown rounding function {name!r}; known: {', '.join(_BLOCK)}")
    if n_random < 0 or n_random % _ROW != 0:
        raise ValueError(f"n_random must be a non-negative multiple of {_ROW}, got {n_random}")
    block = _BLOCK[name]
    edge = [_zero_blocks(block)]
    if name == "fp4_e4m3":
        # The scale E4M3(amax / 6) changes where amax / 6 is an E4M3 midpoint; those above the floor 6 * 2^-9.
        edge.append(_amax_blocks(_ulp_neighbours(6 * _midpoints(_E4M3_GRID)[1:]), block))
    edge = torch.cat(edge).bfloat16().float().flatten()
    edge = torch.cat([edge, torch.zeros(-len(edge) % _ROW, dtype=_F32)])
    gen = torch.Generator().manual_seed(seed)
    f64 = torch.float64

    def sign(n: int) -> torch.Tensor:
        return torch.randint(0, 2, (n,), generator=gen, dtype=f64) * 2 - 1

    # Mixed: per block a top exponent a and a gap d; element 0 near 2^a, element 1 near 2^(a - d), the rest either.
    blocks = n_random // block
    top = torch.randint(-80, 100, (blocks, 1), generator=gen, dtype=f64)
    gap = torch.randint(21, 41, (blocks, 1), generator=gen, dtype=f64)
    low = torch.randint(0, 2, (blocks, block), generator=gen, dtype=torch.bool)
    low[:, 0], low[:, 1] = False, True
    fraction = torch.rand(blocks, block, generator=gen, dtype=f64)
    mixed = torch.exp2(top - torch.where(low, gap, 0) + fraction).flatten() * sign(n_random)
    normal = torch.randn(n_random, generator=gen, dtype=f64)
    exponent = torch.rand(n_random, generator=gen, dtype=f64) * 254 - 126  # [2^-126, 2^128), capped below
    wide = torch.exp2(exponent).clamp(max=_BF16_MAX) * sign(n_random)
    random = torch.cat([mixed, normal, wide]).bfloat16()
    return torch.cat([edge.bfloat16(), random]).view(-1, _ROW).contiguous()
