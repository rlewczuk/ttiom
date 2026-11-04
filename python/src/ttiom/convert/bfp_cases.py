# SPDX-License-Identifier: Apache-2.0
"""The bfp packer's test cases, and their files for test/convert/test_bfp_pack.cpp.

python -m ttiom.convert.bfp_cases DIR writes, little-endian, per case NAME: NAME.f32 (the input,
row-major [B, R, C]), NAME.<fmt> (the pages of pack(to_tiles(x))) and NAME.<fmt>.f32 (the unpacked
pages, row-major), for fmt bfp8_b and bfp4_b; and DIR/index.txt, one line "NAME B R C" per case.

A face row is 16 consecutive columns of one matrix row, 16-aligned (docs/formats.md § Tile byte layout).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from ttiom.convert import bfp, tiles

FACE = 16
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def fp4_grid(rng: np.random.Generator, shape: tuple[int, int, int], k_low: int = -30, k_high: int = 2) -> np.ndarray:
    """FP4 E2M1 values of both signs × an E8M0 scale 2^k per 32 consecutive columns, as fp32 [B, R, C].

    Zeros are +0: the packer stores −0 as +0 anyway, and +0 keeps the bfp8_b round trip bitwise exact.
    """
    b, r, c = shape
    values = E2M1[rng.integers(0, 8, size=shape)]
    values[rng.random(shape) < 0.5] *= -1
    values[values == 0] = 0.0
    k = rng.integers(k_low, k_high + 1, size=(b, r, -(-c // 32)))
    return np.ldexp(values, np.repeat(k, 32, axis=-1)[..., :c]).astype(np.float32)


def _bits(sign, exponent, mantissa) -> np.ndarray:
    bits = (np.asarray(sign, np.uint32) << 31) | (np.asarray(exponent, np.uint32) << 23)
    return (bits | np.asarray(mantissa, np.uint32)).view(np.float32)


def _normal_rows(rng, shape):
    b, r, c = shape
    k = rng.integers(-40, 41, size=(b, r, c // FACE))
    return np.ldexp(rng.standard_normal(shape, dtype=np.float32), np.repeat(k, FACE, axis=-1))


def _normal_wide(rng, shape):
    return np.ldexp(rng.standard_normal(shape, dtype=np.float32), rng.integers(-40, 41, size=shape))


def _ties(rng, shape):
    """Rounding ties after the truncating shift, a bfp8_b tie or a bfp4_b tie per face row.

    The kept magnitude q, a set guard bit and random bits below the shift: those are lost before
    the rounding, so the value is still a tie for tt-metal. A quarter of the values are q = 2^W − 1
    at no shift, whose round-up carries into the clamp.
    """
    b, r, c = shape
    rows = (b, r, c // FACE)
    width = np.where(np.arange(r)[None, :, None] % 2 == 0, 7, 3) * np.ones(rows, dtype=np.int64)
    w = np.repeat(width, FACE, axis=-1)
    gap = rng.integers(0, 3, size=shape)
    gap[..., ::FACE] = 0  # the face row's largest exponent
    top = (1 << (w - gap)) - 1
    q = rng.integers(1 << (w - 1 - gap), top + 1)
    carry = rng.random(shape) < 0.25
    q[carry] = ((1 << w) - 1)[carry]
    gap[carry] = 0
    s = 24 - w
    m = ((q << s) | (1 << (s - 1))) << gap
    m |= rng.integers(0, 1 << gap)
    exponent = np.repeat(rng.integers(90, 160, size=rows), FACE, axis=-1) - gap
    return _bits(rng.integers(0, 2, size=shape), exponent, m & 0x7FFFFF)


def _zeros(rng, shape):
    """±0, denormals alone and mixed with normals, all-zero tiles, negatives that round to 0; one kind per tile."""
    b, r, c = shape
    sign = rng.integers(0, 2, size=shape)
    denormal = rng.integers(1, 1 << 23, size=shape)
    normal_exp = rng.integers(100, 140, size=shape)
    mantissa = rng.integers(0, 1 << 23, size=shape)
    kind = (np.arange(b) % 4)[:, None, None]
    zero = _bits(sign, 0, 0)
    denormals = _bits(sign, 0, np.where(rng.random(shape) < 0.2, 0, denormal))
    pick = rng.integers(0, 3, size=shape)
    mixed = np.choose(pick, [zero, _bits(sign, 0, denormal), _bits(sign, normal_exp, mantissa)])
    # One positive value per face row, the others negative and 8–30 binades smaller: they round to 0 in both widths.
    big = np.repeat(rng.integers(100, 200, size=(b, r, c // FACE)), FACE, axis=-1)
    under = _bits(1, big - rng.integers(8, 31, size=shape), mantissa)
    under[..., ::FACE] = _bits(0, big[..., ::FACE], mantissa[..., ::FACE])
    return np.choose(np.broadcast_to(kind, shape), [zero, denormals, mixed, under]).astype(np.float32)


def _gaps(rng, shape):
    """One large value per face row; the others smaller by 31, 32, 62, 63 or up to 120 binades; exponents 1 and 254."""
    b, r, c = shape
    rows = (b, r, c // FACE)
    leader = rng.integers(121, 255, size=rows)
    leader.reshape(-1)[::7] = 254
    leader.reshape(-1)[3::11] = 1
    choices = np.array([31, 32, 62, 63])
    gap = np.where(rng.random(shape) < 0.5, choices[rng.integers(0, 4, size=shape)], rng.integers(1, 121, size=shape))
    exponent = np.maximum(np.repeat(leader, FACE, axis=-1) - gap, 1)
    position = rng.integers(0, FACE, size=rows)
    at = np.arange(c).reshape(1, 1, c) % FACE == np.repeat(position, FACE, axis=-1)
    exponent[at] = np.repeat(leader, FACE, axis=-1)[at]
    return _bits(rng.integers(0, 2, size=shape), exponent, rng.integers(0, 1 << 23, size=shape))


# name → (shape, generator); the tile counts are fixed by the Spec, 10,240 in all.
CASES = {
    "normal-rows": ((2, 1024, 2048), _normal_rows),
    "normal-wide": ((1, 2048, 1024), _normal_wide),
    "fp4": ((1, 1536, 2048), fp4_grid),
    "ties": ((1, 512, 1024), _ties),
    "zeros": ((256, 32, 32), _zeros),
    "gaps": ((2, 128, 1024), _gaps),
}


def cases(seed: int = 0) -> dict[str, np.ndarray]:
    """name → float32 [B, R, C], R and C multiples of 32; the same arrays for the same seed."""
    out = {}
    for index, (name, (shape, generate)) in enumerate(CASES.items()):
        rng = np.random.default_rng([seed, index])
        x = np.ascontiguousarray(generate(rng, shape), dtype=np.float32)
        assert x.shape == shape and np.isfinite(x).all(), name
        out[name] = x
    return out


def write(directory: Path, seed: int = 0) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    index = []
    for name, x in cases(seed).items():
        x.astype("<f4").tofile(directory / f"{name}.f32")
        for fmt in bfp.FORMATS:
            pages = bfp.pack(tiles.to_tiles(x), fmt)
            pages.tofile(directory / f"{name}.{fmt}")
            tiles.from_tiles(bfp.unpack(pages, fmt), x.shape).astype("<f4").tofile(directory / f"{name}.{fmt}.f32")
        index.append(f"{name} {' '.join(map(str, x.shape))}\n")
    (directory / "index.txt").write_text("".join(index))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttiom.convert.bfp_cases", description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    write(parser.parse_args(argv).directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
