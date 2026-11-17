# SPDX-License-Identifier: Apache-2.0
"""The fixture oracle of mxfp4_matmul: checkpoint-form FP4 matrices, their Coded Form pages and their values.

The pages follow docs/formats.md § Coded Pack, Page layout, written by this script's own copy of MXFP4-PROBE's
packer (.cswd/issues/004-IQUANTS/MXFP4-PROBE/experiments/pack.py `pack`); the values are ttiom's dequant_fp4 of the
checkpoint form, -0 written as +0. The C++ decode (test/support/devexp/coded.hpp) must reproduce them bit for bit.

For each case of cases.json ([{name, rows, cols}]), little-endian raw files in --output:
  <name>.codes   uint8 [rows, cols/2]   checkpoint E2M1 codes, element 2j in the low nibble of byte j
  <name>.scales  uint8 [rows, cols/32]  E8M0 scale bytes, one per 32 columns
  <name>.pages   uint8 [P, 1088]        the Coded Form pages, page order as in a slot
  <name>.values  float32 [rows, cols]   dequant_fp4(codes, scales), -0 as +0

Cases:
  lossless   32 x 64, one page: tile A = columns 0-31 (code bytes 0-15, scale column 0), tile B = columns 32-63
             (code bytes 16-31, scale column 1). Code byte j (0-15) of block b of row r, i.e. byte 16b + j, holds
             low nibble (j + r) % 16 and high nibble (15 - j + r) % 16: every scale block holds all 16 checkpoint
             nibbles (8, -0, included) in both nibble positions, so both tiles and all four faces hold them all.
             Scale [r, b] is LOSSLESS_SCALES[2r + b]: block 0 (row 0, tile A) 3, block 1 (row 0, tile B) 252,
             blocks 2-12 117-127, blocks 13-63 51 bytes spread over 4-251 outside 117-127.
  random_a   64 x 128: uniform codes, scales uniform in 117-127 (the checkpoint's range).
  random_b   96 x 256: uniform codes, scales uniform in 3-252 (the decode's whole range).

  mxfp4_fixture.py --output DIR
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ttiom.convert.quant import dequant_fp4

PAGE = 1088
# stored nibble for each E2M1 code: magnitudes 5 (3.0) and 6 (4.0) swap, the sign bit stays, and -0 (code 8)
# becomes +0 (docs/formats.md § Codes)
NIB = np.array([0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15], np.uint8)
UNNIB = np.array([0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 11, 12, 14, 13, 15], np.uint8)  # inverse, +0 for both zeros
BYTE = (NIB[np.arange(256) & 15] | (NIB[np.arange(256) >> 4] << 4)).astype(np.uint8)
UNBYTE = (UNNIB[np.arange(256) & 15] | (UNNIB[np.arange(256) >> 4] << 4)).astype(np.uint8)

S_MIN, S_MAX = 3, 252  # scale bytes the decode is exact for

_OTHER = np.array([v for v in range(S_MIN + 1, S_MAX) if not 117 <= v <= 127], np.uint8)
LOSSLESS_SCALES = np.concatenate(
    [[S_MIN, S_MAX], np.arange(117, 128), _OTHER[np.round(np.linspace(0, _OTHER.size - 1, 51)).astype(int)]]
).astype(np.uint8)


def tile_codes(codes_b: np.ndarray) -> np.ndarray:
    """[N, K/2] codes -> [T, 512] in bfp4_b mantissa order, tiles (tr, tc) row-major."""
    n, kb = codes_b.shape
    rt, ct = n // 32, kb // 16
    # byte (n, 16 tc + 8 jh + b) -> tile (tr, tc), face 2 ih + jh, face row fr, byte b; m = 256 f + 16 fr + fc
    t = codes_b.reshape(rt, 2, 16, ct, 2, 8).transpose(0, 3, 1, 4, 2, 5)
    return np.ascontiguousarray(t).reshape(rt * ct, 512)


def untile_codes(t: np.ndarray, n: int, kb: int) -> np.ndarray:
    rt, ct = n // 32, kb // 16
    m = t.reshape(rt, ct, 2, 2, 16, 8).transpose(0, 2, 4, 1, 3, 5)
    return np.ascontiguousarray(m).reshape(n, kb)


def tile_scales(scale_b: np.ndarray) -> np.ndarray:
    """E8M0 [N, K/32] -> [T, 32]: tile (tr, tc), tile row i."""
    n, ct = scale_b.shape
    return np.ascontiguousarray(scale_b.reshape(n // 32, 32, ct).transpose(0, 2, 1)).reshape(-1, 32)


def untile_scales(t: np.ndarray, n: int, ct: int) -> np.ndarray:
    return np.ascontiguousarray(t.reshape(n // 32, ct, 32).transpose(0, 2, 1)).reshape(n, ct)


def pack(codes_b: np.ndarray, scale_b: np.ndarray) -> np.ndarray:
    """One matrix -> uint8 [T/2, 1088] Coded Form pages."""
    lo, hi = int(scale_b.min()), int(scale_b.max())
    if lo < S_MIN or hi > S_MAX:
        raise ValueError(f"scale bytes {lo}..{hi} outside {S_MIN}..{S_MAX}")
    c = BYTE[tile_codes(codes_b)]
    e = (tile_scales(scale_b) + 1).astype(np.uint8)
    if c.shape[0] % 2:
        raise ValueError("odd tile count")
    pages = np.empty((c.shape[0] // 2, PAGE), np.uint8)
    pages[:, 0:512] = c[0::2]
    pages[:, 512:544] = e[0::2]
    pages[:, 544:576] = e[1::2]
    pages[:, 576:1088] = c[1::2]
    return pages


def unpack(pages: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of pack: (codes [rows, cols/2] with -0 nibbles as +0, scales [rows, cols/32])."""
    p = pages.reshape(-1, PAGE)
    c = UNBYTE[np.stack([p[:, 0:512], p[:, 576:1088]], axis=1).reshape(-1, 512)]
    e = np.stack([p[:, 512:544], p[:, 544:576]], axis=1).reshape(-1, 32)
    return untile_codes(c, rows, cols // 2), untile_scales(e - 1, rows, cols // 32)


def lossless() -> tuple[np.ndarray, np.ndarray]:
    r = np.arange(32)[:, None]
    j = np.arange(16)[None, :]
    block = ((j + r) % 16 | ((15 - j + r) % 16) << 4).astype(np.uint8)  # [32, 16], one scale block per row
    return np.concatenate([block, block], axis=1), LOSSLESS_SCALES.reshape(32, 2)


def random_case(rows: int, cols: int, s_lo: int, s_hi: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(s_lo, s_hi + 1, (rows, cols // 32), dtype=np.uint8)
    return codes, scales


def cases() -> list[tuple[str, np.ndarray, np.ndarray]]:
    return [
        ("lossless", *lossless()),
        ("random_a", *random_case(64, 128, 117, 127, 4001)),
        ("random_b", *random_case(96, 256, S_MIN, S_MAX, 4002)),
    ]


def values(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return (dequant_fp4(codes, scales).astype(np.float32) + np.float32(0)).astype("<f4")  # -0 + 0 = +0


def write(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for name, codes, scales in cases():
        rows, cols = codes.shape[0], codes.shape[1] * 2
        codes.tofile(out / f"{name}.codes")
        scales.tofile(out / f"{name}.scales")
        pack(codes, scales).tofile(out / f"{name}.pages")
        values(codes, scales).tofile(out / f"{name}.values")
        meta.append({"name": name, "rows": rows, "cols": cols})
    (out / "cases.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, required=True)
    write(ap.parse_args(argv).output)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
