# SPDX-License-Identifier: Apache-2.0
"""bfp8_b and bfp4_b pages, bit for bit as tt-metal's host pack_as_bfp{8,4}_tiles writes them.

Page layout and mantissa encoding: docs/formats.md § Tile byte layout. The rounding is
convert_u32_to_bfp<Fmt, false> with is_exp_a = false (tt_metal/impl/data_format/blockfloat_common.cpp
L238-334), done in integers on the fp32 bits; unpack mirrors convert_bfp_to_u32 (L136-234).
"""

import numpy as np

from ttiom.convert.tiles import TILE, from_faces, to_faces

FORMATS = {"bfp8_b": 1088, "bfp4_b": 576}
WIDTH = {"bfp8_b": 7, "bfp4_b": 3}  # magnitude bits, hidden bit included
EXPONENTS = 64  # one shared exponent per face row: 4 faces × 16 rows
CHUNK = 64  # tiles per pass: the temporaries stay in L2 (bfp_bench, 16 processes: 32–128 alike, 256 ~3x slower)

_ELEMENTS = TILE * TILE


def _width(fmt: str) -> int:
    if fmt not in WIDTH:
        raise ValueError(f"unknown bfp format {fmt!r}; expected one of {', '.join(WIDTH)}")
    return WIDTH[fmt]


def pack(tiles: np.ndarray, fmt: str, *, chunk: int = CHUNK) -> np.ndarray:
    """float32 [n, 32, 32] tiles in logical order → uint8 [n, tile bytes] pages."""
    w = _width(fmt)
    if not isinstance(tiles, np.ndarray) or tiles.dtype != np.float32:
        raise TypeError(f"pack needs a float32 array, got {getattr(tiles, 'dtype', type(tiles))}")
    if tiles.ndim != 3 or tiles.shape[1:] != (TILE, TILE):
        raise ValueError(f"pack needs [n, 32, 32] tiles, got shape {tiles.shape}")
    if chunk < 1:
        raise ValueError(f"chunk must be positive, got {chunk}")
    n = tiles.shape[0]
    pages = np.empty((n, FORMATS[fmt]), dtype=np.uint8)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        _pack_chunk(tiles[start:stop], w, pages[start:stop], start)
    return pages


def _pack_chunk(tiles: np.ndarray, w: int, out: np.ndarray, first: int) -> None:
    c = tiles.shape[0]
    shift = 24 - w  # mantissa bits dropped by the rounding
    u = to_faces(tiles).view(np.uint32).reshape(c, EXPONENTS, 16)  # face rows

    e = u >> 23
    e &= 0xFF
    shared = e.max(axis=-1)
    if (shared == 0xFF).any():
        tile = int(np.nonzero((shared == 0xFF).any(axis=-1))[0][0])
        raise ValueError(f"tile {first + tile} holds a non-finite value")
    out[:, :EXPONENTS] = shared

    # The 24-bit mantissa with its hidden bit; ±0 and denormals (exponent 0) give 0.
    m = u & 0x7FFFFF
    m |= 0x800000
    m *= e != 0
    # Truncating shift by the gap to the shared exponent; any gap ≥ 24 already gives 0.
    gap = np.subtract(shared[..., None], e, out=e)
    np.minimum(gap, 31, out=gap)
    m >>= gap
    # Round to nearest, ties to even, on the dropped bits; then saturate.
    lsb = m >> shift
    lsb &= 1
    m += (1 << (shift - 1)) - 1
    m += lsb
    m >>= shift
    q = np.minimum(m, (1 << w) - 1, out=m)
    # Sign only on a nonzero magnitude: q + 2^w - 1 reaches bit w exactly when q ≥ 1.
    sign = u >> 31
    nonzero = np.add(q, (1 << w) - 1, out=lsb)
    nonzero >>= w
    sign &= nonzero
    sign <<= w
    q |= sign
    codes = q.reshape(c, _ELEMENTS)
    if w == 7:
        out[:, EXPONENTS:] = codes
    else:
        out[:, EXPONENTS:] = codes[:, 0::2] | (codes[:, 1::2] << 4)


def _unpack_tables(w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per mantissa code: fp32 sign and mantissa bits, the normalising shift, and 1 for a nonzero magnitude."""
    codes = np.arange(1 << (w + 1), dtype=np.uint32)
    sign = (codes >> w) << 31
    q = codes & ((1 << w) - 1)
    top = np.zeros_like(q)
    for bit in range(w):
        top[q >> bit != 0] = bit
    shift = (w - 1) - top  # shifts until bit w-1 is set
    mantissa = ((q << (shift + 1)) & ((1 << w) - 1)) << (23 - w)  # hidden bit dropped
    nonzero = (q != 0).astype(np.uint32)
    return sign | mantissa * nonzero, shift.astype(np.int32) * nonzero.astype(np.int32), nonzero


_TABLES = {fmt: _unpack_tables(w) for fmt, w in WIDTH.items()}


def unpack(pages, fmt: str) -> np.ndarray:
    """uint8 [n, tile bytes] pages (or flat bytes of whole pages) → float32 [n, 32, 32] in logical order."""
    w = _width(fmt)
    size = FORMATS[fmt]
    pages = np.frombuffer(pages, dtype=np.uint8) if not isinstance(pages, np.ndarray) else pages
    if pages.dtype != np.uint8 or pages.size % size or (pages.ndim == 2 and pages.shape[1] != size) or pages.ndim > 2:
        raise ValueError(f"unpack needs uint8 pages of {size} bytes, got {pages.dtype} of shape {pages.shape}")
    pages = pages.reshape(-1, size)
    n = pages.shape[0]
    if w == 7:
        codes = pages[:, EXPONENTS:]
    else:
        body = pages[:, EXPONENTS:]
        codes = np.stack([body & 0xF, body >> 4], axis=-1).reshape(n, _ELEMENTS)
    signed_mantissa, shift, nonzero = (table[codes].reshape(n, EXPONENTS, 16) for table in _TABLES[fmt])
    exponent = pages[:, :EXPONENTS, None].astype(np.int32) - shift
    if (exponent < 0).any():
        tile = int(np.nonzero((exponent < 0).any(axis=(1, 2)))[0][0])
        raise ValueError(f"tile {tile}: a nonzero mantissa needs a larger shared exponent than the page has")
    bits = signed_mantissa | (exponent.astype(np.uint32) << 23) * nonzero
    return from_faces(bits.reshape(n, _ELEMENTS).view(np.float32))
