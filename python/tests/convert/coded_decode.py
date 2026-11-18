# SPDX-License-Identifier: Apache-2.0
"""The tests' own decoder of Coded Pack pages, written from docs/formats.md § Coded Pack, Page layout alone (never
from ttiom.convert.coded): pages back to the checkpoint's bytes and to values, and the host emulation of the device
path (the reader's bfp4_b tiles, tt-metal's bfp4_b unpack, then the decode's correction)."""

import numpy as np

from ttiom.convert import quant, tiles

PAGE = 1088
# § Codes, inverted: stored nibble -> checkpoint nibble (5 <-> 6, 13 <-> 14; 0 stays +0, so -0 comes back as +0)
_UNNIB = np.arange(16, dtype=np.uint8)
_UNNIB[[5, 6, 13, 14]] = [6, 5, 14, 13]
_UNBYTE = (_UNNIB[np.arange(256) & 15] | (_UNNIB[np.arange(256) >> 4] << 4)).astype(np.uint8)


def _split(pages: np.ndarray, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(code bytes [T, 512] as stored, e bytes [T, 32]) of every tile in row-major tile order."""
    pages = np.asarray(pages, np.uint8).reshape(-1, PAGE)
    t = n * k // 1024
    if pages.shape[0] * 2 != t:
        raise ValueError(f"{pages.shape[0]} pages for W [{n}, {k}], expected {t // 2}")
    codes = np.empty((t, 512), np.uint8)
    e = np.empty((t, 32), np.uint8)
    codes[0::2], e[0::2], e[1::2], codes[1::2] = pages[:, :512], pages[:, 512:544], pages[:, 544:576], pages[:, 576:]
    return codes, e


def to_checkpoint(pages: np.ndarray, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(the `.weight` bytes uint8 [N, K/2], -0 codes as +0; the `.scale` bytes uint8 [N, K/32])."""
    codes, e = _split(pages, n, k)
    rt, ct = n // 32, k // 32
    # code byte 128 f + 8 fr + b of tile (tr, tc), f = 2 fi + fj, is .weight[32 tr + 16 fi + fr, 16 tc + 8 fj + b]
    by_tile = codes.reshape(rt, ct, 2, 2, 16, 8)  # tr, tc, fi, fj, fr, b
    weight = _UNBYTE[by_tile.transpose(0, 2, 4, 1, 3, 5).reshape(n, k // 2)]  # tr, fi, fr | tc, fj, b
    # e byte i of tile (tr, tc) is .scale[32 tr + i, tc] + 1
    scale = (e.reshape(rt, ct, 32).transpose(0, 2, 1).reshape(n, ct) - 1).astype(np.uint8)
    return weight, scale


def plus_zero(x: np.ndarray) -> np.ndarray:
    x = np.array(x, np.float32)
    x[x == 0] = 0.0
    return x


def to_values(pages: np.ndarray, n: int, k: int) -> np.ndarray:
    """W as fp32 [N, K]: quant.dequant_fp4 of the decoded checkpoint bytes, -0 as +0."""
    weight, scale = to_checkpoint(pages, n, k)
    return plus_zero(quant.dequant_fp4(weight, scale))


def unpack_bfp4_b(t: np.ndarray) -> np.ndarray:
    """bfp4_b tiles uint8 [T, 576] (§ Page layout: 64 face-row exponents e, then the nibbles of the 1024 elements in
    face order, low nibble first; sign bit 3, magnitude q in bits 0-2, W = 3) as fp32 [T, 32, 32] in logical order:
    (-1)^s · q · 2^(e - 129)."""
    n = t.shape[0]
    body = t[:, 64:]
    codes = np.stack([body & 15, body >> 4], axis=-1).reshape(n, 64, 16)
    v = np.ldexp((codes & 7).astype(np.float32), t[:, :64, None].astype(np.int32) - 129)
    v = np.where(codes >> 3 == 1, -v, v).astype(np.float32)
    return tiles.from_faces(v.reshape(n, 1024))


def device_path(pages: np.ndarray, n: int, k: int) -> np.ndarray:
    """W as fp32 [N, K] the way the device decodes it: each tile as a bfp4_b tile of § Page layout (the 512 code
    bytes as mantissas; face exponents e[0..15], e[0..15], e[16..31], e[16..31]), unpack_bfp4_b, then
    v += 3·(v & 2^21) on the fp32 bits; -0 as +0."""
    codes, e = _split(pages, n, k)
    t = np.empty((codes.shape[0], 576), np.uint8)
    t[:, :64] = np.concatenate([e[:, :16], e[:, :16], e[:, 16:], e[:, 16:]], axis=1)
    t[:, 64:] = codes
    v = unpack_bfp4_b(t).view(np.uint32)
    bit = v & np.uint32(0x200000)
    v = (v + np.uint32(3) * bit).view(np.float32)
    return plus_zero(tiles.from_tiles(v, (n, k))[0])


def differing(path, checkpoint_dir, matrices, device: bool = False) -> tuple[int, int]:
    """(matrices compared, values differing) of `matrices`, (name, file offset, N, K) of the Coded Pack at `path`:
    each read back, decoded (to_values, or device_path when `device`) and compared bitwise with quant.dequant_fp4 of
    its checkpoint `.weight` and `.scale`, -0 as +0. A top-level function, for spawned processes."""
    import os

    from ttiom.convert.sources import Checkpoint

    checkpoint = Checkpoint(checkpoint_dir)
    decode = device_path if device else to_values
    count = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        for name, offset, n, k in matrices:
            size = n * k // 2048 * PAGE
            data = os.pread(fd, size, offset)
            if len(data) != size:
                raise ValueError(f"{name}: {len(data)} B at {offset}, expected {size}")
            pages = np.frombuffer(data, np.uint8)
            weight = checkpoint.read(name)
            scale = checkpoint.read(name.removesuffix("weight") + "scale")
            ref = plus_zero(quant.dequant_fp4(weight, scale))
            count += int(np.count_nonzero(decode(pages, n, k).view(np.uint32) != ref.view(np.uint32)))
    finally:
        os.close(fd)
    return len(matrices), count
