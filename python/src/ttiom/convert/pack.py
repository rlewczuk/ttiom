# SPDX-License-Identifier: Apache-2.0
"""The Device Pack writer: the fixed-D header, each tensor's payload converted from the checkpoint in bounded memory
and written at its planned offset, and the checksum patch. docs/formats.md § Device Pack defines the bytes; PLAN's
entries say what goes where. BUILD calls these functions from its workers and owns their order."""

import logging
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import numpy as np

from ttiom.convert import bfp, quant, tiles
from ttiom.convert import gguf as ttgguf
from ttiom.convert.plan import PACK_ARCH, PACK_D, ROW_MAJOR, Entry, Format, Orientation, Plan
from ttiom.convert.sources import Checkpoint

CHUNK_BUDGET = 64 << 20
CHECKSUM_KEY = f"{PACK_ARCH}.tensor.checksum"
TILE = tiles.TILE

log = logging.getLogger(__name__)


def sync(path: Path | str) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        os.fdatasync(fd)
    finally:
        os.close(fd)


def write_header(path: Path | str, plan: Plan) -> None:
    """Creates `path` afresh: the header with zeroed checksums, then sparse zeros up to the planned end."""
    Path(path).unlink(missing_ok=True)
    tensors = [(e.name, e.ggml_type, e.ne, e.bytes) for e in plan.pack]
    offsets = ttgguf.write_header(path, PACK_ARCH, PACK_D, plan.pack_kvs, tensors)
    for e, offset in zip(plan.pack, offsets, strict=True):
        if offset != e.offset:
            raise ValueError(f"{e.name}: the header puts it at {offset}, the plan at {e.offset}")
    last = plan.pack[-1]
    end = last.offset + -(-last.bytes // ttgguf.ALIGNMENT) * ttgguf.ALIGNMENT
    if end != plan.pack_bytes:
        raise ValueError(f"{path}: the last tensor ends at {end}, the plan at {plan.pack_bytes}")
    os.truncate(path, end)
    sync(path)


def patch_checksums(path: Path | str, plan: Plan, digests: Mapping[str, bytes]) -> None:
    """Writes each tensor's 16-B canonical digest into the checksum array, in plan order."""
    names = [e.name for e in plan.pack]
    missing = [n for n in names if n not in digests]
    extra = sorted(set(digests) - set(names))
    if missing:
        raise ValueError(f"{missing[0]}: no digest ({len(missing)} tensors without one)")
    if extra:
        raise ValueError(f"{extra[0]}: a digest for no tensor of the plan ({len(extra)} in all)")
    ttgguf.patch_array(path, CHECKSUM_KEY, [v for n in names for v in ttgguf.lohi(digests[n])])
    sync(path)


# Payloads. A chunk is G whole tile rows of one stored matrix (docs/formats.md § Layout), or whole rows for
# row-major; its values come from the source rows (nk) or source columns (kn) behind them.

_FORMATS = {
    "BF16": (Format.bf16,),
    "F32": (Format.fp32,),
    "F8_E4M3": (Format.bf16,),
    "I8": (Format.bfp8_b, Format.bfp4_b),
}
_SCALED = ("F8_E4M3", "I8")
_BITS = {Format.bf16: np.dtype("<u2"), Format.fp32: np.dtype("<u4")}
_EXPONENT = {Format.bf16: 0x7F80, Format.fp32: 0x7F800000}
_NEG_ZERO = {Format.bf16: 0x8000, Format.fp32: 0x80000000}


class _Source:
    """An entry's weight as B source matrices of N × K values, and the decoder of its raw bytes."""

    def __init__(self, entry: Entry, checkpoint: Checkpoint):
        self.entry, self.checkpoint, self.name = entry, checkpoint, entry.name
        weight = entry.sources[0]
        info = checkpoint.tensors[weight]
        self.weight, self.dtype = weight, info.dtype
        if self.dtype not in _FORMATS:
            raise ValueError(f"{self.name}: source {weight} is {self.dtype}, which the Pack does not convert")
        if entry.format not in _FORMATS[self.dtype]:
            raise ValueError(f"{self.name}: {self.dtype} source, but format {entry.format.name}")
        if entry.tile == ROW_MAJOR and (entry.orientation != Orientation.nk or entry.format not in _BITS):
            raise ValueError(f"{self.name}: row-major is for nk bf16 and fp32 only")
        shape = info.shape if len(info.shape) != 1 else (1, *info.shape)
        if len(shape) != 2:
            raise ValueError(f"{self.name}: source shape {list(info.shape)} is neither 1-D nor 2-D")
        rows, k = shape
        if self.dtype == "I8":
            k *= 2  # two FP4 values per byte
        self.one_d = len(info.shape) == 1
        b, r, c = entry.shape
        self.kn = entry.orientation == Orientation.kn
        want = (b * c, r) if self.kn else (b * r, c)
        if (rows, k) != want:
            raise ValueError(
                f"{self.name}: source {weight} {list(info.shape)} does not give the stored shape "
                f"{list(entry.shape)} in {entry.orientation.name}"
            )
        self.n, self.k = rows // b, k
        self.row_bytes = info.nbytes // rows
        self.scale = None
        if self.dtype in _SCALED:
            if len(entry.sources) != 2:
                raise ValueError(f"{self.name}: a {self.dtype} source needs its scale, got {list(entry.sources)}")
            self.scale = checkpoint.read(entry.sources[1])  # read whole: at most 368,640 B on the real model

    def read(self, rows: range) -> np.ndarray:
        """Raw bytes of global source rows `rows`, uint8 [rows, row bytes]."""
        if self.one_d:
            return self.checkpoint.read(self.weight).reshape(1, -1)
        return self.checkpoint.read(self.weight, rows=rows)

    def decode(self, raw: np.ndarray, row0: int, col0: int) -> np.ndarray:
        """raw: the bytes of global source rows [row0, ...) and value columns [col0, ...) → output values."""
        fmt = self.entry.format
        if self.dtype == "F8_E4M3":
            return self._fp8(raw, row0, col0)
        if self.dtype == "I8":
            return self._fp4(raw, row0, col0)
        bits = np.ascontiguousarray(raw).view(_BITS[fmt])
        self._check(bits & _EXPONENT[fmt] == _EXPONENT[fmt], row0, col0, "a non-finite value")
        bits[bits == _NEG_ZERO[fmt]] = 0
        return bits

    def _fp8(self, raw: np.ndarray, row0: int, col0: int) -> np.ndarray:
        """FP8 × its 32 × 32 E8M0 block → bf16 bits, the upper half of the exact fp32 product."""
        rows, cols = raw.shape
        if row0 % 32 or col0 % 32:
            raise ValueError(f"{self.name}: FP8 rows from {row0}, columns from {col0} are not whole scale blocks")
        scale = self.scale[row0 // 32 : -(-(row0 + rows) // 32), col0 // 32 : -(-(col0 + cols) // 32)]
        f32 = quant.dequant_fp8(raw, scale).view(np.uint32)
        self._check(f32 & 0x7F800000 == 0x7F800000, row0, col0, "a non-finite value")
        self._check(f32 & 0xFFFF != 0, row0, col0, "an FP8 value not exact in bf16")
        bits = (f32 >> 16).astype(np.uint16)
        bits[bits == 0x8000] = 0
        return bits

    def _fp4(self, raw: np.ndarray, row0: int, col0: int) -> np.ndarray:
        """FP4 nibbles × their E8M0 scale per 32 → fp32 for bfp.pack, checked finite here to name the element."""
        rows, cols = raw.shape[0], raw.shape[1] * 2
        if col0 % 32 or cols % 32:
            raise ValueError(f"{self.name}: FP4 columns [{col0}, +{cols}) are not whole scale groups")
        values = quant.dequant_fp4(raw, self.scale[row0 : row0 + rows, col0 // 32 : (col0 + cols) // 32])
        self._check(~np.isfinite(values), row0, col0, "a non-finite value")
        return values

    def _check(self, bad: np.ndarray, row0: int, col0: int, what: str) -> None:
        if not bad.any():
            return
        i, j = (int(x) for x in np.argwhere(bad)[0])
        g, k = row0 + i, col0 + j
        b, n = divmod(g, self.n)
        r, c = (k, n) if self.kn else (n, k)
        raise ValueError(f"{self.name}: {what} at stored (b, r, c) = ({b}, {r}, {c})")


def _encode(entry: Entry, values: np.ndarray) -> np.ndarray:
    if entry.tile == ROW_MAJOR:
        return values.astype(_BITS[entry.format], copy=False).reshape(-1).view(np.uint8)
    t = tiles.to_tiles(values)
    if entry.format in _BITS:
        return tiles.to_faces(t).astype(_BITS[entry.format], copy=False).reshape(-1).view(np.uint8)
    return bfp.pack(t, entry.format.name).reshape(-1)


def _chunks(entry: Entry, budget: int) -> Iterator[tuple[int, int, int]]:
    """(b, first stored row, stop row) per chunk: G whole tile rows, or for row-major the rows whose fp32 fits."""
    b_, r, _ = entry.shape
    cp = entry.padded_shape[2]
    if entry.tile == ROW_MAJOR:
        step = max(1, budget // (cp * 4))
    else:
        step = max(1, budget // (TILE * cp * 4)) * TILE
    for b in range(b_):
        for a in range(0, r, step):
            yield b, a, min(a + step, r)


def _columns(src: _Source, b: int, start: int, stop: int, budget: int) -> np.ndarray:
    """Source columns [start, stop) of matrix b as [N, stop - start] values, read in bands of whole 32-row
    multiples of at most `budget` raw bytes; only the column slice of each band is decoded."""
    band = min(src.n, max(TILE, budget // src.row_bytes // TILE * TILE))
    lo, hi = start * src.row_bytes // src.k, stop * src.row_bytes // src.k
    slab = None
    for s in range(0, src.n, band):
        row0 = b * src.n + s
        rows = range(row0, b * src.n + min(s + band, src.n))
        part = src.decode(src.read(rows)[:, lo:hi], row0, start)
        if slab is None:
            slab = np.empty((src.n, stop - start), part.dtype)
        slab[s : s + len(rows)] = part
        del part
    return slab


def payload(entry: Entry, checkpoint: Checkpoint, budget: int = CHUNK_BUDGET) -> Iterator[np.ndarray]:
    """The entry's payload as 1-D uint8 chunks, each whole tile rows of one matrix (or whole rows for row-major)."""
    src = _Source(entry, checkpoint)
    chunks = list(_chunks(entry, budget))
    for i, (b, start, stop) in enumerate(chunks, start=1):
        if src.kn:
            log.debug("%s: kn pass %d/%d", entry.name, i, len(chunks))
            values = _columns(src, b, start, stop, budget).T
        else:
            row0 = b * src.n + start
            values = src.decode(src.read(range(row0, b * src.n + stop)), row0, 0)
        yield _encode(entry, values)
        del values


def write_tensor(path: Path | str, entry: Entry, checkpoint: Checkpoint, budget: int = CHUNK_BUDGET) -> bytes:
    """Writes the entry's payload at its offset of the existing file and returns its 16-B canonical digest."""
    return write_chunks(path, entry, payload(entry, checkpoint, budget))


def write_chunks(path: Path | str, entry: Entry, chunks: Iterable[np.ndarray]) -> bytes:
    """Writes the chunks, in order, from the entry's offset of the existing file, checks they fill exactly its bytes,
    syncs and returns their 16-B canonical digest (the Device Pack's and the Coded Pack's writer).

    Its own fd, never truncating: tensors of one file can be written concurrently, and a rewrite is idempotent."""
    hasher = ttgguf.Hasher()
    done = 0
    fd = os.open(path, os.O_WRONLY)
    try:
        for chunk in chunks:
            view = memoryview(chunk).cast("B")
            if done + len(view) > entry.bytes:
                raise ValueError(f"{entry.name}: the payload runs past its {entry.bytes} B")
            hasher.update(view)
            while len(view):
                n = os.pwrite(fd, view, entry.offset + done)
                view, done = view[n:], done + n
        if done != entry.bytes:
            raise ValueError(f"{entry.name}: the payload has {done} B, the plan {entry.bytes} B")
        os.fdatasync(fd)
    finally:
        os.close(fd)
    return hasher.digest()
