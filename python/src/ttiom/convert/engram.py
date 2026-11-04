# SPDX-License-Identifier: Apache-2.0
"""The Engram File writer: the fixed-D header, the two row tables streamed from the checkpoint's Engram shards, and
the hash tables, computed with ttiom.ref.engram and written only if they equal ISTA shard 1's. docs/formats.md
§ Engram File defines the file. BUILD calls these functions from its workers; nothing here orchestrates."""

import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType

from ttiom.convert import gguf as ttgguf
from ttiom.convert.gguf import PIECE, Hasher, combine_pieces, cs, lohi
from ttiom.convert.plan import BLOCK_BYTES, ENGRAM_ARCH, ENGRAM_D, ROW_BYTES, ROWS_PER_BLOCK, Entry, Plan
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.ref import tokenizer
from ttiom.ref.engram import EngramLayout, NgramHash, compressed_token_map
from ttiom.ref.weights import config

CHUNK_BLOCKS = 4096  # 16 MiB of output per inner chunk


class EngramMismatch(ValueError):
    """A source disagrees with the plan or with another source: names the key or tensor, expected and found."""

    def __init__(self, item: str, expected, found):
        super().__init__(f"{item}: expected {expected!r}, found {found!r}")
        self.item, self.expected, self.found = item, expected, found


# docs/formats.md § Engram File § Keys: (ttiom-engram key, ISTA shard 1 key, inference/config.json key)
_KEYS = (
    ("layer_ids", "deepseek41.engram.layer_ids", "engram_layer_ids"),
    ("num_embeddings", "deepseek41.engram.num_embeddings", "engram_num_embeddings"),
    ("n_heads", "deepseek41.engram_n_heads", "engram_n_heads"),
    ("head_dim", "deepseek41.engram_head_dim", "engram_head_dim"),
    ("max_ngram_size", "deepseek41.engram_max_ngram_size", "engram_max_ngram_size"),
    ("vocab_size", "deepseek41.engram_vocab_size", "engram_vocab_size"),
    ("compressed_vocab_size", "deepseek41.engram_compressed_vocab_size", "engram_compressed_vocab_size"),
    ("pad_token_id", "deepseek41.engram_pad_token_id", "engram_pad_id"),
)
_CONFIG = "inference/config.json"


def _plan_kvs(plan: Plan) -> dict[str, tuple]:
    """The plan's Engram keys by name, as (type, sub_type, value)."""
    out = {}
    for key, vtype, value, *sub in plan.engram_kvs:
        out[key] = (vtype, sub[0] if sub else None, value)
    return out


def check_keys(plan: Plan, checkpoint: Checkpoint, ista: Ista) -> None:
    """Raises EngramMismatch at the first model key of ISTA or the config that differs from the plan's, or at the
    first row-table source whose dtype or shape does not fit the plan's keys."""
    kvs = _plan_kvs(plan)
    config = json.loads(checkpoint.config_inference)
    for key, ista_key, config_key in _KEYS:
        planned = kvs[f"{ENGRAM_ARCH}.{key}"]
        kv = ista.engram_keys.get(ista_key)
        if kv is None:
            raise EngramMismatch(ista_key, "present", "missing")
        if config_key not in config:
            raise EngramMismatch(f"{_CONFIG} {config_key}", "present", "missing")
        found = (kv.type, kv.sub_type, list(kv.value) if isinstance(kv.value, list) else kv.value)
        if found != planned:
            raise EngramMismatch(ista_key, planned, found)
        if config[config_key] != planned[2]:
            raise EngramMismatch(f"{_CONFIG} {config_key}", planned[2], config[config_key])

    head_dim = kvs[f"{ENGRAM_ARCH}.head_dim"][2]
    layers, rows = kvs[f"{ENGRAM_ARCH}.layer_ids"][2], kvs[f"{ENGRAM_ARCH}.num_embeddings"][2]
    for layer, n in zip(layers, rows, strict=True):
        for suffix, dtype, width in (("weight", "F8_E4M3", head_dim), ("scale", "F8_E8M0", head_dim // 32)):
            name = f"layers.{layer}.engram.embed.{suffix}"
            info = checkpoint.tensors.get(name)
            if info is None:
                raise EngramMismatch(name, "present", "missing")
            if info.dtype != dtype:
                raise EngramMismatch(name, dtype, info.dtype)
            if info.shape != (n, width):
                raise EngramMismatch(name, (n, width), info.shape)
    row_bytes = kvs[f"{ENGRAM_ARCH}.row_bytes"][2]
    if head_dim + head_dim // 32 != row_bytes:
        raise EngramMismatch(f"{ENGRAM_ARCH}.row_bytes", row_bytes, head_dim + head_dim // 32)


_GGML = {np.dtype("<i4"): GGMLQuantizationType.I32, np.dtype("<i8"): GGMLQuantizationType.I64}
_TABLES: dict[tuple[Path, Path], dict[str, bytes]] = {}


def _ref_tables(checkpoint: Checkpoint) -> dict[str, np.ndarray]:
    """The four hash tables of ttiom.ref.engram, in file order and numpy order (n_layers, columns)."""
    args = config(checkpoint.dir)
    tok = tokenizer.load(checkpoint.dir / "tokenizer.json")
    _, size = compressed_token_map(tok)
    if size != args.engram_compressed_vocab_size:  # NgramHash only asserts it
        raise EngramMismatch(f"{_CONFIG} engram_compressed_vocab_size", args.engram_compressed_vocab_size, size)
    h = NgramHash(args, EngramLayout.from_args(args), tok)
    n = len(args.engram_layer_ids)
    return {
        "engram_token_map.weight": h.token_map.numpy().astype("<i4"),
        "engram_primes.weight": h.primes.reshape(n, -1).numpy().astype("<i8"),
        "engram_offsets.weight": h.offsets.numpy().reshape(n, -1).astype("<i8"),
        "engram_multipliers.weight": h.multipliers.numpy().astype("<i8"),
    }


def hash_tables(checkpoint: Checkpoint, ista: Ista) -> dict[str, bytes]:
    """The four hash tables in file order, little-endian, each checked equal to ISTA shard 1's in GGML type, ne and
    bytes (EngramMismatch otherwise: expected is ISTA's, found ttiom.ref's). Memoized per pair of directories."""
    key = (checkpoint.dir.resolve(), ista.dir.resolve())
    if key not in _TABLES:
        tables = {}
        for name, table in _ref_tables(checkpoint).items():
            ttype, ne, payload = ista.engram_tensor(name)
            if ttype != _GGML[table.dtype]:
                raise EngramMismatch(f"{name} type", ttype.name, _GGML[table.dtype].name)
            if ne != table.shape[::-1]:
                raise EngramMismatch(f"{name} ne", ne, table.shape[::-1])
            theirs = np.frombuffer(payload, table.dtype).reshape(table.shape)
            if not np.array_equal(theirs, table):
                at = tuple(int(i) for i in np.argwhere(theirs != table)[0])
                raise EngramMismatch(f"{name}[{', '.join(map(str, at))}]", int(theirs[at]), int(table[at]))
            tables[name] = table.tobytes()
        _TABLES[key] = tables
    return dict(_TABLES[key])


def write_header(path: Path | str, plan: Plan, checkpoint: Checkpoint, ista: Ista) -> None:
    """`path` afresh: the header of D bytes, then zeros (sparse) up to the planned end. Keys and hash tables are
    checked first, so a mismatch writes nothing."""
    check_keys(plan, checkpoint, ista)
    hash_tables(checkpoint, ista)
    tensors = [(e.name, e.ggml_type, e.ne, e.bytes) for e in plan.engram]
    offsets = ttgguf.write_header(path, ENGRAM_ARCH, ENGRAM_D, plan.engram_kvs, tensors)
    for entry, offset in zip(plan.engram, offsets, strict=True):
        if offset != entry.offset:
            os.unlink(path)
            raise EngramMismatch(f"{entry.name} offset", entry.offset, offset)
    os.truncate(path, plan.engram_bytes)


def piece_count(entry: Entry, piece: int = PIECE) -> int:
    """The pieces of the entry's payload, ⌈bytes / piece⌉."""
    return -(-entry.bytes // piece)


def _pwrite(fd: int, data, offset: int) -> None:
    view = memoryview(data).cast("B")
    while len(view):
        n = os.pwrite(fd, view, offset)
        if n == 0:
            raise OSError(f"pwrite wrote nothing at {offset}")
        view, offset = view[n:], offset + n


def _chunk(out: int, sources: dict[str, int], entry: Entry, checkpoint: Checkpoint, blocks: range, hasher) -> None:
    """Blocks [blocks.start, blocks.stop) of the row table: read, placed, written and hashed. Its arrays die on
    return, so at most one chunk is alive at a time."""
    r0, r1 = blocks.start * ROWS_PER_BLOCK, min(blocks.stop * ROWS_PER_BLOCK, entry.rows)
    full, rem = divmod(r1 - r0, ROWS_PER_BLOCK)
    buf = np.zeros((len(blocks), BLOCK_BYTES), np.uint8)
    # A 3-D view: buf[:, :3960].reshape(-1, 264) would be a copy, and assigning into it would leave buf zero.
    slots = buf[:, : ROWS_PER_BLOCK * ROW_BYTES].reshape(len(blocks), ROWS_PER_BLOCK, ROW_BYTES)
    start = 0
    for name in entry.sources:  # weight, then scale
        part = checkpoint.read(name, rows=range(r0, r1))
        width = part.shape[1]
        slots[:full, :, start : start + width] = part[: full * ROWS_PER_BLOCK].reshape(full, ROWS_PER_BLOCK, width)
        if rem:  # the table's last block
            slots[full, :rem, start : start + width] = part[full * ROWS_PER_BLOCK :]
        start += width
        info = checkpoint.tensors[name]
        # the 203 GB stream must not evict PACK's page cache
        os.posix_fadvise(sources[info.file], info.offset + r0 * width, (r1 - r0) * width, os.POSIX_FADV_DONTNEED)
    _pwrite(out, buf, entry.offset + blocks.start * BLOCK_BYTES)
    hasher.update(buf)


def write_rows(
    path: Path | str,
    entry: Entry,
    checkpoint: Checkpoint,
    pieces: range,
    piece: int = PIECE,
    chunk_blocks: int = CHUNK_BLOCKS,
) -> list[bytes]:
    """Writes the row table's bytes [pieces.start * piece, min(pieces.stop * piece, entry.bytes)) into the file
    made by write_header, then fdatasyncs. Returns each piece's digest, in order. Any split of the pieces gives the
    same bytes and digests."""
    if piece % BLOCK_BYTES or not 0 < piece <= PIECE:
        raise ValueError(f"{entry.name}: piece {piece} is no multiple of {BLOCK_BYTES} in (0, {PIECE}]")
    n = piece_count(entry, piece)
    if not (isinstance(pieces, range) and pieces.step == 1 and 0 <= pieces.start <= pieces.stop <= n):
        raise ValueError(f"{entry.name}: pieces {pieces!r} is no step-1 range in range({n})")
    if chunk_blocks <= 0:
        raise ValueError(f"{entry.name}: chunk_blocks {chunk_blocks} is not positive")
    n_blocks, per_piece = entry.bytes // BLOCK_BYTES, piece // BLOCK_BYTES
    files = {checkpoint.tensors[name].file for name in entry.sources}
    out = os.open(path, os.O_WRONLY)
    sources: dict[str, int] = {}
    try:
        for file in files:
            sources[file] = os.open(checkpoint.dir / file, os.O_RDONLY)
        digests = []
        for p in pieces:
            hasher = Hasher()
            end = min((p + 1) * per_piece, n_blocks)
            for b in range(p * per_piece, end, chunk_blocks):
                _chunk(out, sources, entry, checkpoint, range(b, min(b + chunk_blocks, end)), hasher)
            digests.append(hasher.digest())
        os.fdatasync(out)
    finally:
        for fd in (out, *sources.values()):
            os.close(fd)
    return digests


def write_tensor(path: Path | str, entry: Entry, checkpoint: Checkpoint, ista: Ista) -> bytes:
    """Writes one entry's payload into the file made by write_header and returns its cs. Idempotent; safe to run
    concurrently with calls for other entries."""
    if entry.rows is not None:
        return combine_pieces(write_rows(path, entry, checkpoint, range(piece_count(entry))))
    data = hash_tables(checkpoint, ista)[entry.name]
    if len(data) != entry.bytes:
        raise EngramMismatch(f"{entry.name} bytes", entry.bytes, len(data))
    fd = os.open(path, os.O_WRONLY)
    try:
        _pwrite(fd, data, entry.offset)
        os.fdatasync(fd)
    finally:
        os.close(fd)
    return cs(data)


def patch_checksums(path: Path | str, plan: Plan, digests: Mapping[str, bytes]) -> None:
    """Writes `digests` (entry name -> 16-B digest, one per entry) into ttiom-engram.tensor.checksum, then
    fdatasyncs."""
    names = [e.name for e in plan.engram]
    missing, extra = [n for n in names if n not in digests], [n for n in digests if n not in names]
    if missing or extra:
        raise ValueError(f"{path}: checksums missing for {missing}, extra for {extra}")
    ttgguf.patch_array(path, f"{ENGRAM_ARCH}.tensor.checksum", [v for n in names for v in lohi(digests[n])])
    fd = os.open(path, os.O_WRONLY)
    try:
        os.fdatasync(fd)
    finally:
        os.close(fd)
