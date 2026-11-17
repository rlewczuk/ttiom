# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack writer: its plan from the checkpoint's headers, the Coded Form pages of one expert matrix, the
fixed-D header, each tensor's payload at its planned offset, and the checksum patch. docs/formats.md § Coded Pack
defines the bytes; the coded-pack step (coded_pack.py) calls these functions and owns their order. The page layout
is the one MXFP4-PROBE proved lossless (findings.md § Tile layout)."""

import dataclasses
import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import gguf as ttgguf
from ttiom.convert import pack, plan
from ttiom.convert.plan import MODEL_NAME, Entry, PlanError
from ttiom.convert.sources import Checkpoint

CODED_FILE = "coded-pack.gguf"
CODED_ARCH = "ttiom-coded"
CODED_D = plan.PACK_D
CHECKSUM_KEY = f"{CODED_ARCH}.tensor.checksum"
PAGE = 1088
CODES = 512  # a tile's code bytes
CHUNK_BUDGET = pack.CHUNK_BUDGET  # code bytes read per band
S_MIN, S_MAX = 3, 252  # the scale bytes the decode is exact for (§ Page layout, Range)
_MATRICES = ("w1", "w3", "w2")  # gate, up, down

# § Page layout, Codes: the stored nibble of each E2M1 code; 5 and 6 swap (and 13, 14), -0 (8) becomes +0.
NIB = np.array([0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15], np.uint8)
BYTE = (NIB[np.arange(256) & 15] | (NIB[np.arange(256) >> 4] << 4)).astype(np.uint8)


@dataclasses.dataclass(frozen=True)
class CodedPlan:
    entries: tuple[Entry, ...]  # shape = (N, K), the logical matrix W
    kvs: list[tuple]
    converter: str
    bytes: int  # the file
    header: int  # the header without the filler
    sources: tuple[str, ...]  # the checkpoint shards read, in checkpoint order


def _check_scale_range(name: str, scales: np.ndarray) -> None:
    lo, hi = int(scales.min()), int(scales.max())
    if lo < S_MIN or hi > S_MAX:
        raise ValueError(f"{name}: scale bytes {lo}..{hi}, outside {S_MIN}..{S_MAX}, where the Coded Form is exact")


def pages(codes: np.ndarray, scales: np.ndarray, name: str = "matrix") -> np.ndarray:
    """W's checkpoint bytes, codes uint8 [N, K/2] (element 2j in the low nibble of byte j) and E8M0 scales uint8
    [N, K/32], -> uint8 [N·K/2048, 1088] Coded Form pages. N may be any multiple of 32 (a band of whole tile rows)."""
    n, kb = codes.shape
    if n % 32 or kb % 32 or scales.shape != (n, kb // 16):
        raise ValueError(
            f"{name}: codes {list(codes.shape)} and scales {list(scales.shape)} are no [N, K/2] and [N, K/32]"
        )
    _check_scale_range(name, scales)
    rt, ct = n // 32, kb // 16
    # byte (32 tr + 16 ih + fr, 16 tc + 8 jh + b) -> tile (tr, tc), face 2 ih + jh, face row fr, byte b
    c = codes.reshape(rt, 2, 16, ct, 2, 8).transpose(0, 3, 1, 4, 2, 5).reshape(rt * ct, CODES)
    c = BYTE[c]
    e = (scales.reshape(rt, 32, ct).transpose(0, 2, 1).reshape(rt * ct, 32) + 1).astype(np.uint8)
    out = np.empty((rt * ct // 2, PAGE), np.uint8)
    out[:, :512] = c[0::2]
    out[:, 512:544] = e[0::2]
    out[:, 544:576] = e[1::2]
    out[:, 576:] = c[1::2]
    return out


def _spec(checkpoint: Checkpoint, file_index: dict[str, int], name: str) -> dict:
    """One expert matrix's fields but index and offset; PlanError names what does not fit § Page layout."""
    weight, scale = name, name.removesuffix(".weight") + ".scale"
    for t in (weight, scale):
        if t not in checkpoint.tensors:
            raise PlanError(f"{t}: missing in the checkpoint")
    w, s = checkpoint.tensors[weight], checkpoint.tensors[scale]
    if w.dtype != "I8" or len(w.shape) != 2:
        raise PlanError(f"{weight}: {w.dtype} {list(w.shape)}, expected I8 [N, K/2]")
    n, k = w.shape[0], 2 * w.shape[1]
    if s.dtype != "F8_E8M0" or list(s.shape) != [n, k // 32]:
        raise PlanError(f"{scale}: {s.dtype} {list(s.shape)}, expected F8_E8M0 {[n, k // 32]}")
    if n % 32 or k % 64:
        raise PlanError(f"{weight}: W [{n}, {k}]: N must be a multiple of 32 and K of 64")
    if s.file != w.file:
        raise PlanError(f"{scale}: in {s.file}, but its weight {weight} is in {w.file}")
    p = n * k // 2048
    return {
        "name": name,
        "ggml_type": GGMLQuantizationType.I8,
        "ne": (PAGE, p),
        "bytes": PAGE * p,
        "sources": (weight, scale),
        "source_file": file_index[w.file],
        "shape": (n, k),
    }


def _kvs(checkpoint: Checkpoint, entries: tuple[Entry, ...], conv: str) -> list[tuple]:
    """§ Coded Pack § Keys without general.architecture, general.alignment and the filler."""
    a, args, V = CODED_ARCH, checkpoint.args, GGUFValueType
    return [
        ("general.name", V.STRING, MODEL_NAME),
        (f"{a}.version_major", V.UINT32, 1),
        (f"{a}.version_minor", V.UINT32, 0),
        (f"{a}.converter", V.STRING, conv),
        (f"{a}.config.hf", V.STRING, checkpoint.config_hf),
        (f"{a}.config.inference", V.STRING, checkpoint.config_inference),
        (f"{a}.expert.layers", V.UINT32, args.n_layers),
        (f"{a}.expert.count", V.UINT32, args.n_routed_experts),
        (f"{a}.source.files", V.ARRAY, list(checkpoint.files), V.STRING),
        (f"{a}.tensor.shape", V.ARRAY, [v for e in entries for v in e.shape], V.UINT32),
        (f"{a}.tensor.source", V.ARRAY, [",".join(e.sources) for e in entries], V.STRING),
        (f"{a}.tensor.source_file", V.ARRAY, [e.source_file for e in entries], V.UINT16),
        (f"{a}.tensor.checksum", V.ARRAY, [0] * (2 * len(entries)), V.UINT64),
    ]


def make_plan(checkpoint: Checkpoint, conv: str | None = None) -> CodedPlan:
    """The Coded Pack of `checkpoint`'s Routed Experts (§ Tensor order and names); conv: the converter string (None:
    this checkout's)."""
    args = checkpoint.args
    file_index = {f: i for i, f in enumerate(checkpoint.files)}
    names = [
        f"layers.{layer}.ffn.experts.{e}.{w}.weight"
        for layer in range(args.n_layers)
        for e in range(args.n_routed_experts)
        for w in _MATRICES
    ]
    entries, size = plan._entries([_spec(checkpoint, file_index, name) for name in names], CODED_D)
    conv = plan.converter() if conv is None else conv
    kvs = _kvs(checkpoint, entries, conv)
    used = {e.source_file for e in entries}
    return CodedPlan(
        entries=entries,
        kvs=kvs,
        converter=conv,
        bytes=size,
        header=plan._header(CODED_ARCH, CODED_D, kvs, entries),
        sources=tuple(f for i, f in enumerate(checkpoint.files) if i in used),
    )


def plan_hash(p: CodedPlan, checkpoint: Checkpoint) -> str:
    """The cs_hex over the plan (the converter, the entries and the keys) and the checkpoint's names, sizes and
    mtimes: what a resumed step must find unchanged."""
    doc = {"converter": p.converter, "entries": p.entries, "kvs": p.kvs, "sources": checkpoint.stat()}
    text = json.dumps(plan._jsonable(doc), sort_keys=True, separators=(",", ":"))
    return ttgguf.cs_hex(text.encode("utf-8"))


def write_header(path: Path | str, p: CodedPlan) -> None:
    """Creates `path` afresh: the header with zeroed checksums, then sparse zeros up to the planned end."""
    Path(path).unlink(missing_ok=True)
    tensors = [(e.name, e.ggml_type, e.ne, e.bytes) for e in p.entries]
    offsets = ttgguf.write_header(path, CODED_ARCH, CODED_D, p.kvs, tensors)
    for e, offset in zip(p.entries, offsets, strict=True):
        if offset != e.offset:
            raise ValueError(f"{e.name}: the header puts it at {offset}, the plan at {e.offset}")
    if (end := os.stat(path).st_size) != p.bytes:
        raise ValueError(f"{path}: the file ends at {end}, the plan at {p.bytes}")
    pack.sync(path)


def write_tensor(path: Path | str, entry: Entry, checkpoint: Checkpoint, budget: int = CHUNK_BUDGET) -> bytes:
    """Writes the entry's pages at its offset of the existing file, in bands of whole tile rows, and returns their
    16-B canonical digest. Its own fd, never truncating: tensors can be written concurrently, and a rewrite is
    idempotent. A scale byte outside S_MIN..S_MAX fails before any write."""
    weight, scale = entry.sources
    n, k = entry.shape
    scales = checkpoint.read(scale)  # whole: 368,640 B on the real model
    _check_scale_range(entry.name, scales)
    band = min(n, max(32, budget // (k // 2) // 32 * 32))
    bands = (range(row, min(row + band, n)) for row in range(0, n, band))
    chunks = (pages(checkpoint.read(weight, rows=r), scales[r.start : r.stop], entry.name) for r in bands)
    return pack.write_chunks(path, entry, chunks)


def patch_checksums(path: Path | str, p: CodedPlan, digests: Mapping[str, bytes]) -> None:
    """Writes each tensor's 16-B canonical digest into the checksum array, in plan order."""
    names = [e.name for e in p.entries]
    missing = [n for n in names if n not in digests]
    extra = sorted(set(digests) - set(names))
    if missing:
        raise ValueError(f"{missing[0]}: no digest ({len(missing)} tensors without one)")
    if extra:
        raise ValueError(f"{extra[0]}: a digest for no tensor of the plan ({len(extra)} in all)")
    ttgguf.patch_array(path, CHECKSUM_KEY, [v for n in names for v in ttgguf.lohi(digests[n])])
    pack.sync(path)
