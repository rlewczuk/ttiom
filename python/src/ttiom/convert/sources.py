# SPDX-License-Identifier: Apache-2.0
"""The converter's sources, indexed from their headers alone: the original checkpoint (safetensors) and ISTA's 4
IQ2_XS shards (GGUF). Payloads are read on demand with os.preadv; no file or mapping stays open between calls, so
the sources pickle to worker processes and are safe across threads."""

import json
import math
import os
import struct
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType

from ttiom.ref.ista import N_SHARDS, shard_files
from ttiom.ref.weights import ModelArgs, config


class SourceError(ValueError):
    """A source's files disagree with each other or are cut short."""


# safetensors dtype -> bytes per element, for the dtypes of the checkpoint
ITEMSIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "I32": 4, "I64": 8}


def _pread(path: Path, offset: int, n: int, what: str) -> np.ndarray:
    """n bytes of `path` at `offset` into one fresh buffer."""
    buf = np.empty(n, np.uint8)
    view, got = memoryview(buf), 0
    fd = os.open(path, os.O_RDONLY)
    try:
        while got < n:
            k = os.preadv(fd, [view[got:]], offset + got)
            if k == 0:
                raise SourceError(f"{path.name}: {what}: {n - got} bytes missing at {offset + got}")
            got += k
    finally:
        os.close(fd)
    return buf


def _stat(root: Path, names: list[str]) -> list[tuple[str, int, int]]:
    return [(name, (s := os.stat(root / name)).st_size, s.st_mtime_ns) for name in names]


class TensorInfo(NamedTuple):
    file: str
    dtype: str  # safetensors dtype
    shape: tuple[int, ...]  # as stored
    offset: int  # absolute, in the file
    nbytes: int


def _safetensors_header(path: Path) -> tuple[dict, int]:
    """A shard's header JSON and where its data section starts."""
    try:
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
    except (OSError, struct.error, ValueError) as e:
        raise SourceError(f"{path.name}: no readable safetensors header: {e}") from e
    return header, 8 + length


class Checkpoint:
    """The original checkpoint by its index and its shards' safetensors headers."""

    METADATA = ("model.safetensors.index.json", "config.json", "inference/config.json", "tokenizer.json")

    def __init__(self, dir: Path | str):
        self.dir = Path(dir)
        weight_map: dict[str, str] = json.loads((self.dir / self.METADATA[0]).read_text())["weight_map"]
        self.files: list[str] = sorted(set(weight_map.values()))
        tensors: dict[str, TensorInfo] = {}
        for file in self.files:
            header, data_start = _safetensors_header(self.dir / file)
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if weight_map.get(name) != file:
                    where = f"in {weight_map[name]}" if name in weight_map else "missing"
                    raise SourceError(f"{file}: holds {name}, which the index lists {where}")
                dtype, shape, (begin, end) = entry["dtype"], tuple(entry["shape"]), entry["data_offsets"]
                if dtype not in ITEMSIZE:
                    raise SourceError(f"{file}: {name}: unknown dtype {dtype}")
                if end - begin != math.prod(shape) * ITEMSIZE[dtype]:
                    raise SourceError(f"{file}: {name}: bytes [{begin}, {end}) do not hold {dtype} {list(shape)}")
                tensors[name] = TensorInfo(file, dtype, shape, data_start + begin, end - begin)
        for name, file in weight_map.items():
            if name not in tensors:
                raise SourceError(f"{file}: lacks {name}, which the index lists there")
        self.tensors: dict[str, TensorInfo] = {name: tensors[name] for name in sorted(tensors)}
        self.args: ModelArgs = config(self.dir)
        self.config_hf = (self.dir / "config.json").read_bytes().decode("utf-8")
        self.config_inference = (self.dir / "inference" / "config.json").read_bytes().decode("utf-8")

    def read(self, name: str, rows: range | None = None) -> np.ndarray:
        """The stored bytes of `name`, uint8 [*shape[:-1], shape[-1] * itemsize] ([nbytes] for a 1-D tensor); with
        `rows` (a step-1 range over dimension 0 of a tensor of 2 or more dimensions), only those rows."""
        info = self.tensors[name]
        shape = (*info.shape[:-1], info.shape[-1] * ITEMSIZE[info.dtype]) if len(info.shape) > 1 else (info.nbytes,)
        offset, n = info.offset, info.nbytes
        if rows is not None:
            ok = isinstance(rows, range) and rows.step == 1 and 0 <= rows.start <= rows.stop <= shape[0]
            if not ok or len(shape) < 2:
                raise ValueError(f"{info.file}: {name} {list(info.shape)}: rows {rows!r} is no step-1 range in it")
            row_bytes = info.nbytes // shape[0] if shape[0] else 0
            offset, n = offset + rows.start * row_bytes, len(rows) * row_bytes
            shape = (len(rows), *shape[1:])
        return _pread(self.dir / info.file, offset, n, name).reshape(shape)

    def stat(self) -> list[tuple[str, int, int]]:
        """(name relative to dir, size, mtime_ns) of the metadata files and every shard."""
        return _stat(self.dir, [*self.METADATA, *self.files])


class IstaTensor(NamedTuple):
    shard: int  # 0-3
    type: GGMLQuantizationType
    ne: tuple[int, ...]  # GGUF order, ne0 first
    offset: int  # absolute, in the shard (gguf-py's ReaderTensor.data_offset)
    nbytes: int


class KV(NamedTuple):
    type: GGUFValueType
    value: Any
    sub_type: GGUFValueType | None  # the element type of an ARRAY


_SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")
_MATRICES = ("gate", "up", "down")
# Shard 1's keys the Host Pack copies (docs/formats.md § Host Pack, Keys) and its shape.
_KEYS = (
    "deepseek41.block_count",
    "deepseek41.expert_count",
    "deepseek41.embedding_length",
    "deepseek41.expert_feed_forward_length",
    "deepseek41.expert_used_count",
    "deepseek41.swiglu_clamp_exp",
)


class Ista:
    """ISTA's 4 IQ2_XS shards in `dir` by their GGUF headers, each parsed once with GGUFReader, which is then
    dropped: only plain values are kept, so no mapping outlives the constructor. Other builds in `dir` are ignored."""

    BUILD = "IQ2_XS"

    def __init__(self, dir: Path | str):
        self.dir = Path(dir)
        self.files: list[str] = shard_files(self.BUILD)
        self.tensors: dict[str, IstaTensor] = {}
        self.engram_keys: dict[str, KV] = {}
        self.keys: dict[str, Any] = {}  # shard 1's _KEYS, plain values (the Host Pack's keys)
        self._data_offsets: list[int] = []
        counts = []
        for shard, file in enumerate(self.files):
            path = self.dir / file
            if not path.is_file():
                raise SourceError(f"{file}: missing in {self.dir}")
            try:
                reader = GGUFReader(path)
            except (OSError, ValueError) as e:
                raise SourceError(f"{file}: no readable GGUF header: {e}") from e
            split = {}
            for key in _SPLIT_KEYS:
                if key not in reader.fields:
                    raise SourceError(f"{file}: no {key}")
                split[key] = int(reader.fields[key].contents())
            if split["split.count"] != N_SHARDS:
                raise SourceError(f"{file}: split.count {split['split.count']}, expected {N_SHARDS}")
            if split["split.no"] != shard:
                raise SourceError(f"{file}: split.no {split['split.no']}, expected {shard}")
            counts.append(split["split.tensors.count"])
            for t in reader.tensors:
                if t.name in self.tensors:
                    raise SourceError(f"{file}: {t.name} is also in {self.files[self.tensors[t.name].shard]}")
                ne = tuple(int(x) for x in t.shape)
                info = IstaTensor(
                    shard, GGMLQuantizationType(int(t.tensor_type)), ne, int(t.data_offset), int(t.n_bytes)
                )
                self.tensors[t.name] = info
            if shard == 0:
                for key in _KEYS:
                    if (field := reader.fields.get(key)) is not None:
                        self.keys[key] = field.contents()
                for key, field in reader.fields.items():
                    if key.startswith("deepseek41.engram"):
                        vtype = GGUFValueType(int(field.types[0]))
                        sub = GGUFValueType(int(field.types[1])) if vtype == GGUFValueType.ARRAY else None
                        self.engram_keys[key] = KV(vtype, field.contents(), sub)
            self._data_offsets.append(int(reader.data_offset))
            del reader
        if len(set(counts)) != 1:
            raise SourceError(f"{self.dir}: split.tensors.count differs between the shards: {counts}")
        self.tensor_count: int = counts[0]
        if len(self.tensors) != self.tensor_count:
            raise SourceError(f"{self.dir}: {len(self.tensors)} tensors, split.tensors.count {self.tensor_count}")

    def expert_type(self, layer: int, matrix: str) -> GGMLQuantizationType:
        """The type of blk.{layer}.ffn_{matrix}_exps.weight; KeyError if there is none."""
        if matrix not in _MATRICES:
            raise KeyError(f"{matrix}: no expert matrix, expected one of {_MATRICES}")
        return self.tensors[f"blk.{layer}.ffn_{matrix}_exps.weight"].type

    def key(self, name: str):
        """Shard 1's value of `name` (one of _KEYS), as gguf-py's contents() gives it; SourceError if it has none."""
        if name not in self.keys:
            raise SourceError(f"{self.files[0]}: no key {name}")
        return self.keys[name]

    def header_bytes(self, shard: int) -> bytes:
        """Bytes [0, data offset) of the shard."""
        return _pread(self.dir / self.files[shard], 0, self._data_offsets[shard], "header").tobytes()

    def engram_tensor(self, name: str) -> tuple[GGMLQuantizationType, tuple[int, ...], bytes]:
        """(type, ne, payload) of one of shard 1's engram_* tensors."""
        info = self.tensors.get(name) if name.startswith("engram_") else None
        if info is None or info.shard != 0:
            raise KeyError(f"{name}: no engram_* tensor of {self.files[0]}")
        return info.type, info.ne, _pread(self.dir / self.files[0], info.offset, info.nbytes, name).tobytes()

    def stat(self) -> list[tuple[str, int, int]]:
        """(name, size, mtime_ns) of the 4 shards."""
        return _stat(self.dir, self.files)
