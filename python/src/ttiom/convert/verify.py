# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert verify: the quick and full checks of a Model Directory (docs/formats.md § Quick check, § Full check).

The converter's own checker, independent of LOADER's C++ ModelDir. Its checks have the order and the conditions of
src/loader/model_dir.cpp, device_pack.cpp, engram_file.cpp and ista.cpp, so both checkers fail first on the same fault.
"""

import argparse
import dataclasses
import errno
import json
import mmap
import os
import re
import stat
import struct
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
import xxhash

from ttiom import paths
from ttiom.convert.gguf import PIECE, combine_pieces, cs_file


@dataclass(frozen=True)
class ModelShape:
    """LOADER's ttiom::ModelShape: the dimensions every file must have; defaults = docs/formats.md."""

    layers: int = 40
    experts: int = 384
    hidden: int = 5120
    intermediate: int = 2304
    ista_tensors: int = 1008


REAL = ModelShape()


class VerifyError(ValueError):
    """A failed check. file: a name in the directory, or the manifest's own file name; tensor: the Pack or Engram
    File tensor, when there is one."""

    def __init__(self, file: str, tensor: str | None, reason: str) -> None:
        super().__init__(f"{file}: {tensor}: {reason}" if tensor is not None else f"{file}: {reason}")
        self.file = file
        self.tensor = tensor
        self.reason = reason


@dataclass(frozen=True)
class Report:
    """What full_check hashed."""

    files: int
    tensors: int
    bytes: int
    seconds: float


MANIFEST = "manifest.json"
LEARNED = "usage-profile.learned"
PACK_D = 1 << 24
ENGRAM_D = 1 << 16
SHARDS = 4


def shard_name(i: int) -> str:
    return f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-0000{i + 1}-of-00004.gguf"


@dataclass(frozen=True)
class _Fixed:
    name: str
    role: str
    format: str
    major: int
    header_bytes: int  # 0: covers the file
    optional: bool = False  # a directory may lack it (the Host Pack)


# docs/formats.md § Model Directory: the files every Model Directory lists, and the optional Host Pack.
FIXED = (
    _Fixed("device-pack.gguf", "device-pack", "ttiom-pack", 2, PACK_D),
    _Fixed("engram.gguf", "engram", "ttiom-engram", 1, ENGRAM_D),
    *(_Fixed(shard_name(i), "ista-shard", "gguf", 3, 0) for i in range(SHARDS)),
    _Fixed("usage-profile.shipped", "usage-profile", "ttiom-usage-profile", 1, 0),
    _Fixed("coded-pack.gguf", "coded-pack", "ttiom-coded", 1, PACK_D),
    _Fixed("host-pack.gguf", "host-pack", "ttiom-host", 1, PACK_D, optional=True),
)
_PACK, _ENGRAM, _PROFILE, _CODED, _HOST = 0, 1, 2 + SHARDS, 3 + SHARDS, 4 + SHARDS
CODED_ARCH = FIXED[_CODED].format
HOST_ARCH = FIXED[_HOST].format


@dataclass
class _Entry:
    name: str
    role: str
    format: str
    major: int
    size: int
    checksum: bytes
    header_bytes: int | None  # None: covers the file


# The manifest (quick check step 1).


def _json_type(v) -> str:
    """nlohmann json's type names, as LOADER's messages use them."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int | float):
        return "number"
    return {str: "string", list: "array", dict: "object"}.get(type(v), type(v).__name__)


def _unsigned(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


class _Manifest:
    """Reads the manifest's fields. A fault of the manifest itself names its file; a fault of one well-named entry
    names that entry's file, and the message names the manifest and files[i]."""

    def __init__(self, name: str) -> None:
        self.name = name

    def fail(self, where: str, reason: str, file: str | None = None):
        prefix = self.name if file is not None else ""
        where = " ".join(p for p in (prefix, where) if p)
        raise VerifyError(file or self.name, None, f"{where}: {reason}" if where else reason)

    def field(self, obj, key: str, where: str, file: str | None = None):
        if not isinstance(obj, dict):
            self.fail(where, f"expected an object, found {_json_type(obj)}", file)
        if key not in obj:
            self.fail(where, f"key {key} is missing", file)
        return obj[key]

    def string(self, obj, key: str, where: str, file: str | None = None) -> str:
        v = self.field(obj, key, where, file)
        if not isinstance(v, str):
            self.fail(where, f"key {key}: expected a string, found {_json_type(v)} {json.dumps(v)}", file)
        return v

    def unsigned(self, obj, key: str, where: str, file: str | None = None) -> int:
        v = self.field(obj, key, where, file)
        if not _unsigned(v):
            self.fail(where, f"key {key}: expected an unsigned integer, found {_json_type(v)} {json.dumps(v)}", file)
        return v

    def version(self, obj, where: str, file: str | None = None) -> list[int]:
        v = self.field(obj, "version", where, file)
        if not (isinstance(v, list) and len(v) == 2 and all(map(_unsigned, v))):
            self.fail(where, f"key version: expected [major, minor], found {json.dumps(v)}", file)
        return v


def _read_manifest(path: Path) -> dict:
    if not path.is_file():
        raise VerifyError(path.name, None, "missing or not a regular file; the Model Directory is incomplete")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise VerifyError(path.name, None, str(e)) from e


def _check_manifest_header(r: _Manifest, manifest) -> None:
    if (format_ := r.string(manifest, "format", "")) != "ttiom-manifest":
        r.fail("", f'format "{format_}", expected "ttiom-manifest"')
    if (v := r.version(manifest, ""))[0] != 1:
        r.fail("", f"version [{v[0]}, {v[1]}]: major {v[0]}, this reader knows 1")
    cs = r.field(manifest, "checksum", "")
    if (algorithm := r.string(cs, "algorithm", "checksum")) != "xxh3-128":
        r.fail("checksum", f'algorithm "{algorithm}", expected "xxh3-128"')
    if (piece := r.unsigned(cs, "piece_bytes", "checksum")) != PIECE:
        r.fail("checksum", f"piece_bytes {piece}, expected {PIECE}")


def _listable_problem(name: str) -> str | None:
    """A plain file name the manifest may list: never a path, the manifest itself, the learned profile, its temporary
    or a tool's .ttiom- file."""
    if name in ("", ".", "..") or "/" in name or "\0" in name:
        return "is not a plain file name"
    if name in (MANIFEST, LEARNED, LEARNED + ".tmp") or name.startswith(".ttiom-"):
        return "is a file the manifest never lists"
    return None


_HEX = re.compile(r"[0-9a-fA-F]{32}")


def _read_entry(r: _Manifest, obj, index: int) -> _Entry:
    where = f"files[{index}]"
    name = r.string(obj, "name", where)
    where += f" ({name})"
    if (problem := _listable_problem(name)) is not None:
        r.fail(where, f'name "{name}" {problem}')
    role = r.string(obj, "role", where, name)
    format_ = r.string(obj, "format", where, name)
    major = r.version(obj, where, name)[0]
    size = r.unsigned(obj, "size", where, name)
    hex_ = r.string(obj, "checksum", where, name)
    if not _HEX.fullmatch(hex_):
        r.fail(where, f'key checksum: "{hex_}" is not 32 hex digits', name)
    covers = r.string(obj, "covers", where, name)
    header_bytes = None
    if covers == "header":
        header_bytes = r.unsigned(obj, "header_bytes", where, name)
    elif covers != "file":
        r.fail(where, f'key covers: "{covers}", expected "file" or "header"', name)
    return _Entry(name, role, format_, major, size, bytes.fromhex(hex_), header_bytes)


def _check_fixed_entry(r: _Manifest, e: _Entry, f: _Fixed, where: str) -> None:
    if e.role != f.role:
        r.fail(where, f'role "{e.role}", expected "{f.role}"', e.name)
    if e.format != f.format:
        r.fail(where, f'format "{e.format}", expected "{f.format}"', e.name)
    if e.major != f.major:
        r.fail(where, f"version major {e.major}, this reader knows {f.major} for {f.format}", e.name)

    def covers(header: bool) -> str:
        return '"header"' if header else '"file"'

    if (e.header_bytes is not None) != (f.header_bytes != 0):
        r.fail(where, f"covers {covers(e.header_bytes is not None)}, expected {covers(f.header_bytes != 0)}", e.name)
    if f.header_bytes and e.header_bytes != f.header_bytes:
        r.fail(where, f"header_bytes {e.header_bytes}, expected {f.header_bytes}", e.name)


def _read_entries(r: _Manifest, manifest) -> tuple[list[_Entry], list[int]]:
    """The entries in manifest order, and the index among them of each FIXED file (-1: an optional one not listed)."""
    files = r.field(manifest, "files", "")
    if not isinstance(files, list):
        r.fail("", f"key files: expected an array, found {_json_type(files)}")
    entries: list[_Entry] = []
    fixed = [-1] * len(FIXED)
    seen = set()
    for i, obj in enumerate(files):
        e = _read_entry(r, obj, i)
        where = f"files[{i}] ({e.name})"
        if e.name in seen:
            r.fail(where, "the name is listed twice", e.name)
        seen.add(e.name)
        for k, f in enumerate(FIXED):
            if f.name == e.name:
                _check_fixed_entry(r, e, f, where)
                fixed[k] = i
        entries.append(e)
    for k, f in enumerate(FIXED):
        if fixed[k] < 0 and not f.optional:
            r.fail("files", f"no entry for {f.name}", f.name)
    return entries, fixed


def _sources(r: _Manifest, manifest, index: int, name: str) -> list[tuple[str, int]]:
    """(name, size) of each of files[index].sources."""
    where = f"files[{index}] ({name})"
    sources = r.field(manifest["files"][index], "sources", where, name)
    if not isinstance(sources, list):
        r.fail(where, f"key sources: expected an array, found {_json_type(sources)}", name)
    out = []
    for j, source in enumerate(sources):
        at = f"{where} sources[{j}]"
        out.append((r.string(source, "name", at, name), r.unsigned(source, "size", at, name)))
    return out


def _check_files(dir: Path, entries: list[_Entry], manifest_name: str) -> None:
    """Every entry is a regular file of its size, at least its header long."""
    for e in entries:
        try:
            st = os.stat(dir / e.name)
        except FileNotFoundError:
            raise VerifyError(e.name, None, f"listed in {manifest_name} but missing") from None
        except OSError as error:
            raise VerifyError(e.name, None, f"cannot stat: {error}") from error
        if not stat.S_ISREG(st.st_mode):
            raise VerifyError(e.name, None, f"listed in {manifest_name} but not a regular file")
        if st.st_size != e.size:
            raise VerifyError(e.name, None, f"size {st.st_size}, {manifest_name} {e.size}")
        if e.header_bytes is not None and st.st_size < e.header_bytes:
            raise VerifyError(
                e.name, None, f"size {st.st_size} is less than the manifest's header_bytes {e.header_bytes}"
            )


# GGUF headers through gguf-py.

_VT = gguf.GGUFValueType
_QT = gguf.GGMLQuantizationType


class _Gguf:
    """One GGUF header read by gguf-py's GGUFReader; every failure names the file."""

    def __init__(self, dir: Path, name: str) -> None:
        self.name = name
        try:
            self.reader = gguf.GGUFReader(dir / name)
        except OSError as e:
            raise VerifyError(name, None, f"cannot read: {e}") from e
        except Exception as e:  # gguf-py raises ValueError, KeyError, IndexError, struct.error, ... on a bad header
            raise VerifyError(name, None, f"gguf-py cannot parse the header: {type(e).__name__}: {e}") from e
        if (version := int(self.reader.fields["GGUF.version"].parts[0][0])) != 3:
            self.fail(f"GGUF version {version} is not supported, only version 3")
        # A tensor ending past the file end never gets here: gguf-py's reshape of its data raises a ValueError.

    def fail(self, reason: str, tensor: str | None = None):
        raise VerifyError(self.name, tensor, reason)

    @property
    def tensors(self) -> list:
        return self.reader.tensors

    @property
    def data_offset(self) -> int:
        return int(self.reader.data_offset)

    @property
    def alignment(self) -> int:
        return int(self.reader.alignment)

    def keys(self) -> list[str]:
        return [k for k in self.reader.fields if not k.startswith("GGUF.")]  # gguf-py's pseudo-fields

    def _types(self, key: str) -> tuple[_VT, bool, int] | None:
        """(type, is array, count) of the key, None if missing."""
        field = self.reader.fields.get(key)
        if field is None or key.startswith("GGUF."):
            return None
        if field.types[0] != _VT.ARRAY:
            return field.types[0], False, 1
        # parts: key length, key, value type, element type, count, elements
        return _VT(int(field.parts[3][0])), True, int(field.parts[4][0])

    def describe(self, key: str) -> str:
        info = self._types(key)
        if info is None:
            return "no such key"
        vtype, array, count = info
        return f"ARRAY[{vtype.name}] of {count}" if array else f"a {vtype.name} scalar"

    def _check_type(self, key: str, vtype: _VT, array: bool) -> None:
        info = self._types(key)
        requested = f"ARRAY[{vtype.name}]" if array else vtype.name
        if info is None:
            self.fail(f"key '{key}': missing, requested {requested}")
        if info[0] != vtype or info[1] != array:
            self.fail(f"key '{key}': stored {self.describe(key)}, requested {requested}")

    def has(self, key: str, vtype: _VT, array: bool, count: int) -> bool:
        return self._types(key) == (vtype, array, count)

    def get(self, key: str, vtype: _VT):
        self._check_type(key, vtype, False)
        field = self.reader.fields[key]
        return str(field.parts[-1].tobytes(), encoding="utf-8") if vtype == _VT.STRING else int(field.parts[-1][0])

    def array(self, key: str, vtype: _VT):
        """A numpy view of the elements, or a list of str."""
        self._check_type(key, vtype, True)
        field = self.reader.fields[key]
        if vtype == _VT.STRING:
            return field.contents()
        count = int(field.parts[4][0])
        dtype = np.dtype(gguf.GGUFReader.gguf_scalar_to_np[vtype]).newbyteorder("<")
        first = field.offset + 8 + len(key.encode()) + 4 + 4 + 8
        return self.reader.data[first : first + count * dtype.itemsize].view(dtype)


def _digest(lo: int, hi: int) -> bytes:
    """The canonical digest of a GGUF checksum pair (docs/formats.md § Checksum)."""
    return hi.to_bytes(8, "big") + lo.to_bytes(8, "big")


@dataclass(frozen=True)
class _Tensor:
    """A Pack, Engram File or Coded Pack tensor: what the full check hashes, and the per-tensor metadata the shape
    checks read."""

    name: str
    offset: int
    size: int
    checksum: bytes
    format: int = 0
    tile: tuple[int, ...] = ()
    shape: tuple[int, ...] = ()


# The Device Pack (LOADER's DevicePack::open, items 1-3).

PACK_ARCH = "ttiom-pack"
_FORMATS = ("bf16", "fp32")
_TILE_BYTES = (2048, 4096)
# docs/formats.md § Keys: the per-tensor arrays of n, 4n, 3n and 2n elements.
_PACK_ARRAYS = (
    ("tensor.format", _VT.UINT8, 1),
    ("tensor.orientation", _VT.UINT8, 1),
    ("tensor.tile", _VT.UINT8, 4),
    ("tensor.shape", _VT.UINT32, 3),
    ("tensor.padded_shape", _VT.UINT32, 3),
    ("tensor.source", _VT.STRING, 1),
    ("tensor.source_file", _VT.UINT16, 1),
    ("tensor.checksum", _VT.UINT64, 2),
)


def _round_up_32(x: int) -> int:
    return (x + 31) // 32 * 32


def _braces(values) -> str:
    return "{" + ", ".join(str(v) for v in values) + "}"


def _open_header(g: _Gguf, arch: str, arrays, major: int) -> tuple[list, int]:
    """§ Quick check step 3, common to the Pack and the Coded Pack: the architecture, major version (the reader's
    `major`), alignment and data offset, and the per-tensor arrays (element i of each describes tensor info i).
    Returns the tensor infos and the length of <arch>.source.files."""
    major_key = f"{arch}.version_major"
    if (found := g.get("general.architecture", _VT.STRING)) != arch:
        g.fail(f"general.architecture: {found}, expected {arch}")
    if (found_major := g.get(major_key, _VT.UINT32)) != major:
        g.fail(f"{major_key}: {found_major}, this reader knows {major}")
    if (alignment := g.get("general.alignment", _VT.UINT32)) != 4096:
        g.fail(f"general.alignment: {alignment}, expected 4096")
    if g.data_offset != PACK_D:
        g.fail(f"data section at {g.data_offset}, expected {PACK_D}")
    infos = g.tensors
    n = len(infos)
    for name, vtype, per_tensor in arrays:
        k = f"{arch}.{name}"
        if not g.has(k, vtype, True, per_tensor * n):
            g.fail(f"{k}: expected ARRAY[{vtype.name}] of {per_tensor * n} elements, found {g.describe(k)}")
    return infos, len(g.array(f"{arch}.source.files", _VT.STRING))


def _open_pack(g: _Gguf) -> list[_Tensor]:
    def key(name: str) -> str:
        return f"{PACK_ARCH}.{name}"

    # 1. Architecture, major version, alignment, data offset; 2. the per-tensor arrays.
    infos, source_file_count = _open_header(g, PACK_ARCH, _PACK_ARRAYS, FIXED[_PACK].major)
    formats = g.array(key("tensor.format"), _VT.UINT8).tolist()
    orientations = g.array(key("tensor.orientation"), _VT.UINT8).tolist()
    tiles = g.array(key("tensor.tile"), _VT.UINT8).tolist()
    shapes = g.array(key("tensor.shape"), _VT.UINT32).tolist()
    padded_shapes = g.array(key("tensor.padded_shape"), _VT.UINT32).tolist()
    source_files = g.array(key("tensor.source_file"), _VT.UINT16).tolist()
    checksums = g.array(key("tensor.checksum"), _VT.UINT64).tolist()

    # 3. Per tensor, in LOADER's order, so each broken file stops at its own item.
    tensors = []
    for i, info in enumerate(infos):

        def fail(k: str, reason: str, name=info.name) -> None:
            g.fail(f"{key(k)}: {reason}" if k else reason, name)

        ne = info.shape.tolist()
        if info.tensor_type != _QT.I8 or len(ne) != 2:
            fail("", f"GGUF type {info.tensor_type.name} with {len(ne)} dimensions, expected I8 with 2")
        format_ = formats[i]
        if format_ > 1:
            fail("tensor.format", f"code {format_}, expected 0 or 1")
        if orientations[i] > 1:
            fail("tensor.orientation", f"code {orientations[i]}, expected 0 or 1")
        tile = tuple(tiles[4 * i : 4 * i + 4])
        tiled, row_major = tile == (32, 32, 16, 16), tile == (0, 0, 0, 0)
        if not tiled and not row_major:
            fail("tensor.tile", f"{', '.join(map(str, tile))}, expected 32, 32, 16, 16 or 0, 0, 0, 0")
        shape = tuple(shapes[3 * i : 3 * i + 3])
        padded = tuple(padded_shapes[3 * i : 3 * i + 3])
        expected_padded = (shape[0], *(shape[1:] if row_major else map(_round_up_32, shape[1:])))
        if padded != expected_padded:
            fail("tensor.padded_shape", f"{_braces(padded)}, expected {_braces(expected_padded)}")
        if row_major:
            ne0 = shape[2] * (2 if format_ == 0 else 4)
            size = ne0 * shape[0] * shape[1]
        else:
            ne0 = _TILE_BYTES[format_]
            size = padded[0] * (padded[1] // 32) * (padded[2] // 32) * ne0
        if info.n_bytes != size or ne[0] != ne0:
            fail(
                "",
                f"GGUF size {info.n_bytes} with ne0 {ne[0]}, but {key('tensor.format')} {_FORMATS[format_]} and "
                f"{key('tensor.padded_shape')} {_braces(padded)} give {size} with ne0 {ne0}",
            )
        if source_files[i] >= source_file_count:
            fail(
                "tensor.source_file",
                f"{source_files[i]}, but {key('source.files')} has {source_file_count} entries",
            )
        checksum = _digest(checksums[2 * i], checksums[2 * i + 1])
        tensors.append(_Tensor(info.name, int(info.data_offset), int(info.n_bytes), checksum, format_, tile, shape))
    return tensors


# The Engram File (LOADER's EngramFile::open).

ENGRAM_ARCH = "ttiom-engram"
_ROW_BYTES, _ROWS_PER_BLOCK, _BLOCK_BYTES = 264, 15, 4096
_TABLES, _COLUMNS, _MULTIPLIERS, _ENGRAM_TENSORS = 2, 24, 4, 6


def _open_engram(g: _Gguf) -> list[_Tensor]:
    def key(name: str) -> str:
        return f"{ENGRAM_ARCH}.{name}"

    def equal(name: str, got: int, expected: int) -> None:
        if got != expected:
            g.fail(f"{name} is {got}, not {expected}")

    def key_equal(name: str, expected: int) -> None:
        equal(key(name), g.get(key(name), _VT.UINT32), expected)

    def tensor(i: int, name: str, type_: _QT, ne: list[int]) -> None:
        t = g.tensors[i]
        if t.name != name:
            g.fail(f"tensor {i} is '{t.name}', not '{name}'")
        if t.tensor_type != type_:
            g.fail(f"tensor '{name}' has type {t.tensor_type.name}, not {type_.name}", name)
        if (found := t.shape.tolist()) != ne:
            g.fail(f"tensor '{name}' has ne {found}, not {ne}", name)

    if (arch := g.get("general.architecture", _VT.STRING)) != ENGRAM_ARCH:
        g.fail(f"general.architecture is '{arch}', not '{ENGRAM_ARCH}'")
    key_equal("version_major", 1)
    equal("general.alignment", g.alignment, 4096)
    equal(f"the data section (at the end of {key('header_pad')})", g.data_offset, ENGRAM_D)
    key_equal("row_bytes", _ROW_BYTES)
    key_equal("rows_per_block", _ROWS_PER_BLOCK)
    key_equal("block_bytes", _BLOCK_BYTES)

    layer_ids = g.array(key("layer_ids"), _VT.INT32).tolist()
    num_embeddings = g.array(key("num_embeddings"), _VT.INT32).tolist()
    equal(f"{key('layer_ids')} length", len(layer_ids), _TABLES)
    equal(f"{key('num_embeddings')} length", len(num_embeddings), _TABLES)
    for i, rows in enumerate(num_embeddings):
        if rows < 1:
            g.fail(f"{key('num_embeddings')}[{i}] is {rows}, not >= 1")

    equal("the tensor count", len(g.tensors), _ENGRAM_TENSORS)
    for i in range(_TABLES):
        blocks = (num_embeddings[i] + _ROWS_PER_BLOCK - 1) // _ROWS_PER_BLOCK
        tensor(i, f"layers.{layer_ids[i]}.engram.rows", _QT.I8, [_BLOCK_BYTES, blocks])
    token_map_ne = g.tensors[2].shape.tolist()
    vocab = token_map_ne[0] if token_map_ne else 0
    tensor(2, "engram_token_map.weight", _QT.I32, [vocab])
    tensor(3, "engram_primes.weight", _QT.I64, [_COLUMNS, _TABLES])
    tensor(4, "engram_offsets.weight", _QT.I64, [_COLUMNS, _TABLES])
    tensor(5, "engram_multipliers.weight", _QT.I64, [_MULTIPLIERS, _TABLES])

    equal(f"{key('tensor.source')} length", len(g.array(key("tensor.source"), _VT.STRING)), _ENGRAM_TENSORS)
    source_files = len(g.array(key("source.files"), _VT.STRING))
    source_file = g.array(key("tensor.source_file"), _VT.UINT16).tolist()
    equal(f"{key('tensor.source_file')} length", len(source_file), _ENGRAM_TENSORS)
    for i, f in enumerate(source_file):
        if f >= source_files:
            g.fail(f"{key('tensor.source_file')}[{i}] is {f}, but {key('source.files')} has {source_files}")
    checksums = g.array(key("tensor.checksum"), _VT.UINT64).tolist()
    equal(f"{key('tensor.checksum')} length", len(checksums), 2 * _ENGRAM_TENSORS)
    if (pad := g.get(key("pad_token_id"), _VT.UINT32)) >= vocab:
        g.fail(f"{key('pad_token_id')} is {pad}, not below the token map's {vocab}")
    return [
        _Tensor(t.name, int(t.data_offset), int(t.n_bytes), _digest(checksums[2 * i], checksums[2 * i + 1]))
        for i, t in enumerate(g.tensors)
    ]


# The Coded Pack (docs/formats.md § Quick check step 3, Coded Pack bullets).

_PAGE = 1088
_MATRICES = ("w1", "w3", "w2")  # gate, up, down: docs/formats.md § Coded Pack, Tensor order and names
_CODED_ARRAYS = (
    ("tensor.shape", _VT.UINT32, 2),
    ("tensor.source", _VT.STRING, 1),
    ("tensor.source_file", _VT.UINT16, 1),
    ("tensor.checksum", _VT.UINT64, 2),
)


def _open_coded(g: _Gguf) -> list[_Tensor]:
    def key(name: str) -> str:
        return f"{CODED_ARCH}.{name}"

    infos, source_file_count = _open_header(g, CODED_ARCH, _CODED_ARRAYS, FIXED[_CODED].major)
    n = len(infos)
    shapes = g.array(key("tensor.shape"), _VT.UINT32).tolist()
    source_files = g.array(key("tensor.source_file"), _VT.UINT16).tolist()
    checksums = g.array(key("tensor.checksum"), _VT.UINT64).tolist()

    tensors = []
    for i, info in enumerate(infos):
        shape = tuple(shapes[2 * i : 2 * i + 2])
        pages, rest = divmod(shape[0] * shape[1], 2048)
        ne = info.shape.tolist()
        if info.tensor_type != _QT.I8 or ne != [_PAGE, pages] or rest:
            g.fail(
                f"GGUF type {info.tensor_type.name} with ne {ne}, but {key('tensor.shape')} {_braces(shape)} gives "
                f"I8 with ne [{_PAGE}, N·K / 2048]",
                info.name,
            )
        if source_files[i] >= source_file_count:
            g.fail(
                f"{key('tensor.source_file')}: {source_files[i]}, but {key('source.files')} has {source_file_count} "
                "entries",
                info.name,
            )
        checksum = _digest(checksums[2 * i], checksums[2 * i + 1])
        tensors.append(_Tensor(info.name, int(info.data_offset), int(info.n_bytes), checksum, shape=shape))

    layers = g.get(key("expert.layers"), _VT.UINT32)
    count = g.get(key("expert.count"), _VT.UINT32)
    if 3 * layers * count != n:  # the expert matrices and nothing else (§ Coded Pack)
        g.fail(
            f"{key('expert.layers')} {layers} and {key('expert.count')} {count} give {3 * layers * count} expert "
            f"tensors, the file has {n} tensors, and the Coded Pack holds nothing else"
        )
    for layer in range(layers):
        for e in range(count):
            first = 3 * (layer * count + e)
            for m in range(3):
                t = tensors[first + m]
                if t.name != (expected := f"layers.{layer}.ffn.experts.{e}.{_MATRICES[m]}.weight"):
                    g.fail(f"tensor {first + m} is {t.name}, expected {expected}")
                ref = tensors[3 * layer * count + m]
                if t.shape != ref.shape:
                    g.fail(
                        f"{key('tensor.shape')}: {_braces(t.shape)}, but {ref.name} has {_braces(ref.shape)} "
                        "(one per layer and matrix)",
                        t.name,
                    )
    return tensors


def _check_same_model(coded: _Gguf, pack: _Gguf, coded_sources, pack_sources) -> None:
    """§ Coded Pack, Keys: the Coded Pack belongs to the Device Pack's model."""
    if (a := coded.get("general.name", _VT.STRING)) != (b := pack.get("general.name", _VT.STRING)):
        coded.fail(f"general.name {a!r}, the Device Pack's is {b!r}")
    for k in ("config.hf", "config.inference"):
        if coded.get(f"{CODED_ARCH}.{k}", _VT.STRING) != pack.get(f"{PACK_ARCH}.{k}", _VT.STRING):
            coded.fail(f"{CODED_ARCH}.{k} differs from the Device Pack's {PACK_ARCH}.{k}")
    for k in ("expert.layers", "expert.count"):
        a, b = coded.get(f"{CODED_ARCH}.{k}", _VT.UINT32), pack.get(f"{PACK_ARCH}.{k}", _VT.UINT32)
        if a != b:
            coded.fail(f"{CODED_ARCH}.{k} {a}, the Device Pack's {PACK_ARCH}.{k} is {b}")
    sizes = dict(pack_sources)
    for name, size in coded_sources:
        if sizes.get(name) != size:
            found = (
                "not among the Device Pack's sources" if name not in sizes else f"the Device Pack's has {sizes[name]}"
            )
            coded.fail(f"manifest source {name} of {size} B: {found}")


def _check_header_checksum(dir: Path, e: _Entry) -> None:
    """[0, header_bytes) hashed before the header is parsed, so a corrupted header fails as a manifest mismatch."""
    try:
        found = cs_file(dir / e.name, 0, e.header_bytes)
    except (OSError, ValueError) as error:  # ValueError: the file is shorter than its stat said
        raise VerifyError(e.name, None, f"cannot read: {error}") from error
    if found != e.checksum:
        raise VerifyError(
            e.name,
            None,
            f"header [0, {e.header_bytes}) checksum {found.hex()} does not match the manifest's {e.checksum.hex()}",
        )


def _check_version_major(g: _Gguf, arch: str, e: _Entry) -> None:
    if (major := g.get(f"{arch}.version_major", _VT.UINT32)) != e.major:
        g.fail(f"{arch}.version_major {major}, manifest {e.major}")


# The Host Pack (docs/formats.md § Quick check step 3, Host Pack bullets).

# § Host Variants' slice table: bytes per 256-value block of each Host Variant type.
_HOST_BLOCK_BYTES = {_QT.IQ2_XXS: 66, _QT.IQ2_XS: 74, _QT.IQ2_S: 82, _QT.IQ3_XXS: 98}


def _pad4096(x: int) -> int:
    return -(-x // 4096) * 4096


def _open_host(g: _Gguf, pack: _Gguf, shape: ModelShape) -> list[_Tensor]:
    """The header's checks in LOADER's order (HostPack::open): architecture, major, alignment, data offset; the
    same-model keys against the Device Pack; the record count and the arrays; block_count, the layer types; then the
    records' names, offsets and shapes, each over all records."""

    def key(name: str) -> str:
        return f"{HOST_ARCH}.{name}"

    if (found := g.get("general.architecture", _VT.STRING)) != HOST_ARCH:
        g.fail(f"general.architecture: {found}, expected {HOST_ARCH}")
    if (major := g.get(key("version_major"), _VT.UINT32)) != FIXED[_HOST].major:
        g.fail(f"{key('version_major')}: {major}, this reader knows {FIXED[_HOST].major}")
    if (alignment := g.get("general.alignment", _VT.UINT32)) != 4096:
        g.fail(f"general.alignment: {alignment}, expected 4096")
    if g.data_offset != PACK_D:
        g.fail(f"data section at {g.data_offset}, expected {PACK_D}")
    if (a := g.get("general.name", _VT.STRING)) != (b := pack.get("general.name", _VT.STRING)):
        g.fail(f"general.name {a!r}, the Device Pack's is {b!r}")
    for k in ("config.hf", "config.inference"):
        if g.get(key(k), _VT.STRING) != pack.get(f"{PACK_ARCH}.{k}", _VT.STRING):
            g.fail(f"{key(k)} differs from the Device Pack's {PACK_ARCH}.{k}")
    layers, count = g.get(key("expert.layers"), _VT.UINT32), g.get(key("expert.count"), _VT.UINT32)
    for k, found in (("expert.layers", layers), ("expert.count", count)):
        if found != (want := pack.get(f"{PACK_ARCH}.{k}", _VT.UINT32)):
            g.fail(f"{key(k)} {found}, the Device Pack's {PACK_ARCH}.{k} is {want}")
    infos = g.tensors
    n = len(infos)
    if n != layers * count:
        g.fail(
            f"{key('expert.layers')} {layers} and {key('expert.count')} {count} give {layers * count} records, the "
            f"file has {n} tensors"
        )
    for name, vtype, length in (
        ("tensor.checksum", _VT.UINT64, 2 * n),
        ("source.files", _VT.STRING, SHARDS),
        ("source.checksum", _VT.UINT64, 2 * SHARDS),
        ("layer.types", _VT.UINT32, 3 * layers),
        ("swiglu_clamp_exp", _VT.FLOAT32, layers),
    ):
        if not g.has(key(name), vtype, True, length):
            g.fail(f"{key(name)}: expected ARRAY[{vtype.name}] of {length} elements, found {g.describe(key(name))}")
    if (blocks := g.get(key("block_count"), _VT.UINT32)) != layers:
        g.fail(f"{key('block_count')} {blocks}, expected {key('expert.layers')} {layers}")
    types = g.array(key("layer.types"), _VT.UINT32).tolist()
    rec = []
    for layer in range(layers):
        three = types[3 * layer : 3 * layer + 3]
        for m, t in zip(_STACKED, three, strict=True):
            if t not in {int(x) for x in _HOST_BLOCK_BYTES}:
                g.fail(f"{key('layer.types')}: layer {layer} {m}: type {t}, not IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS")
        if three[0] != three[1]:
            g.fail(f"{key('layer.types')}: layer {layer}: gate {_QT(three[0]).name} and up {_QT(three[1]).name} differ")
        rec.append(sum(shape.hidden * (shape.intermediate // 256) * _HOST_BLOCK_BYTES[_QT(t)] for t in three))
    for i, info in enumerate(infos):
        if info.name != (expected := f"blk.{i // count}.ffn_exps.{i % count}"):
            g.fail(f"tensor {i} is {info.name}, expected {expected}")
    at = PACK_D
    for i, info in enumerate(infos):
        if int(info.data_offset) != at:
            g.fail(
                f"tensor-info offset {int(info.data_offset) - PACK_D}, expected off(L, E) - D = {at - PACK_D}",
                info.name,
            )
        at += _pad4096(rec[i // count])
    checksums = g.array(key("tensor.checksum"), _VT.UINT64).tolist()
    tensors = []
    for i, info in enumerate(infos):
        r = rec[i // count]
        ne = info.shape.tolist()
        if info.tensor_type != _QT.I8 or ne != [r, 1]:
            g.fail(
                f"GGUF type {info.tensor_type.name} with ne {ne}, expected I8 with ne [{r}, 1] ([1, rec(L)])", info.name
            )
        checksum = _digest(checksums[2 * i], checksums[2 * i + 1])
        tensors.append(_Tensor(info.name, int(info.data_offset), r, checksum))
    return tensors


def _check_host_sources(g: _Gguf, entries: list[_Entry], fixed: list[int]) -> None:
    """The same-model check's manifest half (§ Host Pack, Keys): each (source.files[i], source.checksum[i]) is the
    name and checksum of ISTA shard i's manifest entry."""
    files = g.array(f"{HOST_ARCH}.source.files", _VT.STRING)
    sums = g.array(f"{HOST_ARCH}.source.checksum", _VT.UINT64).tolist()
    for i in range(SHARDS):
        e = entries[fixed[2 + i]]
        if files[i] != e.name:
            g.fail(f"{HOST_ARCH}.source.files[{i}] {files[i]}, the manifest's ISTA shard {i + 1} is {e.name}")
        if (found := _digest(sums[2 * i], sums[2 * i + 1])) != e.checksum:
            g.fail(
                f"{HOST_ARCH}.source.checksum[{i}] {found.hex()}, the manifest's {e.name} has {e.checksum.hex()}; "
                "the Host Pack was cut from other shards"
            )


# The ISTA shards (LOADER's IstaGguf constructor).

ISTA_ARCH = "deepseek41"
_IQ_TYPES = (_QT.IQ2_XXS, _QT.IQ2_XS, _QT.IQ2_S, _QT.IQ3_XXS)  # docs/formats.md § Host Variants
_STACKED = ("gate", "up", "down")


@dataclass(frozen=True)
class _Ista:
    shards: list[_Gguf]
    stacked: dict[str, tuple[int, list[int]]]  # name: (shard, ne), for gate, up, down of each layer


def _open_ista(dir: Path) -> _Ista:
    shards = [_Gguf(dir, shard_name(i)) for i in range(SHARDS)]
    shard1 = shards[0]
    if (arch := shard1.get("general.architecture", _VT.STRING)) != ISTA_ARCH:
        shard1.fail(f"general.architecture is '{arch}', expected '{ISTA_ARCH}'")
    total = shard1.get("split.tensors.count", _VT.INT32)
    counted = 0
    for i, g in enumerate(shards):
        if (count := g.get("split.count", _VT.UINT16)) != SHARDS:
            g.fail(f"split.count is {count}, expected {SHARDS}")
        if (no := g.get("split.no", _VT.UINT16)) != i:
            g.fail(f"split.no is {no}, expected {i} by its name")
        if (count := g.get("split.tensors.count", _VT.INT32)) != total:
            g.fail(f"split.tensors.count is {count}, shard 1 has {total}")
        if i > 0:
            for k in g.keys():
                if k == "general.architecture" or k.startswith(f"{ISTA_ARCH}."):
                    g.fail(f"key {k} is only allowed in shard 1")
        counted += len(g.tensors)
    # Faults LOADER reports against the directory name shard 1, which holds split.tensors.count.
    if total < 0 or counted != total:
        shard1.fail(f"the shards hold {counted} tensors, split.tensors.count is {total}")

    def dimension(k: str) -> int:
        if (value := shard1.get(k, _VT.UINT32)) == 0:
            shard1.fail(f"{k} is 0")
        return value

    layers = dimension(f"{ISTA_ARCH}.block_count")
    experts = dimension(f"{ISTA_ARCH}.expert_count")
    hidden = dimension(f"{ISTA_ARCH}.embedding_length")
    intermediate = dimension(f"{ISTA_ARCH}.expert_feed_forward_length")
    if 3 * layers > counted:
        shard1.fail(
            f"{ISTA_ARCH}.block_count is {layers}, but the shards hold only {counted} tensors "
            "(3 expert tensors per layer)"
        )
    by_name = [{t.name: t for t in g.tensors} for g in shards]
    stacked = {}
    for layer in range(layers):
        for m in _STACKED:
            name = f"blk.{layer}.ffn_{m}_exps.weight"
            found = [i for i in range(SHARDS) if name in by_name[i]]
            if not found:
                shard1.fail(f"{name} is in no shard")
            if len(found) > 1:
                shard1.fail(f"{name} is in shards {found[0] + 1} and {found[1] + 1}")
            g, t = shards[found[0]], by_name[found[0]][name]
            ne = [intermediate, hidden, experts] if m == "down" else [hidden, intermediate, experts]
            if (got := t.shape.tolist()) != ne:
                g.fail(f"{name}: ne {got}, expected {ne}")
            if t.tensor_type not in _IQ_TYPES:
                g.fail(f"{name}: type {t.tensor_type.name} is not IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS")
            stacked[name] = (found[0], got)
    return _Ista(shards, stacked)


# Dimensions against the shape (LOADER's ModelDir::open, step 6), and the Usage Profile (step 7).


def _check_equal(g: _Gguf, what: str, found: int, expected: int) -> None:
    if found != expected:
        g.fail(f"{what} {found}, expected {expected}")


def _check_pack_shape(g: _Gguf, tensors: list[_Tensor], shape: ModelShape) -> None:
    _check_equal(g, f"{PACK_ARCH}.expert.layers", g.get(f"{PACK_ARCH}.expert.layers", _VT.UINT32), shape.layers)
    _check_equal(g, f"{PACK_ARCH}.expert.count", g.get(f"{PACK_ARCH}.expert.count", _VT.UINT32), shape.experts)
    embedding = [t for t in tensors if t.name == "embed.weight"]
    if not embedding:
        g.fail("no tensor embed.weight")
    (embedding,) = embedding
    if embedding.format != 0 or embedding.tile != (0, 0, 0, 0):
        g.fail("not bf16 row-major", embedding.name)
    _check_equal(g, "tensor embed.weight: C", embedding.shape[2], shape.hidden)


def _check_coded_shape(g: _Gguf, tensors: list[_Tensor], shape: ModelShape) -> None:
    """Each matrix's [N, K]: gate and up [intermediate, hidden], down [hidden, intermediate]."""
    for i in range(3 * shape.layers * shape.experts):
        t = tensors[i]
        nk = (shape.hidden, shape.intermediate) if i % 3 == 2 else (shape.intermediate, shape.hidden)
        if t.shape != nk:
            g.fail(f"shape [N, K] [{t.shape[0]}, {t.shape[1]}], expected [{nk[0]}, {nk[1]}]", t.name)


def _check_ista_shape(ista: _Ista, shape: ModelShape) -> None:
    g = ista.shards[0]
    for k, expected in (
        ("block_count", shape.layers),
        ("expert_count", shape.experts),
        ("embedding_length", shape.hidden),
        ("expert_feed_forward_length", shape.intermediate),
    ):
        _check_equal(g, f"{ISTA_ARCH}.{k}", g.get(f"{ISTA_ARCH}.{k}", _VT.UINT32), expected)
    _check_equal(g, "split.tensors.count", g.get("split.tensors.count", _VT.INT32), shape.ista_tensors)
    for layer in range(shape.layers):
        for m in _STACKED:
            name = f"blk.{layer}.ffn_{m}_exps.weight"
            file, ne = ista.stacked[name]
            down = m == "down"
            expected = [shape.intermediate, shape.hidden] if down else [shape.hidden, shape.intermediate]
            expected.append(shape.experts)
            if ne != expected:
                ista.shards[file].fail(f"layer {layer} matrix {m}: ne {ne}, expected {expected}")


_PROFILE_HEADER = 128


def _check_profile(dir: Path, e: _Entry, shape: ModelShape) -> None:
    """docs/formats.md § Usage Profile: the 128-byte header, parsed with struct."""

    def fail(reason: str):
        raise VerifyError(e.name, None, reason)

    def equal(what: str, found: int, expected: int) -> None:
        if found != expected:
            fail(f"{what} {found}, expected {expected}")

    try:
        with open(dir / e.name, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            h = f.read(_PROFILE_HEADER)
    except OSError as error:
        raise VerifyError(e.name, None, f"cannot read: {error}") from error
    if size < _PROFILE_HEADER or len(h) < _PROFILE_HEADER:
        fail(f"size {size}, less than the 128-byte header")
    magic, major, _minor, header_bytes, layers, experts, count_type = struct.unpack_from("<8sHHIIII", h)
    if magic != b"TTIOM-UP":
        fail(f'magic "{magic.decode("latin-1")}", expected "TTIOM-UP"')
    equal("version major", major, 1)
    equal("version major (manifest)", major, e.major)
    if header_bytes < _PROFILE_HEADER:
        fail(f"header_bytes {header_bytes}, less than 128")
    equal("layers", layers, shape.layers)
    equal("experts", experts, shape.experts)
    equal("count type", count_type, 1)
    equal("size", size, header_bytes + 8 * layers * experts)


# The checks.


@dataclass
class _State:
    """What the quick check found, for the full check."""

    dir: Path
    manifest: dict
    entries: list[_Entry]
    fixed: list[int]
    pack: list[_Tensor]
    engram: list[_Tensor]
    coded: list[_Tensor]
    host: list[_Tensor] | None  # None: the manifest lists no Host Pack


def _quick(dir, manifest, shape: ModelShape) -> _State:
    dir = Path(dir)
    if isinstance(manifest, dict):
        name, parsed = MANIFEST, manifest
    else:
        path = Path(manifest) if manifest is not None else dir / MANIFEST
        name, parsed = path.name, _read_manifest(path)
    r = _Manifest(name)
    _check_manifest_header(r, parsed)
    entries, fixed = _read_entries(r, parsed)
    _check_files(dir, entries, name)

    opened = {}
    for k, arch, open_ in ((_PACK, PACK_ARCH, _open_pack), (_ENGRAM, ENGRAM_ARCH, _open_engram)):
        e = entries[fixed[k]]
        _check_header_checksum(dir, e)
        g = _Gguf(dir, e.name)
        opened[k] = g, open_(g)
        _check_version_major(g, arch, e)
    e = entries[fixed[_CODED]]
    _check_header_checksum(dir, e)
    g = _Gguf(dir, e.name)
    coded = _open_coded(g)
    _check_version_major(g, CODED_ARCH, e)
    pack_sources = _sources(r, parsed, fixed[_PACK], FIXED[_PACK].name)
    _check_same_model(g, opened[_PACK][0], _sources(r, parsed, fixed[_CODED], e.name), pack_sources)
    ista = _open_ista(dir)

    _check_pack_shape(*opened[_PACK], shape)
    _check_coded_shape(g, coded, shape)
    _check_ista_shape(ista, shape)
    _check_profile(dir, entries[fixed[_PROFILE]], shape)
    # The Host Pack last, as LOADER opens it: its checks need the shape and the shards' entries checked first.
    host = None
    if fixed[_HOST] >= 0:
        e = entries[fixed[_HOST]]
        _check_header_checksum(dir, e)
        h = _Gguf(dir, e.name)
        host = _open_host(h, opened[_PACK][0], shape)
        _check_version_major(h, HOST_ARCH, e)
        _check_host_sources(h, entries, fixed)
    return _State(dir, parsed, entries, fixed, opened[_PACK][1], opened[_ENGRAM][1], coded, host)


def quick_check(dir, manifest=None, shape: ModelShape = REAL) -> dict:
    """docs/formats.md § Quick check on the Model Directory dir; returns the parsed manifest. manifest: a path read in
    place of dir/manifest.json, or a parsed manifest (the files it lists are still looked up in dir). Raises
    VerifyError."""
    return _quick(dir, manifest, shape).manifest


# The full check (docs/formats.md § Full check, steps 2 and 3).

_BUFFER = 1 << 24
_BLOCK = 4096


@dataclass(frozen=True)
class _Item:
    """One range to hash and compare: a tensor, a whole file or an extra entry's header."""

    file: int  # index into the entries
    tensor: str | None  # None: the manifest's checksum
    offset: int
    size: int
    expected: bytes


class _Reader:
    """A worker thread's direct reads: one descriptor per file and one page-aligned 16 MiB buffer."""

    def __init__(self) -> None:
        self.buffer = mmap.mmap(-1, _BUFFER)
        self.view = memoryview(self.buffer)
        self.fds: dict[Path, int] = {}

    def fd(self, path: Path) -> int:
        if (fd := self.fds.get(path)) is None:
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            except OSError as e:
                if e.errno != errno.EINVAL:  # a file system without O_DIRECT: read it buffered
                    raise
                fd = os.open(path, os.O_RDONLY)
            self.fds[path] = fd
        return fd

    def hash(self, path: Path, offset: int, size: int) -> bytes | int:
        """XXH3-128 of the file's [offset, offset + size), or the offset where the file ended too early."""
        fd = self.fd(path)
        h = xxhash.xxh3_128()
        end = offset + size
        pos = offset // _BLOCK * _BLOCK
        while pos < end:
            want = min(_BUFFER, (end + _BLOCK - 1) // _BLOCK * _BLOCK - pos)
            got = os.preadv(fd, [self.view[:want]], pos)
            if pos + got < min(end, pos + want):
                return pos + got
            h.update(self.view[max(offset, pos) - pos : min(end, pos + got) - pos])
            pos += want
        return h.digest()

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.view.release()
        self.buffer.close()


def _items(s: _State, files: set[str] | None = None) -> list[_Item]:
    """In manifest order: the Pack's, the Engram File's, the Coded Pack's tensors and the Host Pack's records (their
    rec(L) bytes, not the padding), every other entry whole (or its header); files: only these entries'."""
    items = []
    by_file = {s.fixed[_PACK]: s.pack, s.fixed[_ENGRAM]: s.engram, s.fixed[_CODED]: s.coded}
    if s.host is not None:
        by_file[s.fixed[_HOST]] = s.host
    for f, e in enumerate(s.entries):
        if files is not None and e.name not in files:
            continue
        if f in by_file:
            items += [_Item(f, t.name, t.offset, t.size, t.checksum) for t in by_file[f]]
        else:
            items.append(_Item(f, None, 0, e.size if e.header_bytes is None else e.header_bytes, e.checksum))
    return items


def _mismatch(s: _State, item: _Item, found: bytes, root: Path) -> VerifyError:
    e = s.entries[item.file]
    if item.tensor is not None:
        reason = f"checksum {found.hex()}, expected {item.expected.hex()}"
    elif e.header_bytes is not None:
        reason = f"header [0, {item.size}) checksum {found.hex()} does not match the manifest's {item.expected.hex()}"
    else:
        reason = f"checksum {found.hex()}, manifest {item.expected.hex()}"
    return VerifyError(_label(s, root, e.name), item.tensor, reason)


def _label(s: _State, root: Path, name: str) -> str:
    """A file as a VerifyError names it: its name in the Model Directory, root/name in a Replica."""
    return name if root == s.dir else str(root / name)


def full_check(
    dir,
    manifest=None,
    threads: int = 0,
    shape: ModelShape = REAL,
    progress: Callable[[str, float], None] | None = None,
    files: set[str] | None = None,
) -> Report:
    """quick_check, then every Pack, Engram File, Coded Pack and Host Pack tensor and every covers-file entry hashed in
    256 MiB pieces by threads workers (0: os.cpu_count()) with direct reads. Stops at the first mismatch and raises
    VerifyError. files: hash only these entries' items (the quick check is always whole).

    progress(file, done): done = bytes hashed / the file's item bytes, serialized, never decreasing per file, called
    from the workers; each listed file gets exactly one 1.0 when the check passes."""
    start = time.monotonic()
    s = _quick(dir, manifest, shape)
    items = _items(s, files)
    hashed = _hash_items(s, items, s.dir, threads, progress)
    tensors = sum(1 for i in items if i.tensor is not None)
    return Report(len(s.entries), tensors, hashed, time.monotonic() - start)


def _hash_items(
    s: _State, items: list[_Item], root: Path, threads: int, progress: Callable[[str, float], None] | None
) -> int:
    """Hashes the items from root/<name> in 256 MiB pieces by threads workers; raises the first mismatch's
    VerifyError; returns the bytes hashed. progress as full_check's, for the items' files."""
    total = [0] * len(s.entries)
    done = [0] * len(s.entries)
    tasks = []  # (item, piece, offset, size)
    digests: list[list[bytes]] = []
    remaining = []
    for i, item in enumerate(items):
        total[item.file] += item.size
        pieces = max(1, -(-item.size // PIECE))
        tasks += [(i, p, item.offset + p * PIECE, min(PIECE, item.size - p * PIECE)) for p in range(pieces)]
        digests.append([b""] * pieces)
        remaining.append(pieces)

    lock = threading.Lock()  # guards digests, remaining, done, errors, readers and the progress calls
    stop = threading.Event()
    errors: list[BaseException] = []
    readers: list[_Reader] = []
    local = threading.local()

    def reader() -> _Reader:
        if (r := getattr(local, "reader", None)) is None:
            r = local.reader = _Reader()
            with lock:
                readers.append(r)
        return r

    def fail(error: BaseException) -> None:
        with lock:
            if not errors:
                errors.append(error)
            stop.set()

    def run(task) -> None:
        if stop.is_set():
            return
        i, piece, offset, size = task
        item = items[i]
        name = s.entries[item.file].name
        label = _label(s, root, name)
        try:
            digest = reader().hash(root / name, offset, size)
            if isinstance(digest, int):
                raise VerifyError(
                    label, item.tensor, f"read of [{offset}, {offset + size}) ended at {digest}: the file shrank"
                )
            with lock:
                if stop.is_set():
                    return
                digests[i][piece] = digest
                done[item.file] += size
                remaining[i] -= 1
                if remaining[i] == 0 and (found := combine_pieces(digests[i])) != item.expected:
                    errors.append(_mismatch(s, item, found, root))
                    stop.set()
                    return
                if size and progress is not None:
                    progress(label, done[item.file] / total[item.file])
        except OSError as e:
            fail(VerifyError(label, item.tensor, f"read of [{offset}, {offset + size}): {e}"))
        except BaseException as e:  # stored, and raised in the caller's thread
            fail(e)

    workers = threads or os.cpu_count() or 1
    pool = ThreadPoolExecutor(max(1, min(workers, len(tasks))))
    try:
        for task in tasks:
            pool.submit(run, task)
        pool.shutdown()
    except BaseException:  # Ctrl-C: the queued tasks return at once, and the readers close after the workers end
        stop.set()
        pool.shutdown(cancel_futures=True)
        raise
    finally:
        for r in readers:
            r.close()
    if errors:
        raise errors[0]
    if progress is not None and root == s.dir:
        for f, e in enumerate(s.entries):
            if total[f] == 0:
                progress(e.name, 1.0)
    return sum(total)


def replica_check(
    dir,
    replicas,
    manifest=None,
    threads: int = 0,
    shape: ModelShape = REAL,
    progress: Callable[[str, float], None] | None = None,
) -> list[Report]:
    """docs/formats.md § Full check of Replicas: the quick check of dir once; then, for each Replica directory in
    order, the packs the manifest lists that it holds (at least one) must have the manifest's sizes, and their
    full_check items are hashed from the Replica's files. dir's own files are not hashed. Raises VerifyError naming
    the Replica's file (or the Replica) and the tensor; returns one Report per Replica."""
    s = _quick(dir, manifest, shape)
    packs = [s.entries[s.fixed[k]] for k in (_CODED, _HOST) if s.fixed[k] >= 0]
    reports = []
    for replica in map(Path, replicas):
        start = time.monotonic()
        try:
            names = set(os.listdir(replica))
        except OSError as e:
            raise VerifyError(str(replica), None, f"cannot open the directory: {e.strerror}") from e
        held = [e for e in packs if e.name in names]
        if not held:
            listed = ", ".join(e.name for e in packs)
            raise VerifyError(str(replica), None, f"holds no pack the manifest lists ({listed})")
        for e in held:
            try:
                size = (replica / e.name).stat().st_size
            except OSError as x:
                raise VerifyError(str(replica / e.name), None, f"cannot open: {x.strerror}") from x
            if size != e.size:
                raise VerifyError(str(replica / e.name), None, f"size {size} B, manifest {e.size} B")
        items = _items(s, {e.name for e in held})
        hashed = _hash_items(s, items, replica, threads, progress)
        tensors = sum(1 for i in items if i.tensor is not None)
        reports.append(Report(len(held), tensors, hashed, time.monotonic() - start))
    return reports


# ttiom-convert verify.

_PROGRESS_SECONDS = 10.0


def _shape(text: str) -> ModelShape:
    fields = [f.name for f in dataclasses.fields(ModelShape)]
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) != len(fields) or min(values) < 1:
        raise argparse.ArgumentTypeError(f"{text!r}: expected {len(fields)} integers >= 1, {','.join(fields)}")
    return ModelShape(*values)


def _threads(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r}: expected an integer >= 0")
    return value


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "the full check of a Model Directory (docs/formats.md § Full check)"
    parser = subparsers.add_parser("verify", help=text, description=text)
    parser.add_argument("--model-dir", type=Path, help="the Model Directory (default: $TTIOM_MODEL_DIR)")
    parser.add_argument("--threads", type=_threads, default=0, help="hashing threads (default 0: one per CPU)")
    parser.add_argument(
        "--replica",
        type=Path,
        action="append",
        metavar="DIR",
        help="check the packs in a Replica directory against the Model Directory's manifest instead of hashing the "
        "Model Directory's files (repeatable)",
    )
    parser.add_argument(
        "--shape",
        type=_shape,
        default=REAL,
        metavar="L,E,H,I,T",
        help="layers, experts, hidden, intermediate, ISTA tensors (default: the real model's)",
    )
    return parser


class _Progress:
    """stderr lines: one per file reaching 1.0, and at most every 10 s the unfinished files' percentages."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done: dict[str, float] = {}
        self.last = time.monotonic()

    def __call__(self, file: str, done: float) -> None:
        with self.lock:
            self.done[file] = done
            if done == 1.0:
                print(f"verify: {file} ok", file=sys.stderr, flush=True)
            if (now := time.monotonic()) - self.last >= _PROGRESS_SECONDS:
                self.last = now
                busy = ", ".join(f"{f} {100 * d:.1f} %" for f, d in self.done.items() if d < 1.0)
                if busy:
                    print(f"verify: {busy}", file=sys.stderr, flush=True)


def run(args: argparse.Namespace) -> int:
    dir = args.model_dir if args.model_dir is not None else paths.model_dir()
    if args.replica:
        reports = replica_check(dir, args.replica, threads=args.threads, shape=args.shape, progress=_Progress())
        for replica, r in zip(args.replica, reports, strict=True):
            gb = r.bytes / 1e9
            print(
                f"verify: ok: replica {replica}: {r.files} files, {r.tensors} tensors, {gb:.3f} GB in "
                f"{r.seconds:.1f} s ({gb / max(r.seconds, 1e-9):.2f} GB/s)"
            )
        return 0
    r = full_check(dir, threads=args.threads, shape=args.shape, progress=_Progress())
    gb = r.bytes / 1e9
    print(
        f"verify: ok: {r.files} files, {r.tensors} tensors, {gb:.3f} GB in {r.seconds:.1f} s "
        f"({gb / max(r.seconds, 1e-9):.2f} GB/s)"
    )
    return 0
