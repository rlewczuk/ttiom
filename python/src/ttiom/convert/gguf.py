# SPDX-License-Identifier: Apache-2.0
"""Pieced XXH3-128 and fixed-D GGUF writing, shared by the converter and the loader's fixtures.

docs/formats.md § Checksum and § Byte order and GGUF rules define both.
"""

import math
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import xxhash

PIECE = 1 << 28  # docs/formats.md § Checksum
ALIGNMENT = 4096
_READ = 1 << 24


# Pieced XXH3-128. Digests are the 16-byte canonical form.


def combine_pieces(digests: Iterable[bytes]) -> bytes:
    """The checksum of a byte range from the digests of its pieces, in order."""
    digests = list(digests)
    if not digests:
        raise ValueError("combine_pieces needs at least one piece digest")
    return digests[0] if len(digests) == 1 else xxhash.xxh3_128_digest(b"".join(digests))


class Hasher:
    """Streaming cs: update() any number of times, digest() at any time without ending the stream."""

    def __init__(self) -> None:
        self._done: list[bytes] = []
        self._piece = xxhash.xxh3_128()
        self._fill = 0  # bytes in the current piece

    def update(self, data) -> None:
        view = memoryview(data).cast("B")
        while len(view):
            # A full piece is closed only when more bytes come, so k * PIECE bytes give k pieces.
            if self._fill == PIECE:
                self._done.append(self._piece.digest())
                self._piece = xxhash.xxh3_128()
                self._fill = 0
            take = min(PIECE - self._fill, len(view))
            self._piece.update(view[:take])
            self._fill += take
            view = view[take:]

    def digest(self) -> bytes:
        return combine_pieces([*self._done, self._piece.digest()])


def cs(data) -> bytes:
    """The canonical digest of any bytes-like object (bytes, memoryview, C-contiguous numpy array)."""
    hasher = Hasher()
    hasher.update(data)
    return hasher.digest()


def cs_hex(data) -> str:
    return cs(data).hex()


def lohi(digest: bytes) -> tuple[int, int]:
    """The GGUF array pair of a canonical digest: low 64 bits first."""
    return int.from_bytes(digest[8:], "big"), int.from_bytes(digest[:8], "big")


def cs_lohi(data) -> tuple[int, int]:
    return lohi(cs(data))


def cs_file(path: Path | str, offset: int = 0, size: int | None = None) -> bytes:
    """cs of the file's bytes [offset, offset + size); size None: up to the file end."""
    hasher = Hasher()
    with open(path, "rb") as f:
        end = os.fstat(f.fileno()).st_size
        if size is None:
            size = end - offset
        if offset < 0 or size < 0 or offset + size > end:
            raise ValueError(f"{path}: range [{offset}, +{size}) ends past the file end ({end} B)")
        f.seek(offset)
        left = size
        while left:
            chunk = f.read(min(left, _READ))
            if not chunk:
                raise ValueError(f"{path}: range [{offset}, +{size}) ends past the file end (short read)")
            hasher.update(chunk)
            left -= len(chunk)
    return hasher.digest()


# GGUF writing.


class Writer(gguf.GGUFWriter):
    """GGUFWriter that also writes an empty ARRAY, with its explicit sub_type and count 0."""

    def _pack_val(self, val: Any, vtype: gguf.GGUFValueType, add_vtype: bool, sub_type: Any = None) -> bytes:
        if vtype == gguf.GGUFValueType.ARRAY and len(val) == 0:
            if sub_type is None:
                raise ValueError("an empty array needs its sub_type")
            return (self._pack("I", vtype) if add_vtype else b"") + self._pack("I", sub_type) + self._pack("Q", 0)
        return super()._pack_val(val, vtype, add_vtype, sub_type)


def add_kvs(writer: Writer, kvs: Sequence[tuple]) -> None:
    """kvs: (key, GGUFValueType, value[, sub_type]) in file order."""
    for key, vtype, value, *sub in kvs:
        writer.add_key_value(key, value, vtype, sub[0] if sub else None)


def _tensor_nbytes(name: str, ttype: gguf.GGMLQuantizationType, ne: Sequence[int]) -> int:
    block_elems, block_bytes = gguf.GGML_QUANT_SIZES[ttype]
    if ne[0] % block_elems:
        raise ValueError(f"{name}: ne0 {ne[0]} is not a multiple of {block_elems}")
    return math.prod(ne) // block_elems * block_bytes


def _writer(path: Path | str | None, arch: str, kvs: Sequence[tuple], tensors: Sequence[tuple]) -> Writer:
    """The writer of write_header without the filler key; header_size measures the same one."""
    writer = Writer(path, arch)
    writer.add_custom_alignment(ALIGNMENT)
    add_kvs(writer, kvs)
    for name, ttype, ne, nbytes in tensors:
        expected = _tensor_nbytes(name, ttype, ne)
        if nbytes != expected:
            raise ValueError(f"{name}: nbytes is {nbytes}, but {ttype.name} {list(ne)} takes {expected}")
        # Not uint8: with uint8 and raw_dtype, gguf-py reads the shape as a byte shape and rescales it.
        writer.add_tensor_info(name, list(reversed(ne)), np.dtype(np.int8), nbytes, raw_dtype=ttype)
    return writer


def _size(writer: Writer) -> int:
    size = 4 + 4 + 8 + 8
    for key, value in writer.kv_data[0].items():
        size += len(writer._pack_val(key, gguf.GGUFValueType.STRING, add_vtype=False))
        size += len(writer._pack_val(value.value, value.type, add_vtype=True, sub_type=value.sub_type))
    for name, info in writer.tensors[0].items():
        size += 8 + len(name.encode()) + 4 + 8 * len(info.shape) + 4 + 8
    return size


def header_size(arch: str, kvs: Sequence[tuple], tensors: Sequence[tuple]) -> int:
    """The header's bytes without the filler key, for the arguments of write_header."""
    return _size(_writer(None, arch, kvs, tensors))


def _padded(n: int) -> int:
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def write_header(path: Path | str, arch: str, d: int, kvs: Sequence[tuple], tensors: Sequence[tuple]) -> list[int]:
    """A ttiom GGUF header of exactly d bytes, the file extended with zeros to its final size.

    kvs as add_kvs, without general.architecture, general.alignment and the filler; tensors:
    (name, GGMLQuantizationType, ne, nbytes) in file order, ne0 first. Returns each tensor's absolute offset.
    """
    if d % ALIGNMENT:
        raise ValueError(f"{path}: D = {d} is not a multiple of {ALIGNMENT}")
    writer = _writer(path, arch, kvs, tensors)
    pad_key = f"{arch}.header_pad"
    need = _size(writer) + 8 + len(pad_key.encode()) + 4 + 8  # + the filler record with an empty string
    if need > d:
        raise ValueError(f"{path}: the header needs {need} bytes, more than D = {d}")
    writer.add_key_value(pad_key, " " * (d - need), gguf.GGUFValueType.STRING)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.close()

    offsets = []
    end = d
    for *_, nbytes in tensors:
        offsets.append(end)
        end += _padded(nbytes)
    os.truncate(path, end)
    return offsets


def patch_array(path: Path | str, key: str, values: Sequence) -> None:
    """Overwrites the elements of the existing fixed-width ARRAY key in place; nothing else changes."""
    field = gguf.GGUFReader(path).get_field(key)
    if field is None:
        raise ValueError(f"{path}: no key {key}")
    if field.types[0] != gguf.GGUFValueType.ARRAY:
        raise ValueError(f"{path}: {key} is a {field.types[0].name}, not an ARRAY")
    # parts: key length, key, value type, element type, count, elements; an empty array has no types[1].
    sub_type = gguf.GGUFValueType(int(field.parts[3][0]))
    np_type = gguf.GGUFReader.gguf_scalar_to_np.get(sub_type)
    if np_type is None:
        raise ValueError(f"{path}: {key} is an ARRAY[{sub_type.name}], not of a fixed-width type")
    count = int(field.parts[4][0])
    if count != len(values):
        raise ValueError(f"{path}: {key} has {count} elements, not {len(values)}")
    try:
        elements = np.array(values, dtype=np.dtype(np_type).newbyteorder("<"))
    except (OverflowError, TypeError, ValueError) as error:  # numpy raises OverflowError for out-of-range ints
        raise ValueError(f"{path}: {key}: {error}") from error
    if elements.shape != (count,):
        raise ValueError(f"{path}: {key}: the values are not {count} scalars")
    first = field.offset + 8 + len(key.encode()) + 4 + 4 + 8
    with open(path, "r+b") as f:
        f.seek(first)
        f.write(elements.tobytes())


def write_fixed_d(
    path: Path | str, arch: str, d: int, kvs: Sequence[tuple], tensors: Sequence[tuple], checksum_key: str
) -> list[int]:
    """A whole ttiom GGUF from in-memory payloads: write_header, the payloads, then the checksums patched in.

    kvs includes checksum_key as 2 * len(tensors) zeros; tensors: (name, raw_dtype, ne, payload bytes-like).
    Returns the offsets.
    """
    offsets = write_header(path, arch, d, kvs, [(name, t, ne, memoryview(p).nbytes) for name, t, ne, p in tensors])
    with open(path, "r+b") as f:
        for offset, (*_, payload) in zip(offsets, tensors, strict=True):
            f.seek(offset)
            f.write(payload)
    patch_array(path, checksum_key, [v for *_, payload in tensors for v in cs_lohi(payload)])
    return offsets
