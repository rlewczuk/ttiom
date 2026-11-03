# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the loader fixture parts: arguments, OUT, checksums, GGUF writing and records."""

import argparse
import shutil
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import xxhash

PIECE = 1 << 28  # docs/formats.md § Checksum
MARKER = ".ttiom-fixtures"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write the loader's synthetic test files and their record.json.")
    parser.add_argument("out", type=Path, help="output directory (emptied first)")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--intermediate", type=int, default=256)
    args = parser.parse_args(argv)
    if args.layers < 3:
        parser.error("--layers must be at least 3 (ISTA's 4 shards)")
    if args.experts < 1:
        parser.error("--experts must be at least 1")
    for name in ("hidden", "intermediate"):
        value = getattr(args, name)
        if value < 256 or value % 256:
            parser.error(f"--{name} must be a positive multiple of 256 (ISTA blocks), got {value}")
    return args


def prepare_out(out: Path) -> None:
    """Empties OUT, but only if it is empty or was written by this generator (it holds the marker)."""
    if out.exists():
        if any(out.iterdir()) and not (out / MARKER).is_file():
            raise SystemExit(f"{out}: not empty and not a fixture directory (no {MARKER}); refusing to empty it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARKER).write_text("written by test/loader/make_fixtures.py; emptied by its next run\n")


# Pieced XXH3-128 (docs/formats.md § Checksum).


def _combine(digests: list[bytes]) -> bytes:
    return digests[0] if len(digests) == 1 else xxhash.xxh3_128_digest(b"".join(digests))


def cs(data: bytes | bytearray | memoryview) -> bytes:
    """The 16-byte canonical digest."""
    view = memoryview(data).cast("B")
    pieces = [view[i : i + PIECE] for i in range(0, len(view), PIECE)] or [view]
    return _combine([xxhash.xxh3_128_digest(p) for p in pieces])


def cs_hex(data: bytes | bytearray | memoryview) -> str:
    return cs(data).hex()


def lohi(digest: bytes) -> tuple[int, int]:
    """The GGUF array pair of a canonical digest: low 64 bits first."""
    return int.from_bytes(digest[8:], "big"), int.from_bytes(digest[:8], "big")


def cs_lohi(data: bytes | bytearray | memoryview) -> tuple[int, int]:
    return lohi(cs(data))


def cs_file(path: Path, offset: int, size: int) -> bytes:
    """cs of a file range, read piece by piece."""
    digests = []
    with open(path, "rb") as f:
        f.seek(offset)
        done = 0
        while True:
            piece = min(PIECE, size - done)
            h = xxhash.xxh3_128()
            left = piece
            while left:
                chunk = f.read(min(left, 1 << 24))
                if not chunk:
                    raise ValueError(f"{path}: range [{offset}, +{size}) ends past the file end")
                h.update(chunk)
                left -= len(chunk)
            digests.append(h.digest())
            done += piece
            if done >= size:
                return _combine(digests)


def check_cs() -> None:
    """Fails the setup unless cs() gives the test vectors of docs/formats.md § Checksum."""
    vectors = [
        (b"", "99aa06d3014798d86001c324468d497f"),
        (b"ttiom", "cd64e49d26e81f0e365ce8d3160d61be"),
        (bytes(PIECE), "e7e6e2cfd0fb193c998e510addb2da2d"),
        (bytes(PIECE + 1), "ab48184653c398f724ecb9e333a6902c"),
    ]
    for data, expected in vectors:
        got = cs_hex(data)
        if got != expected:
            raise SystemExit(f"check_cs: cs of {len(data)} bytes is {got}, docs/formats.md says {expected}")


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


def add_raw_tensor(writer: Writer, name: str, raw_dtype: gguf.GGMLQuantizationType, ne: Sequence[int], payload: bytes):
    """A tensor of ggml type raw_dtype with GGUF shape ne (ne0 first), from its payload bytes."""
    block_elems, block_bytes = gguf.GGML_QUANT_SIZES[raw_dtype]
    if ne[0] % block_elems:
        raise ValueError(f"{name}: ne0 {ne[0]} is not a multiple of {block_elems}")
    byte_shape = (*reversed(ne[1:]), ne[0] // block_elems * block_bytes)
    array = np.frombuffer(payload, dtype=np.uint8).reshape(byte_shape)
    writer.add_tensor(name, array, raw_dtype=raw_dtype)


def write_gguf(path: Path, arch: str, kvs: Sequence[tuple], tensors: Sequence[tuple], alignment: int | None) -> None:
    """kvs as add_kvs; tensors: (name, raw_dtype, ne, payload) in file order; alignment None: no general.alignment."""
    writer = Writer(path, arch)
    if alignment is not None:
        writer.add_custom_alignment(alignment)
    add_kvs(writer, kvs)
    for name, raw_dtype, ne, payload in tensors:
        add_raw_tensor(writer, name, raw_dtype, ne, payload)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _header_size(writer: Writer) -> int:
    size = 4 + 4 + 8 + 8
    for key, value in writer.kv_data[0].items():
        size += len(writer._pack_val(key, gguf.GGUFValueType.STRING, add_vtype=False))
        size += len(writer._pack_val(value.value, value.type, add_vtype=True, sub_type=value.sub_type))
    for name, info in writer.tensors[0].items():
        size += 8 + len(name.encode()) + 4 + 8 * len(info.shape) + 4 + 8
    return size


def write_fixed_d(
    path: Path, arch: str, d: int, kvs: Sequence[tuple], tensors: Sequence[tuple], checksum_key: str, *, out: Path
) -> dict:
    """A ttiom GGUF whose data starts at d (docs/formats.md § Byte order and GGUF rules).

    kvs as add_kvs, including checksum_key as ARRAY[UINT64] of 2 * len(tensors) zeros; tensors as write_gguf.
    The checksums are patched in place after the payloads. Returns describe_gguf(path, out).
    """
    writer = Writer(path, arch)
    writer.add_custom_alignment(4096)
    add_kvs(writer, kvs)
    pad_key = f"{arch}.header_pad"
    writer.add_key_value(pad_key, "", gguf.GGUFValueType.STRING)
    for name, raw_dtype, ne, payload in tensors:
        add_raw_tensor(writer, name, raw_dtype, ne, payload)
    pad = d - _header_size(writer)
    if pad < 0:
        raise ValueError(f"{path}: the header needs {d - pad} bytes, more than D = {d}")
    writer.kv_data[0][pad_key] = gguf.GGUFValue(" " * pad, gguf.GGUFValueType.STRING)  # same place, no warning
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    field = gguf.GGUFReader(path).get_field(checksum_key)
    if field is None or field.types != [gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64]:
        raise ValueError(f"{path}: {checksum_key} is not an ARRAY[UINT64]")
    if len(field.data) != 2 * len(tensors):
        raise ValueError(f"{path}: {checksum_key} has {len(field.data)} entries, not 2 per tensor")
    values = [v for *_, payload in tensors for v in cs_lohi(payload)]
    first = field.offset + 8 + len(checksum_key.encode()) + 4 + 4 + 8
    with open(path, "r+b") as f:
        f.seek(first)
        f.write(struct.pack(f"<{len(values)}Q", *values))
    return describe_gguf(path, out)


# Records.


def describe_gguf(path: Path, out: Path) -> dict:
    """What a GGUF holds, as gguf-py's GGUFReader sees it (tensors and offsets only, never the KV contents)."""
    reader = gguf.GGUFReader(path)
    return {
        "file": path.relative_to(out).as_posix(),
        "size": path.stat().st_size,
        "alignment": int(reader.alignment),
        "data_offset": int(reader.data_offset),
        "tensors": [
            {
                "name": t.name,
                "type": t.tensor_type.name,
                "type_id": int(t.tensor_type),
                "ne": [int(n) for n in t.shape],
                "offset": int(t.data_offset),
                "size": int(t.n_bytes),
                "checksum": cs_file(path, int(t.data_offset), int(t.n_bytes)).hex(),
            }
            for t in reader.tensors
        ],
    }


def kv_record(key: str, vtype: gguf.GGUFValueType, value: Any, sub_type: gguf.GGUFValueType | None = None) -> dict:
    """A record "kv" entry; for arrays, "type" is the element type, as gguf::ValueInfo has it."""
    array = vtype == gguf.GGUFValueType.ARRAY
    if array and sub_type is None:
        raise ValueError(f"{key}: an array record needs its sub_type")
    return {"key": key, "type": (sub_type if array else vtype).name, "array": array, "value": value}
