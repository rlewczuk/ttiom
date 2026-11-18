# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the loader fixture parts: arguments, OUT, checksums, GGUF writing and records."""

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gguf
import numpy as np
from ttiom.convert import gguf as tg
from ttiom.convert.gguf import (  # noqa: F401 (re-exported to the fixture parts as common.<name>)
    PIECE,
    Writer,
    add_kvs,
    cs,
    cs_file,
    cs_hex,
    cs_lohi,
    lohi,
)

MARKER = ".ttiom-fixtures"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write the loader's synthetic test files and their record.json.")
    parser.add_argument("out", type=Path, help="output directory (emptied first)")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument(
        "--only-pack", action="store_true", help="write only model/device-pack.gguf and record['pack'], no variants"
    )
    parser.add_argument(
        "--coded",
        action="store_true",
        help="with --only-pack: also write model/coded-pack.gguf (record['coded']), without its variants",
    )
    args = parser.parse_args(argv)
    if args.coded and not args.only_pack:
        parser.error("--coded needs --only-pack (the full set always holds the Coded Pack)")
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


def write_fixed_d(
    path: Path, arch: str, d: int, kvs: Sequence[tuple], tensors: Sequence[tuple], checksum_key: str, *, out: Path
) -> dict:
    """A ttiom GGUF whose data starts at d (docs/formats.md § Byte order and GGUF rules).

    kvs as add_kvs, including checksum_key as ARRAY[UINT64] of 2 * len(tensors) zeros; tensors as write_gguf.
    The checksums are patched in place after the payloads. Returns describe_gguf(path, out).
    """
    tg.write_fixed_d(path, arch, d, kvs, tensors, checksum_key)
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
