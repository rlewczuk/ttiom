# SPDX-License-Identifier: Apache-2.0
"""Completes OUT/model/ as a Model Directory (docs/formats.md § Model Directory) for ModelDir.

Runs after the ENGRAM, PACK, ISTA, CODED and HOST parts, which wrote engram.gguf, device-pack.gguf, the 4 shards,
coded-pack.gguf and host-pack.gguf there.
Adds usage-profile.shipped (§ Usage Profile), the ignored files usage-profile.learned, usage-profile.learned.tmp
and .ttiom-convert.journal (seeded random bytes no reader parses), and last manifest.json (§ Manifest). Leaves
the files read only. OUT/model-no-host/ holds hard links to the same files but the Host Pack, and a manifest
[1, 1] without its entry: a Model Directory written before the Host Pack.

record["modeldir"]: "shape" (layers, experts, hidden, intermediate, ista_tensors), "files" (per manifest entry:
name, size, covers, header_bytes for covers header, checksum), "ignored" (the names above), "no_host" (that directory).
"""

import argparse
import json
import struct
from pathlib import Path

import gguf
import numpy as np

from . import coded, common, engram, host, ista, pack

PROFILE = "usage-profile.shipped"
PROFILE_HEADER_BYTES = 128
K = 6
TOKENS = 1000
SOURCE = "make_fixtures"
IGNORED = ["usage-profile.learned", "usage-profile.learned.tmp", ".ttiom-convert.journal"]
IGNORED_BYTES = 4096
CREATED = "2026-01-01T00:00:00Z"
SEED = 0x6D6F646C


def _string(value: str, size: int) -> bytes:
    raw = value.encode()
    if len(raw) > size:
        raise ValueError(f"{value!r} does not fit {size} bytes")
    return raw.ljust(size, b"\0")


def _profile(args: argparse.Namespace, model: str, rng: np.random.Generator) -> bytes:
    """§ Usage Profile: the 128-byte header, then each layer's counts summing to K * TOKENS."""
    header = struct.pack(
        "<8sHHIIIIIQ", b"TTIOM-UP", 1, 0, PROFILE_HEADER_BYTES, args.layers, args.experts, 1, K, TOKENS
    )
    header += _string(SOURCE, 56) + _string(model, 32)
    assert len(header) == PROFILE_HEADER_BYTES
    counts = np.stack([rng.multinomial(K * TOKENS, [1 / args.experts] * args.experts) for _ in range(args.layers)])
    assert (counts.sum(axis=1) == K * TOKENS).all()
    return header + counts.astype("<u8").tobytes()


def _kv(path: Path, key: str):
    field = gguf.GGUFReader(path).get_field(key)
    if field is None:
        raise ValueError(f"{path}: no {key}")
    return field.contents()


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    model_dir = out / "model"
    rng = np.random.default_rng(SEED)
    pack_path = model_dir / "device-pack.gguf"
    model = _kv(pack_path, "general.name")
    converter = _kv(pack_path, f"{pack.ARCH}.converter")

    (model_dir / PROFILE).write_bytes(_profile(args, model, rng))
    for name in IGNORED:
        (model_dir / name).write_bytes(rng.integers(0, 256, IGNORED_BYTES, dtype=np.uint8).tobytes())

    ista_tensors = _kv(model_dir / ista.shard_name(0), "split.tensors.count")
    assert ista_tensors == record["ista"]["shape"]["tensors"], (ista_tensors, record["ista"]["shape"])

    # (name, role, format, version, header_bytes or None for covers file), in § Model Directory order.
    listed = [
        ("device-pack.gguf", "device-pack", pack.ARCH, [2, 0], pack.D),
        ("engram.gguf", "engram", engram.ARCH, [1, 0], engram.D),
        *((ista.shard_name(i), "ista-shard", "gguf", [3, 0], None) for i in range(ista.SHARDS)),
        (PROFILE, "usage-profile", "ttiom-usage-profile", [1, 0], None),
        (coded.NAME, "coded-pack", coded.ARCH, [1, 0], coded.D),
        (host.NAME, "host-pack", host.ARCH, [1, 0], host.D),
    ]
    entries = []
    files = []
    for name, role, format_, version, header_bytes in listed:
        path = model_dir / name
        size = path.stat().st_size
        covered = size if header_bytes is None else header_bytes
        checksum = common.cs_file(path, 0, covered).hex()
        entry = {"name": name, "role": role, "format": format_, "version": version, "size": size}
        entry["checksum"] = checksum
        entry["covers"] = "file" if header_bytes is None else "header"
        described = {"name": name, "size": size, "covers": entry["covers"], "checksum": checksum}
        if header_bytes is not None:
            entry["header_bytes"] = header_bytes
            described["header_bytes"] = header_bytes
        entry["sources"] = []
        if name == host.NAME:  # § Manifest: the 4 ISTA shards, as its source.files and source.checksum
            entry["sources"] = [{k: e[k] for k in ("name", "size", "checksum")} for e in entries[2 : 2 + ista.SHARDS]]
        entries.append(entry)
        files.append(described)

    manifest = {
        "format": "ttiom-manifest",
        "version": [1, 2],
        "model": model,
        "created": CREATED,
        "converter": converter,
        "checksum": {"algorithm": "xxh3-128", "piece_bytes": common.PIECE},
        "files": entries,
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Read only: the tests' copies hard-link its large files, and a write through a link fails instead of changing them.
    for path in model_dir.iterdir():
        path.chmod(0o444)
    no_host = out / "model-no-host"
    no_host.mkdir()
    for path in sorted(model_dir.iterdir()):
        if path.name not in (host.NAME, "manifest.json"):
            (no_host / path.name).hardlink_to(path)
    old = {**manifest, "version": [1, 1], "files": [e for e in entries if e["name"] != host.NAME]}
    (no_host / "manifest.json").write_text(json.dumps(old, indent=2) + "\n", encoding="utf-8")
    (no_host / "manifest.json").chmod(0o444)

    record["modeldir"] = {
        "shape": {
            "layers": args.layers,
            "experts": args.experts,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "ista_tensors": ista_tensors,
        },
        "files": files,
        "ignored": IGNORED,
        "no_host": no_host.relative_to(out).as_posix(),
    }
