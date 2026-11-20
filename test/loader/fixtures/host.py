# SPDX-License-Identifier: Apache-2.0
"""The synthetic Host Pack (docs/formats.md § Host Pack) for HostPack and ModelDir, and its broken variants.

Runs after the PACK and ISTA parts, whose Device Pack it belongs to and whose shards it is cut from, and before
MODELDIR's, which lists it. Each record is its expert's gate, up and down slices of the shards, cut with numpy by
§ Host Variants' slice formula from record["ista"], never through the converter.

- OUT/model/host-pack.gguf, written in full (the filler's spaces, the records, the checksums).
- OUT/host-variants/<case>.gguf, each opened against model/device-pack.gguf, written hollow: the filler's value and
  the records are file holes (ttiom.convert.hollow.write_hollow_header), so each costs a few KiB though it is D
  long. Readers never look at the filler, and the open reads no record.

record["host"]: path, size, data_offset, layers, experts, block_count, expert_used_count, swiglu_clamp_exp, types
(per layer gate, up, down type names), rec (per layer), records (name, layer, expert, offset, size, checksum, slices:
per matrix shard, offset, size), source_files, source_checksums, variants.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import gguf
import numpy as np
from ttiom.convert.hollow import write_hollow_header

from . import coded, common, ista, pack

V = gguf.GGUFValueType
T = gguf.GGMLQuantizationType
ARCH = "ttiom-host"
D = pack.D
NAME = "host-pack.gguf"
CHECKSUM_KEY = f"{ARCH}.tensor.checksum"
MATRICES = ("gate", "up", "down")


def _pad(x: int) -> int:
    return -(-x // 4096) * 4096


@dataclass
class Record:
    name: str
    ne: list[int]  # GGUF order: [rec, 1]
    payload: bytes | None = None  # None: a hole


@dataclass
class Build:
    """What a writer gets; a variant mutates it."""

    keys: dict  # coded.pack_keys of the Device Pack
    shard1: dict  # block_count, expert_used_count, swiglu_clamp_exp
    types: list[int]  # 3 per layer
    records: list[Record]
    source_files: list[str]
    source_checksums: list[bytes]
    extra_kvs: dict = field(default_factory=dict)  # key -> (type, value[, sub_type]): overrides or additions
    d: int = D
    arch: str = ARCH


def make_kvs(b: Build) -> list[tuple]:
    """The 15 keys before header_pad (general.architecture and .alignment come from the GGUF writer)."""
    kvs = {
        "general.name": (V.STRING, b.keys["general.name"]),
        f"{ARCH}.version_major": (V.UINT32, 1),
        f"{ARCH}.version_minor": (V.UINT32, 0),
        f"{ARCH}.converter": (V.STRING, "ttiom-convert 0.0.0+gsynthetic"),
        f"{ARCH}.config.hf": (V.STRING, b.keys["config.hf"]),
        f"{ARCH}.config.inference": (V.STRING, b.keys["config.inference"]),
        f"{ARCH}.expert.layers": (V.UINT32, b.keys["expert.layers"]),
        f"{ARCH}.expert.count": (V.UINT32, b.keys["expert.count"]),
        f"{ARCH}.block_count": (V.UINT32, b.shard1["block_count"]),
        f"{ARCH}.expert_used_count": (V.UINT32, b.shard1["expert_used_count"]),
        f"{ARCH}.swiglu_clamp_exp": (V.ARRAY, b.shard1["swiglu_clamp_exp"], V.FLOAT32),
        f"{ARCH}.layer.types": (V.ARRAY, b.types, V.UINT32),
        f"{ARCH}.source.files": (V.ARRAY, b.source_files, V.STRING),
        f"{ARCH}.source.checksum": (V.ARRAY, [v for c in b.source_checksums for v in common.lohi(c)], V.UINT64),
        CHECKSUM_KEY: (V.ARRAY, [0] * (2 * len(b.records)), V.UINT64),
    }
    kvs.update(b.extra_kvs)
    return [(key, *value) for key, value in kvs.items()]


def _tensors(b: Build) -> list[tuple]:
    return [(r.name, T.I8, r.ne, r.ne[0] * r.ne[1]) for r in b.records]


def make_build(out: Path, record: dict, hidden: int, intermediate: int, cut: bool) -> Build:
    """The Host Pack of the fixture shards (record["ista"]) for model/device-pack.gguf; cut False: records as holes,
    sized for hidden and intermediate (a variant of another shape may set them)."""
    model = out / "model"
    keys = coded.pack_keys(model / "device-pack.gguf")
    shard1 = gguf.GGUFReader(model / ista.shard_name(0))
    s1 = {k: shard1.get_field(f"deepseek41.{k}").contents() for k in ("block_count", "expert_used_count")}
    s1["swiglu_clamp_exp"] = shard1.get_field("deepseek41.swiglu_clamp_exp").contents()
    experts = {(x["layer"], x["matrix"]): x for x in record["ista"]["experts"]}
    layers, count = keys["expert.layers"], keys["expert.count"]
    types, records = [], []
    shards = [np.memmap(model / ista.shard_name(i), np.uint8, "r") for i in range(ista.SHARDS)] if cut else []
    for layer in range(layers):
        three = [experts[(layer, m)] for m in MATRICES]
        types += [int(T[x["type"]]) for x in three]
        rec = sum(hidden * (intermediate // 256) * ista.SLICE_TABLE[T[x["type"]]][1] for x in three)
        for e in range(count):
            payload = None
            if cut:
                parts = [shards[x["shard"]][x["offset"] + e * x["slice_bytes"] :][: x["slice_bytes"]] for x in three]
                payload = b"".join(p.tobytes() for p in parts)
                assert len(payload) == rec
            records.append(Record(f"blk.{layer}.ffn_exps.{e}", [rec, 1], payload))
    files = [ista.shard_name(i) for i in range(ista.SHARDS)]
    checksums = [common.cs_file(model / f) for f in files]
    return Build(keys, s1, types, records, files, checksums)


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    b = make_build(out, record, args.hidden, args.intermediate, cut=True)
    path = out / "model" / NAME
    tensors = [(r.name, T.I8, r.ne, r.payload) for r in b.records]
    described = common.write_fixed_d(path, ARCH, D, make_kvs(b), tensors, CHECKSUM_KEY, out=out)
    count = b.keys["expert.count"]
    experts = {(x["layer"], x["matrix"]): x for x in record["ista"]["experts"]}
    records, at = [], D
    for i, (r, t) in enumerate(zip(b.records, described["tensors"], strict=True)):
        layer, e = divmod(i, count)
        assert (t["name"], t["offset"], t["size"]) == (r.name, at, r.ne[0]), (t, at)
        slices = [
            {"shard": x["shard"], "offset": x["offset"] + e * x["slice_bytes"], "size": x["slice_bytes"]}
            for x in (experts[(layer, m)] for m in MATRICES)
        ]
        records.append(
            {"name": r.name, "layer": layer, "expert": e, "offset": at, "size": r.ne[0], "checksum": t["checksum"]}
            | {"slices": slices}
        )
        at += _pad(r.ne[0])
    assert at == described["size"]
    layers = b.keys["expert.layers"]
    record["host"] = {
        "path": described["file"],
        "size": described["size"],
        "data_offset": described["data_offset"],
        "layers": layers,
        "experts": count,
        "block_count": b.shard1["block_count"],
        "expert_used_count": b.shard1["expert_used_count"],
        "swiglu_clamp_exp": b.shard1["swiglu_clamp_exp"],
        "types": [[T(t).name for t in b.types[3 * la : 3 * la + 3]] for la in range(layers)],
        "rec": [records[la * count]["size"] for la in range(layers)],
        "records": records,
        "source_files": b.source_files,
        "source_checksums": [c.hex() for c in b.source_checksums],
        "variants": write_variants(out, record, args),
    }


# Variants: each breaks one rule of HostPack::open, opened against model/device-pack.gguf.


@dataclass
class Variant:
    mutate: Callable[[Build], None]
    message: str  # a substring of the LoadError; empty if the file opens
    after: Callable[[Path], None] | None = None
    hidden: int | None = None  # the shape it is opened with; the fixture's unless given
    intermediate: int | None = None


def write_variants(out: Path, record: dict, args: argparse.Namespace) -> dict:
    results = {}
    for case, v in variants().items():
        hidden, intermediate = v.hidden or args.hidden, v.intermediate or args.intermediate
        b = make_build(out, record, hidden, intermediate, cut=False)
        v.mutate(b)
        path = out / "host-variants" / f"{case}.gguf"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_hollow_header(path, b.arch, b.d, make_kvs(b), _tensors(b))
        if v.after:
            v.after(path)
        results[case] = {
            "file": path.relative_to(out).as_posix(),
            "pack": "model/device-pack.gguf",
            "hidden": hidden,
            "intermediate": intermediate,
            "opens": not v.message,
            "message": v.message,
        }
    return results


def _set(key: str, vtype, value, sub=None) -> Callable[[Build], None]:
    def mutate(b: Build) -> None:
        b.extra_kvs[key] = (vtype, value) if sub is None else (vtype, value, sub)

    return mutate


def _minor(b: Build) -> None:
    b.extra_kvs[f"{ARCH}.version_minor"] = (V.UINT32, 3)
    b.extra_kvs[f"{ARCH}.future"] = (V.STRING, "a key this reader does not know")


def _arch(b: Build) -> None:
    b.arch = pack.ARCH


def _other_d(b: Build) -> None:
    """The data section one block past D: the file still holds [0, D) for the manifest's header checksum."""
    b.d = D + 4096


def _keys(key: str, value) -> Callable[[Build], None]:
    def mutate(b: Build) -> None:
        b.keys[key] = value(b.keys[key])

    return mutate


def _swap(b: Build) -> None:
    b.records[0], b.records[1] = b.records[1], b.records[0]


def _shape(b: Build) -> None:
    """Record blk.1.ffn_exps.1 as [2, rec / 2]: its bytes, so every offset holds."""
    r = b.records[b.keys["expert.count"] + 1]
    r.ne = [r.ne[0] // 2, 2]


def _offset(b: Build) -> None:
    """Record 0 one block longer, so record 1 starts 4096 B past off(0, 1)."""
    b.records[0].ne = [b.records[0].ne[0] + 4096, 1]


def _types(edit: Callable[[list[int]], list[int]]) -> Callable[[Build], None]:
    def mutate(b: Build) -> None:
        b.types = edit(list(b.types))

    return mutate


def _gate_up(types: list[int]) -> list[int]:
    types[1] = next(t for t in (int(x) for x in ista.TYPES) if t != types[0])
    return types


def _unknown(types: list[int]) -> list[int]:
    types[2] = int(T.Q8_0)
    return types


def _swiglu_short(b: Build) -> None:
    b.shard1["swiglu_clamp_exp"] = b.shard1["swiglu_clamp_exp"][:-1]


def _checksum_short(b: Build) -> None:
    b.extra_kvs[CHECKSUM_KEY] = (V.ARRAY, [0] * (2 * len(b.records) - 2), V.UINT64)


def variants() -> dict[str, Variant]:
    """Acceptance, Quick check: case -> mutation and the item the error names. The manifest's parts (size, header
    checksum, source.checksum) are ModelDir's cases."""
    a = ARCH
    return {
        "minor": Variant(_minor, ""),
        "arch": Variant(_arch, "general.architecture"),
        "major0": Variant(_set(f"{a}.version_major", V.UINT32, 0), f"{a}.version_major"),
        "major2": Variant(_set(f"{a}.version_major", V.UINT32, 2), f"{a}.version_major"),
        # hidden = intermediate = 2048: every matrix whole 4096-B blocks, so the offsets hold at alignment 32 too.
        "alignment": Variant(lambda b: None, "general.alignment", pack._set_alignment_32, 2048, 2048),
        "offset": Variant(_other_d, str(D)),
        "name": Variant(_keys("general.name", lambda x: x + " other"), "general.name"),
        "config": Variant(_keys("config.inference", lambda x: x + " "), f"{a}.config.inference"),
        "layers": Variant(_keys("expert.layers", lambda x: x + 1), f"{a}.expert.layers"),
        "experts": Variant(_keys("expert.count", lambda x: x + 1), f"{a}.expert.count"),
        "order": Variant(_swap, "blk.0.ffn_exps.0"),
        "shape": Variant(_shape, "blk.1.ffn_exps.1"),
        "tensor_offset": Variant(_offset, "blk.0.ffn_exps.1"),
        "types_length": Variant(_types(lambda t: t[:-1]), f"{a}.layer.types"),
        "types_unknown": Variant(_types(_unknown), f"{a}.layer.types"),
        "types_gate_up": Variant(_types(_gate_up), f"{a}.layer.types"),
        "block_count": Variant(_set(f"{a}.block_count", V.UINT32, 1), f"{a}.block_count"),
        "swiglu": Variant(_swiglu_short, f"{a}.swiglu_clamp_exp"),
        "checksum_length": Variant(_checksum_short, f"{a}.tensor.checksum"),
    }
