# SPDX-License-Identifier: Apache-2.0
"""The synthetic Device Pack (docs/formats.md § Device Pack) for DevicePack, and its broken variants.

Writes OUT/model/device-pack.gguf at the generator's shape and OUT/pack-variants/<case>.gguf at the mini
shape, each variant one mutation of a good build (no variants with --only-pack). record["pack"] describes
the Pack as gguf-py reads it, plus each variant's expected outcome.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import gguf
import numpy as np

from . import common

V = gguf.GGUFValueType
ARCH = "ttiom-pack"
D = 16 * 1024 * 1024
VOCAB = 1000
SEED = 0x7061636B

BF16, FP32, BFP8_B, BFP4_B = 0, 1, 2, 3
TILE_BYTES = {BF16: 2048, FP32: 4096, BFP8_B: 1088, BFP4_B: 576}
ELEMENT_BYTES = {BF16: 2, FP32: 4}
NK, KN = 0, 1
TILE = (32, 32, 16, 16)
ROW_MAJOR = (0, 0, 0, 0)
# gate, up, down by layer mod 4: the four kinds of § Expert regions.
EXPERT_FORMATS = [
    (BFP4_B, BFP4_B, BFP4_B),
    (BFP4_B, BFP4_B, BFP8_B),
    (BFP8_B, BFP8_B, BFP4_B),
    (BFP8_B, BFP8_B, BFP8_B),
]
MATRICES = ("w1", "w3", "w2")  # gate, up, down: § Tensor order and names
SOURCE_FILES = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
MINI = {"layers": 1, "experts": 2, "hidden": 256, "intermediate": 256}


@dataclass
class Tensor:
    name: str
    format: int
    orientation: int
    tile: tuple[int, int, int, int]
    shape: tuple[int, int, int]  # B, R, C
    padded_shape: tuple[int, int, int]
    source: str
    source_file: int
    payload: bytes
    ne: list[int]  # GGUF shape: [tile_bytes, tiles] in tile layout, [C · element bytes, B · R] row-major


@dataclass
class Build:
    """What write_fixed_d gets; a variant mutates it."""

    shape: dict
    tensors: list[Tensor]
    extra_kvs: dict  # key -> (type, value[, sub_type]): overrides or additions to make_kvs, in order
    arch: str = ARCH
    d: int = D


def _padded(shape: tuple[int, int, int]) -> tuple[int, int, int]:
    b, r, c = shape
    return b, -(-r // 32) * 32, -(-c // 32) * 32


def _bfp_payload(rng: np.random.Generator, fmt: int, tiles: int) -> bytes:
    """Well-formed bfp tiles: exponents in 120-134, random mantissas with -0 written as +0."""
    data = rng.integers(0, 256, (tiles, TILE_BYTES[fmt]), dtype=np.uint8)
    data[:, :64] = rng.integers(120, 135, (tiles, 64), dtype=np.uint8)
    mant = data[:, 64:]
    if fmt == BFP8_B:
        mant[mant == 0x80] = 0
    else:
        lo, hi = mant & 0x0F, mant >> 4
        lo[lo == 0x8] = 0
        hi[hi == 0x8] = 0
        mant[:] = lo | (hi << 4)
    return data.tobytes()


def _values(rng: np.random.Generator, fmt: int, shape: tuple[int, int, int], padded: tuple[int, int, int]):
    """Random finite values (σ 0.05) as bf16 (uint16) or fp32 (uint32) bits, -0 as +0, padded with +0."""
    values = np.zeros(padded, dtype=np.float32)
    b, r, c = shape
    values[:, :r, :c] = rng.normal(0.0, 0.05, (b, r, c)).astype(np.float32)
    bits = values.view(np.uint32)
    if fmt == BF16:
        bits = (bits >> 16).astype(np.uint16)
        bits[bits == 0x8000] = 0
    else:
        bits[bits == 0x80000000] = 0
    return bits


def _tilize(bits: np.ndarray) -> bytes:
    """[B, R', C'] → tiles in row-major order, faces in TILED_NFACES order (§ Tile byte layout)."""
    b, r, c = bits.shape
    rt, ct = r // 32, c // 32
    faces = bits.reshape(b, rt, 2, 16, ct, 2, 16).transpose(0, 1, 4, 2, 5, 3, 6)
    return np.ascontiguousarray(faces).astype(bits.dtype.newbyteorder("<")).tobytes()


def make_tensor(
    rng, name: str, fmt: int, orientation: int, shape: tuple[int, int, int], source: str, source_file: int
) -> Tensor:
    tile = TILE
    if name == "embed.weight":
        tile = ROW_MAJOR
    padded = shape if tile == ROW_MAJOR else _padded(shape)
    if fmt in (BFP8_B, BFP4_B):
        b, r, c = padded
        payload = _bfp_payload(rng, fmt, b * (r // 32) * (c // 32))
    else:
        bits = _values(rng, fmt, shape, padded)
        payload = bits.astype(bits.dtype.newbyteorder("<")).tobytes() if tile == ROW_MAJOR else _tilize(bits)
    if tile == ROW_MAJOR:
        ne = [padded[2] * ELEMENT_BYTES[fmt], padded[0] * padded[1]]
    else:
        ne = [TILE_BYTES[fmt], len(payload) // TILE_BYTES[fmt]]
    return Tensor(name, fmt, orientation, tile, shape, padded, source, source_file, payload, ne)


def make_tensors(shape: dict, rng: np.random.Generator) -> list[Tensor]:
    layers, experts, h, i = shape["layers"], shape["experts"], shape["hidden"], shape["intermediate"]
    tensors = []
    for layer in range(layers):
        formats = EXPERT_FORMATS[layer % 4]
        for expert in range(experts):
            for matrix, fmt in zip(MATRICES, formats, strict=True):
                name = f"layers.{layer}.ffn.experts.{expert}.{matrix}.weight"
                stored = (1, i, h) if matrix == "w2" else (1, h, i)
                source = f"{name},{name.removesuffix('.weight')}.scale"
                tensors.append(make_tensor(rng, name, fmt, KN, stored, source, layer % 2))
    for layer in range(layers):
        for suffix, fmt, orientation, stored in (
            ("attn.wo_a.weight", BF16, KN, (2, h, 64)),
            ("ffn.gate.weight", BF16, KN, (1, h, experts)),
            ("ffn_norm.weight", BF16, NK, (1, 1, h)),
            ("hc_attn_scale", FP32, NK, (1, 1, 3)),
        ):
            name = f"layers.{layer}.{suffix}"
            tensors.append(make_tensor(rng, name, fmt, orientation, stored, name, layer % 2))
    tensors.append(make_tensor(rng, "head.weight", BF16, KN, (1, h, VOCAB), "head.weight", 0))
    tensors.append(make_tensor(rng, "norm.weight", BF16, NK, (1, 1, h), "norm.weight", 0))
    tensors.append(make_tensor(rng, "embed.weight", BF16, NK, (1, VOCAB, h), "embed.weight", 0))
    return tensors


def make_kvs(build: Build) -> list[tuple]:
    """The 18 keys before header_pad (general.architecture and .alignment come from write_fixed_d)."""
    s, t = build.shape, build.tensors
    config_hf = {
        "num_hidden_layers": s["layers"],
        "n_routed_experts": s["experts"],
        "hidden_size": s["hidden"],
        "moe_intermediate_size": s["intermediate"],
        "vocab_size": VOCAB,
    }
    config_inference = {
        "n_layers": s["layers"],
        "n_routed_experts": s["experts"],
        "dim": s["hidden"],
        "moe_inter_dim": s["intermediate"],
        "vocab_size": VOCAB,
    }
    kvs = {
        "general.name": (V.STRING, "DeepSeek-V4.1-Flash-1017"),
        f"{ARCH}.version_major": (V.UINT32, 1),
        f"{ARCH}.version_minor": (V.UINT32, 0),
        f"{ARCH}.converter": (V.STRING, "ttiom-convert 0.0.0+gsynthetic"),
        f"{ARCH}.config.hf": (V.STRING, json.dumps(config_hf, indent=2)),
        f"{ARCH}.config.inference": (V.STRING, json.dumps(config_inference, indent=2)),
        f"{ARCH}.expert.layers": (V.UINT32, s["layers"]),
        f"{ARCH}.expert.count": (V.UINT32, s["experts"]),
        f"{ARCH}.source.files": (V.ARRAY, SOURCE_FILES, V.STRING),
        f"{ARCH}.tensor.format": (V.ARRAY, [x.format for x in t], V.UINT8),
        f"{ARCH}.tensor.orientation": (V.ARRAY, [x.orientation for x in t], V.UINT8),
        f"{ARCH}.tensor.tile": (V.ARRAY, [v for x in t for v in x.tile], V.UINT8),
        f"{ARCH}.tensor.shape": (V.ARRAY, [v for x in t for v in x.shape], V.UINT32),
        f"{ARCH}.tensor.padded_shape": (V.ARRAY, [v for x in t for v in x.padded_shape], V.UINT32),
        f"{ARCH}.tensor.source": (V.ARRAY, [x.source for x in t], V.STRING),
        f"{ARCH}.tensor.source_file": (V.ARRAY, [x.source_file for x in t], V.UINT16),
        f"{ARCH}.tensor.checksum": (V.ARRAY, [0] * (2 * len(t)), V.UINT64),
    }
    kvs.update(build.extra_kvs)
    return [(key, *value) for key, value in kvs.items()]


def write_build(build: Build, path: Path, out: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [(x.name, gguf.GGMLQuantizationType.I8, x.ne, x.payload) for x in build.tensors]
    return common.write_fixed_d(path, build.arch, build.d, make_kvs(build), tensors, f"{ARCH}.tensor.checksum", out=out)


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    shape = {"layers": args.layers, "experts": args.experts, "hidden": args.hidden, "intermediate": args.intermediate}
    build = Build(shape, make_tensors(shape, np.random.default_rng(SEED)), {})
    path = out / "model" / "device-pack.gguf"
    described = write_build(build, path, out)

    tensors = []
    for x, t in zip(build.tensors, described["tensors"], strict=True):
        if x.name != t["name"]:
            raise ValueError(f"{path}: tensor {t['name']} where {x.name} was written")
        tensors.append(
            {
                "name": x.name,
                "format": x.format,
                "orientation": x.orientation,
                "tile": list(x.tile),
                "shape": list(x.shape),
                "padded_shape": list(x.padded_shape),
                "source": x.source,
                "source_file": x.source_file,
                "offset": t["offset"],
                "size": t["size"],
                "checksum": t["checksum"],
            }
        )
    expert_records = []
    for layer in range(shape["layers"]):
        for expert in range(shape["experts"]):
            gate, _, down = tensors[
                3 * (layer * shape["experts"] + expert) : 3 * (layer * shape["experts"] + expert) + 3
            ]
            expert_records.append(
                {
                    "layer": layer,
                    "expert": expert,
                    "offset": gate["offset"],
                    "size": down["offset"] + down["size"] - gate["offset"],
                }
            )
    record["pack"] = {
        "path": described["file"],
        "size": described["size"],
        "data_offset": described["data_offset"],
        "layers": shape["layers"],
        "experts": shape["experts"],
        "vocab": VOCAB,
        "tensors": tensors,
        "expert_regions": expert_records,
        "variants": {} if args.only_pack else write_variants(out),
    }


# Variants: each breaks one rule of DevicePack::open (acceptance item 6) on a fresh mini build.


@dataclass
class Variant:
    mutate: Callable[[Build, np.random.Generator], None]
    message: str  # a substring of the LoadError; empty if the file opens
    after: Callable[[Path], None] | None = None


def write_variants(out: Path) -> dict:
    results = {}
    for case, variant in variants().items():
        rng = np.random.default_rng(SEED + 1)
        build = Build(dict(MINI), make_tensors(MINI, rng), {})
        variant.mutate(build, rng)
        path = out / "pack-variants" / f"{case}.gguf"
        write_build(build, path, out)
        if variant.after:
            variant.after(path)
        results[case] = {
            "file": path.relative_to(out).as_posix(),
            "opens": not variant.message,
            "message": variant.message,
        }
    return results


def _find(build: Build, name: str) -> int:
    return next(i for i, x in enumerate(build.tensors) if x.name == name)


def _set_alignment_32(path: Path) -> None:
    """general.alignment 32 in place; the data still starts at D, a multiple of 32."""
    reader = gguf.GGUFReader(path, "r+")
    field = reader.fields["general.alignment"]
    field.parts[field.data[0]][0] = 32
    reader.data.flush()


def _truncate(path: Path) -> None:
    with open(path, "r+b") as f:
        f.truncate(path.stat().st_size - 4096)


def _minor(build: Build, rng) -> None:
    build.extra_kvs[f"{ARCH}.version_minor"] = (V.UINT32, 7)
    build.extra_kvs[f"{ARCH}.future"] = (V.STRING, "a key this reader does not know")


def _arch(build: Build, rng) -> None:
    build.arch = "ttiom-engram"


def _major(build: Build, rng) -> None:
    build.extra_kvs[f"{ARCH}.version_major"] = (V.UINT32, 2)


def _offset(build: Build, rng) -> None:
    build.d = D - 4096


def _length(build: Build, rng) -> None:
    build.extra_kvs[f"{ARCH}.tensor.format"] = (V.ARRAY, [x.format for x in build.tensors[:-1]], V.UINT8)


def _code(build: Build, rng) -> None:
    i = _find(build, "norm.weight")
    build.tensors[i] = replace(build.tensors[i], format=4)


def _tile(build: Build, rng) -> None:
    i = _find(build, "norm.weight")
    build.tensors[i] = replace(build.tensors[i], tile=(32, 32, 16, 8))


def _padded_shape(build: Build, rng) -> None:
    i = _find(build, "norm.weight")
    x = build.tensors[i]
    b, _, c = x.padded_shape
    build.tensors[i] = replace(
        x, padded_shape=(b, 64, c), payload=x.payload + bytes(len(x.payload)), ne=[x.ne[0], 2 * x.ne[1]]
    )


def _size(build: Build, rng) -> None:
    i = _find(build, "head.weight")
    build.tensors[i] = replace(build.tensors[i], format=FP32)


def _source(build: Build, rng) -> None:
    i = _find(build, "norm.weight")
    build.tensors[i] = replace(build.tensors[i], source_file=2)


def _order(build: Build, rng) -> None:
    build.tensors[0], build.tensors[1] = build.tensors[1], build.tensors[0]


def _mixed(build: Build, rng) -> None:
    i = _find(build, "layers.0.ffn.experts.1.w1.weight")
    x = build.tensors[i]
    build.tensors[i] = make_tensor(rng, x.name, BFP8_B, x.orientation, x.shape, x.source, x.source_file)


def _count(build: Build, rng) -> None:
    build.extra_kvs[f"{ARCH}.expert.count"] = (V.UINT32, 100)


def variants() -> dict[str, Variant]:
    """Acceptance item 6: case -> mutation and the bracketed item the error names."""
    return {
        "minor": Variant(_minor, ""),
        "arch": Variant(_arch, "general.architecture"),
        "major": Variant(_major, f"{ARCH}.version_major"),
        "offset": Variant(_offset, str(D)),
        "alignment": Variant(lambda b, r: None, "general.alignment", after=_set_alignment_32),
        "length": Variant(_length, f"{ARCH}.tensor.format"),
        "code": Variant(_code, f"{ARCH}.tensor.format"),
        "tile": Variant(_tile, "norm.weight"),
        "padded": Variant(_padded_shape, "norm.weight"),
        "size": Variant(_size, "head.weight"),
        "source": Variant(_source, f"{ARCH}.tensor.source_file"),
        "order": Variant(_order, "layers.0.ffn.experts.0.w1.weight"),
        "mixed": Variant(_mixed, "layers.0.ffn.experts.1.w1.weight"),
        "count": Variant(_count, f"{ARCH}.expert.count"),
        "truncated": Variant(lambda b, r: None, "truncated.gguf", after=_truncate),
    }
