# SPDX-License-Identifier: Apache-2.0
"""The synthetic Coded Pack (docs/formats.md § Coded Pack) for CodedPack, its broken variants and model-coded/.

Runs after the PACK part (and MODELDIR's, in the full set), whose Device Pack it belongs to: it reads general.name,
the two config strings and the expert counts from that file. Pages follow § Page layout, built with numpy from
random `.weight` bytes and `.scale` bytes in 3-252, never through the converter.

- With --only-pack: OUT/model/coded-pack.gguf only, beside the Device Pack (the Expert Cache's tests).
- Otherwise: OUT/model-coded/, hard links of every OUT/model/ file, the Coded Pack and its own manifest.json
  (version [1, 1], 8 entries), so model/ stays the directory without it; and OUT/coded-variants/<case>.gguf at
  the mini shape, each opened against pack-variants/minor.gguf.

record["coded"]: path, size, data_offset, layers, experts, page_bytes, tensors (name, n, k, pages, source,
source_file, offset, size, checksum), expert_regions, variants. record["modeldir_coded"]: as record["modeldir"]
for model-coded/.
"""

import argparse
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import gguf
import numpy as np

from . import common, modeldir, pack

V = gguf.GGUFValueType
ARCH = "ttiom-coded"
D = pack.D
SMALL_D = 64 * 1024  # the variants that fail at or before the data offset check
NAME = "coded-pack.gguf"
PAGE = 1088
SEED = 0x636F6465
MATRICES = pack.MATRICES

# § Page layout, Codes: the checkpoint nibble -> the stored nibble.
NIBBLE = np.arange(16, dtype=np.uint8)
NIBBLE[[5, 6, 13, 14, 8]] = [6, 5, 14, 13, 0]


@dataclass
class Tensor:
    name: str
    n: int
    k: int
    source: str
    source_file: int
    payload: bytes


@dataclass
class Build:
    """What write_fixed_d gets; a variant mutates it."""

    keys: dict  # general.name, config strings, layers, count from the Device Pack
    tensors: list[Tensor]
    extra_kvs: dict  # key -> (type, value[, sub_type]): overrides or additions to make_kvs
    d: int = D
    arch: str = ARCH


def pages(weight: np.ndarray, scale: np.ndarray) -> bytes:
    """§ Page layout of W [N, K] from .weight [N, K/2] (two E2M1 codes a byte) and .scale [N, K/32] (E8M0)."""
    n, half = weight.shape
    rt, ct = n // 32, half // 16
    mapped = NIBBLE[weight & 0x0F] | (NIBBLE[weight >> 4] << 4)
    # Code byte 128f + 8fr + b of tile (tr, tc) = .weight[32tr + 16(f // 2) + fr, 16tc + 8(f % 2) + b].
    codes = mapped.reshape(rt, 2, 16, ct, 2, 8).transpose(0, 3, 1, 4, 2, 5).reshape(rt, ct // 2, 2, 512)
    # Exponent i of tile (tr, tc) = .scale[32tr + i, tc] + 1.
    exps = (scale + 1).astype(np.uint8).reshape(rt, 32, ct).transpose(0, 2, 1).reshape(rt, ct // 2, 2, 32)
    page = np.concatenate([codes[:, :, 0], exps[:, :, 0], exps[:, :, 1], codes[:, :, 1]], axis=-1)
    assert page.shape[-1] == PAGE
    return np.ascontiguousarray(page).tobytes()


def make_tensors(shape: dict, rng: np.random.Generator) -> list[Tensor]:
    """The experts' matrices in § Tensor order: W [N, K] is gate and up [intermediate, hidden], down the reverse."""
    h, i = shape["hidden"], shape["intermediate"]
    tensors = []
    for layer in range(shape["layers"]):
        for expert in range(shape["experts"]):
            for matrix in MATRICES:
                name = f"layers.{layer}.ffn.experts.{expert}.{matrix}.weight"
                n, k = (h, i) if matrix == "w2" else (i, h)
                weight = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
                scale = rng.integers(3, 253, (n, k // 32), dtype=np.uint8)
                source = f"{name},{name.removesuffix('.weight')}.scale"
                tensors.append(Tensor(name, n, k, source, layer % 2, pages(weight, scale)))
    return tensors


def pack_keys(path: Path) -> dict:
    """The same-model keys of the Device Pack at path (§ Coded Pack, Keys)."""
    reader = gguf.GGUFReader(path)

    def kv(key: str):
        return reader.get_field(key).contents()

    return {
        "general.name": kv("general.name"),
        "config.hf": kv(f"{pack.ARCH}.config.hf"),
        "config.inference": kv(f"{pack.ARCH}.config.inference"),
        "expert.layers": kv(f"{pack.ARCH}.expert.layers"),
        "expert.count": kv(f"{pack.ARCH}.expert.count"),
    }


def make_kvs(build: Build) -> list[tuple]:
    """The 13 keys before header_pad (general.architecture and .alignment come from write_fixed_d)."""
    k, t = build.keys, build.tensors
    kvs = {
        "general.name": (V.STRING, k["general.name"]),
        f"{ARCH}.version_major": (V.UINT32, 1),
        f"{ARCH}.version_minor": (V.UINT32, 0),
        f"{ARCH}.converter": (V.STRING, "ttiom-convert 0.0.0+gsynthetic"),
        f"{ARCH}.config.hf": (V.STRING, k["config.hf"]),
        f"{ARCH}.config.inference": (V.STRING, k["config.inference"]),
        f"{ARCH}.expert.layers": (V.UINT32, k["expert.layers"]),
        f"{ARCH}.expert.count": (V.UINT32, k["expert.count"]),
        f"{ARCH}.source.files": (V.ARRAY, pack.SOURCE_FILES, V.STRING),
        f"{ARCH}.tensor.shape": (V.ARRAY, [v for x in t for v in (x.n, x.k)], V.UINT32),
        f"{ARCH}.tensor.source": (V.ARRAY, [x.source for x in t], V.STRING),
        f"{ARCH}.tensor.source_file": (V.ARRAY, [x.source_file for x in t], V.UINT16),
        f"{ARCH}.tensor.checksum": (V.ARRAY, [0] * (2 * len(t)), V.UINT64),
    }
    kvs.update(build.extra_kvs)
    return [(key, *value) for key, value in kvs.items()]


def write_build(build: Build, path: Path, out: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [(x.name, gguf.GGMLQuantizationType.I8, [PAGE, len(x.payload) // PAGE], x.payload) for x in build.tensors]
    return common.write_fixed_d(path, build.arch, build.d, make_kvs(build), tensors, f"{ARCH}.tensor.checksum", out=out)


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    shape = {"layers": args.layers, "experts": args.experts, "hidden": args.hidden, "intermediate": args.intermediate}
    keys = pack_keys(out / "model" / "device-pack.gguf")
    build = Build(keys, make_tensors(shape, np.random.default_rng(SEED)), {})
    path = out / ("model" if args.only_pack else "model-coded") / NAME
    described = write_build(build, path, out)

    tensors = []
    for x, t in zip(build.tensors, described["tensors"], strict=True):
        if x.name != t["name"]:
            raise ValueError(f"{path}: tensor {t['name']} where {x.name} was written")
        tensors.append(
            {
                "name": x.name,
                "n": x.n,
                "k": x.k,
                "pages": x.n * x.k // 2048,
                "source": x.source,
                "source_file": x.source_file,
                "offset": t["offset"],
                "size": t["size"],
                "checksum": t["checksum"],
            }
        )
    experts = shape["experts"]
    regions = []
    for layer in range(shape["layers"]):
        for expert in range(experts):
            gate, _, down = tensors[3 * (layer * experts + expert) : 3 * (layer * experts + expert) + 3]
            regions.append(
                {
                    "layer": layer,
                    "expert": expert,
                    "offset": gate["offset"],
                    "size": down["offset"] + down["size"] - gate["offset"],
                }
            )
    record["coded"] = {
        "path": described["file"],
        "size": described["size"],
        "data_offset": described["data_offset"],
        "layers": shape["layers"],
        "experts": experts,
        "page_bytes": PAGE,
        "tensors": tensors,
        "expert_regions": regions,
        "variants": {} if args.only_pack else write_variants(out),
    }
    if not args.only_pack:
        write_model_coded(out, record)


def write_model_coded(out: Path, record: dict) -> None:
    """model-coded/: model/'s files as hard links, the Coded Pack, and model/'s manifest with its entry added."""
    source, target = out / "model", out / "model-coded"
    for path in source.iterdir():
        if path.name != "manifest.json":
            os.link(path, target / path.name)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    coded = target / NAME
    size = coded.stat().st_size
    checksum = common.cs_file(coded, 0, D).hex()
    manifest["version"] = [1, 1]
    manifest["files"].append(
        {
            "name": NAME,
            "role": "coded-pack",
            "format": ARCH,
            "version": [1, 0],
            "size": size,
            "checksum": checksum,
            "covers": "header",
            "header_bytes": D,
            "sources": [],
        }
    )
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in (coded, target / "manifest.json"):
        path.chmod(0o444)

    described = dict(record["modeldir"])
    described["files"] = [
        *record["modeldir"]["files"],
        {"name": NAME, "size": size, "covers": "header", "checksum": checksum, "header_bytes": D},
    ]
    assert described["ignored"] == modeldir.IGNORED
    record["modeldir_coded"] = described


# Variants: each breaks one rule of CodedPack::open on a fresh mini build, opened against the mini Device Pack.


@dataclass
class Variant:
    mutate: Callable[[Build], None]
    message: str  # a substring of the LoadError; empty if the file opens
    after: Callable[[Path], None] | None = None
    shape: dict | None = None  # pack.MINI unless given


def write_variants(out: Path) -> dict:
    keys = pack_keys(out / "pack-variants" / "minor.gguf")
    results = {}
    for case, variant in variants().items():
        build = Build(dict(keys), make_tensors(variant.shape or pack.MINI, np.random.default_rng(SEED + 1)), {})
        variant.mutate(build)
        path = out / "coded-variants" / f"{case}.gguf"
        write_build(build, path, out)
        if variant.after:
            variant.after(path)
        results[case] = {
            "file": path.relative_to(out).as_posix(),
            "pack": "pack-variants/minor.gguf",
            "opens": not variant.message,
            "message": variant.message,
        }
    return results


def _small(mutate: Callable[[Build], None]) -> Callable[[Build], None]:
    def small(build: Build) -> None:
        build.d = SMALL_D
        mutate(build)

    return small


def _minor(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.version_minor"] = (V.UINT32, 3)
    build.extra_kvs[f"{ARCH}.future"] = (V.STRING, "a key this reader does not know")


def _arch(build: Build) -> None:
    build.arch = pack.ARCH


def _major(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.version_major"] = (V.UINT32, 2)


def _layers(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.expert.layers"] = (V.UINT32, build.keys["expert.layers"] + 1)


def _experts(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.expert.count"] = (V.UINT32, build.keys["expert.count"] + 1)


def _order(build: Build) -> None:
    build.tensors[0], build.tensors[1] = build.tensors[1], build.tensors[0]


def _size(build: Build) -> None:
    """tensor.shape [N, K + 64] for expert 1's up, whose pages stay those of [N, K]."""
    i = next(i for i, x in enumerate(build.tensors) if x.name == "layers.0.ffn.experts.1.w3.weight")
    build.tensors[i] = replace(build.tensors[i], k=build.tensors[i].k + 64)


def _length(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.tensor.source_file"] = (V.ARRAY, [x.source_file for x in build.tensors[:-1]], V.UINT16)


def variants() -> dict[str, Variant]:
    """Acceptance item 2: case -> mutation and the item the error names."""
    return {
        "minor": Variant(_minor, ""),
        "arch": Variant(_small(_arch), "general.architecture"),
        "major": Variant(_small(_major), f"{ARCH}.version_major"),
        "layers": Variant(_small(_layers), f"{ARCH}.expert.layers"),
        "experts": Variant(_small(_experts), f"{ARCH}.expert.count"),
        # Hidden 512: matrices of 64 pages, whole 4096-byte blocks, so the tensor offsets stay valid at alignment 32.
        "alignment": Variant(
            _small(lambda b: None),
            "general.alignment",
            after=pack._set_alignment_32,
            shape={**pack.MINI, "hidden": 512},
        ),
        "offset": Variant(_small(lambda b: None), str(D)),
        "order": Variant(_order, "layers.0.ffn.experts.0.w1.weight"),
        "size": Variant(_size, "layers.0.ffn.experts.1.w3.weight"),
        "length": Variant(_length, f"{ARCH}.tensor.source_file"),
    }
