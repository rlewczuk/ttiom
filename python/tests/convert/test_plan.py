# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.plan on the mini sources and, as `model` tests, on the real headers. Expected values are written
here from docs/formats.md (§ Device Pack, § Engram File), never taken from plan.py."""

import copy
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import gguf
import pytest

from ttiom import paths
from ttiom.convert import plan as plan_mod
from ttiom.convert import testing
from ttiom.convert.gguf import write_header
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.convert.testing import MiniShape

from ..ref.formats_doc import section

Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType


def test_converter_string():
    got = plan_mod.converter()
    m = re.fullmatch(r"ttiom-convert (\S+)\+g([0-9a-f]{7,40})", got)
    assert m, got
    assert m.group(1) == importlib.metadata.version("ttiom")
    head = subprocess.run(
        ["git", "-C", str(Path(plan_mod.__file__).parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head.startswith(m.group(2))


def test_converter_without_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(plan_mod.subprocess, "run", no_git)
    try:
        plan_mod.converter()
    except plan_mod.PlanError as e:
        assert "git" in str(e)
    else:
        raise AssertionError("converter() without git did not raise PlanError")


# --- the mini plan (`host`)

TILE_BYTES = {"bf16": 2048, "fp32": 4096, "bfp8_b": 1088, "bfp4_b": 576}  # § Tile byte layout
D_PACK, D_ENGRAM = 16_777_216, 65_536  # § Byte order and GGUF rules


def _pad4096(n: int) -> int:
    return -(-n // 4096) * 4096


def _ceil32(n: int) -> int:
    return -(-n // 32) * 32


def _pattern(name: str) -> str:
    return re.sub(r"\.experts\.\d+\.", ".experts.E.", re.sub(r"^layers\.\d+\.", "layers.L.", name))


def _mapping_classes() -> dict[str, tuple[str, str, str]]:
    """§ Mapping from the checkpoint, first table: name pattern -> (format column, layout, orientation)."""
    out, last = {}, None
    for line in section("Mapping from the checkpoint").splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) != 9 or not cells[0].startswith("`"):
            continue
        fmt, layout = cells[3], cells[4]
        if fmt == "as w1":
            fmt, layout = last
        last = fmt, layout
        kind, orientation = (x.strip() for x in layout.split(","))
        for name in re.findall(r"`([^`]+)`", cells[0]):
            if name != ".scale":
                out[name] = (fmt, kind, orientation)
    return out


# The Device Variant rule (Epic spec § Conversion, docs/adr/002-engine.md "IQ2_XXS Device Variants stay bfp4_b")
VARIANT = {Q.IQ2_XXS: "bfp4_b", Q.IQ2_XS: "bfp8_b", Q.IQ2_S: "bfp8_b", Q.IQ3_XXS: "bfp8_b"}
MATRIX = {"w1": "gate", "w3": "up", "w2": "down"}


def _expected_pack(ck: Checkpoint, ista: Ista) -> list[dict]:
    """The Pack's entries in file order, from § Tensor order and names, § Mapping, § Layout, § Small and odd
    tensors and § Sizes, evaluated on the checkpoint's stored dtypes and shapes."""
    args, classes = ck.args, _mapping_classes()
    experts = [
        f"layers.{layer}.ffn.experts.{e}.{w}.weight"
        for layer in range(args.n_layers)
        for e in range(args.n_routed_experts)
        for w in ("w1", "w3", "w2")
    ]
    dense = [
        n
        for layer in range(args.n_layers)
        for n in sorted(
            (
                n
                for n in ck.tensors
                if n.startswith(f"layers.{layer}.") and _pattern(n) in classes and ".experts." not in n
            ),
            key=str.encode,
        )
    ]
    out = []
    for name in [*experts, *dense, "head.weight", "norm.weight", "embed.weight"]:
        info = ck.tensors[name]
        fmt, kind, orientation = classes[_pattern(name)]
        shape = list(info.shape)
        if info.dtype == "I8":  # FP4: two values per byte
            shape[-1] *= 2
            layer, w = int(name.split(".")[1]), name.split(".")[5]
            fmt = VARIANT[ista.expert_type(layer, MATRIX[w])]
        if len(shape) == 1:
            stored = (1, 1, shape[0])
        else:
            n, k = shape
            b = args.o_groups if name.endswith("attn.wo_a.weight") else 1
            stored = (b, n // b, k) if orientation == "nk" else (b, k, n // b)
        b, r, c = stored
        if kind == "row-major":
            padded, tile, size, ne = stored, (0, 0, 0, 0), r * c * 2, (c * 2, r)
        else:
            padded, tile = (b, _ceil32(r), _ceil32(c)), (32, 32, 16, 16)
            tiles = b * _ceil32(r) // 32 * _ceil32(c) // 32
            size, ne = tiles * TILE_BYTES[fmt], (TILE_BYTES[fmt], tiles)
        scale = name.removesuffix(".weight") + ".scale"
        out.append(
            {
                "name": name,
                "format": fmt,
                "orientation": orientation,
                "tile": tile,
                "shape": stored,
                "padded_shape": padded,
                "bytes": size,
                "ne": ne,
                "sources": (name, scale) if scale in ck.tensors else (name,),
                "source_file": ck.files.index(info.file),
            }
        )
    return out


def _as_dict(e) -> dict:
    return {
        "name": e.name,
        "format": e.format.name,
        "orientation": e.orientation.name,
        "tile": e.tile,
        "shape": e.shape,
        "padded_shape": e.padded_shape,
        "bytes": e.bytes,
        "ne": e.ne,
        "sources": e.sources,
        "source_file": e.source_file,
    }


@pytest.fixture(scope="module")
def checkpoint(mini_checkpoint):
    return Checkpoint(mini_checkpoint)


@pytest.fixture(scope="module")
def ista(mini_ista):
    return Ista(mini_ista)


def test_mini_pack_entries(mini_plan, checkpoint, ista):
    want = _expected_pack(checkpoint, ista)
    args = checkpoint.args
    n_experts = 3 * 4 * 8
    assert (args.n_layers, args.n_routed_experts) == (4, 8)
    assert [_as_dict(e) for e in mini_plan.pack] == want
    assert [e.index for e in mini_plan.pack] == list(range(len(want)))
    assert all(e.ggml_type == Q.I8 and e.rows is None for e in mini_plan.pack)
    by_name = {e.name: e for e in mini_plan.pack}
    assert all(".experts." in e.name for e in mini_plan.pack[:n_experts])
    assert [e.name for e in mini_plan.pack[-3:]] == ["head.weight", "norm.weight", "embed.weight"]
    # the odd classes, written out at the mini dims (dim 512, o_groups 2, hc_mult 4, n_heads 8)
    assert by_name["layers.0.attn.wo_a.weight"].shape == (2, 256, 64)
    assert by_name["layers.0.hc_attn_fn"].shape == (1, 2048, 24)
    assert by_name["layers.0.hc_attn_fn"].padded_shape == (1, 2048, 32)
    assert by_name["layers.0.attn.attn_sink"].shape == (1, 1, 8)
    assert by_name["layers.0.attn.attn_sink"].padded_shape == (1, 32, 32)
    assert by_name["layers.0.engram.q_weight"].padded_shape == (1, 32, 512)
    assert by_name["layers.0.engram.q_weight"].orientation == plan_mod.Orientation.nk
    embed = by_name["embed.weight"]
    assert (embed.tile, embed.shape, embed.ne, embed.bytes) == ((0, 0, 0, 0), (1, 271, 512), (1024, 271), 271 * 1024)
    assert by_name["layers.0.ffn.experts.0.w1.weight"].shape == (1, 256, 512)
    assert by_name["layers.0.ffn.experts.0.w2.weight"].shape == (1, 512, 256)
    # every class of the table occurs
    assert {_pattern(e.name) for e in mini_plan.pack} == set(_mapping_classes())


def test_mini_names_accounted_once(mini_plan, checkpoint):
    pack = [e.name for e in mini_plan.pack]
    scales = [e.sources[1] for e in mini_plan.pack if len(e.sources) == 2]
    engram = [f"layers.{layer}.engram.embed.{s}" for layer in (0, 1) for s in ("weight", "scale")]
    excluded = list(mini_plan.excluded)
    names = pack + scales + engram + excluded
    assert len(names) == len(set(names)) and set(names) == set(checkpoint.tensors)
    assert excluded == sorted(excluded)
    want = {
        n for n in checkpoint.tensors if re.match(r"(mtp|vision|aligner)\.|image_|layers\.\d+\.ffn\.gate\.bias_vl$", n)
    }
    assert set(excluded) == want
    assert sum(n.endswith("bias_vl") for n in excluded) == 4


def test_mini_device_variant_rule(mini_plan):
    formats = {e.name: e.format.name for e in mini_plan.pack}
    want = [("bfp4_b", "bfp4_b"), ("bfp4_b", "bfp8_b"), ("bfp8_b", "bfp4_b"), ("bfp8_b", "bfp8_b")]
    for layer, (gate_up, down) in enumerate(want):
        for e in range(8):
            p = f"layers.{layer}.ffn.experts.{e}."
            assert (formats[p + "w1.weight"], formats[p + "w3.weight"], formats[p + "w2.weight"]) == (
                gate_up,
                gate_up,
                down,
            ), layer


@pytest.mark.parametrize("qtype", [Q.Q8_0, Q.IQ1_M])
def test_device_variant_rule_rejects_other_types(mini_checkpoint, checkpoint, tmp_path, qtype):
    other = Ista(testing.write_mini_ista(tmp_path, mini_checkpoint, types={(1, "down"): qtype}))
    with pytest.raises(plan_mod.PlanError, match=rf"blk\.1\.ffn_down_exps\.weight.*{qtype.name}"):
        plan_mod.make_plan(checkpoint, other)


def test_mini_pack_offsets(mini_plan, checkpoint):
    pack = mini_plan.pack
    assert pack[0].offset == D_PACK
    for a, b in zip(pack, pack[1:], strict=False):
        assert b.offset == a.offset + _pad4096(a.bytes), b.name
    assert all(e.offset % 4096 == 0 for e in pack)
    assert mini_plan.pack_bytes == pack[-1].offset + _pad4096(pack[-1].bytes)
    for e in pack:
        assert checkpoint.files[e.source_file] == checkpoint.tensors[e.name].file


def _edited(ck: Checkpoint, **tensors) -> Checkpoint:
    """A shallow copy of ck with some tensor infos added or replaced: make_plan reads only the headers."""
    out = copy.copy(ck)
    out.tensors = {**ck.tensors, **tensors}
    return out


def test_unknown_tensor_raises(checkpoint, ista):
    info = checkpoint.tensors["layers.0.attn_norm.weight"]
    ck = _edited(checkpoint, **{"layers.0.unknown.weight": info})
    with pytest.raises(plan_mod.PlanError, match=r"layers\.0\.unknown\.weight"):
        plan_mod.make_plan(ck, ista)


def test_fp8_scale_of_128_blocks_raises(checkpoint, ista):
    name = "layers.0.attn.wq_a.scale"  # weight [128, 512]: 32-blocks [4, 16], 128-blocks [1, 4]
    ck = _edited(checkpoint, **{name: checkpoint.tensors[name]._replace(shape=(1, 4), nbytes=4)})
    with pytest.raises(plan_mod.PlanError, match=r"layers\.0\.attn\.wq_a\.scale.*\[1, 4\].*\[4, 16\]"):
        plan_mod.make_plan(ck, ista)


def test_wrong_dtype_raises(checkpoint, ista):
    name = "layers.2.attn.wq_b.weight"
    ck = _edited(checkpoint, **{name: checkpoint.tensors[name]._replace(dtype="BF16")})
    with pytest.raises(plan_mod.PlanError, match=r"layers\.2\.attn\.wq_b\.weight.*BF16.*F8_E4M3"):
        plan_mod.make_plan(ck, ista)


def _kv_dict(kvs) -> dict:
    return {key: (vtype, value, *sub) for key, vtype, value, *sub in kvs}


def test_mini_engram_entries(mini_plan, ista):
    rows = MiniShape().engram_rows
    assert rows == (2946, 6076)
    engram = mini_plan.engram
    hash_tables = [
        "engram_token_map.weight",
        "engram_primes.weight",
        "engram_offsets.weight",
        "engram_multipliers.weight",
    ]
    assert [e.name for e in engram] == ["layers.0.engram.rows", "layers.1.engram.rows", *hash_tables]
    assert [e.index for e in engram] == list(range(6))
    for i, layer in enumerate((0, 1)):
        e = engram[i]
        blocks = -(-rows[i] // 15)
        assert (e.ggml_type, e.ne, e.bytes, e.rows) == (Q.I8, (4096, blocks), 4096 * blocks, rows[i])
        assert e.sources == (f"layers.{layer}.engram.embed.weight", f"layers.{layer}.engram.embed.scale")
        assert e.source_file == i
        assert (e.format, e.orientation, e.tile, e.shape, e.padded_shape) == (None,) * 5
    for e in engram[2:]:
        t = ista.tensors[e.name]
        assert (e.ggml_type, e.ne, e.bytes, e.sources, e.source_file, e.rows) == (
            t.type,
            t.ne,
            t.nbytes,
            (e.name,),
            2,
            None,
        )
    assert [(e.ggml_type, e.ne) for e in engram[2:]] == [
        (Q.I32, (271,)),
        (Q.I64, (24, 2)),
        (Q.I64, (24, 2)),
        (Q.I64, (4, 2)),
    ]
    assert engram[0].offset == D_ENGRAM
    for a, b in zip(engram, engram[1:], strict=False):
        assert b.offset == a.offset + _pad4096(a.bytes)
    assert mini_plan.engram_bytes == engram[-1].offset + _pad4096(engram[-1].bytes)
    kvs = _kv_dict(mini_plan.engram_kvs)
    assert kvs["ttiom-engram.source.files"] == (
        V.ARRAY,
        [
            "model-00007-of-00009.safetensors",
            "model-00008-of-00009.safetensors",
            testing.ISTA_STEM + "-00001-of-00004.gguf",
        ],
        V.STRING,
    )


def test_mini_engram_model_keys(mini_plan):
    kvs = _kv_dict(mini_plan.engram_kvs)
    p = "ttiom-engram."
    want = {  # the mini ISTA's types (those of the real shard 1) and mini_args' values
        "layer_ids": (V.ARRAY, [0, 1], V.INT32),
        "num_embeddings": (V.ARRAY, [2946, 6076], V.INT32),
        "n_heads": (V.UINT32, 8),
        "head_dim": (V.UINT32, 256),
        "max_ngram_size": (V.UINT32, 4),
        "vocab_size": (V.UINT32, 64),
        "compressed_vocab_size": (V.UINT32, 232),
        "pad_token_id": (V.UINT32, 2),
        "row_bytes": (V.UINT32, 264),
        "rows_per_block": (V.UINT32, 15),
        "block_bytes": (V.UINT32, 4096),
    }
    assert {k: kvs[p + k] for k in want} == want


def _ista_with_keys(ista: Ista, keys: dict) -> Ista:
    out = copy.copy(ista)
    out.engram_keys = keys
    return out


def test_engram_key_changed_raises(checkpoint, ista):
    key = "deepseek41.engram_n_heads"
    other = _ista_with_keys(ista, {**ista.engram_keys, key: ista.engram_keys[key]._replace(value=4)})
    with pytest.raises(plan_mod.PlanError, match=r"deepseek41\.engram_n_heads.*4.*engram_n_heads.*8"):
        plan_mod.make_plan(checkpoint, other)


def test_engram_key_removed_raises(checkpoint, ista):
    key = "deepseek41.engram.num_embeddings"
    other = _ista_with_keys(ista, {k: v for k, v in ista.engram_keys.items() if k != key})
    with pytest.raises(plan_mod.PlanError, match=r"deepseek41\.engram\.num_embeddings.*missing"):
        plan_mod.make_plan(checkpoint, other)


PACK_KEYS = [  # § Device Pack § Keys
    "general.architecture",
    "general.alignment",
    "general.name",
    *(
        f"ttiom-pack.{k}"
        for k in (
            "version_major",
            "version_minor",
            "converter",
            "config.hf",
            "config.inference",
            "expert.layers",
            "expert.count",
            "source.files",
            "tensor.format",
            "tensor.orientation",
            "tensor.tile",
            "tensor.shape",
            "tensor.padded_shape",
            "tensor.source",
            "tensor.source_file",
            "tensor.checksum",
            "header_pad",
        )
    ),
]
ENGRAM_KEYS = [  # § Engram File § Keys
    "general.architecture",
    "general.alignment",
    "general.name",
    *(
        f"ttiom-engram.{k}"
        for k in (
            "version_major",
            "version_minor",
            "converter",
            "layer_ids",
            "num_embeddings",
            "n_heads",
            "head_dim",
            "max_ngram_size",
            "vocab_size",
            "compressed_vocab_size",
            "pad_token_id",
            "row_bytes",
            "rows_per_block",
            "block_bytes",
            "source.files",
            "tensor.source",
            "tensor.source_file",
            "tensor.checksum",
            "header_pad",
        )
    ),
]


def _written(tmp_path, arch: str, d: int, kvs, entries) -> gguf.GGUFReader:
    path = tmp_path / f"{arch}.gguf"
    offsets = write_header(path, arch, d, kvs, [(e.name, e.ggml_type, e.ne, e.bytes) for e in entries])
    assert offsets == [e.offset for e in entries]
    reader = gguf.GGUFReader(path)
    assert reader.data_offset == d
    assert [t.name for t in reader.tensors] == [e.name for e in entries]
    assert [int(t.data_offset) for t in reader.tensors] == [e.offset for e in entries]
    return reader


def _keys(reader: gguf.GGUFReader) -> list[str]:
    """The file's keys, without the reader's GGUF.* pseudo-fields."""
    return [k for k in reader.fields if not k.startswith("GGUF.")]


def _header_without_filler(reader: gguf.GGUFReader, arch: str, d: int) -> int:
    key = f"{arch}.header_pad"
    return d - (8 + len(key) + 4 + 8 + len(reader.fields[key].contents()))


# 16 MiB written: the Pack header is D bytes by the format (docs/formats.md).
def test_mini_pack_header(mini_plan, mini_checkpoint, checkpoint, tmp_path):
    reader = _written(tmp_path, "ttiom-pack", D_PACK, mini_plan.pack_kvs, mini_plan.pack)
    assert _keys(reader) == PACK_KEYS and len(PACK_KEYS) == 20
    f = {k: reader.fields[k].contents() for k in PACK_KEYS}
    n, p = len(mini_plan.pack), "ttiom-pack."
    assert (f["general.architecture"], f["general.alignment"], f["general.name"]) == (
        "ttiom-pack",
        4096,
        "DeepSeek-V4.1-Flash-1017",
    )
    assert (f[p + "version_major"], f[p + "version_minor"], f[p + "converter"]) == (1, 0, mini_plan.converter)
    assert f[p + "config.hf"] == (mini_checkpoint / "config.json").read_text()
    assert f[p + "config.inference"] == (mini_checkpoint / "inference" / "config.json").read_text()
    assert (f[p + "expert.layers"], f[p + "expert.count"]) == (4, 8)
    assert f[p + "source.files"] == [f"model-{i:05d}-of-00009.safetensors" for i in range(1, 10)]
    lengths = {"format": n, "orientation": n, "tile": 4 * n, "shape": 3 * n, "padded_shape": 3 * n}
    lengths |= {"source": n, "source_file": n, "checksum": 2 * n}
    assert {k: len(f[p + "tensor." + k]) for k in lengths} == lengths
    assert f[p + "tensor.checksum"] == [0] * (2 * n)
    assert f[p + "tensor.format"] == [int(e.format) for e in mini_plan.pack]
    assert f[p + "tensor.orientation"] == [int(e.orientation) for e in mini_plan.pack]
    assert f[p + "tensor.tile"] == [v for e in mini_plan.pack for v in e.tile]
    assert f[p + "tensor.shape"] == [v for e in mini_plan.pack for v in e.shape]
    assert f[p + "tensor.padded_shape"] == [v for e in mini_plan.pack for v in e.padded_shape]
    assert f[p + "tensor.source"][:2] == [
        "layers.0.ffn.experts.0.w1.weight,layers.0.ffn.experts.0.w1.scale",
        "layers.0.ffn.experts.0.w3.weight,layers.0.ffn.experts.0.w3.scale",
    ]
    assert f[p + "tensor.source"][-1] == "embed.weight"
    assert f[p + "tensor.source_file"] == [e.source_file for e in mini_plan.pack]
    types = {k: (reader.fields[k].types[0], reader.fields[k].types[1:]) for k in PACK_KEYS}
    assert types[p + "tensor.format"] == (V.ARRAY, [V.UINT8])
    assert types[p + "tensor.shape"] == (V.ARRAY, [V.UINT32])
    assert types[p + "tensor.source_file"] == (V.ARRAY, [V.UINT16])
    assert types[p + "tensor.checksum"] == (V.ARRAY, [V.UINT64])
    assert _header_without_filler(reader, "ttiom-pack", D_PACK) == mini_plan.pack_header


def test_mini_engram_header(mini_plan, tmp_path):
    reader = _written(tmp_path, "ttiom-engram", D_ENGRAM, mini_plan.engram_kvs, mini_plan.engram)
    assert _keys(reader) == ENGRAM_KEYS and len(ENGRAM_KEYS) == 22
    p = "ttiom-engram."
    f = {k: reader.fields[k].contents() for k in ENGRAM_KEYS}
    assert (f["general.architecture"], f["general.name"], f[p + "converter"]) == (
        "ttiom-engram",
        "DeepSeek-V4.1-Flash-1017",
        mini_plan.converter,
    )
    assert f[p + "tensor.source"] == [
        "layers.0.engram.embed.weight,layers.0.engram.embed.scale",
        "layers.1.engram.embed.weight,layers.1.engram.embed.scale",
        "engram_token_map.weight",
        "engram_primes.weight",
        "engram_offsets.weight",
        "engram_multipliers.weight",
    ]
    assert f[p + "tensor.source_file"] == [0, 1, 2, 2, 2, 2]
    assert f[p + "tensor.checksum"] == [0] * 12
    assert _header_without_filler(reader, "ttiom-engram", D_ENGRAM) == mini_plan.engram_header


def test_mini_copies_sizes_and_shape(mini_plan, mini_ista, checkpoint, ista, tmp_path):
    names = [testing.ISTA_STEM + f"-{i:05d}-of-00004.gguf" for i in range(1, 5)]
    committed = Path(__file__).resolve().parents[3] / "data" / "usage-profile" / "usage-profile.shipped"
    want = [(n, mini_ista / n, (mini_ista / n).stat().st_size) for n in names]
    want.append(("usage-profile.shipped", committed, committed.stat().st_size))
    assert [(c.name, Path(c.path).resolve(), c.size) for c in mini_plan.copies] == [
        (n, p.resolve(), s) for n, p, s in want
    ]
    assert mini_plan.total_bytes == mini_plan.pack_bytes + mini_plan.engram_bytes + sum(s for *_, s in want)
    assert mini_plan.shape == testing.model_shape(MiniShape())
    profile = tmp_path / "mini.profile"
    profile.write_bytes(b"x" * 100)
    other = plan_mod.make_plan(checkpoint, ista, profile)
    assert (other.copies[-1].name, Path(other.copies[-1].path), other.copies[-1].size) == (
        "usage-profile.shipped",
        profile,
        100,
    )


def test_missing_profile_raises(checkpoint, ista, tmp_path):
    with pytest.raises(plan_mod.PlanError, match="no-such.profile"):
        plan_mod.make_plan(checkpoint, ista, tmp_path / "no-such.profile")


def test_header_over_d_raises(checkpoint, ista, monkeypatch):
    monkeypatch.setattr(plan_mod, "PACK_D", 4096)
    with pytest.raises(plan_mod.PlanError, match=r"ttiom-pack.*4096"):
        plan_mod.make_plan(checkpoint, ista)


MIB = 1 << 20  # the manifest's and journal's allowance (spec § Space)


def _disk_usage(monkeypatch, free: int) -> list:
    """shutil.disk_usage in plan's namespace, reporting `free`; returns the paths it was asked about."""
    asked = []

    def disk_usage(path):
        asked.append(Path(path))
        return shutil._ntuple_diskusage(10 * free + 1, 0, free)

    monkeypatch.setattr(plan_mod.shutil, "disk_usage", disk_usage)
    return asked


def test_free_space_limit(mini_plan, tmp_path, monkeypatch):
    needed = mini_plan.total_bytes + MIB
    asked = _disk_usage(monkeypatch, needed - 1)
    with pytest.raises(plan_mod.PlanError, match=rf"{needed} B .*{needed - 1} B"):
        plan_mod.check_free_space(mini_plan, tmp_path)
    _disk_usage(monkeypatch, needed)
    plan_mod.check_free_space(mini_plan, tmp_path)
    assert asked == [tmp_path]


def test_free_space_counts_outputs_present(mini_plan, tmp_path, monkeypatch):
    (tmp_path / "engram.gguf").write_bytes(b"\1" * 8192)
    (tmp_path / "unrelated.bin").write_bytes(b"\1" * 8192)
    allocated = (tmp_path / "engram.gguf").stat().st_blocks * 512
    assert 0 < allocated <= mini_plan.engram_bytes
    needed = mini_plan.total_bytes + MIB - allocated
    _disk_usage(monkeypatch, needed - 1)
    with pytest.raises(plan_mod.PlanError, match=rf"{needed} B"):
        plan_mod.check_free_space(mini_plan, tmp_path)
    _disk_usage(monkeypatch, needed)
    plan_mod.check_free_space(mini_plan, tmp_path)


def test_free_space_of_a_new_directory(mini_plan, tmp_path, monkeypatch):
    model_dir = tmp_path / "not" / "yet"
    asked = _disk_usage(monkeypatch, mini_plan.total_bytes + MIB)
    plan_mod.check_free_space(mini_plan, model_dir)
    assert asked == [tmp_path]
    assert list(tmp_path.iterdir()) == []


def _hash(ck_dir, ista_dir, profile=None) -> str:
    ck, ista = Checkpoint(ck_dir), Ista(ista_dir)
    return plan_mod.plan_hash(plan_mod.make_plan(ck, ista, profile), ck, ista)


def test_plan_hash_is_stable(mini_plan, mini_checkpoint, mini_ista, checkpoint, ista):
    start = time.perf_counter()
    first = _hash(mini_checkpoint, mini_ista)
    elapsed = time.perf_counter() - start
    assert re.fullmatch(r"[0-9a-f]{32}", first)
    assert plan_mod.plan_hash(mini_plan, checkpoint, ista) == first
    assert elapsed <= 2.0, f"make_plan and plan_hash on the mini sources took {elapsed:.2f} s"
    code = (
        "import sys; from ttiom.convert.plan import make_plan, plan_hash;"
        "from ttiom.convert.sources import Checkpoint, Ista;"
        "ck, ista = Checkpoint(sys.argv[1]), Ista(sys.argv[2]);"
        "print(plan_hash(make_plan(ck, ista), ck, ista))"
    )
    env = {**os.environ, "PYTHONHASHSEED": "123"}
    out = subprocess.run(
        [sys.executable, "-c", code, str(mini_checkpoint), str(mini_ista)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert out.stdout.strip() == first


def test_plan_hash_changes(mini_checkpoint, mini_ista, tmp_path, monkeypatch):
    ck_dir, ista_dir = tmp_path / "ck", tmp_path / "ista"
    # Symlinks into the cache keep the sizes and mtimes; the file whose mtime is bumped is a copy of its own (copy2
    # keeps the mtime), so the shared fixture is untouched: ~52 MiB written as two full copies.
    shutil.copytree(mini_checkpoint, ck_dir, copy_function=os.symlink)
    shutil.copytree(mini_ista, ista_dir, copy_function=os.symlink)
    bumped = ck_dir / "model-00003-of-00009.safetensors"
    bumped.unlink()
    shutil.copy2(mini_checkpoint / bumped.name, bumped)
    profile = tmp_path / "usage-profile.shipped"
    shutil.copy2(Path(plan_mod.__file__).resolve().parents[4] / "data/usage-profile/usage-profile.shipped", profile)
    base = _hash(ck_dir, ista_dir, profile)
    assert base == _hash(mini_checkpoint, mini_ista, profile)
    seen = {base}

    def bump(path):
        s = path.stat()
        os.utime(path, ns=(s.st_atime_ns, s.st_mtime_ns + 1_000_000_000))

    bump(bumped)
    changed = _hash(ck_dir, ista_dir, profile)
    seen.add(changed)
    bump(profile)
    seen.add(_hash(ck_dir, ista_dir, profile))
    assert len(seen) == 3
    with monkeypatch.context() as m:
        m.setattr(plan_mod, "converter", lambda: "ttiom-convert 9+gdeadbee")
        seen.add(_hash(ck_dir, ista_dir, profile))
    assert len(seen) == 4
    # IQ2_S is bfp8_b like the default IQ2_XS: the Pack is the same, the ISTA header is not
    other = testing.write_mini_ista(tmp_path / "ista2", mini_checkpoint, types={(1, "down"): Q.IQ2_S})
    seen.add(_hash(ck_dir, other, profile))
    assert len(seen) == 5


# --- the real plan (`model`): headers only, payloads never read


def _numbers(text: str) -> list[int]:
    """'[24, 20,480]' -> [24, 20480]: dimensions separated by ', ', thousands by ','."""
    return [int(x.replace(",", "")) for x in text.strip("[]").split(", ")]


def _layer_set(text: str) -> list[int]:
    """'0–7, 13, 15' -> [0, ..., 7, 13, 15]."""
    out = []
    for part in re.findall(r"\d+(?:–\d+)?", text):
        a, _, b = part.partition("–")
        out += range(int(a), int(b or a) + 1)
    return out


def _mapping_rows() -> list[dict]:
    """§ Mapping from the checkpoint, first table, one dict per name with its cells; 'as w1' cells inherited."""
    rows, last = [], None
    for line in section("Mapping from the checkpoint").splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) != 9 or not cells[0].startswith("`"):
            continue
        if last:
            cells = [b if a == "as w1" else a for a, b in zip(cells, last, strict=True)]
        last = cells
        layers_text = cells[2].partition(", E ")[0]
        for name in re.findall(r"`([^`]+)`", cells[0]):
            if name != ".scale":
                rows.append(
                    {
                        "name": name,
                        "layers": None if cells[2] == "—" else _layer_set(layers_text),
                        "format": cells[3],
                        "layout": cells[4],
                        "stored": cells[5],
                        "padded": cells[6],
                        "bytes": cells[7],
                        "gguf": cells[8],
                    }
                )
    return rows


def _bcr(shape: list[int]) -> tuple[int, int, int]:
    """A table's [R, C] or [B, R, C] as B, R, C."""
    return tuple([1] * (3 - len(shape)) + shape)


@pytest.fixture(scope="module")
def real():
    """(checkpoint, ista, plan) of the real sources, with every payload read refused."""

    def refuse(*args, **kwargs):
        raise AssertionError("the plan read a payload")

    start = time.perf_counter()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(Checkpoint, "read", refuse)
        m.setattr(Ista, "engram_tensor", refuse)
        ck = Checkpoint(paths.checkpoint_dir())
        ista = Ista(paths.ista_dir())
        plan = plan_mod.make_plan(ck, ista)
        plan_mod.plan_hash(plan, ck, ista)
    elapsed = time.perf_counter() - start
    assert elapsed <= 60, f"the real plan took {elapsed:.1f} s"
    return ck, ista, plan


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_pack_tensors(real):
    ck, ista, plan = real
    pack = plan.pack
    assert len(pack) == 46_964
    for i, e in enumerate(pack[:46_080]):  # § Tensor order and names
        w = ("w1", "w3", "w2")[i % 3]
        assert e.name == f"layers.{i // 1152}.ffn.experts.{i // 3 % 384}.{w}.weight", i
    dense = pack[46_080:-1]
    assert len(dense) == 883 and [e.name for e in dense[-2:]] == ["head.weight", "norm.weight"]
    assert pack[-1].name == "embed.weight"
    by_pattern: dict[str, list] = {}
    for e in pack:
        by_pattern.setdefault(_pattern(e.name), []).append(e)
    rows = _mapping_rows()
    assert {r["name"] for r in rows} == set(by_pattern)
    for row in rows:
        entries = by_pattern[row["name"]]
        layers = sorted({int(e.name.split(".")[1]) for e in entries}) if row["layers"] is not None else None
        assert layers == row["layers"], row["name"]
        stored = _bcr(_numbers(row["stored"]))
        padded = stored if row["padded"] == "same" else _bcr(_numbers(row["padded"]))
        kind, orientation = (x.strip() for x in row["layout"].split(","))
        # "bfp4_b or bfp8_b": bytes and GGUF shape in the same order
        formats = re.findall(r"bfp\d_b|bf16|fp32", row["format"])
        options = dict(
            zip(formats, zip(row["bytes"].split(" or "), row["gguf"].split(" or "), strict=True), strict=True)
        )
        for e in entries:
            assert e.format.name in options, (e.name, e.format.name)
            size, ggml = options[e.format.name]
            assert e.orientation.name == orientation and (e.tile == (0, 0, 0, 0)) == (kind == "row-major"), e.name
            assert (e.shape, e.padded_shape) == (stored, padded), e.name
            assert _pad4096(e.bytes) == int(size.replace(",", "")), e.name
            assert e.ne == tuple(reversed(_numbers(ggml))) and e.ggml_type == Q.I8, e.name


# § Expert regions and example 1
REGIONS = [
    ([*range(8), 13, 15, 19, 20, 33, 35, 36, 37], 19_906_560),
    ([8, 10, 11, 14, 16, 18, 21, 22, 28, 29, 32, 34, 39], 25_804_800),
    ([30, 31], 31_703_040),
    ([9, 12, 17, 23, 24, 25, 26, 27, 38], 37_601_280),
]
EXAMPLE_1 = [  # name, [begin, end) of the file, tensor-info offset
    ("layers.39.ffn.experts.383.w1.weight", 405_412_397_056, 405_419_032_576, 405_395_619_840),
    ("layers.39.ffn.experts.383.w3.weight", 405_419_032_576, 405_425_668_096, 405_402_255_360),
    ("layers.39.ffn.experts.383.w2.weight", 405_425_668_096, 405_438_201_856, 405_408_890_880),
]


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_expert_regions(real):
    plan = real[2]
    experts = plan.pack[:46_080]
    regions = [experts[i : i + 3] for i in range(0, 46_080, 3)]
    r = {}
    for k, region in enumerate(regions):
        layer = k // 384
        size = sum(e.bytes for e in region)
        assert r.setdefault(layer, size) == size, region[0].name
        assert region[1].offset == region[0].offset + region[0].bytes
        assert region[2].offset == region[1].offset + region[1].bytes
    assert [len(layers) for layers, _ in REGIONS] == [16, 13, 2, 9]
    assert {layer: size for layers, size in REGIONS for layer in layers} == r
    assert sum(r.values()) == 1_055_784_960
    assert sum(e.bytes for e in experts) == 405_421_424_640
    by_name = {e.name: e for e in experts[-3:]}
    for name, begin, end, info_offset in EXAMPLE_1:
        e = by_name[name]
        assert (e.offset, e.offset + e.bytes, e.offset - D_PACK) == (begin, end, info_offset), name
    assert experts[-1].offset + experts[-1].bytes == 405_438_201_856


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_file_layout_and_sizes(real):
    plan = real[2]
    dense, embed = plan.pack[46_080:-1], plan.pack[-1]
    assert dense[0].offset == 405_438_201_856
    assert dense[-1].offset + _pad4096(dense[-1].bytes) == embed.offset == 420_877_860_864
    assert sum(_pad4096(e.bytes) for e in dense) == 15_439_659_008
    assert plan.pack_bytes == 422_201_688_064
    assert plan.total_bytes == 787_149_690_816  # § Total size
    assert plan.shape == {"layers": 40, "experts": 384, "hidden": 5120, "intermediate": 2304, "ista_tensors": 1008}


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_engram_file(real):
    plan = real[2]
    want = [  # § Engram File § File layout and § Tensors
        ("layers.1.engram.rows", Q.I8, (4096, 25_600_412), 104_859_287_552, 65_536),
        ("layers.14.engram.rows", Q.I8, (4096, 25_601_113), 104_862_158_848, 104_859_353_088),
        ("engram_token_map.weight", Q.I32, (129_280,), 517_120, 209_721_511_936),
        ("engram_primes.weight", Q.I64, (24, 2), 384, 209_722_032_128),
        ("engram_offsets.weight", Q.I64, (24, 2), 384, 209_722_036_224),
        ("engram_multipliers.weight", Q.I64, (4, 2), 64, 209_722_040_320),
    ]
    assert [(e.name, e.ggml_type, e.ne, e.bytes, e.offset) for e in plan.engram] == want
    assert plan.engram_bytes == 209_722_044_416
    kvs, p = _kv_dict(plan.engram_kvs), "ttiom-engram."
    want = {
        "layer_ids": (V.ARRAY, [1, 14], V.INT32),
        "num_embeddings": (V.ARRAY, [384_006_168, 384_016_682], V.INT32),
        "n_heads": (V.UINT32, 8),
        "head_dim": (V.UINT32, 256),
        "max_ngram_size": (V.UINT32, 4),
        "vocab_size": (V.UINT32, 16_000_000),
        "compressed_vocab_size": (V.UINT32, 99_092),
        "pad_token_id": (V.UINT32, 2),
        "row_bytes": (V.UINT32, 264),
        "rows_per_block": (V.UINT32, 15),
        "block_bytes": (V.UINT32, 4096),
        "source.files": (
            V.ARRAY,
            [
                "model-00047-of-00048.safetensors",
                "model-00048-of-00048.safetensors",
                "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf",
            ],
            V.STRING,
        ),
    }
    assert {k: kvs[p + k] for k in want} == want


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_headers(real):
    plan = real[2]
    assert abs(plan.pack_header - 9_337_377) <= 64  # § Device Pack § File layout
    assert plan.pack_header + 20 + len("ttiom-pack.header_pad") <= D_PACK
    assert plan.engram_header < 4096
    assert (len(plan.pack_kvs) + 3, len(plan.engram_kvs) + 3) == (20, 22)


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_exclusions(real):
    ck, _, plan = real
    scales = [e.sources[1] for e in plan.pack if len(e.sources) == 2]
    expert_scales = [s for s in scales if ".experts." in s]
    assert (len(ck.tensors), len(plan.pack), len(scales), len(expert_scales)) == (96_085, 46_964, 46_410, 46_080)
    assert len(plan.excluded) == 2_707
    rows = {s for e in plan.engram[:2] for s in e.sources}
    assert len(rows) == 4
    assert {e.name for e in plan.pack} | set(scales) | rows | set(plan.excluded) == set(ck.tensors)
    count = {
        k: sum(bool(re.match(p, n)) for n in plan.excluded)
        for k, p in {
            "mtp": r"mtp\.",
            "vision": r"vision\.",
            "aligner": r"aligner\.",
            "image": r"image_",
            "bias_vl": r"layers\.\d+\.ffn\.gate\.bias_vl$",
        }.items()
    }
    assert count == {"mtp": 2_401, "vision": 259, "aligner": 4, "image": 3, "bias_vl": 40}


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_shards(real):
    ck, _, plan = real

    def shard(e) -> int:  # 1-based, as in model-000NN-of-00048
        return int(re.match(r"model-(\d+)-of-00048\.safetensors", ck.files[e.source_file]).group(1))

    for e in plan.pack:
        m = re.match(r"layers\.(\d+)\.", e.name)
        if e.name in ("head.weight", "norm.weight"):
            assert shard(e) == 43, e.name
        elif e.name == "embed.weight":
            assert shard(e) == 2
        elif ".engram." in e.name:
            assert shard(e) == {1: 47, 14: 48}[int(m.group(1))], e.name
        else:
            assert shard(e) == int(m.group(1)) + 3, e.name
    assert sorted({shard(e) for e in plan.pack}) == [*range(2, 44), 47, 48]


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR")
def test_real_free_space(real):
    plan = real[2]
    plan_mod.check_free_space(plan, paths.model_dir())

    def nearest(path: Path) -> Path:
        return next(p for p in (path, *path.parents) if p.exists())

    small = Path("/tmp") / f"ttiom-plan-{uuid.uuid4().hex}" / "model"
    if shutil.disk_usage("/").free >= plan.total_bytes + MIB:
        pytest.skip("the root filesystem has room for the Model Directory")
    assert nearest(small).stat().st_dev != nearest(paths.model_dir()).stat().st_dev
    with pytest.raises(plan_mod.PlanError, match=r"needs \d+ B"):
        plan_mod.check_free_space(plan, small)
    assert not small.parent.exists()
