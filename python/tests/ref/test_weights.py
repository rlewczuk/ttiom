# SPDX-License-Identifier: Apache-2.0
# Long (docs/TESTING_MANUAL.md § Which language). Default coverage: convert/test_plan.py, convert/test_pack.py (config,
# checkpoint_dtype, write_checkpoint through the converter, values against safetensors).
import dataclasses
import json
import struct
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
import torch

from ttiom import paths
from ttiom.ref import weights
from ttiom.ref.testing import write_checkpoint
from ttiom.ref.weights import ModelArgs

from . import numpy_ref as ref
from .deepseek_src import fp4_table, model_args_fields

pytestmark = pytest.mark.long

# acceptance.md's tiny config: model.py's defaults with these changes.
TINY = ModelArgs(
    vocab_size=1024,
    dim=256,
    moe_inter_dim=128,
    n_layers=4,
    compress_ratios=(0, 2, 1, 1),
    kv_source_layers=(1, 2),
    index_source_layers=(1, 2, 3),
    candidate_source_layer=2,
    candidate_topk_blocks=2,
    candidate_block_size=8,
    n_routed_experts=8,
    engram_layer_ids=(1, 2),
    engram_num_embeddings=(3001, 4093),  # not multiples of 32 or of each other (plan decision 12)
    engram_max_ngram_size=3,
    engram_n_heads=2,
    engram_head_dim=64,
    engram_vocab_size=1000,
    engram_compressed_vocab_size=1024,
)


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_model_args_fields_order_and_defaults_equal_model_py():
    got = [(f.name, getattr(ModelArgs(), f.name)) for f in dataclasses.fields(ModelArgs)]

    assert got == model_args_fields()


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_model_args_accepts_the_checkpoint_config_json_as_generate_py_loads_it():
    with open(paths.checkpoint_dir() / "inference" / "config.json") as f:
        args = ModelArgs(**json.load(f))

    assert (args.dim, args.n_layers, args.engram_layer_ids) == (5120, 40, [1, 14])
    assert args.vision_enabled
    assert args.get_moe_config(0) == (384, 6)


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_config_reads_the_checkpoint_config_with_lists_as_tuples():
    raw = json.loads((paths.checkpoint_dir() / "inference" / "config.json").read_text())

    args = weights.config()

    for key, value in raw.items():
        assert getattr(args, key) == (tuple(value) if isinstance(value, list) else value), key
    assert args.kv_source_layers == (2, 8, 14, 20)
    assert len(args.compress_ratios) == 43


def test_config_of_a_directory_with_default_config_json_equals_default_model_args(tmp_path):
    (tmp_path / "inference").mkdir()
    (tmp_path / "inference" / "config.json").write_text(json.dumps(dataclasses.asdict(ModelArgs())))

    assert weights.config(tmp_path) == ModelArgs()


def test_layout_of_the_tiny_config_has_the_hand_checked_entries():
    # D 256, I 128, Hd 16*128, Q 256, O 8*256, M (2+4)*4, C (3-1)*2*64; FP8 scales per 32x32, FP4 per 32 along C.
    layout = weights.checkpoint_layout(TINY)

    expected = {
        "embed.weight": ("BF16", (1024, 256)),
        "head.weight": ("BF16", (1024, 256)),
        "norm.weight": ("BF16", (256,)),
        "layers.0.hc_attn_fn": ("F32", (24, 1024)),
        "layers.3.hc_ffn_scale": ("F32", (3,)),
        "layers.0.attn.attn_sink": ("F32", (16,)),
        "layers.0.attn.wq_b.weight": ("F8_E4M3", (2048, 256)),
        "layers.0.attn.wq_b.scale": ("F8_E8M0", (64, 8)),
        "layers.0.attn.wo_a.weight": ("F8_E4M3", (2048, 256)),
        "layers.0.attn.wo_a.scale": ("F8_E8M0", (64, 8)),
        "layers.0.attn.wkv.scale": ("F8_E8M0", (4, 8)),
        "layers.0.attn.kv_norm.weight": ("BF16", (128,)),
        "layers.1.attn.compressor.wgate.weight": ("BF16", (128, 256)),
        "layers.2.attn.compressor.wkv.weight": ("BF16", (128, 256)),
        "layers.2.attn.compressor.norm.weight": ("BF16", (128,)),
        "layers.1.attn.indexer.wk.weight": ("BF16", (64, 128)),
        "layers.2.attn.indexer.k_norm.weight": ("BF16", (64,)),
        "layers.3.attn.indexer.wq_b.weight": ("F8_E4M3", (1024, 256)),
        "layers.3.attn.indexer.wq_b.scale": ("F8_E8M0", (32, 8)),
        "layers.3.attn.indexer.weights_proj.weight": ("BF16", (16, 256)),
        "layers.0.ffn.gate.weight": ("BF16", (8, 256)),
        "layers.3.ffn.gate.bias_vl": ("F32", (8,)),
        "layers.0.ffn.shared_experts.w2.weight": ("F8_E4M3", (256, 128)),
        "layers.0.ffn.shared_experts.w2.scale": ("F8_E8M0", (8, 4)),
        "layers.0.ffn.experts.7.w1.weight": ("I8", (128, 128)),
        "layers.0.ffn.experts.7.w1.scale": ("F8_E8M0", (128, 8)),
        "layers.0.ffn.experts.7.w2.weight": ("I8", (256, 64)),
        "layers.0.ffn.experts.7.w2.scale": ("F8_E8M0", (256, 4)),
        "layers.1.engram.embed.weight": ("F8_E4M3", (3001, 64)),
        "layers.1.engram.embed.scale": ("F8_E8M0", (3001, 2)),
        "layers.2.engram.embed.weight": ("F8_E4M3", (4093, 64)),
        "layers.2.engram.wkv.weight": ("F8_E4M3", (1280, 256)),
        "layers.2.engram.wkv.scale": ("F8_E8M0", (40, 8)),
        "layers.2.engram.q_weight": ("BF16", (4, 256)),
        "layers.2.engram.k_weight": ("BF16", (4, 256)),
    }
    assert {name: layout.get(name) for name in expected} == expected


def test_layout_of_the_tiny_config_has_compressor_indexer_and_engram_only_where_the_config_says():
    names = weights.checkpoint_layout(TINY)

    def present(tensor):
        return [layer for layer in range(4) if f"layers.{layer}.{tensor}" in names]

    assert present("attn.compressor.wkv.weight") == [1, 2]  # KV sources
    assert present("attn.compressor.wgate.weight") == [1]  # ... with ratio > 1
    assert present("attn.indexer.wq_b.weight") == [1, 2, 3]  # index sources
    assert present("attn.indexer.wk.weight") == [1, 2]  # ... that are also KV sources
    assert present("engram.wkv.weight") == [1, 2]
    assert present("ffn.experts.8.w1.weight") == []
    assert not [n for n in names if n.startswith(("mtp.", "layers.4."))]


def test_layout_has_the_same_tensors_in_every_layer_apart_from_compressor_indexer_and_engram():
    names = weights.checkpoint_layout(TINY)
    optional = (".attn.compressor.", ".attn.indexer.", ".engram.")

    per_layer = [
        {n.split(".", 2)[2] for n in names if n.startswith(f"layers.{layer}.") and not any(o in n for o in optional)}
        for layer in range(4)
    ]

    assert per_layer[0] == per_layer[1] == per_layer[2] == per_layer[3]
    # 6 hc + 2 norms + attn (sink, 5 FP8 pairs, 2 norms) + gate (3) + shared (3 FP8 pairs) + routed (8 * 3 FP4 pairs)
    assert len(per_layer[0]) == 6 + 2 + (1 + 10 + 2) + 3 + 6 + 48


def test_checkpoint_dtype_agrees_with_the_layout_on_every_name():
    layout = weights.checkpoint_layout(TINY)

    assert {name: weights.checkpoint_dtype(name) for name in layout} == {n: d for n, (d, _) in layout.items()}


@pytest.mark.parametrize("name", ["mtp.0.attn.wq_a.weight", "vision.blocks.0.mlp.w1.weight", "image_start"])
def test_checkpoint_dtype_raises_key_error_outside_the_backbone(name):
    with pytest.raises(KeyError):
        weights.checkpoint_dtype(name)


@pytest.mark.parametrize("change", [{"dtype": "bf16"}, {"expert_dtype": None}])
def test_layout_is_only_defined_for_the_original_fp8_fp4_checkpoint(change):
    with pytest.raises(ValueError):
        weights.checkpoint_layout(dataclasses.replace(TINY, **change))


# --- the checkpoint as the tests read it: headers and raw bytes, without safetensors or ttiom.ref -------------------


def header(shard: Path) -> dict:
    with open(shard, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def raw_tensors(checkpoint: Path) -> dict[str, tuple[str, tuple[int, ...], np.ndarray]]:
    """name -> (dtype, shape, stored array): u8 for F8_E4M3, I8 and F8_E8M0, bf16 (ml_dtypes) or fp32."""
    views = {"BF16": ml_dtypes.bfloat16, "F32": np.float32, "F8_E4M3": np.uint8, "I8": np.uint8, "F8_E8M0": np.uint8}
    out = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        h = header(shard)
        with open(shard, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
        data = np.fromfile(shard, dtype=np.uint8, offset=8 + length)
        for name, t in h.items():
            begin, end = t["data_offsets"]
            out[name] = (t["dtype"], tuple(t["shape"]), data[begin:end].view(views[t["dtype"]]).reshape(t["shape"]))
    return out


def ml_e2m1_table() -> np.ndarray:
    """The E2M1 values of codes 0-15 from ml_dtypes, for tests that must not read convert.py."""
    return ref.e2m1(np.arange(16, dtype=np.uint8))


def dequantized(raw, name: str, fp4_table) -> np.ndarray:
    """A stored matrix as float64 in its logical shape, by the numpy reference."""
    dtype, _, w = raw[name]
    if dtype in ("BF16", "F32"):
        return w.astype(np.float64)
    stem = name.removesuffix(".weight")
    scale = raw[f"{stem}.scale"][2]
    if dtype == "I8":
        return ref.dequant_fp4(w, scale, fp4_table)
    block = (1, 32) if name.endswith("engram.embed.weight") else (32, 32)
    return ref.dequant_fp8(w, scale, block)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    return write_checkpoint(tmp_path_factory.mktemp("tiny"), TINY, 0)


@pytest.fixture(scope="module")
def tiny_raw(tiny):
    return raw_tensors(tiny)


def test_write_checkpoint_writes_the_layout_names_dtypes_and_shapes(tiny):
    layout = weights.checkpoint_layout(TINY)
    index = json.loads((tiny / "model.safetensors.index.json").read_text())

    assert set(index["weight_map"]) == set(layout)
    stored = {
        name: (t["dtype"], tuple(t["shape"])) for s in tiny.glob("*.safetensors") for name, t in header(s).items()
    }
    assert stored == layout
    assert {index["weight_map"][name] for name in layout} == {p.name for p in tiny.glob("*.safetensors")}
    sizes = sum(
        t["data_offsets"][1] - t["data_offsets"][0] for s in tiny.glob("*.safetensors") for t in header(s).values()
    )
    assert index["metadata"]["total_size"] == sizes


def test_write_checkpoint_shards_hold_the_embedding_each_layer_head_and_norm_and_each_engram_layer(tiny):
    weight_map = json.loads((tiny / "model.safetensors.index.json").read_text())["weight_map"]
    shards: dict[str, set[str]] = {}
    for name, shard in weight_map.items():
        shards.setdefault(shard, set()).add(name)

    def group(name):
        parts = name.split(".")
        if parts[0] != "layers":
            return "embed" if name == "embed.weight" else "head"
        return f"engram {parts[1]}" if parts[2] == "engram" else f"layer {parts[1]}"

    n = 1 + 4 + 1 + 2
    expected = ["embed", "layer 0", "layer 1", "layer 2", "layer 3", "head", "engram 1", "engram 2"]
    assert sorted(shards) == [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    assert [{group(name) for name in shards[s]} for s in sorted(shards)] == [{g} for g in expected]
    assert shards[sorted(shards)[5]] == {"head.weight", "norm.weight"}


def test_write_checkpoint_writes_a_config_that_reads_back_as_the_args(tiny):
    assert (tiny / "inference" / "config.json").is_file()
    assert weights.config(tiny) == TINY


def test_write_checkpoint_is_deterministic_per_seed(tmp_path, tiny):
    again = write_checkpoint(tmp_path / "again", TINY, 0)
    other = write_checkpoint(tmp_path / "other", TINY, 1)

    files = sorted(p.relative_to(tiny) for p in tiny.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(again) for p in again.rglob("*") if p.is_file())
    assert all((tiny / f).read_bytes() == (again / f).read_bytes() for f in files)
    assert (tiny / "model-00002-of-00008.safetensors").read_bytes() != (
        other / "model-00002-of-00008.safetensors"
    ).read_bytes()


def test_write_checkpoint_values_are_sane(tiny_raw):
    table = ml_e2m1_table()
    norm_like = ("norm.weight", "engram.q_weight", "engram.k_weight")
    for name, (dtype, shape, stored) in tiny_raw.items():
        if name.endswith(".scale"):
            exponents = np.unique(stored)
            assert len(exponents) >= 2, name
            assert (exponents != 255).all(), name
            continue
        if dtype == "F8_E4M3":
            assert ((stored & 0x7F) != 0x7F).all(), name  # no NaN code
        if name.endswith(norm_like) or len(shape) == 1:
            values = stored.astype(np.float64)
            center = 1.0 if name.endswith(norm_like) else 0.0
            # U(center - 0.1, center + 0.1), with the bounds rounded to the stored dtype
            low, high = np.array([center - 0.1, center + 0.1]).astype(stored.dtype).astype(np.float64)
            assert ((values >= low) & (values <= high)).all() and values.std() > 0.01, name
        else:
            values = dequantized(tiny_raw, name, table)
            target = values.shape[-1] ** -0.5
            assert target / 2 <= values.std() <= target * 2, (name, values.std(), target)


def test_write_checkpoint_rejects_dims_that_a_32_block_would_split(tmp_path):
    with pytest.raises(ValueError):
        write_checkpoint(tmp_path, dataclasses.replace(TINY, q_lora_rank=200), 0)


# --- CheckpointSource on the tiny checkpoint ----------------------------------------------------------------------


def bits(t: torch.Tensor) -> np.ndarray:
    """A bf16 or fp32 tensor's bit patterns, for bitwise comparison with numpy."""
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32).numpy()


def expected(raw, name: str, table) -> np.ndarray:
    """The numpy reference of tensor(name): bf16 for F8_E4M3, I8 and BF16, fp32 for F32, as bit patterns."""
    values = dequantized(raw, name, table)
    if raw[name][0] == "F32":
        return values.astype(np.float32).view(np.int32)
    return values.astype(ml_dtypes.bfloat16).view(np.int16)


def readable_names(layout) -> list[str]:
    return [n for n in layout if not n.endswith(".scale") and not n.endswith("engram.embed.weight")]


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_tensor_equals_the_numpy_reference_bitwise_for_every_readable_name(tiny, tiny_raw):
    source, table = weights.CheckpointSource(tiny), fp4_table()

    for name in readable_names(weights.checkpoint_layout(TINY)):
        assert np.array_equal(bits(source.tensor(name)), expected(tiny_raw, name, table)), name


def test_tensor_returns_bf16_or_fp32_in_the_logical_shape(tiny):
    source, layout = weights.CheckpointSource(tiny), weights.checkpoint_layout(TINY)

    for name in readable_names(layout):
        (dtype, shape), t = layout[name], source.tensor(name)
        logical = (shape[0], shape[1] * 2) if dtype == "I8" else shape
        assert (t.dtype, tuple(t.shape)) == (torch.float32 if dtype == "F32" else torch.bfloat16, logical), name


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_expert_returns_w1_w2_w3_equal_to_the_numpy_reference_for_every_layer_and_expert(tiny, tiny_raw):
    source, table = weights.CheckpointSource(tiny), fp4_table()

    for layer in range(4):
        for e in range(8):
            w1, w2, w3 = source.expert(layer, e)
            assert (w1.shape, w2.shape, w3.shape) == ((128, 256), (256, 128), (128, 256))
            assert w1.dtype == w2.dtype == w3.dtype == torch.bfloat16
            for w, t in zip(("w1", "w2", "w3"), (w1, w2, w3), strict=True):
                name = f"layers.{layer}.ffn.experts.{e}.{w}.weight"
                assert np.array_equal(bits(t), expected(tiny_raw, name, table)), name


def convert_py_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """convert.py L157-173 verbatim, on the stored F8_E4M3 weight and F8_E8M0 scale."""
    assert weight.size(0) % scale.size(0) == 0
    assert weight.size(1) % scale.size(1) == 0
    out_block_size = weight.size(0) // scale.size(0)
    in_block_size = weight.size(1) // scale.size(1)
    assert (out_block_size, in_block_size) in ((32, 32), (128, 128))
    weight = (
        weight.unflatten(0, (-1, out_block_size)).unflatten(-1, (-1, in_block_size)).float()
        * scale[:, None, :, None].float()
    )
    return weight.flatten(2, 3).flatten(0, 1).bfloat16()


def stored_torch(raw, name: str) -> torch.Tensor:
    dtypes = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}
    return torch.from_numpy(raw[name][2].copy()).view(dtypes[raw[name][0]])


def test_wo_a_equals_convert_py_formula_bitwise(tiny, tiny_raw):
    source = weights.CheckpointSource(tiny)
    for layer in range(4):
        name = f"layers.{layer}.attn.wo_a.weight"
        want = convert_py_wo_a(stored_torch(tiny_raw, name), stored_torch(tiny_raw, f"layers.{layer}.attn.wo_a.scale"))

        got = source.tensor(name)

        assert got.dtype == torch.bfloat16
        assert torch.equal(got, want), name


@pytest.mark.parametrize(
    "name", ["layers.0.attn.wq_a.scale", "layers.1.engram.embed.weight", "layers.1.engram.embed.scale", "nope.weight"]
)
def test_tensor_raises_key_error_for_scales_the_engram_table_and_unknown_names(tiny, name):
    with pytest.raises(KeyError):
        weights.CheckpointSource(tiny).tensor(name)


def mapped_shards(directory: Path) -> set[str]:
    with open("/proc/self/maps") as f:
        paths = {line.split(maxsplit=5)[5].strip() for line in f if len(line.split(maxsplit=5)) == 6}
    return {p for p in paths if p.startswith(str(directory)) and p.endswith(".safetensors")}


def test_checkpoint_source_keeps_at_most_two_shards_mapped_while_returned_tensors_live(tmp_path):
    checkpoint = write_checkpoint(tmp_path / "ck", TINY, 0)
    source = weights.CheckpointSource(checkpoint)
    kept = [source.tensor("embed.weight")]
    assert len(mapped_shards(checkpoint)) == 1

    for name in ["layers.0.attn.wq_a.weight", "layers.1.ffn.gate.weight", "layers.2.hc_attn_fn", "head.weight"]:
        kept.append(source.tensor(name))

    assert len(mapped_shards(checkpoint)) <= 2


@pytest.mark.parametrize("layer, n_rows", [(1, 3001), (2, 4093)])
def test_engram_rows_gathers_unsorted_repeated_rows_bitwise(tiny, tiny_raw, layer, n_rows):
    rows = torch.tensor([[5, 0, n_rows - 1, 5, 17], [n_rows - 1, 2000, 0, 3, 3], [1, 2, 1, 999, n_rows - 2]])
    _, _, codes = tiny_raw[f"layers.{layer}.engram.embed.weight"]
    _, _, scale = tiny_raw[f"layers.{layer}.engram.embed.scale"]
    flat = rows.flatten().numpy()
    reference = ref.dequant_fp8(codes[flat], scale[flat], (1, 32)).astype(ml_dtypes.bfloat16).reshape(3, 5, 64)

    got = weights.CheckpointSource(tiny).engram_rows(layer, rows)

    assert (got.dtype, tuple(got.shape)) == (torch.bfloat16, (3, 5, 64))
    assert np.array_equal(bits(got), reference.view(np.int16))


def test_engram_rows_raises_key_error_for_a_layer_without_engram(tiny):
    with pytest.raises(KeyError):
        weights.CheckpointSource(tiny).engram_rows(0, torch.tensor([0]))


@pytest.mark.parametrize("row", [-1, 3001])
def test_engram_rows_raises_index_error_outside_the_table(tiny, row):
    with pytest.raises(IndexError):
        weights.CheckpointSource(tiny).engram_rows(1, torch.tensor([[0, row]]))


def test_checkpoint_source_is_a_weight_source(tiny):
    assert isinstance(weights.CheckpointSource(tiny), weights.WeightSource)


def test_transformed_source_passes_every_tensor_through_fn_under_its_checkpoint_name(tiny):
    source = weights.CheckpointSource(tiny)
    seen = []

    def negate(name, t):
        seen.append(name)
        return -t

    transformed = weights.TransformedSource(source, negate)
    rows = torch.tensor([[3, 0], [3000, 3]])

    assert isinstance(transformed, weights.WeightSource)
    assert transformed.config() == source.config()
    for name in ["embed.weight", "layers.0.attn.wo_a.weight", "layers.1.hc_ffn_fn", "layers.2.ffn.gate.bias"]:
        assert torch.equal(transformed.tensor(name), -source.tensor(name)), name
    for got, want in zip(transformed.expert(3, 7), source.expert(3, 7), strict=True):
        assert torch.equal(got, -want)
    assert torch.equal(transformed.engram_rows(1, rows), -source.engram_rows(1, rows))
    assert seen == [
        "embed.weight",
        "layers.0.attn.wo_a.weight",
        "layers.1.hc_ffn_fn",
        "layers.2.ffn.gate.bias",
        "layers.3.ffn.experts.7.w1.weight",
        "layers.3.ffn.experts.7.w2.weight",
        "layers.3.ffn.experts.7.w3.weight",
        "layers.1.engram.embed.weight",
    ]


# --- the real checkpoint ------------------------------------------------------------------------------------------

EXCLUDED = ("mtp.", "vision.", "aligner.", "image_")


def real_headers() -> dict[str, tuple[Path, dict]]:
    """name -> (shard, header entry) over every shard of $TTIOM_CHECKPOINT_DIR, reading headers only."""
    out = {}
    for shard in sorted(paths.checkpoint_dir().glob("model-*.safetensors")):
        out |= {name: (shard, t) for name, t in header(shard).items()}
    return out


def raw_tensor(entry: tuple[Path, dict], rows: np.ndarray | None = None) -> np.ndarray:
    """One stored tensor, or some of its rows, as u8 / bf16 / fp32, read with np.fromfile at its byte range."""
    shard, t = entry
    views = {"BF16": ml_dtypes.bfloat16, "F32": np.float32, "F8_E4M3": np.uint8, "I8": np.uint8, "F8_E8M0": np.uint8}
    with open(shard, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
    begin, end = t["data_offsets"]
    shape = t["shape"]
    if rows is None:
        data = np.fromfile(shard, np.uint8, end - begin, offset=8 + length + begin)
        return data.view(views[t["dtype"]]).reshape(shape)
    row_bytes = (end - begin) // shape[0]
    chunks = [np.fromfile(shard, np.uint8, row_bytes, offset=8 + length + begin + int(r) * row_bytes) for r in rows]
    return np.stack(chunks).view(views[t["dtype"]])


def rss_kb(field: str) -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_layout_equals_the_real_checkpoint_on_every_backbone_name():
    real = {
        name: (t["dtype"], tuple(t["shape"]))
        for name, (_, t) in real_headers().items()
        if not name.startswith(EXCLUDED)
    }

    assert weights.checkpoint_layout(weights.config()) == real
    assert all(weights.checkpoint_dtype(name) == dtype for name, (dtype, _) in real.items())


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_checkpoint_source_reads_the_real_checkpoint_exactly_without_loading_a_shard():
    shapes = {
        "layers.2.attn.wq_b.weight": (torch.bfloat16, (32768, 1280)),
        "layers.2.attn.wo_a.weight": (torch.bfloat16, (8192, 4096)),
        "layers.2.attn.compressor.wgate.weight": (torch.bfloat16, (512, 5120)),
        "layers.2.attn.attn_sink": (torch.float32, (64,)),
        "layers.2.hc_attn_fn": (torch.float32, (24, 20480)),
        "layers.20.attn.indexer.wq_b.weight": (torch.bfloat16, (4096, 1280)),
        "layers.20.attn.compressor.wkv.weight": (torch.bfloat16, (512, 5120)),
    }
    experts = [f"layers.20.ffn.experts.383.{w}.weight" for w in ("w1", "w2", "w3")]
    shapes |= dict(zip(experts, [(torch.bfloat16, s) for s in [(2304, 5120), (5120, 2304), (2304, 5120)]], strict=True))
    args = weights.config()
    rng = np.random.default_rng(0)
    engram_rows = {}
    for layer, n in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        engram_rows[layer] = torch.from_numpy(np.concatenate([rng.integers(0, n, 500), [0, n - 1]]))

    # Every read before the numpy reference, whose float64 copies would raise the peak themselves.
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")  # resets VmHWM to the current RSS
    before = rss_kb("VmRSS")
    source = weights.CheckpointSource()
    got = {name: source.tensor(name) for name in shapes if name not in experts}
    got |= dict(zip(experts, source.expert(20, 383), strict=True))
    got_rows = {layer: source.engram_rows(layer, rows) for layer, rows in engram_rows.items()}
    peak_gb = (rss_kb("VmHWM") - before) / 2**20
    print(f"peak RSS rise of the reads: {peak_gb:.2f} GB")
    del source

    assert peak_gb <= 2, peak_gb
    for name, (dtype, shape) in shapes.items():
        assert (got[name].dtype, tuple(got[name].shape)) == (dtype, shape), name
        assert torch.isfinite(got[name]).all(), name
    for layer, t in got_rows.items():
        assert (t.dtype, tuple(t.shape)) == (torch.bfloat16, (502, 256)), layer
        assert torch.isfinite(t).all(), layer

    headers, table = real_headers(), fp4_table()

    def stored(name):
        """The stored tensor and its scale, if any, in raw_tensors()'s form."""
        scale = name.removesuffix(".weight") + ".scale"
        names = [name, scale] if name.endswith(".weight") and scale in headers else [name]
        return {n: (headers[n][1]["dtype"], None, raw_tensor(headers[n])) for n in names}

    for name, t in got.items():
        assert np.array_equal(bits(t), expected(stored(name), name, table)), name
    wo_a = "layers.2.attn.wo_a.weight"
    raw = stored(wo_a)
    assert torch.equal(
        got[wo_a], convert_py_wo_a(stored_torch(raw, wo_a), stored_torch(raw, "layers.2.attn.wo_a.scale"))
    )
    for layer, rows in engram_rows.items():
        stem = f"layers.{layer}.engram.embed"
        codes = raw_tensor(headers[f"{stem}.weight"], rows.numpy())
        scale = raw_tensor(headers[f"{stem}.scale"], rows.numpy())
        reference = ref.dequant_fp8(codes, scale, (1, 32)).astype(ml_dtypes.bfloat16)
        assert np.array_equal(bits(got_rows[layer]), reference.view(np.int16)), layer
