# SPDX-License-Identifier: Apache-2.0
"""The mini source generators, checked through their outputs with independent readers."""

import dataclasses
import filecmp
import json
import os
import re
import time
from collections import defaultdict

import gguf
import pytest
import torch
from safetensors import safe_open

from ttiom.convert import testing
from ttiom.convert.plan import make_plan
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.convert.testing import MiniShape, mini_args
from ttiom.ref import tokenizer
from ttiom.ref.engram import EngramLayout, build_compressed_token_map
from ttiom.ref.ista import shard_files
from ttiom.ref.weights import CheckpointSource, checkpoint_layout

from ..ref.formats_doc import section


def test_mini_shape_defaults_and_engram_rows():
    shape = MiniShape()
    assert (shape.layers, shape.experts, shape.hidden, shape.intermediate) == (4, 8, 512, 256)
    assert (shape.engram_layers, shape.engram_vocab_size) == ((0, 1), 64)
    layout = EngramLayout.from_args(mini_args(shape))
    sums = tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in layout.primes)
    assert shape.engram_rows == sums
    assert len(layout.primes) == 2 and all(len(t) == 3 and all(len(h) == 8 for h in t) for t in layout.primes)
    assert any(rows % 15 for rows in shape.engram_rows)
    assert all(p > 15 for layer in layout.primes for per_ngram in layer for p in per_ngram)


@pytest.mark.parametrize(
    "change",
    [
        {"layers": 3},
        {"hidden": 384},
        {"intermediate": 0},
        {"experts": 0},
        {"engram_layers": (1, 1)},
        {"engram_layers": (0, 4)},
        {"engram_layers": (0,)},
        {"hc_mult": 0},
    ],
)
def test_mini_shape_rejects(change):
    with pytest.raises(ValueError):
        MiniShape(**change)


def test_mini_shape_accepts_larger():
    shape = MiniShape(layers=6, experts=3, hidden=768, intermediate=512, engram_layers=(5, 2))
    args = mini_args(shape)
    assert (args.n_layers, args.n_routed_experts, args.dim, args.moe_inter_dim) == (6, 3, 768, 512)
    assert args.compress_ratios == (0, 2, 1, 1, 0, 0, 0)
    assert args.engram_layer_ids == (5, 2) and args.engram_num_embeddings == shape.engram_rows


def test_mini_args_fields():
    args = mini_args()
    assert args.compress_ratios == (0, 2, 1, 1, 0)
    assert (args.kv_source_layers, args.index_source_layers, args.n_mtp_layers) == ((1, 2), (1, 2, 3), 1)
    fields = dataclasses.asdict(args)
    expected = {
        "n_layers": 4,
        "dim": 512,
        "moe_inter_dim": 256,
        "n_routed_experts": 8,
        "n_activated_experts": 2,
        "n_heads": 8,
        "head_dim": 64,
        "q_lora_rank": 128,
        "o_groups": 2,
        "o_lora_rank": 64,
        "index_n_heads": 4,
        "index_head_dim": 32,
        "hc_mult": 4,
        "engram_layer_ids": (0, 1),
        "engram_n_heads": 8,
        "engram_max_ngram_size": 4,
        "engram_head_dim": 256,
        "engram_pad_id": 2,
        "engram_vocab_size": 64,
    }
    assert {k: fields[k] for k in expected} == expected


HC1 = MiniShape(experts=1, hidden=256, hc_mult=1)  # the smallest sources at hc_mult 1, ~12 MiB


def test_hc_mult_1_gives_sources_the_plan_accepts(cached_dir, tmp_path):
    def write(out):
        testing.write_mini_checkpoint(out / "checkpoint", HC1)
        testing.write_mini_ista(out / "ista", out / "checkpoint")

    sources = cached_dir("mini_sources_hc1", write)
    assert mini_args(HC1).hc_mult == 1
    with safe_open(sources / "checkpoint" / _shard_of(sources / "checkpoint", "layers.0.hc_attn_fn"), "pt") as f:
        assert f.get_slice("layers.0.hc_attn_fn").get_shape() == [3, 256]  # (2 + hc) * hc, hc * dim
    with safe_open(sources / "checkpoint" / _shard_of(sources / "checkpoint", "layers.0.engram.wkv.weight"), "pt") as f:
        # dim * (hc + 1), (max_ngram - 1) * engram heads * engram head dim
        assert f.get_slice("layers.0.engram.wkv.weight").get_shape() == [512, 6144]
    profile = testing.write_mini_profile(tmp_path / "usage-profile", HC1)
    plan = make_plan(Checkpoint(sources / "checkpoint"), Ista(sources / "ista"), profile)
    assert plan.shape == testing.model_shape(HC1)


def test_tokenizer_facts(mini_checkpoint):
    tok = tokenizer.load(mini_checkpoint / "tokenizer.json")
    args = mini_args()
    assert len(tok) == args.vocab_size and args.vocab_size % 32
    backend = tok.backend_tokenizer
    assert [backend.id_to_token(i) for i in range(3)] == list(testing.SPECIAL_TOKENS)
    lookup, size = build_compressed_token_map(tok)
    assert size == args.engram_compressed_vocab_size < args.vocab_size
    assert len(set(lookup)) == size and len(lookup) == len(tok)
    # merged tokens that normalize alike share one compressed id
    ids = {t: backend.token_to_id(t) for t in ("The", "the", "THE", "Ġthe", "thÃ©")}
    assert None not in ids.values() and len({lookup[i] for i in ids.values()}) == 1
    raw = [i for i in range(len(tok)) if "�" in backend.decode([i], skip_special_tokens=False)]
    assert raw, "no token takes the '\\ufffd' branch"
    assert tok.encode(" the THE") == [ids["Ġthe"], backend.token_to_id("Ġ"), ids["THE"]]


def test_tokenizer_is_deterministic():
    assert testing._tokenizer().to_str() == testing._tokenizer().to_str()


ALL = {0, 1, 2, 3}
# docs/formats.md § Mapping from the checkpoint, first column of both tables -> the mini layers of its role table
# (spec.md § Mini sources); None for a name without a layer.
EXPECTED_LAYERS = {
    "layers.L.ffn.experts.E.w1.weight": ALL,
    "layers.L.ffn.experts.E.w3.weight": ALL,
    "layers.L.ffn.experts.E.w2.weight": ALL,
    **{
        f"layers.L.{name}": ALL
        for name in (
            "attn.attn_sink",
            "attn.kv_norm.weight",
            "attn.q_norm.weight",
            "attn.wkv.weight",
            "attn.wo_a.weight",
            "attn.wo_b.weight",
            "attn.wq_a.weight",
            "attn.wq_b.weight",
            "attn_norm.weight",
            "ffn.gate.bias",
            "ffn.gate.weight",
            "ffn.shared_experts.w1.weight",
            "ffn.shared_experts.w2.weight",
            "ffn.shared_experts.w3.weight",
            "ffn_norm.weight",
            "hc_attn_base",
            "hc_ffn_base",
            "hc_attn_fn",
            "hc_ffn_fn",
            "hc_attn_scale",
            "hc_ffn_scale",
            "ffn.gate.bias_vl",
        )
    },
    "layers.L.attn.compressor.norm.weight": {1, 2},
    "layers.L.attn.compressor.wgate.weight": {1},
    "layers.L.attn.compressor.wkv.weight": {1, 2},
    "layers.L.attn.indexer.k_norm.weight": {1, 2},
    "layers.L.attn.indexer.weights_proj.weight": {1, 2, 3},
    "layers.L.attn.indexer.wk.weight": {1, 2},
    "layers.L.attn.indexer.wq_b.weight": {1, 2, 3},
    "layers.L.engram.wkv.weight": {0, 1},
    "layers.L.engram.q_weight": {0, 1},
    "layers.L.engram.k_weight": {0, 1},
    "layers.{1,14}.engram.embed.weight": {0, 1},
    "head.weight": None,
    "norm.weight": None,
    "embed.weight": None,
    "mtp.*": None,
    "vision.*": None,
    "aligner.*": None,
    "image_start": None,
    "image_end": None,
    "image_newline": None,
}


def _doc_classes() -> dict[str, bool]:
    """Each name of the first column of § Mapping from the checkpoint's two tables -> whether `.scale` goes with it."""
    classes = {}
    for line in section("Mapping from the checkpoint").splitlines():
        if not line.startswith("| `"):
            continue
        first = line.split("|")[1]
        names = re.findall(r"`([^`]+)`", first)
        for name in names:
            if name != ".scale":
                classes[name] = ".scale" in names
    return classes


def _regex(pattern: str) -> re.Pattern:
    escaped = re.escape(pattern).replace(r"\{1,14\}", "L").replace(r"\*", ".+")
    escaped = re.sub(r"(?<=layers\\\.)L(?=\\\.)", r"(?P<layer>\\d+)", escaped)
    return re.compile(escaped.replace(r"experts\.E\.", r"experts\.\d+\.") + "$")


def _dtypes(root) -> dict[str, str]:
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for shard in sorted(set(index.values())):
        with safe_open(root / shard, "pt") as f:
            out |= {name: f.get_slice(name).get_dtype() for name in f.keys()}
    assert set(out) == set(index)
    return out


def test_mini_checkpoint_classes(mini_checkpoint):
    classes = _doc_classes()
    assert set(classes) == set(EXPECTED_LAYERS)
    dtypes = _dtypes(mini_checkpoint)
    matched = set()
    for pattern, scaled in classes.items():
        regex, layers = _regex(pattern), defaultdict(set)
        for name in dtypes:
            if m := regex.match(name):
                matched.add(name)
                layers[int(m.group("layer")) if "layer" in regex.groupindex else None].add(name)
                if scaled:
                    assert name.removesuffix(".weight") + ".scale" in dtypes, name
        expected = EXPECTED_LAYERS[pattern]
        assert set(layers) == ({None} if expected is None else expected), pattern
        if ".experts.E." in pattern:
            assert all(len(names) == mini_args().n_routed_experts for names in layers.values()), pattern
    for name in set(dtypes) - matched:  # only the scales of matched weights are left
        assert name.endswith(".scale") and name.removesuffix(".scale") + ".weight" in matched, name
    mtp = {name: dtype for name, dtype in dtypes.items() if name.startswith("mtp.")}
    for weight_dtype in ("F8_E4M3", "I8"):
        weights = [n for n, d in mtp.items() if d == weight_dtype and n.endswith(".weight")]
        assert any(mtp.get(n.removesuffix(".weight") + ".scale") == "F8_E8M0" for n in weights), weight_dtype
    assert "BF16" in mtp.values()
    assert {"aligner.w1.weight", "aligner.w1.bias"} <= set(dtypes)
    for name in ("image_start", "image_end", "image_newline"):
        with safe_open(mini_checkpoint / _shard_of(mini_checkpoint, name), "pt") as f:
            assert (f.get_slice(name).get_dtype(), f.get_slice(name).get_shape()) == ("BF16", [mini_args().dim])


def _shard_of(root, name: str) -> str:
    return json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][name]


def test_mini_checkpoint_index_and_files(mini_checkpoint):
    index = json.loads((mini_checkpoint / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    assert list(weight_map) == sorted(weight_map)
    shards = sorted(set(weight_map.values()))
    n = len(shards)
    assert shards == [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    assert sorted(p.name for p in mini_checkpoint.glob("*.safetensors")) == shards
    excluded = {name for name, shard in weight_map.items() if shard == shards[-1]}
    assert excluded and all(
        name.split(".")[0] in ("mtp", "vision", "aligner") or name.startswith("image_") for name in excluded
    )
    total = 0
    for shard in shards:
        with safe_open(mini_checkpoint / shard, "pt") as f:
            total += sum(f.get_tensor(name).nbytes for name in f.keys())
    assert index["metadata"]["total_size"] == total
    hf = json.loads((mini_checkpoint / "config.json").read_text())
    assert (hf["hidden_size"], hf["num_hidden_layers"], hf["vocab_size"]) == (512, 4, mini_args().vocab_size)
    assert json.loads((mini_checkpoint / "inference" / "config.json").read_text())["n_layers"] == 4


def test_checkpoint_source_reads_mini_checkpoint(mini_checkpoint):
    args = mini_args()
    layout = checkpoint_layout(args)
    source = CheckpointSource(mini_checkpoint)
    assert source.config() == args
    one_per_class = {}
    for name in layout:
        if name.endswith(".scale") or name.endswith("engram.embed.weight") or ".experts." in name:
            continue
        one_per_class.setdefault(re.sub(r"^layers\.\d+\.", "layers.L.", name), name)
    for name in one_per_class.values():
        assert tuple(source.tensor(name).shape) == layout[name][1], name
    d, inter = args.dim, args.moe_inter_dim
    for layer in range(args.n_layers):
        w1, w2, w3 = source.expert(layer, layer % args.n_routed_experts)
        assert (tuple(w1.shape), tuple(w2.shape), tuple(w3.shape)) == ((inter, d), (d, inter), (inter, d))
    for layer, rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        assert tuple(source.engram_rows(layer, torch.tensor([0, rows - 1])).shape) == (2, args.engram_head_dim)


Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType
SPLIT_KEYS = ["split.no", "split.count", "split.tensors.count"]
# spec.md § Mini sources: the default (gate = up, down) types of layers 0-3, repeated by further layers
DEFAULT_TYPES = [(Q.IQ2_XXS, Q.IQ2_XXS), (Q.IQ2_XXS, Q.IQ2_XS), (Q.IQ2_S, Q.IQ2_XXS), (Q.IQ3_XXS, Q.IQ2_S)]


def _readers(root):
    return [gguf.GGUFReader(root / name) for name in shard_files("IQ2_XS")]


def _keys(reader) -> list[str]:
    return [key for key in reader.fields if not key.startswith("GGUF.")]


def test_mini_ista_shards(mini_ista):
    assert sorted(p.name for p in mini_ista.iterdir()) == shard_files("IQ2_XS")
    readers = _readers(mini_ista)
    total = testing.model_shape(MiniShape())["ista_tensors"]
    assert total == 4 + 4 * 4 + 1 == sum(len(r.tensors) for r in readers)
    for i, reader in enumerate(readers):
        split = [reader.fields[k].contents() for k in SPLIT_KEYS]
        assert split == [i, 4, total]
        assert [reader.fields[k].types for k in SPLIT_KEYS] == [[V.UINT16], [V.UINT16], [V.INT32]]
        if i:
            assert _keys(reader) == SPLIT_KEYS
    names = [[t.name for t in r.tensors] for r in readers]
    engram = ["engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight"]

    def layer(n, matrices=("gate", "down", "up"), norm=True):
        return [f"blk.{n}.attn_norm.weight"] * norm + [f"blk.{n}.ffn_{m}_exps.weight" for m in matrices]

    assert names == [
        engram + layer(0),
        layer(1, ("gate", "down")),
        layer(1, ("up",), norm=False) + layer(2),
        layer(3) + ["output.weight"],
    ]


def test_mini_ista_shard1_keys(mini_ista, mini_checkpoint):
    args = mini_args()
    reader = _readers(mini_ista)[0]
    tok = tokenizer.load(mini_checkpoint / "tokenizer.json").backend_tokenizer
    expected = {
        "general.architecture": ([V.STRING], "deepseek41"),
        "deepseek41.block_count": ([V.UINT32], 4),
        "deepseek41.expert_count": ([V.UINT32], 8),
        "deepseek41.embedding_length": ([V.UINT32], 512),
        "deepseek41.expert_feed_forward_length": ([V.UINT32], 256),
        "deepseek41.expert_used_count": ([V.UINT32], 2),
        "deepseek41.swiglu_clamp_exp": ([V.ARRAY, V.FLOAT32], [args.swiglu_limit] * 4),
        "deepseek41.engram.layer_ids": ([V.ARRAY, V.INT32], [0, 1]),
        "deepseek41.engram.num_embeddings": ([V.ARRAY, V.INT32], list(MiniShape().engram_rows)),
        "deepseek41.engram_n_heads": ([V.UINT32], 8),
        "deepseek41.engram_head_dim": ([V.UINT32], 256),
        "deepseek41.engram_max_ngram_size": ([V.UINT32], 4),
        "deepseek41.engram_vocab_size": ([V.UINT32], 64),
        "deepseek41.engram_compressed_vocab_size": ([V.UINT32], args.engram_compressed_vocab_size),
        "deepseek41.engram_pad_token_id": ([V.UINT32], 2),
        "tokenizer.ggml.model": ([V.STRING], "gpt2"),
        "tokenizer.ggml.pre": ([V.STRING], "joyai-llm"),
        "tokenizer.ggml.tokens": ([V.ARRAY, V.STRING], [tok.id_to_token(i) for i in range(args.vocab_size)]),
    }
    keys = [k for k in _keys(reader) if k not in SPLIT_KEYS]
    assert sorted(keys) == sorted(expected)
    for key, (types, value) in expected.items():
        field = reader.fields[key]
        assert (field.types, field.contents()) == (types, value), key


def _tensor_types(root) -> dict[str, tuple]:
    return {t.name: (t.tensor_type, t.shape.tolist(), t.n_bytes) for r in _readers(root) for t in r.tensors}


def test_mini_ista_tensor_types(mini_ista):
    args = mini_args()
    tensors = _tensor_types(mini_ista)
    for layer in range(4):
        gate, down = DEFAULT_TYPES[layer]
        for matrix, t in (("gate", gate), ("up", gate), ("down", down)):
            ne = [512, 256, 8] if matrix != "down" else [256, 512, 8]
            assert tensors[f"blk.{layer}.ffn_{matrix}_exps.weight"][:2] == (t, ne)
        assert tensors[f"blk.{layer}.attn_norm.weight"] == (Q.F32, [512], 2048)
    assert tensors["output.weight"] == (Q.F32, [512, args.vocab_size], 4 * 512 * args.vocab_size)
    assert tensors["engram_token_map.weight"][:2] == (Q.I32, [args.vocab_size])
    for name in ("primes", "offsets"):
        assert tensors[f"engram_{name}.weight"] == (Q.I64, [24, 2], 384)
    assert tensors["engram_multipliers.weight"] == (Q.I64, [4, 2], 64)


def test_mini_ista_custom_types_and_cycle(mini_checkpoint, tmp_path):
    shape = MiniShape(layers=6, experts=1, hidden=256)  # the narrowest 6 layers: ~56 MiB written at the default widths
    checkpoint = testing.write_mini_checkpoint(tmp_path / "c", shape)
    custom = {(1, "up"): Q.Q8_0, (5, "down"): Q.IQ3_XXS}
    root = testing.write_mini_ista(tmp_path / "i", checkpoint, types=custom)
    tensors = _tensor_types(root)
    assert sum(len(r.tensors) for r in _readers(root)) == testing.model_shape(shape)["ista_tensors"] == 29
    for layer in range(6):
        gate, down = DEFAULT_TYPES[layer % 4]
        for matrix, t in (("gate", gate), ("up", gate), ("down", down)):
            want = custom.get((layer, matrix), t)
            assert tensors[f"blk.{layer}.ffn_{matrix}_exps.weight"][0] == want, (layer, matrix)
    readers = _readers(root)
    assert [t.name for t in readers[2].tensors][:5] == [
        "blk.1.ffn_up_exps.weight",
        *(f"blk.{n}.{m}" for n in [2] for m in ("attn_norm.weight", "ffn_gate_exps.weight", "ffn_down_exps.weight")),
        "blk.2.ffn_up_exps.weight",
    ]
    assert [t.name for t in readers[2].tensors][-1] == "blk.3.ffn_up_exps.weight"
    assert readers[3].tensors[0].name == "blk.4.attn_norm.weight"


def test_mini_ista_rejects_blocks_that_do_not_divide_k(mini_checkpoint, tmp_path):
    root = tmp_path / "c"
    (root / "inference").mkdir(parents=True)
    (root / "tokenizer.json").write_bytes((mini_checkpoint / "tokenizer.json").read_bytes())
    args = dataclasses.replace(mini_args(), moe_inter_dim=288)
    (root / "inference" / "config.json").write_text(json.dumps(dataclasses.asdict(args)))
    with pytest.raises(ValueError, match="ffn_down_exps"):
        testing.write_mini_ista(tmp_path / "i", root, types={(layer, "down"): Q.Q8_0 for layer in range(1, 4)})
    assert not (tmp_path / "i").exists() or not any((tmp_path / "i").iterdir())


def test_model_shape():
    assert testing.model_shape(MiniShape()) == {
        "layers": 4,
        "experts": 8,
        "hidden": 512,
        "intermediate": 256,
        "ista_tensors": 21,
    }


def _differences(left, right) -> list[str]:
    """Paths that differ between two directory trees, by content."""
    out = []

    def walk(cmp: filecmp.dircmp, prefix: str):
        out.extend(prefix + name for name in cmp.left_only + cmp.right_only + cmp.funny_files)
        _, mismatch, errors = filecmp.cmpfiles(cmp.left, cmp.right, cmp.common_files, shallow=False)
        out.extend(prefix + name for name in mismatch + errors)
        for name, sub in cmp.subdirs.items():
            walk(sub, f"{prefix}{name}/")

    walk(filecmp.dircmp(left, right), "")
    return out


def _size(root) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


# Writes the default mini sources three times (~144 MiB), so opt-in (docs/TESTING_MANUAL.md § Test disk writes); the
# default test below keeps its crucial aspect, determinism. Run: set -a; . .cswd/machine.env; set +a; uv run --project
# python pytest -m long python/tests/convert/test_testing.py -k deterministic
@pytest.mark.long
def test_writers_are_deterministic_fast_and_small(tmp_path):
    start = time.perf_counter()
    first = testing.write_mini_checkpoint(tmp_path / "c1")
    first_ista = testing.write_mini_ista(tmp_path / "i1", first)
    elapsed = time.perf_counter() - start
    size = _size(first) + _size(first_ista)
    assert elapsed <= 3.0, f"the default writers took {elapsed:.2f} s"
    assert size <= 64 << 20, f"the default writers wrote {size} B"

    second = testing.write_mini_checkpoint(tmp_path / "c2")
    second_ista = testing.write_mini_ista(tmp_path / "i2", second)
    assert _differences(first, second) == []
    assert _differences(first_ista, second_ista) == []
    assert (first / "inference").is_dir() and not filecmp.dircmp(first, second).subdirs["inference"].diff_files

    other = testing.write_mini_checkpoint(tmp_path / "c3", seed=1)
    shards = sorted(p.name for p in first.glob("*.safetensors"))
    assert sorted(_differences(first, other)) == shards
    assert _differences(first_ista, testing.write_mini_ista(tmp_path / "i3", first, seed=1)) == shard_files("IQ2_XS")[:]


def test_copy_sparse_gives_the_same_bytes_writing_only_the_data_extents(disk_tmp_path):
    src, dst = disk_tmp_path / "src", disk_tmp_path / "dst"
    with open(src, "wb") as f:
        f.write(b"head")
        f.seek(10 << 20)
        f.write(b"middle")
        f.truncate(20 << 20)  # ends in a hole
    testing.copy_sparse(src, dst)
    assert dst.read_bytes() == src.read_bytes()
    assert os.stat(dst).st_blocks * 512 <= 64 * 1024


SMALL = MiniShape(experts=1, hidden=256)  # the smallest mini sources, ~21 MiB


def test_writers_give_the_same_bytes_as_an_earlier_process(cached_dir, tmp_path):
    # The crucial aspect of test_writers_are_deterministic_fast_and_small (long): the writers give the same bytes
    # again. The earlier write is cached_dir's, made by the same code (in an earlier session once it is warm).
    earlier = cached_dir("mini_sources_small", lambda out: _write_small(out))
    again = _write_small(tmp_path / "again")
    assert _differences(earlier / "checkpoint", again / "checkpoint") == []
    assert _differences(earlier / "ista", again / "ista") == []


def test_the_default_mini_sources_are_within_64_mib(mini_checkpoint, mini_ista):
    # The size bound of test_writers_are_deterministic_fast_and_small (long), on the cached default sources: no writes.
    size = _size(mini_checkpoint) + _size(mini_ista)
    assert size <= 64 << 20, f"the default writers wrote {size} B"


def test_another_seed_changes_exactly_the_shards(cached_dir, tmp_path):
    # The seed check of test_writers_are_deterministic_fast_and_small (long), on the smallest sources. ~21 MiB: one
    # write of them at seed 1, the least that shows every shard changing (docs/TESTING_MANUAL.md § Test disk writes).
    earlier = cached_dir("mini_sources_small", lambda out: _write_small(out))
    checkpoint = testing.write_mini_checkpoint(tmp_path / "checkpoint", SMALL, seed=1)
    shards = sorted(p.name for p in (earlier / "checkpoint").glob("*.safetensors"))
    assert sorted(_differences(earlier / "checkpoint", checkpoint)) == shards
    ista = testing.write_mini_ista(tmp_path / "ista", earlier / "checkpoint", seed=1)
    assert _differences(earlier / "ista", ista) == shard_files("IQ2_XS")[:]


def _write_small(root):
    testing.write_mini_checkpoint(root / "checkpoint", SMALL)
    testing.write_mini_ista(root / "ista", root / "checkpoint")
    return root


def test_write_hollow_header_gives_write_headers_bytes_but_the_filler_a_hole(tmp_path):
    from ttiom.convert import gguf as ttgguf
    from ttiom.convert.testing import filler_range, hollow_copy, write_hollow_header

    kvs = [("general.name", V.STRING, "x"), ("a.list", V.ARRAY, [1, 2, 3], V.UINT32)]
    tensors = [("t0", Q.I8, (5000, 1), 5000), ("t1", Q.I8, (4096, 2), 8192)]
    d = 1 << 20
    full, hollow = tmp_path / "full.gguf", tmp_path / "hollow.gguf"
    offsets = ttgguf.write_header(full, "a", d, kvs, tensors)
    assert write_hollow_header(hollow, "a", d, kvs, tensors) == offsets
    a, b = filler_range(full, "a")
    want, got = full.read_bytes(), hollow.read_bytes()
    assert len(got) == len(want) and b - a > d // 2
    assert got[:a] == want[:a] and got[b:] == want[b:] and set(want[a:b]) == {0x20} and set(got[a:b]) == {0}
    assert hollow.stat().st_blocks * 512 < 64 << 10
    copy = hollow_copy(full, tmp_path / "copy.gguf", "a")
    assert copy.read_bytes() == got and copy.stat().st_blocks * 512 < 64 << 10
