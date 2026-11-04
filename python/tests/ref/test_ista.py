# SPDX-License-Identifier: Apache-2.0
"""IstaSource against CheckpointSource on a small GGUF written from the small checkpoint; the name map, dequantization
and hash tables on the real ISTA files; Q8_K.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: convert/test_sources.py, convert/test_testing.py
(shard_files, N_SHARDS as the converter uses them)."""

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType as Q
from gguf import quants

from ttiom.ref import engram, ista, tokenizer
from ttiom.ref.testing import write_ista_gguf
from ttiom.ref.weights import CheckpointSource, checkpoint_dtype, checkpoint_layout

from .conftest import ENGRAM_CONFIG

pytestmark = pytest.mark.long


def _dense_names(args) -> list[str]:
    """The names REF reads with tensor(): every Backbone tensor but scales, bias_vl, experts and Engram tables."""
    return [
        n
        for n in checkpoint_layout(args)
        if not n.endswith((".scale", "bias_vl", "engram.embed.weight")) and ".experts." not in n
    ]


def _plain(name: str, stored: str):
    """BF16 and F32 as stored; every quantized weight as F32, which holds its dequantized values exactly."""
    return Q.BF16 if stored == "BF16" else Q.F32


def _q8_0(name: str, stored: str):
    return {"BF16": Q.BF16, "F32": Q.F32}.get(stored, Q.Q8_0)


def _q8_0_roundtrip(t: torch.Tensor) -> torch.Tensor:
    x = t.float().numpy()
    return torch.from_numpy(quants.dequantize(quants.quantize(x, Q.Q8_0), Q.Q8_0)).reshape(t.shape)


@pytest.fixture(scope="module")
def engram_source(engram_checkpoint):
    return CheckpointSource(engram_checkpoint)


@pytest.fixture(scope="module")
def plain_gguf(engram_source, tmp_path_factory):
    return write_ista_gguf(tmp_path_factory.mktemp("ista-plain"), engram_source, _plain)


@pytest.fixture(scope="module")
def q8_gguf(engram_source, tmp_path_factory):
    return write_ista_gguf(tmp_path_factory.mktemp("ista-q8"), engram_source, _q8_0)


# the small GGUF


def test_small_dense_tensors_equal_the_checkpoints(plain_gguf, engram_source, engram_checkpoint):
    source = ista.IstaSource(plain_gguf, checkpoint_dir=engram_checkpoint)

    assert source.config() == ENGRAM_CONFIG
    for name in _dense_names(ENGRAM_CONFIG):
        got, want = source.tensor(name), engram_source.tensor(name)
        assert got.dtype == (torch.bfloat16 if checkpoint_dtype(name) == "BF16" else torch.float32), name
        assert torch.equal(got, want.to(got.dtype)), name


def test_small_q8_0_tensors_are_gguf_py_dequantized(q8_gguf, engram_source, engram_checkpoint):
    source = ista.IstaSource(q8_gguf, checkpoint_dir=engram_checkpoint)

    for name in _dense_names(ENGRAM_CONFIG):
        want = engram_source.tensor(name)
        if checkpoint_dtype(name) in ("BF16", "F32"):
            assert torch.equal(source.tensor(name), want), name
        else:
            got = source.tensor(name)
            assert got.dtype == torch.float32, name
            assert torch.equal(got, _q8_0_roundtrip(want)), name


def test_small_experts_equal_the_checkpoints(plain_gguf, engram_source, engram_checkpoint):
    source = ista.IstaSource(plain_gguf, checkpoint_dir=engram_checkpoint)
    args = ENGRAM_CONFIG

    for layer in range(args.n_layers):
        for e in (0, 3, args.n_routed_experts - 1):
            got, want = source.expert(layer, e), engram_source.expert(layer, e)
            for g, w in zip(got, want, strict=True):
                assert g.dtype == torch.float32 and torch.equal(g, w.float()), (layer, e)


def test_small_q8_0_expert_is_its_slice_of_the_whole_stack_dequantized(q8_gguf, engram_checkpoint):
    source = ista.IstaSource(q8_gguf, checkpoint_dir=engram_checkpoint)
    t = source.index["blk.2.ffn_down_exps.weight"]
    raw = np.fromfile(t.file, np.uint8, t.nbytes, offset=t.offset).reshape(-1, t.row_bytes)
    stack = quants.dequantize(raw, Q.Q8_0).reshape(tuple(reversed(t.shape)))

    for e in (0, 5, 7):
        assert torch.equal(source.expert(2, e)[1], torch.from_numpy(stack[e]))


def test_small_engram_rows_equal_the_checkpoints(plain_gguf, engram_source, engram_checkpoint):
    source = ista.IstaSource(plain_gguf, checkpoint_dir=engram_checkpoint)
    g = torch.Generator().manual_seed(0)
    for layer, n in zip(ENGRAM_CONFIG.engram_layer_ids, ENGRAM_CONFIG.engram_num_embeddings, strict=True):
        rows = torch.randint(0, n, (2, 5, 24), generator=g)
        rows[0, 0, :3] = torch.tensor([0, n - 1, 0])  # the ends, and a repeat
        got = source.engram_rows(layer, rows)
        assert got.dtype == torch.bfloat16 and got.shape == (2, 5, 24, ENGRAM_CONFIG.engram_head_dim)
        assert torch.equal(got, engram_source.engram_rows(layer, rows))
        with pytest.raises(IndexError):
            source.engram_rows(layer, torch.tensor([n]))


def test_small_q8_0_engram_rows_are_gguf_py_dequantized(q8_gguf, engram_source, engram_checkpoint):
    source = ista.IstaSource(q8_gguf, checkpoint_dir=engram_checkpoint)
    rows = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6])
    want = _q8_0_roundtrip(engram_source.engram_rows(3, rows))

    assert torch.equal(source.engram_rows(3, rows), want.bfloat16())


def test_small_reads_leave_no_gguf_file_mapped(plain_gguf, engram_checkpoint):
    source = ista.IstaSource(plain_gguf, checkpoint_dir=engram_checkpoint)
    source.tensor("layers.0.attn.wq_a.weight")
    source.expert(1, 3)
    source.engram_rows(1, torch.tensor([[0, 5]]))

    with open("/proc/self/maps") as f:
        assert str(plain_gguf) not in f.read()


def test_reads_past_a_tensor_raise_index_error(plain_gguf, engram_checkpoint):
    source = ista.IstaSource(plain_gguf, checkpoint_dir=engram_checkpoint)
    gname = "blk.0.ffn_gate_exps.weight"
    n_rows = source.index[gname].n_rows

    assert source.rows(gname, n_rows - 1, 1).shape[0] == 1
    for first, n in ((n_rows - 1, 2), (-1, 1), (0, -1)):
        with pytest.raises(IndexError):
            source.rows(gname, first, n)
    with pytest.raises(IndexError):
        source.expert(0, ENGRAM_CONFIG.n_routed_experts)
    with pytest.raises(IndexError):
        source.tensor(f"layers.0.ffn.experts.{ENGRAM_CONFIG.n_routed_experts}.w2.weight")


def test_unknown_names_raise_key_error(plain_gguf, engram_checkpoint):
    source = ista.IstaSource(plain_gguf, checkpoint_dir=engram_checkpoint)

    for name in ("layers.0.ffn.gate.bias_vl", "layers.0.attn.wq_a.scale", "layers.1.engram.embed.weight", "x.weight"):
        with pytest.raises(KeyError):
            source.tensor(name)


def test_missing_shard_is_an_error(plain_gguf, engram_checkpoint, tmp_path):
    for f in plain_gguf.iterdir():
        if "-00002-of-" not in f.name:
            (tmp_path / f.name).symlink_to(f)

    with pytest.raises(FileNotFoundError, match="00002-of-00004"):
        ista.IstaSource(tmp_path, checkpoint_dir=engram_checkpoint)


# the name map


def test_name_map_patterns_are_one_to_one():
    assert len(set(ista.NAME_MAP.values())) == len(ista.NAME_MAP)
    assert not set(ista.NAME_MAP) & set(ista.IGNORED)


def test_gguf_names_round_trip_through_the_map():
    for gguf_pattern, ref_pattern in ista.NAME_MAP.items():
        gguf_name = gguf_pattern.replace("L", "7") if gguf_pattern.startswith("blk.") else gguf_pattern
        ref_name = ref_pattern.replace(".L.", ".7.").replace(".E.", ".11.")
        expert = 11 if ".E." in ref_pattern else None
        assert ista.gguf_name(ref_name) == (gguf_name, expert), ref_name


# the real files


real = pytest.mark.needs("TTIOM_ISTA_DIR", "TTIOM_CHECKPOINT_DIR")


@pytest.fixture(scope="module")
def real_source():
    return ista.IstaSource()


def _uses(args) -> list[str]:
    """Every tensor name REF reads from a source: the dense ones, each Routed Expert and the Engram tables."""
    out = _dense_names(args)
    for layer in range(args.n_layers):
        out += [
            f"layers.{layer}.ffn.experts.{e}.{w}.weight"
            for e in range(args.n_routed_experts)
            for w in "w1 w2 w3".split()
        ]
    return out + [f"layers.{layer}.engram.embed.weight" for layer in args.engram_layer_ids]


@real
def test_real_every_ref_tensor_maps_to_one_gguf_tensor_of_its_shape(real_source):
    args = real_source.config()
    layout = checkpoint_layout(args)
    used: dict[str, set[int | None]] = {}
    for name in _uses(args):
        gname, expert = ista.gguf_name(name)
        assert gname in real_source.index, name
        assert expert not in used.setdefault(gname, set()), name
        used[gname].add(expert)
        stored, shape = layout[name]
        if stored == "I8":  # two FP4 values per stored byte
            shape = (*shape[:-1], 2 * shape[-1])
        assert real_source.logical_shape(name) == shape, name
    assert {n for n in used if used[n] != {None}} == {
        f"blk.{layer}.ffn_{w}_exps.weight" for layer in range(args.n_layers) for w in ("gate", "up", "down")
    }
    unmapped = set(real_source.index) - set(used)
    assert unmapped == set(ista.IGNORED)


@real
def test_real_config_matches_the_gguf_metadata(real_source):
    args, meta = real_source.config(), real_source.metadata
    assert meta["deepseek41.block_count"] == args.n_layers
    assert meta["deepseek41.embedding_length"] == args.dim
    assert meta["deepseek41.expert_count"] == args.n_routed_experts
    assert meta["deepseek41.expert_feed_forward_length"] == args.moe_inter_dim
    assert list(meta["deepseek41.engram.layer_ids"]) == list(args.engram_layer_ids)
    assert real_source.logical_shape("head.weight") == (args.vocab_size, args.dim)


@real
def test_real_engram_hash_tables_equal_refs(real_source):
    args = real_source.config()
    hashing = engram.NgramHash(args, engram.EngramLayout.from_args(args), tokenizer.load())
    n_layers = len(args.engram_layer_ids)

    assert np.array_equal(real_source.array("engram_token_map.weight"), hashing.token_map.numpy())
    assert np.array_equal(real_source.array("engram_primes.weight"), hashing.primes.reshape(n_layers, -1).numpy())
    assert np.array_equal(real_source.array("engram_offsets.weight"), hashing.offsets.numpy())
    assert np.array_equal(real_source.array("engram_multipliers.weight"), hashing.multipliers.numpy())


NINE = {Q.Q5_K, Q.Q8_0, Q.BF16, Q.F32, Q.IQ2_XXS, Q.IQ2_XS, Q.IQ2_S, Q.IQ3_XXS, Q.IQ4_NL}


@real
def test_real_gguf_py_dequantizes_each_of_the_nine_types(real_source):
    first: dict[Q, str] = {}
    for name, t in real_source.index.items():
        if t.n_rows >= 2:  # two rows are read below
            first.setdefault(t.type, name)
    assert {t.type for t in real_source.index.values()} == NINE | {Q.I32, Q.I64}
    assert NINE <= set(first)
    for qtype in NINE:
        values = real_source.rows(first[qtype], 0, 2)
        assert values.dtype == (torch.bfloat16 if qtype == Q.BF16 else torch.float32), qtype
        assert values.shape[0] == 2, qtype
        assert torch.isfinite(values).all() and values.abs().sum() > 0, qtype


# Q8_K


def _blocks(*rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float32)


def test_q8k_all_zero_block_has_zero_scale_and_codes():
    qs, d = ista.quantize_q8_k(torch.zeros(1, 256))

    assert d.tolist() == [0.0]
    assert qs.dtype == torch.int8 and not qs.any()


def test_q8k_single_nonzero_value():
    x = torch.zeros(1, 256)
    x[0, 17] = 3.0
    qs, d = ista.quantize_q8_k(x)

    # max = 3, iscale = -127/3, q = round(-127) = -127, d = 1/iscale = -3/127
    assert qs[0, 17] == -127 and int(qs.abs().sum()) == 127
    assert d.item() == np.float32(1) / (np.float32(-127) / np.float32(3))


def test_q8k_negative_maximum_gives_positive_scale_and_127_at_most():
    x = torch.zeros(1, 256)
    x[0, :3] = torch.tensor([-2.0, 1.0, 2.0])  # |−2| = |2|: the first largest magnitude wins (ggml's strict >)
    qs, d = ista.quantize_q8_k(x)

    # max = -2, iscale = 63.5: -2 -> -127, 1 -> 63.5 -> 64 (half to even), 2 -> 127
    assert qs[0, :3].tolist() == [-127, 64, 127]
    assert d.item() == np.float32(1) / np.float32(63.5)


def test_q8k_rounds_exact_ties_to_even():
    x = torch.zeros(1, 256)
    # max = -127 gives iscale = 1, so iscale * x = x exactly
    x[0, :7] = torch.tensor([-127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5])
    qs, d = ista.quantize_q8_k(x)

    assert qs[0, :7].tolist() == [-127, 0, 2, 2, 0, -2, -2]
    assert d.item() == 1.0


def test_q8k_blocks_are_independent_and_shape_is_kept():
    x = torch.randn(3, 512, generator=torch.Generator().manual_seed(1))
    qs, d = ista.quantize_q8_k(x)

    assert qs.shape == (6, 256) and d.shape == (6,)
    for b in range(6):
        qb, db = ista.quantize_q8_k(x.reshape(6, 256)[b : b + 1])
        assert torch.equal(qs[b : b + 1], qb) and torch.equal(d[b : b + 1], db)
    assert torch.equal(ista.q8_k(x), ista.dequantize_q8_k(qs, d).reshape(3, 512))


def test_q8k_round_trip_error_is_at_most_max_over_254():
    g = torch.Generator().manual_seed(0)
    scales = torch.logspace(-4, 3, 10_000)[:, None]
    x = torch.randn(10_000, 256, generator=g) * scales
    x[::7] = x[::7] ** 3  # heavier tails
    qs, d = ista.quantize_q8_k(x)
    back = ista.dequantize_q8_k(qs, d)

    amax = x.double().abs().amax(-1, keepdim=True)
    assert back.dtype == torch.float32
    # half a step, |d| / 2 = |max| / 254, plus the float32 rounding of iscale * x near a tie (127 * 2^-24 of a step),
    # which ggml has too
    error = (back.double() - x.double()).abs()
    assert (error <= amax / 254 * (1 + 127 * 2**-23)).all()


def test_q8k_rejects_rows_that_are_not_whole_blocks():
    with pytest.raises(ValueError, match="256"):
        ista.quantize_q8_k(torch.zeros(2, 100))


# mapping sanity against the original checkpoint (the full model's files; ~10 min)

COSINE_FLOOR = {"Q8_0": 0.9999, "Q5_K": 0.995, "IQ2_XXS": 0.8, "IQ2_XS": 0.8, "IQ2_S": 0.8, "IQ3_XXS": 0.8}
# layers 0, 2, 20 and 23 (acceptance.md), plus 17: the only IQ2_S of those lists would be missing otherwise
SANITY_LAYERS = (0, 2, 17, 20, 23)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


def _check(real_source, original, name: str, ista_w: torch.Tensor, orig_w: torch.Tensor, seen: dict) -> None:
    gname, _ = ista.gguf_name(name)
    qtype = real_source.index[gname].type.name
    assert ista_w.shape == orig_w.shape, name
    if qtype in ("BF16", "F32"):
        assert torch.equal(ista_w.float(), orig_w.float()), name
        cos = 1.0
    else:
        cos = _cosine(ista_w, orig_w)
        assert cos >= COSINE_FLOOR[qtype], (name, qtype, cos)
    seen.setdefault(qtype, []).append((name, cos))


@real
@pytest.mark.model
@pytest.mark.ram
def test_model_ista_weights_are_close_to_the_originals(real_source):
    original = CheckpointSource()
    args = real_source.config()
    seen: dict[str, list] = {}
    for name in ("embed.weight", "head.weight", "norm.weight"):
        _check(real_source, original, name, real_source.tensor(name), original.tensor(name), seen)
    for layer in SANITY_LAYERS:
        for name in _dense_names(args):
            if name.startswith(f"layers.{layer}."):
                _check(real_source, original, name, real_source.tensor(name), original.tensor(name), seen)
        for e in (0, args.n_routed_experts - 1):
            pairs = zip(real_source.expert(layer, e), original.expert(layer, e), strict=True)
            for w, (a, b) in zip(("w1", "w2", "w3"), pairs, strict=True):
                _check(real_source, original, f"layers.{layer}.ffn.experts.{e}.{w}.weight", a, b, seen)
    g = torch.Generator().manual_seed(0)
    for layer, n in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        rows = torch.randint(0, n, (100,), generator=g)
        a, b = real_source.engram_rows(layer, rows), original.engram_rows(layer, rows)
        per_row = [_cosine(x, y) for x, y in zip(a, b, strict=True)]
        assert min(per_row) >= 0.99, (layer, min(per_row))
        seen.setdefault("IQ4_NL", []).append((f"layers.{layer}.engram.embed rows", min(per_row)))
    assert "layers.20.attn.indexer.wq_b.weight" in [n for n, _ in seen["BF16"]]  # the exact dequant of the FP8
    assert set(seen) == {"Q8_0", "Q5_K", "BF16", "F32", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ4_NL"}
    for qtype, entries in sorted(seen.items()):
        worst = min(entries, key=lambda x: x[1])
        print(f"{qtype}: {len(entries)} tensors, lowest cosine {worst[1]:.6f} ({worst[0]})")
