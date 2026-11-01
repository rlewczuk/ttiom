# SPDX-License-Identifier: Apache-2.0
import dataclasses
import weakref

import pytest
import torch

from ttiom.ref import Model, Rounding, points, weights
from ttiom.ref.weights import CheckpointSource

from .conftest import CONFIG


def _ids(b, t, seed=1):
    return torch.randint(0, CONFIG.vocab_size, (b, t), generator=torch.Generator().manual_seed(seed))


# --- points: names, shapes and layers, hand-checked against the Epic's § Dumps table and the checkpoint's config


@pytest.fixture(scope="module")
def real_args():
    return weights.config()


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
@pytest.mark.parametrize(
    "name, layer, sizes, dtype, shape",
    [
        ("engram.in", 1, {"T": 7}, torch.bfloat16, (7, 4, 5120)),
        ("engram.hash", 14, {"T": 7}, torch.int64, (7, 24)),
        ("engram.rows", 1, {"T": 7}, torch.bfloat16, (7, 24, 256)),
        ("engram.kv", 1, {"T": 7}, torch.bfloat16, (7, 25600)),
        ("engram.gate", 1, {"T": 7}, torch.float32, (7, 4)),
        ("in", 0, {"T": 7}, torch.bfloat16, (7, 4, 5120)),
        ("attn.pre_mix", 0, {"T": 7}, torch.float32, (7, 4)),
        ("attn.mix.comb", 0, {"T": 7}, torch.float32, (7, 4, 4)),
        ("attn.x", 0, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("attn.qr", 0, {"T": 7}, torch.bfloat16, (7, 1280)),
        ("attn.q", 0, {"T": 7}, torch.bfloat16, (7, 64, 512)),
        ("attn.kv", 0, {"T": 7}, torch.bfloat16, (7, 512)),
        ("attn.latent", 2, {"C": 3}, torch.bfloat16, (3, 512)),
        ("attn.compress_kv", 2, {"C": 3}, torch.bfloat16, (3, 512)),
        ("indexer.k", 20, {"C": 3}, torch.bfloat16, (3, 128)),
        ("indexer.q", 24, {"T": 7}, torch.bfloat16, (7, 32, 128)),
        ("indexer.weights", 24, {"T": 7}, torch.bfloat16, (7, 32)),
        ("indexer.score", 24, {"T": 7, "Ctot": 3}, torch.float32, (7, 3)),
        ("indexer.candidates", 20, {"T": 7, "Ctot": 3}, torch.bool, (7, 3)),
        ("attn.topk", 3, {"T": 7, "WK": 9}, torch.int32, (7, 9)),
        ("attn.o", 0, {"T": 7}, torch.bfloat16, (7, 64, 512)),
        ("attn.o_a", 0, {"T": 7}, torch.bfloat16, (7, 8, 1024)),
        ("attn.out", 0, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("attn.stream", 0, {"T": 7}, torch.bfloat16, (7, 4, 5120)),
        ("ffn.mix.pre", 0, {"T": 7}, torch.float32, (7, 4)),
        ("ffn.mix.post", 0, {"T": 7}, torch.float32, (7, 4)),
        ("ffn.x", 0, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("router.scores", 0, {"T": 7}, torch.float32, (7, 384)),
        ("router.picks", 0, {"T": 7}, torch.int64, (7, 6)),
        ("router.weights", 0, {"T": 7}, torch.float32, (7, 6)),
        ("shared.out", 0, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("routed.h", 0, {"T": 7}, torch.bfloat16, (7, 6, 2304)),
        ("routed.each", 0, {"T": 7}, torch.bfloat16, (7, 6, 5120)),
        ("routed.out", 0, {"T": 7}, torch.float32, (7, 5120)),
        ("ffn.out", 0, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("out", 39, {"T": 7}, torch.bfloat16, (7, 4, 5120)),
        ("cache.window", 0, {}, torch.bfloat16, (128, 512)),
        ("cache.compress_kv", 2, {"Ctot": 3}, torch.bfloat16, (3, 512)),
        ("cache.index_k", 2, {"Ctot": 3}, torch.bfloat16, (3, 128)),
        ("cache.kv_state", 2, {}, torch.float32, (2, 512)),
        ("cache.score_state", 8, {}, torch.float32, (2, 512)),
        ("ids", None, {"T": 7}, torch.int64, (7,)),
        ("embed", None, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("final.x", None, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("final.norm", None, {"T": 7}, torch.bfloat16, (7, 5120)),
        ("logits", None, {"Tp": 2}, torch.float32, (2, 129280)),
        ("argmax", None, {"Tp": 2}, torch.int64, (2,)),
    ],
)
def test_points_have_the_dumps_table_dtype_and_shape_on_the_checkpoint(real_args, name, layer, sizes, dtype, shape):
    assert points.POINTS[name].dtype == dtype
    assert points.shape(name, real_args, layer, **sizes) == shape


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
@pytest.mark.parametrize(
    "name, expected",
    [
        ("in", set(range(40))),
        ("attn.topk", set(range(40))),
        ("cache.window", set(range(40))),
        ("attn.latent", {2, 8, 14, 20}),
        ("attn.compress_kv", {2, 8, 14, 20}),
        ("indexer.k", {2, 8, 14, 20}),
        ("cache.compress_kv", {2, 8, 14, 20}),
        ("cache.index_k", {2, 8, 14, 20}),
        ("cache.kv_state", {2, 8, 14}),
        ("cache.score_state", {2, 8, 14}),
        ("indexer.q", {2, 8, 14, 20, 24, 28, 32, 36}),
        ("indexer.weights", {2, 8, 14, 20, 24, 28, 32, 36}),
        ("indexer.score", {2, 8, 14, 20, 24, 28, 32, 36}),
        ("indexer.candidates", {20}),
        ("engram.gate", {1, 14}),
        ("logits", set()),
        ("ids", set()),
    ],
)
def test_layers_are_the_dumps_table_layers_of_the_checkpoint(real_args, name, expected):
    assert points.layers(name, real_args) == expected


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_layers_drop_the_layers_beyond_n_layers(real_args):
    assert points.layers("attn.latent", real_args, n_layers=9) == {2, 8}
    assert points.layers("out", real_args, n_layers=2) == {0, 1}
    assert points.layers("engram.in", real_args, n_layers=14) == {1}


def test_points_hold_every_dumps_name_and_top_holds_the_top_points():
    layer_points = {
        *("engram.in", "engram.hash", "engram.rows", "engram.kv", "engram.gate", "in", "attn.pre_mix"),
        *("attn.mix.pre", "attn.mix.post", "attn.mix.comb", "attn.x", "attn.qr", "attn.q", "attn.kv"),
        *("attn.latent", "attn.compress_kv", "indexer.k", "indexer.q", "indexer.weights", "indexer.score"),
        *("indexer.candidates", "attn.topk", "attn.o", "attn.o_a", "attn.out", "attn.stream"),
        *("ffn.mix.pre", "ffn.mix.post", "ffn.mix.comb", "ffn.x", "router.scores", "router.picks"),
        *("router.weights", "shared.out", "routed.h", "routed.each", "routed.out", "ffn.out", "out"),
        *("cache.window", "cache.compress_kv", "cache.index_k", "cache.kv_state", "cache.score_state"),
    }
    top = {"ids", "embed", "final.x", "final.norm", "logits", "argmax"}

    assert set(points.POINTS) == layer_points | top
    assert points.TOP == top
    assert all(points.POINTS[n].name == n for n in points.POINTS)


def test_expand_resolves_groups_and_names_and_refuses_unknown_ones():
    assert points.expand(["routing", "out"]) == {"router.scores", "router.picks", "router.weights", "out"}
    with pytest.raises(ValueError, match="attn.nope"):
        points.expand(["attn.nope"])


def test_shape_needs_the_call_sizes_of_the_point():
    with pytest.raises(ValueError, match="Ctot"):
        points.shape("indexer.score", weights.ModelArgs(), 1, T=3)


# --- Engram refusal


class _CountingSource:
    """A WeightSource over `source` that counts tensor() and expert() calls, with optional config changes."""

    def __init__(self, source, **config_changes):
        self.source, self.changes = source, config_changes
        self.tensors: list[str] = []
        self.experts: list[tuple[int, int]] = []

    def config(self):
        return dataclasses.replace(self.source.config(), **self.changes)

    def tensor(self, name):
        self.tensors.append(name)
        return self.source.tensor(name)

    def expert(self, layer, e):
        self.experts.append((layer, e))
        return self.source.expert(layer, e)

    def engram_rows(self, layer, rows):
        return self.source.engram_rows(layer, rows)


def test_engram_layers_are_refused_before_any_weight_is_read(config_checkpoint):
    source = _CountingSource(CheckpointSource(config_checkpoint), engram_layer_ids=(1, 3))

    with pytest.raises(NotImplementedError, match=r"layer 1\b.*002-ENGINE/REF/ENGRAM-PORT"):
        Model(source, n_layers=2)
    assert source.tensors == []

    logits = Model(source, n_layers=1).prefill(_ids(1, 5))
    assert logits.shape == (1, 5, CONFIG.vocab_size)


# --- hooks, on the config: a B = 2 prefill of 40 tokens and 2 decode steps


class _CachedSource:
    """A WeightSource that reads each tensor of `source` once and keeps it, so tests can build many Models fast."""

    def __init__(self, source):
        self.source, self._tensors, self._experts = source, {}, {}

    def config(self):
        return self.source.config()

    def tensor(self, name):
        if name not in self._tensors:
            self._tensors[name] = self.source.tensor(name)
        return self._tensors[name]

    def expert(self, layer, e):
        if (layer, e) not in self._experts:
            self._experts[layer, e] = self.source.expert(layer, e)
        return self._experts[layer, e]

    def engram_rows(self, layer, rows):
        return self.source.engram_rows(layer, rows)


@pytest.fixture(scope="module")
def source(config_checkpoint):
    return _CachedSource(CheckpointSource(config_checkpoint))


HOOK_IDS = _ids(2, 40)


def _run(model, steps=2, ids=HOOK_IDS):
    """The prefill of ids and `steps` decode steps; returns each call's logits."""
    calls = [model.prefill(ids)]
    for i in range(steps):
        calls.append(model.decode(_ids(ids.size(0), 1, seed=50 + i)))
    return calls


def _sizes(name, layer, phase, start_pos, t):
    """The call sizes of a point at a layer of the config, worked out from model.py: ratio-r layers hold
    (start_pos + T) // r compressed positions; a call completes C of them; top-k keeps min(index_topk, Ctot)."""
    end = start_pos + t
    ratio = CONFIG.compress_ratios[layer] if layer is not None else 0
    ctot = end // ratio if ratio else 0
    c = ctot - start_pos // ratio if ratio else 0
    window = min(t, CONFIG.window_size) if phase == "prefill" else CONFIG.window_size
    k = min(CONFIG.index_topk, ctot) if ratio else 0
    return {"T": t, "Tp": t, "C": c, "Ctot": ctot, "WK": window + k}


@pytest.mark.parametrize("query_chunk", [1024, 16])
def test_every_point_fires_once_per_call_at_its_layers_with_its_shape_and_dtype(source, query_chunk):
    model = Model(source, query_chunk=query_chunk)
    seen = []
    model.add_hook(lambda ctx, point, value: seen.append((ctx, point, value.dtype, tuple(value.shape))))
    _run(model)

    calls = [("prefill", 0, 40), ("decode", 40, 1), ("decode", 41, 1)]
    for phase, start_pos, t in calls:
        got = [(ctx.layer, point, dtype, shape) for ctx, point, dtype, shape in seen if ctx.start_pos == start_pos]
        assert all(ctx.phase == phase for ctx, *_ in seen if ctx.start_pos == start_pos)
        expected = []
        for name, p in points.POINTS.items():
            if name.startswith("engram.") or (name.startswith("cache.") and phase == "decode"):
                continue
            for layer in sorted(points.layers(name, CONFIG)) if name not in points.TOP else [None]:
                shape = points.shape(name, CONFIG, layer, **_sizes(name, layer, phase, start_pos, t))
                expected.append((layer, name, p.dtype, (2, *shape)))
        key = lambda e: (e[1], -1 if e[0] is None else e[0])  # noqa: E731
        assert sorted(got, key=key) == sorted(expected, key=key), phase


def test_a_hook_on_the_routing_group_sees_only_the_routing_points(source):
    model = Model(source)
    seen = set()
    model.add_hook(lambda ctx, point, value: seen.add(point), points=["routing"])
    model.prefill(_ids(2, 9))

    assert seen == {"router.scores", "router.picks", "router.weights"}
    with pytest.raises(ValueError, match="attn.nope"):
        model.add_hook(lambda ctx, point, value: None, points=["attn.nope"])


def _record(model, wanted):
    """{(layer, point): value} of a 40-token prefill with these points subscribed, and the logits."""
    values = {}
    handle = model.add_hook(lambda ctx, point, value: values.__setitem__((ctx.layer, point), value), points=wanted)
    logits = model.prefill(HOOK_IDS)
    handle.remove()
    return values, logits


def test_a_returned_value_replaces_the_point_downstream(source):
    model = Model(source)
    base, base_logits = _record(model, ["in", "attn.stream"])

    def zero_attn_out(ctx, point, value):
        return torch.zeros_like(value) if ctx.layer == 2 else None

    model.add_hook(zero_attn_out, points=["attn.out"])
    got, logits = _record(model, ["in", "attn.stream"])

    assert torch.equal(got[2, "in"], base[2, "in"])
    assert not torch.equal(got[2, "attn.stream"], base[2, "attn.stream"])
    assert not torch.equal(logits, base_logits)


@pytest.mark.parametrize(
    "replace", [lambda v: v[..., :-1], lambda v: v.float() if v.dtype != torch.float32 else v.double()]
)
def test_a_returned_value_of_another_shape_or_dtype_is_refused_naming_the_point(source, replace):
    model = Model(source)
    model.add_hook(lambda ctx, point, value: replace(value), points=["attn.qr"])

    with pytest.raises(ValueError, match=r"attn\.qr.*layer 0"):
        model.prefill(_ids(1, 4))


def test_points_assembled_over_query_chunks_equal_the_unchunked_ones(source):
    def values(query_chunk):
        model = Model(source, query_chunk=query_chunk)
        got = {}
        model.add_hook(lambda ctx, point, value: got.__setitem__((ctx.start_pos, ctx.layer, point), value))
        _run(model)
        return got

    whole, chunked = values(1024), values(16)

    assert whole.keys() == chunked.keys()
    for key, value in whole.items():
        assert torch.equal(chunked[key], value), key


# --- rounding: each toggle off alone changes its site and nothing before it


@pytest.mark.parametrize(
    "toggle, layer, before, after",
    [
        ("linear", 0, "attn.x", "attn.qr"),
        ("window_kv", 0, "attn.x", "attn.kv"),
        ("compressed_kv", 1, "attn.latent", "attn.compress_kv"),
        ("indexer", 1, "attn.qr", "indexer.q"),
        ("attn_out", 0, "attn.o", "attn.o_a"),
    ],
)
def test_a_rounding_toggle_off_changes_its_site_and_not_the_point_before_it(source, toggle, layer, before, after):
    official, _ = _record(Model(source), [before, after])
    off, _ = _record(
        Model(source, rounding=dataclasses.replace(Rounding.official(), **{toggle: False})), [before, after]
    )

    assert torch.equal(off[layer, before], official[layer, before])
    assert not torch.equal(off[layer, after], official[layer, after])


def test_rounding_none_changes_the_logits_and_models_report_their_rounding(source):
    official = Model(source)
    none = Model(source, rounding=Rounding.none())

    assert none.rounding == Rounding(False, False, False, False, False)
    assert official.rounding == Rounding(True, True, True, True, True)
    assert official.args == CONFIG
    assert not torch.equal(none.prefill(HOOK_IDS), official.prefill(HOOK_IDS))


# --- streaming


class _WeakSource(_CountingSource):
    """Counts reads, and keeps weak references to the Routed Expert tensors it hands out."""

    def __init__(self, source):
        super().__init__(source)
        self.handed: list[weakref.ref] = []

    def expert(self, layer, e):
        tensors = super().expert(layer, e)
        self.handed += [weakref.ref(t) for t in tensors]
        return tensors


def test_dense_tensors_are_read_once_and_experts_once_per_call_when_picked(config_checkpoint):
    source = _WeakSource(CheckpointSource(config_checkpoint))
    model = Model(source)
    picks = []
    model.add_hook(lambda ctx, point, value: picks.append((ctx.layer, value)), points=["router.picks"])

    for call in range(9):
        picks.clear()
        source.experts.clear()
        if call == 0:
            model.prefill(HOOK_IDS)
        else:
            model.decode(_ids(2, 1, seed=call))
        expected = sorted((layer, e) for layer, p in picks for e in p.unique().tolist())
        assert sorted(source.experts) == expected, call
        assert all(ref() is None for ref in source.handed), call

    layout = weights.checkpoint_layout(CONFIG)
    dense = [n for n in layout if ".experts." not in n and not n.endswith((".scale", "bias_vl"))]
    assert sorted(source.tensors) == sorted(dense)


def test_a_model_of_two_layers_reads_nothing_of_the_later_layers(source):
    counting = _CountingSource(source)
    Model(counting, n_layers=2).prefill(HOOK_IDS)

    assert not [n for n in counting.tensors if n.startswith(("layers.2.", "layers.3.", "layers.4."))]
    assert {layer for layer, _ in counting.experts} == {0, 1}


# --- API


def test_prefill_returns_all_the_last_n_or_no_logits(source):
    model = Model(source)

    assert model.prefill(HOOK_IDS, logits="none") is None
    last = model.prefill(HOOK_IDS, logits=5)
    assert (last.dtype, last.shape) == (torch.float32, (2, 5, 129280))
    assert torch.equal(model.prefill(HOOK_IDS), model.prefill(HOOK_IDS))


def test_greedy_continues_with_the_argmax_of_prefill_and_decode(source):
    model = Model(source)
    ids = HOOK_IDS[:1]

    first = int(model.prefill(ids, logits=1)[0, -1].argmax())
    second = int(model.decode(torch.tensor([[first]]))[0, -1].argmax())
    third = int(model.decode(torch.tensor([[second]]))[0, -1].argmax())

    assert model.greedy(ids, 3) == [first, second, third]


def test_calls_out_of_contract_are_refused(source):
    model = Model(source, n_layers=1)

    with pytest.raises(RuntimeError):
        model.decode(_ids(2, 1))
    model.prefill(_ids(2, 3), logits="none")
    with pytest.raises(ValueError):
        model.decode(_ids(1, 1))
    with pytest.raises(ValueError):
        model.prefill(_ids(2, 3), logits=4)
    with pytest.raises(ValueError):
        Model(source, n_layers=6)


# --- the real checkpoint: one layer, since layer 1 has Engram


@pytest.mark.model
@pytest.mark.ram
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_one_layer_of_the_real_checkpoint_prefills_and_decodes_to_finite_logits():
    source = CheckpointSource()
    generator = torch.Generator().manual_seed(7)
    ids = torch.cat([torch.zeros(1, 1, dtype=torch.long), torch.randint(3, 128000, (1, 31), generator=generator)], 1)
    model = Model(source, n_layers=1)

    logits = model.prefill(ids)
    assert logits.shape == (1, 32, 129280) and logits.isfinite().all()
    for _ in range(4):
        step = model.decode(logits[:, -1:].argmax(-1))
        assert step.shape == (1, 1, 129280) and step.isfinite().all()
        logits = step

    with pytest.raises(NotImplementedError, match=r"layer 1\b.*002-ENGINE/REF/ENGRAM-PORT"):
        Model(source, n_layers=2)


# --- failures and edge cases of hooks


def test_a_decode_that_fails_needs_a_new_prefill(source):
    model = Model(source)
    model.prefill(HOOK_IDS)

    def fail(ctx, point, value):
        raise KeyError("hook failed")

    handle = model.add_hook(fail, points=["out"])
    with pytest.raises(KeyError):
        model.decode(_ids(2, 1))
    handle.remove()

    with pytest.raises(RuntimeError):
        model.decode(_ids(2, 1))


def test_removing_a_handle_removes_its_own_registration_once(source):
    model = Model(source, n_layers=1)
    order = []
    f = lambda ctx, point, value: order.append("f")  # noqa: E731
    g = lambda ctx, point, value: order.append("g")  # noqa: E731
    model.add_hook(f, points=["ids"])
    model.add_hook(g, points=["ids"])
    third = model.add_hook(f, points=["ids"])

    third.remove()
    third.remove()
    model.prefill(_ids(1, 2), logits="none")

    assert order == ["f", "g"]


def test_a_replaced_compressed_cache_reaches_the_later_layers_of_the_same_prefill(source):
    base, _ = _record(Model(source), ["attn.out"])
    model = Model(source)
    model.add_hook(lambda ctx, point, value: torch.zeros_like(value), points=["cache.compress_kv"])
    got, _ = _record(model, ["attn.out"])

    assert torch.equal(got[1, "attn.out"], base[1, "attn.out"])  # layer 1 ran before its cache point fired
    assert not torch.equal(got[2, "attn.out"], base[2, "attn.out"])  # layer 2 reads layer 1's compressed KV


def test_a_non_contiguous_replacement_is_taken(source):
    model = Model(source, n_layers=1)
    model.add_hook(lambda ctx, point, value: torch.zeros(value.mT.shape, dtype=value.dtype).mT, points=["attn.o"])

    assert model.prefill(_ids(1, 4)).isfinite().all()
