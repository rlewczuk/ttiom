# SPDX-License-Identifier: Apache-2.0
# Mixed (docs/TESTING_MANUAL.md § Which language): the Model-backed items are long. Default coverage: the tokenizer
# and real_hash tests here (ttiom.convert.engram imports NgramHash, compressed_token_map and tokenizer).
import dataclasses
import threading

import pytest
import tokenizers
import torch

from ttiom import paths
from ttiom.ref import Model, engram, points, testing, tokenizer, weights
from ttiom.ref.weights import CheckpointSource

from .conftest import ENGRAM_CONFIG

pytestmark = pytest.mark.needs("TTIOM_CHECKPOINT_DIR")

BOS = "<｜begin▁of▁sentence｜>"


# --- the tokenizer adapter


def test_tokenizer_counts_the_added_tokens_and_encodes_without_special_tokens():
    tok = tokenizer.load()

    assert len(tok) == 129280
    assert isinstance(tok.backend_tokenizer, tokenizers.Tokenizer)
    ids = tok.encode("Hello world")
    assert ids and 0 not in ids
    assert tok.decode(ids) == "Hello world"
    assert tok.decode([0]) == BOS


def test_tokenizer_loads_an_explicit_path():
    path = paths.checkpoint_dir() / "tokenizer.json"
    tok = tokenizer.load(path)

    assert tok.path == path
    assert tok.encode("Hello world") == tokenizer.load().encode("Hello world")


# --- the hash, against engram.py on the checkpoint's config and tokenizer


@pytest.fixture(scope="module")
def real_hash():
    """(args, the tokenizer, README.md's ids) of the checkpoint."""
    args = weights.config()
    tok = tokenizer.load()
    ids = tok.encode((paths.checkpoint_dir() / "inference" / "README.md").read_text())
    return args, tok, ids


def _hash_calls(fn, ids):
    """fn(ids, start_pos) over a B = 2 prefill of tokens 0-99 and 100-199, then 5 decode steps of the next tokens."""
    seqs = torch.tensor([ids[0:105], ids[100:205]])
    calls = [fn(seqs[:, :100], 0)]
    for i in range(5):
        calls.append(fn(seqs[:, 100 + i : 101 + i], 100 + i))
    return calls


def test_hash_ids_equal_engram_py_in_prefill_and_decode(real_hash):
    args, tok, ids = real_hash
    deepseek = testing.deepseek_engram()
    layout = engram.EngramLayout.from_args(args)
    expected = _hash_calls(deepseek.NgramHashState(args, deepseek.EngramLayout.from_args(args), tok), ids)

    got = _hash_calls(engram.NgramHash(args, layout, tok), ids)

    assert dataclasses.asdict(layout) == dataclasses.asdict(deepseek.EngramLayout.from_args(args))
    assert [tuple(g.shape) for g in got] == [(2, 100, 2, 24)] + [(2, 1, 2, 24)] * 5
    for call, (g, e) in enumerate(zip(got, expected, strict=True)):
        assert g.dtype == torch.int64 and torch.equal(g, e), call


def test_compressed_token_map_equals_engram_py(real_hash):
    _, tok, _ = real_hash

    token_map, size = engram.compressed_token_map(tok)

    assert (token_map, size) == testing.deepseek_engram().build_compressed_token_map(tok)
    assert size == 99092 and len(token_map) == len(tok) == 129280
    assert engram.compressed_token_map(tokenizer.load()) is engram.compressed_token_map(tok)  # once per file


def test_hash_restarts_at_a_prefill_after_decode_steps(real_hash):
    args, tok, ids = real_hash
    ngram = engram.NgramHash(args, engram.EngramLayout.from_args(args), tok)
    first = _hash_calls(ngram, ids)

    again = ngram(torch.tensor([ids[0:100], ids[100:200]]), 0)

    assert torch.equal(again, first[0])
    with pytest.raises(ValueError, match="start_pos"):
        ngram(torch.tensor([[5], [6]]), 99)


# --- the Engram points, on the Engram config: a B = 2 prefill of 40 tokens and 2 decode steps


def _ids(b, t, seed):
    return torch.randint(0, ENGRAM_CONFIG.vocab_size, (b, t), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module")
def engram_model(engram_checkpoint):
    return Model(CheckpointSource(engram_checkpoint))


def _run(model):
    model.prefill(_ids(2, 40, seed=1))
    for i in range(2):
        model.decode(_ids(2, 1, seed=50 + i))


ENGRAM_POINTS = ("engram.in", "engram.hash", "engram.rows", "engram.kv", "engram.gate")


@pytest.mark.long
def test_engram_points_fire_once_per_call_at_the_engram_layers_with_their_shape_and_dtype(engram_model):
    seen = []
    handle = engram_model.add_hook(
        lambda ctx, point, value: seen.append((ctx.phase, ctx.start_pos, ctx.layer, point, value.dtype, value.shape)),
        points=ENGRAM_POINTS,
    )
    _run(engram_model)
    handle.remove()

    shapes = {
        "engram.in": (torch.bfloat16, (4, 1024)),
        "engram.hash": (torch.int64, (24,)),
        "engram.rows": (torch.bfloat16, (24, 64)),
        "engram.kv": (torch.bfloat16, (5120,)),
        "engram.gate": (torch.float32, (4,)),
    }
    expected = [
        (phase, start_pos, layer, name, dtype, (2, t, *rest))
        for phase, start_pos, t in [("prefill", 0, 40), ("decode", 40, 1), ("decode", 41, 1)]
        for layer in (1, 3)
        for name, (dtype, rest) in shapes.items()
    ]
    assert seen == expected
    for name, (dtype, rest) in shapes.items():
        assert (points.POINTS[name].dtype, points.shape(name, ENGRAM_CONFIG, T=40)) == (dtype, (40, *rest))
        assert points.layers(name, ENGRAM_CONFIG) == {1, 3}


@pytest.mark.long
def test_a_zero_gate_at_layer_1_passes_its_stream_through(engram_model):
    values = {}

    def record(ctx, point, value):
        if ctx.layer == 1 and ctx.phase == "prefill":
            values[point] = value

    handles = [
        engram_model.add_hook(
            lambda ctx, point, value: torch.zeros_like(value) if ctx.layer == 1 else None, ["engram.gate"]
        ),
        engram_model.add_hook(record, ["engram.in", "in"]),
    ]
    engram_model.prefill(_ids(2, 40, seed=1))
    for handle in handles:
        handle.remove()

    assert torch.equal(values["in"], values["engram.in"])


class _ConfigOnlySource:
    """The checkpoint's config, and no weights."""

    def config(self):
        return weights.config()

    def tensor(self, name):
        raise AssertionError(f"read {name}")

    def expert(self, layer, e):
        raise AssertionError(f"read expert {e} of layer {layer}")

    def engram_rows(self, layer, rows):
        raise AssertionError(f"read Engram rows of layer {layer}")


@pytest.mark.long
def test_the_checkpoints_40_layers_construct_without_reading_a_weight():
    model = Model(_ConfigOnlySource())

    assert model.n_layers == 40


# --- the real checkpoint: two layers, with Engram before layer 1


class _PeakRssAnon:
    """The peak RssAnon of this process in bytes, sampled every 0.1 s in a thread while the context is open.
    Adapted from colibri c/tools/qwenimage_ref.py rss_gb (e0db083c, Apache-2.0): anonymous memory only, since the
    mapped shards' clean pages can be dropped by the kernel."""

    def __enter__(self):
        self.peak, self._stop = 0, threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def _sample(self):
        while True:
            with open("/proc/self/status") as f:
                kb = next(int(line.split()[1]) for line in f if line.startswith("RssAnon:"))
            self.peak = max(self.peak, kb * 1024)
            if self._stop.wait(0.1):
                return


@pytest.mark.model
@pytest.mark.ram
def test_two_layers_of_the_real_checkpoint_run_engram_on_rows_read_by_range():
    tok = tokenizer.load()
    readme = tok.encode((paths.checkpoint_dir() / "inference" / "README.md").read_text())
    ids = torch.tensor([[0, *readme[:63]]])  # BOS, then 63 tokens
    seen = {"engram.hash": [], "engram.gate": [], "in": {}, "engram.in": {}}

    def record(ctx, point, value):
        if point in ("in", "engram.in"):
            seen[point][ctx.layer, ctx.start_pos] = value
        else:
            seen[point].append(value)

    with _PeakRssAnon() as rss:
        model = Model(CheckpointSource(), n_layers=2, tokenizer=tok)
        model.add_hook(record, ["engram.hash", "engram.gate", "in", "engram.in"])
        logits = model.prefill(ids, logits="all")
        assert logits.shape == (1, 64, 129280) and logits.isfinite().all()
        for _ in range(4):
            logits = model.decode(logits[:, -1:].argmax(-1))
            assert logits.shape == (1, 1, 129280) and logits.isfinite().all()

    print(f"peak RssAnon {rss.peak / 1e9:.2f} GB")
    assert len(seen["engram.hash"]) == len(seen["engram.gate"]) == 5
    assert all(h.min() >= 0 and h.max() < 384006168 for h in seen["engram.hash"])
    assert all(g.min() >= 0 and g.max() <= 1 for g in seen["engram.gate"])
    assert all(not torch.equal(seen["in"][1, pos], seen["engram.in"][1, pos]) for pos in (0, 64, 65, 66, 67))
    assert rss.peak <= 8e9  # the ~100 GB Engram table is never loaded
    assert Model(CheckpointSource()).n_layers == 40
