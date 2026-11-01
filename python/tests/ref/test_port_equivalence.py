# SPDX-License-Identifier: Apache-2.0
import gc

import pytest
import torch

from ttiom.ref import Model, tokenizer
from ttiom.ref.testing import DeepSeekReference
from ttiom.ref.weights import CheckpointSource

from .conftest import CONFIG, ENGRAM_CONFIG

pytestmark = pytest.mark.needs("TTIOM_CHECKPOINT_DIR")


def _ids(b, t, seed=1):
    return torch.randint(0, CONFIG.vocab_size, (b, t), generator=torch.Generator().manual_seed(seed))


def test_reference_runs_model_py_with_full_logits_and_block_outputs(config_checkpoint):
    before = torch.get_default_dtype()
    ref = DeepSeekReference(config_checkpoint, CONFIG)
    logits, outs = ref.prefill(_ids(2, 20))
    step, step_outs = ref.decode(_ids(2, 1, seed=2), 20)

    assert torch.get_default_dtype() == before
    assert (logits.dtype, logits.shape) == (torch.float32, (2, 20, CONFIG.vocab_size))
    assert (step.dtype, step.shape) == (torch.float32, (2, 1, CONFIG.vocab_size))
    assert [(o.dtype, tuple(o.shape)) for o in outs] == [(torch.bfloat16, (2, 20, 4, 1024))] * 5
    assert [tuple(o.shape) for o in step_outs] == [(2, 1, 4, 1024)] * 5
    assert logits.isfinite().all() and step.isfinite().all()

    del ref
    gc.collect()
    again, _ = DeepSeekReference(config_checkpoint, CONFIG).prefill(_ids(2, 20))
    assert torch.equal(again, logits)


ENGRAM_SITES = ("engram.in", "engram.hash", "engram.rows", "engram.kv", "engram.gate", "in")


def _record_engram_sites(ref, record):
    """Calls record(layer, point, value) at the sites of model.py's Engram modules (L296-365), under REF's names:
    engram.in is Engram's input x; engram.hash the indices engram.embed gets (offsets included, as REF's); engram.rows
    embed's output; engram.kv wkv's output; `in` Engram's output, which its block takes in. The gate has no module
    site (L360 computes it inline), so torch.sigmoid is wrapped while Engram.forward runs, where its one call is the
    gate."""
    sigmoid = torch.sigmoid
    for block in ref.model.layers:
        engram = block.engram
        if engram is None:
            continue
        layer = engram.layer_id

        def gate(*args, layer=layer, **kwargs):
            out = sigmoid(*args, **kwargs)
            record(layer, "engram.gate", out)
            return out

        def forward(x, *args, layer=layer, gate=gate, original=engram.forward, **kwargs):
            record(layer, "engram.in", x)
            torch.sigmoid = gate
            try:
                out = original(x, *args, **kwargs)
            finally:
                torch.sigmoid = sigmoid
            record(layer, "in", out)
            return out

        def rows(module, args, out, layer=layer):
            record(layer, "engram.hash", args[0])
            record(layer, "engram.rows", out)

        engram.forward = forward
        engram.embed.register_forward_hook(rows)
        engram.wkv.register_forward_hook(lambda module, args, out, layer=layer: record(layer, "engram.kv", out))


def _reference_run(checkpoint, args, ids, steps, sites=None):
    """[(logits, block outputs)] of model.py for the prefill of ids and `steps` decode steps of fixed ids. `sites`, if
    given, gets the values of the Engram sites by (start_pos, layer, point)."""
    ref = DeepSeekReference(checkpoint, args, tokenizer=tokenizer.load())
    t = ids.size(1)
    start_pos = 0
    if sites is not None:

        def record(layer, point, value):
            sites[start_pos, layer, point] = value.clone()

        _record_engram_sites(ref, record)
    calls = [ref.prefill(ids)]
    for i in range(steps):
        start_pos = t + i
        calls.append(ref.decode(_ids(ids.size(0), 1, seed=100 + i), start_pos))
    del ref
    gc.collect()
    return calls


def _model_run(model, ids, steps, points=("out",)):
    """[(logits, values of `points` in firing order)] of REF for the same calls as _reference_run."""
    outs = []
    handle = model.add_hook(lambda ctx, point, value: outs.append(value), points=points)
    calls = []
    for i in range(steps + 1):
        outs.clear()
        if i == 0:
            logits = model.prefill(ids)
        else:
            logits = model.decode(_ids(ids.size(0), 1, seed=100 + i - 1))
        calls.append((logits, list(outs)))
    handle.remove()
    return calls


def _assert_bit_identical(got, expected):
    assert len(got) == len(expected)
    for call, ((logits, outs), (ref_logits, ref_outs)) in enumerate(zip(got, expected, strict=True)):
        assert len(outs) == len(ref_outs), call
        for i, (o, r) in enumerate(zip(outs, ref_outs, strict=True)):
            assert torch.equal(o, r), f"call {call}, value {i}"
        assert torch.equal(logits, ref_logits), f"call {call}, logits"


# --- the Engram config: compress ratios 0, 1 and 2, KV and index sources, candidate filtering, T > window_size,
# Engram before blocks 1 and 3

PREFILL_IDS = _ids(2, 300)
DECODE_STEPS = 8


def test_port_is_bit_identical_to_model_py(engram_checkpoint):
    expected_sites = {}
    expected = _reference_run(engram_checkpoint, ENGRAM_CONFIG, PREFILL_IDS, DECODE_STEPS, expected_sites)
    model = Model(CheckpointSource(engram_checkpoint))
    sites = {}

    def record(ctx, point, value):
        if ctx.layer in ENGRAM_CONFIG.engram_layer_ids:
            sites[ctx.start_pos, ctx.layer, point] = value

    model.add_hook(record, ENGRAM_SITES)
    got = _model_run(model, PREFILL_IDS, DECODE_STEPS)

    assert len(expected_sites) == (DECODE_STEPS + 1) * 2 * len(ENGRAM_SITES)
    assert sites.keys() == expected_sites.keys()
    for key, value in sorted(expected_sites.items(), key=lambda kv: (kv[0][0], kv[0][1], ENGRAM_SITES.index(kv[0][2]))):
        assert torch.equal(sites[key], value), key
    _assert_bit_identical(got, expected)


def test_query_chunks_give_the_bits_of_the_unchunked_run(config_checkpoint):
    source = CheckpointSource(config_checkpoint)
    points = ["out", "attn.topk"]
    whole = _model_run(Model(source), PREFILL_IDS, DECODE_STEPS, points)
    chunked = _model_run(Model(source, query_chunk=64), PREFILL_IDS, DECODE_STEPS, points)

    _assert_bit_identical(chunked, whole)
