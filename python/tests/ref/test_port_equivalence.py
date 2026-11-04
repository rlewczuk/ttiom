# SPDX-License-Identifier: Apache-2.0
# Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ref/test_dump.py (Model's points and dumps on the
# config checkpoint), ref/test_dense_testkit_expected.py (model.hc_post and the routed sum on golden inputs).
import gc

import pytest
import torch

from ttiom.ref import Model, testing, tokenizer
from ttiom.ref.points import POINTS
from ttiom.ref.testing import NO_SITE, SITES, DeepSeekReference
from ttiom.ref.weights import CheckpointSource

from .conftest import CONFIG, ENGRAM_CONFIG

pytestmark = [pytest.mark.long, pytest.mark.needs("TTIOM_CHECKPOINT_DIR")]

_SIGMOID = torch.sigmoid


def _ids(b, t, seed=1):
    return torch.randint(0, CONFIG.vocab_size, (b, t), generator=torch.Generator().manual_seed(seed))


def test_reference_runs_model_py_with_full_logits_and_block_outputs(config_checkpoint):
    before = torch.get_default_dtype()
    ref = DeepSeekReference(config_checkpoint, CONFIG)
    with pytest.raises(ValueError, match="attn.stream has no model.py site: hc_post"):
        ref.points(["attn.stream"])
    with pytest.raises(ValueError, match="unknown point"):
        ref.points(["attn.nothing"])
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


def _reference_points(checkpoint, args, ids, steps, names):
    """model.py's logits of the prefill of ids and `steps` decode steps of fixed ids, and its values of `names` by
    (start_pos, layer, point)."""
    ref = DeepSeekReference(checkpoint, args, tokenizer=tokenizer.load())
    points = ref.points(names)
    t = ids.size(1)
    logits = [ref.prefill(ids)[0]]
    logits += [ref.decode(_ids(ids.size(0), 1, seed=100 + i), t + i)[0] for i in range(steps)]
    del ref
    gc.collect()
    return logits, points


def _model_points(model, ids, steps, names, before=None):
    """REF's logits and values of `names` by (start_pos, layer, point) in firing order, for the calls of
    _reference_points. `before`, if given, is a hook registered ahead of the recording one."""
    points = {}

    def record(ctx, point, value):
        # model.py's indexer.score site is select_candidate_blocks's input, which only the candidate source calls
        if point != "indexer.score" or ctx.layer == model.args.candidate_source_layer:
            points[ctx.start_pos, ctx.layer, point] = value.clone()

    handles = [] if before is None else [model.add_hook(before, names)]
    handles.append(model.add_hook(record, names))
    logits = [model.prefill(ids)] + [model.decode(_ids(ids.size(0), 1, seed=100 + i)) for i in range(steps)]
    for h in handles:
        h.remove()
    return logits, points


def _first_mismatch(got, expected):
    """The first key of got, in firing order, that expected lacks or holds other bits for, else the first key of
    expected that got lacks; None when they agree."""
    for key, value in got.items():
        other = expected.get(key)
        if other is None or other.dtype != value.dtype or other.shape != value.shape or not torch.equal(other, value):
            return key
    return next((key for key in expected if key not in got), None)


def _model_run(model, ids, steps, points=("out",)):
    """[(logits, values of `points` in firing order)] of REF for the same calls as _reference_points."""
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


@pytest.fixture(scope="module")
def reference(engram_checkpoint):
    """model.py's logits and SITES points for the port-equivalence calls, shared by the tests that compare with it."""
    return _reference_points(engram_checkpoint, ENGRAM_CONFIG, PREFILL_IDS, DECODE_STEPS, SITES)


def test_port_is_bit_identical_to_model_py(engram_checkpoint, reference):
    ref_logits, expected = reference
    logits, got = _model_points(Model(CheckpointSource(engram_checkpoint)), PREFILL_IDS, DECODE_STEPS, SITES)

    assert {name for _, _, name in got} == SITES.keys()
    assert _first_mismatch(got, expected) is None
    for call, (a, b) in enumerate(zip(logits, ref_logits, strict=True)):
        assert torch.equal(a, b), f"call {call}, logits"


def test_mutation_guard_a_one_ulp_change_of_attn_out_is_the_first_mismatch(engram_checkpoint, reference):
    def perturb(ctx, point, value):
        if (ctx.start_pos, ctx.layer, point) != (0, 2, "attn.out"):
            return None
        value = value.clone()
        value.view(torch.int16)[0, 0, 0] += 1  # one bf16 ulp
        return value

    model = Model(CheckpointSource(engram_checkpoint))
    _, got = _model_points(model, PREFILL_IDS, DECODE_STEPS, SITES, before=perturb)

    assert _first_mismatch(got, reference[1]) == (0, 2, "attn.out")


def test_every_point_has_a_site_or_a_reason():
    assert SITES.keys().isdisjoint(NO_SITE)
    assert SITES.keys() | NO_SITE.keys() == POINTS.keys()
    assert NO_SITE.keys() == {
        "attn.stream",  # hc_post's result inside Block.forward: no module, kernel or module-level function boundary
        "router.scores",  # inside Gate.forward: no boundary
        "routed.out",  # inside MoE.forward, before the shared expert is added: no boundary
        "indexer.weights",  # weights_proj's output lacks the scale model.py L556 applies inline
    }
    # and indexer.score at the index sources other than the candidate source: model.py's site is
    # select_candidate_blocks's input, which only the candidate source calls (_model_points drops REF's others)
    assert "candidate source only" in SITES["indexer.score"]


def test_recording_leaves_model_py_unwrapped(reference):
    model_py = testing._model_py()
    for name in ("act_quant", "fp4_act_quant", "sparse_attn", "hc_split_sinkhorn", "select_candidate_blocks"):
        assert getattr(model_py, name).__module__ != testing.__name__, name
    assert torch.sigmoid is _SIGMOID


def test_query_chunks_give_the_bits_of_the_unchunked_run(config_checkpoint):
    source = CheckpointSource(config_checkpoint)
    points = ["out", "attn.topk"]
    whole = _model_run(Model(source), PREFILL_IDS, DECODE_STEPS, points)
    chunked = _model_run(Model(source, query_chunk=64), PREFILL_IDS, DECODE_STEPS, points)

    _assert_bit_identical(chunked, whole)
