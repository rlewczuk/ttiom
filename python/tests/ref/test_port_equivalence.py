# SPDX-License-Identifier: Apache-2.0
import gc

import pytest
import torch

from ttiom.ref import Model
from ttiom.ref.testing import DeepSeekReference
from ttiom.ref.weights import CheckpointSource

from .conftest import CONFIG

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


def _reference_run(checkpoint, args, ids, steps):
    """[(logits, block outputs)] of model.py for the prefill of ids and `steps` decode steps of fixed ids."""
    ref = DeepSeekReference(checkpoint, args)
    t = ids.size(1)
    calls = [ref.prefill(ids)]
    for i in range(steps):
        calls.append(ref.decode(_ids(ids.size(0), 1, seed=100 + i), t + i))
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


# --- the config: compress ratios 0, 1 and 2, KV and index sources, candidate filtering, T > window_size

PREFILL_IDS = _ids(2, 300)
DECODE_STEPS = 8


@pytest.fixture(scope="module")
def reference_calls(config_checkpoint):
    return _reference_run(config_checkpoint, CONFIG, PREFILL_IDS, DECODE_STEPS)


def test_port_is_bit_identical_to_model_py(config_checkpoint, reference_calls):
    got = _model_run(Model(CheckpointSource(config_checkpoint)), PREFILL_IDS, DECODE_STEPS)

    _assert_bit_identical(got, reference_calls)


def test_query_chunks_give_the_bits_of_the_unchunked_run(config_checkpoint):
    source = CheckpointSource(config_checkpoint)
    points = ["out", "attn.topk"]
    whole = _model_run(Model(source), PREFILL_IDS, DECODE_STEPS, points)
    chunked = _model_run(Model(source, query_chunk=64), PREFILL_IDS, DECODE_STEPS, points)

    _assert_bit_identical(chunked, whole)
