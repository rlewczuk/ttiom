# SPDX-License-Identifier: Apache-2.0
"""Real-model checks of REF; run as scripts/device-run --ram --timeout 21600 --
uv run --project python pytest -m model -s python/tests/ref/test_real_model.py"""

import pytest
import torch

from ttiom import paths
from ttiom.ref import Model, Rounding, prompts, resources
from ttiom.ref.weights import CheckpointSource

pytestmark = [pytest.mark.model, pytest.mark.ram, pytest.mark.needs("TTIOM_CHECKPOINT_DIR")]


def test_prefill_matches_decode():
    """Epic acceptance item 6: a prefill of s2 plus the next 16 README tokens (A) against a prefill of s2 followed by
    16 teacher-forced decode steps (B), at positions 200-215. The phases differ by fp32 summation order, as in
    model.py, so the KL bounds are measured ones (max 0.172, mean 0.030); a cache bug gives KL of order 1."""
    readme = prompts.tokenize((paths.checkpoint_dir() / "inference" / "README.md").read_text(encoding="utf-8"))
    ids = [0, *readme[:215]]
    assert ids[:200] == prompts.ids("s2")
    with resources.sample() as usage:
        model = Model(CheckpointSource(), rounding=Rounding.official())
        a = model.prefill(torch.tensor([ids]), logits="all")[0, 200:216].double()
        model.prefill(torch.tensor([ids[:200]]), logits="none")
        b = torch.cat([model.decode(torch.tensor([[t]]))[0] for t in ids[200:216]]).double()
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    kl = (log_a.exp() * (log_a - log_b)).sum(-1)
    print(f"\nKL(prefill || decode) per position: {[f'{x:.3g}' for x in kl.tolist()]}")
    print(f"max KL {kl.max().item():.4g}, mean KL {kl.mean().item():.4g}; argmax {a.argmax(-1).tolist()}")
    print(usage.summary())
    assert torch.equal(a.argmax(-1), b.argmax(-1))
    assert (kl <= 0.25).all()
    assert kl.mean() <= 0.05
