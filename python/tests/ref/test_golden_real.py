# SPDX-License-Identifier: Apache-2.0
"""REF against the real model golden sets (docs/REFDATA.md § Accuracy assessment). Each test writes its report to
$TTIOM_DATA_DIR/ref/golden-check/<commit>/<mode>-<prompt>.json, then asserts the run's bounds (golden.BOUNDS).
Run one group at a time, from a clean commit (`ttiom-golden reports` publishes the directory):

    scripts/device-run --ram --timeout 129600 -- uv run --project python pytest -m model -s \
        python/tests/ref/test_golden_real.py -k per_layer|chain|forced|free
"""

import json

import pytest

from ttiom import paths
from ttiom.ref import Model, Rounding, golden
from ttiom.ref.weights import CheckpointSource

pytestmark = [pytest.mark.model, pytest.mark.ram, pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR")]


@pytest.fixture(scope="module")
def model():
    """One Model for the module: its dense weights are read once."""
    return Model(CheckpointSource(), rounding=Rounding.official())


def _run(model, prompt: str, mode: str, n_decode: int | None = None) -> dict:
    report = golden.compare(model, prompt, mode, n_decode=n_decode)
    out = paths.data_dir() / "ref" / "golden-check" / report["commit"] / f"{mode}-{prompt}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report) + "\n")
    s = report["summary"]
    untied = {n: sum(v["untied"] for v in d.values()) for n, d in report["sets"].items()}
    print(
        f"\n{mode} {prompt}: mean KL {s['mean_kl']:.3e}, max KL {s['max_kl']:.3e}, top-1 {s['top1']:.4f} over "
        f"{s['positions']} positions; untied set rows {untied}; "
        f"wall {report['wall_s']:.0f} s, peak RssAnon {report['peak_rss_anon'] / 1e9:.1f} GB; "
        f"{len(report['failures'])} failures -> {out}"
    )
    if report["failures"]:
        print({k: v for k, v in report["failures"][0].items() if k != "at_layer"})
    return report


@pytest.mark.parametrize("prompt", ["s2", "cs1"])
def test_per_layer(model, prompt):
    report = _run(model, prompt, "per-layer", n_decode=0)

    assert report["failures"] == []


@pytest.mark.parametrize("prompt", ["s2", "cs1"])
def test_chain(model, prompt):
    report = _run(model, prompt, "chain", n_decode=0)

    assert report["failures"] == []


@pytest.mark.parametrize("prompt", ["s1", "s2", "c1", "c2", "cs1", "cs2"])
def test_forced(model, prompt):
    report = _run(model, prompt, "forced")

    if ("forced", prompt) in golden.REPORTED_ONLY:  # the coding sessions: measured, not bounded (round 3)
        info = golden.golden_prompt(prompt)
        assert report["summary"]["positions"] == (info["logits_rows"] or info["n_tokens"]) + info["n_decode"]
    else:
        assert report["failures"] == []


@pytest.mark.parametrize("prompt", ["s2", "cs1"])
def test_free(model, prompt):
    report = _run(model, prompt, "free")

    info = golden.golden_prompt(prompt)
    assert report["summary"]["positions"] == (info["logits_rows"] or info["n_tokens"]) + info["n_decode"]
