# SPDX-License-Identifier: Apache-2.0
"""REF against the small model golden sets (refdata/model/small, docs/REFDATA.md § Accuracy assessment): `chain`
runs within the bounds, prompt parity with the real sets, and the kernel-call replay.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ref/test_golden.py's default metric and bounds
tests; ref/test_dense_testkit_expected.py."""

import pytest
import torch

from ttiom.ref import Model, golden, prompts, tokenizer
from ttiom.ref.weights import CheckpointSource

from .conftest import CachedSource

pytestmark = [pytest.mark.long, pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR")]

CONFIGS = ("noengram", "engram")
PROMPTS = [f"small/{cfg}/{p}" for cfg in CONFIGS for p in ("r0", "r1")]


@pytest.fixture(scope="module")
def tok():
    return tokenizer.load()


@pytest.fixture(scope="module")
def sources():
    """One cached source per config, shared by its prompts' runs."""
    return {
        cfg: CachedSource(CheckpointSource(golden.refdata_dir() / "model/small" / cfg / "checkpoint"))
        for cfg in CONFIGS
    }


@pytest.fixture(scope="module")
def chain(sources, tok):
    """prompt -> its chain report, run once."""
    reports = {}

    def get(prompt):
        if prompt not in reports:
            cfg = prompt.split("/")[1]
            reports[prompt] = golden.compare(Model(sources[cfg], tokenizer=tok), prompt, "chain")
        return reports[prompt]

    return get


@pytest.mark.parametrize("prompt", PROMPTS)
def test_chain_is_within_the_bounds(chain, prompt):
    report = chain(prompt)

    assert report["run"]["n_decode"] == 8 and report["summary"]["positions"] == 300 + 8
    assert len(report["points"]) == 9 and report["missing"] == []
    assert report["failures"] == [], report["failures"][:3]


@pytest.mark.parametrize("prompt", PROMPTS)
def test_chain_compares_refs_own_topk_and_picks_in_every_row(chain, prompt):
    report = chain(prompt)

    for name in golden.FORCED:
        rows = {layer: s["rows"] for layer, s in report["sets"][name].items()}
        assert rows == {str(layer): 300 + 8 for layer in range(5)}, name


def test_prompt_parity_with_the_real_sets():
    for name in prompts.NAMES:
        assert prompts.ids(name) == golden.golden_prompt(name)["ids"], name


def test_kernel_call_replay_of_a_layer_matches_the_kernel_set_bounds():
    calls = golden.replay_calls("small/noengram/r0", "prefill", 0)

    kernels = {c["kernel"] for c in calls}
    assert {"act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn", "hc_split_sinkhorn"} <= kernels
    gemm = [o for c in calls if c["kernel"].endswith("_gemm") for o in c["outputs"].values()]
    total = sum(o["elements"] for o in gemm)
    assert sum(o["identical"] * o["elements"] for o in gemm) / total >= 0.999
    for c in calls:
        if c["kernel"] == "act_quant":
            assert all(o["identical"] == 1.0 for o in c["outputs"].values()), c
    assert torch.tensor([o["rel_l2"] for c in calls for o in c["outputs"].values() if "rel_l2" in o]).max() <= 1e-3
