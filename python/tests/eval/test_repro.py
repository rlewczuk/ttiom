# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval repro --fake against build/ttiom --fake-backend, and first_difference alone."""

import json

import pytest

from ttiom.eval import cli
from ttiom.eval.repro import first_difference

from .test_quality import COMMON


@pytest.fixture(scope="module")
def run(engine_bin, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("repro")
    out = tmp / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        code = cli.main(["repro", "--fake", "--engine", str(engine_bin), "--out", str(out)])
    assert code == 0
    return tmp, out, json.loads((out / "summary.json").read_text())


def test_results_and_tokens(run):
    _, out, summary = run
    [c] = summary["configs"]
    assert c["name"] == "reproducible" and c["config"]["reproducible"] is True
    assert c["results"] == {"runs": 3, "tokens": 256, "identical": True, "first_difference": None}
    runs = json.loads((out / "reproducible" / "tokens.json").read_text())["runs"]
    assert len(runs) == 3 and all(len(r) == 256 for r in runs) and runs[0] == runs[1] == runs[2]


def test_report_tree_and_history(run):
    tmp, out, summary = run
    assert sorted(p.name for p in out.iterdir()) == ["reproducible", "summary.json", "summary.md"]
    assert sorted(p.name for p in (out / "reproducible").iterdir()) == ["engine.stderr.jsonl", "tokens.json"]
    assert set(COMMON) <= set(summary) and summary["kind"] == "repro"
    stderr = (out / "reproducible" / "engine.stderr.jsonl").read_text().splitlines()
    assert sum(json.loads(line)["type"] == "ready" for line in stderr) == 2  # engines A and B
    [line] = (tmp / "data" / "eval" / "history.jsonl").read_text().splitlines()
    h = json.loads(line)
    assert h["kind"] == "repro" and h["headline"] == {"identical": True}
    assert "identical" in (out / "summary.md").read_text()


def test_first_difference():
    a = list(range(256))
    c = list(a)
    c[17] = -1
    assert first_difference([a, list(a), c]) == [3, 17]
    assert first_difference([a, list(a), list(a)]) is None
    assert first_difference([a, a[:255], list(a)]) == [2, 255]
