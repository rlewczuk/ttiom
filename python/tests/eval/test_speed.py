# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval speed --fake against build/ttiom --fake-backend: a one-run and a three-run report checked by several
tests, and the decode statistics alone."""

import json

import numpy as np
import pytest

from ttiom.eval import cli
from ttiom.eval.runs import RunError
from ttiom.eval.speed import decode_stats

from .test_quality import COMMON

RESULTS = (
    "prompt_tokens prefill_tok_s decode_tok_s_median decode_ms_p10 decode_ms_p50 decode_ms_p90 decode_ms_mean "
    "decode_steps hot_share"
).split()


def _speed(engine_bin, tmp, *extra) -> tuple[int, dict]:
    out = tmp / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        code = cli.main(["speed", "--fake", "--engine", str(engine_bin), "--out", str(out), *extra])
    return code, out


@pytest.fixture(scope="module")
def one(engine_bin, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("speed1")
    code, out = _speed(engine_bin, tmp)
    assert code == 0
    return tmp, out, json.loads((out / "summary.json").read_text())


@pytest.fixture(scope="module")
def three(engine_bin, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("speed3")
    code, out = _speed(engine_bin, tmp, "--runs", "3")
    assert code == 0
    return tmp, out, json.loads((out / "summary.json").read_text())


def _events(out) -> list[dict]:
    return [json.loads(line) for line in (out / "default" / "events.jsonl").read_text().splitlines()]


def test_report_tree_and_history(one):
    tmp, out, summary = one
    assert sorted(p.name for p in out.iterdir()) == ["default", "summary.json", "summary.md"]
    assert sorted(p.name for p in (out / "default").iterdir()) == ["engine.stderr.jsonl", "events.jsonl"]
    assert set(COMMON) <= set(summary) and summary["kind"] == "speed"
    [c] = summary["configs"]
    assert c["name"] == "default" and c["config"]["placement.profile.shipped_only"] is True
    assert list(c["results"]) == [*RESULTS, "per_run"]
    [line] = (tmp / "data" / "eval" / "history.jsonl").read_text().splitlines()
    h = json.loads(line)
    assert h["kind"] == "speed"
    assert h["headline"] == {k: c["results"][k] for k in ("prefill_tok_s", "decode_tok_s_median")}
    md = (out / "summary.md").read_text()
    assert "prefill tok/s" in md and "Hot share" in md and "PCIe" in md


def test_results_recomputed_from_events(one):
    _, out, summary = one
    r = summary["configs"][0]["results"]
    events = _events(out)
    tokens = [e for e in events if e["type"] == "token"]
    [final] = [e for e in events if e["type"] == "final"]
    assert len(tokens) == 257 and all(e["run"] == 1 for e in events)
    steps = np.array([e["ms"] for e in tokens[1:]])
    assert (r["prompt_tokens"], r["decode_steps"]) == (8192, 256) == (final["prompt_tokens"], len(steps))
    want = {
        "decode_ms_p10": np.percentile(steps, 10),
        "decode_ms_p50": np.median(steps),
        "decode_ms_p90": np.percentile(steps, 90),
        "decode_ms_mean": steps.mean(),
        "decode_tok_s_median": 1000 / np.median(steps),
    }
    for k, v in want.items():
        assert r[k] == pytest.approx(v, rel=0, abs=1e-9), k
    assert r["prefill_tok_s"] == final["timings"]["prefill_tok_s"]
    assert final["stats"]["routed_picks"] > 0
    assert r["hot_share"] == final["stats"]["hot_picks"] / final["stats"]["routed_picks"]
    assert r["per_run"] == [{k: r[k] for k in RESULTS}]


def test_three_runs_report_their_medians(three):
    _, out, summary = three
    r = summary["configs"][0]["results"]
    assert len(r["per_run"]) == 3
    stderr = (out / "default" / "engine.stderr.jsonl").read_text().splitlines()
    assert sum(json.loads(line)["type"] == "ready" for line in stderr) == 3  # three engines
    events = _events(out)
    assert [e["run"] for e in events if e["type"] == "final"] == [1, 2, 3]
    for k in RESULTS:
        assert r[k] == np.median([p[k] for p in r["per_run"]]), k


def test_decode_stats_leave_out_the_first_token():
    ms = [1e6, *range(1, 257)]
    s = decode_stats(ms)
    assert s["decode_ms_p50"] == np.median(range(1, 257)) == 128.5
    assert s["decode_ms_mean"] == 128.5 and s["decode_steps"] == 256
    assert s["decode_tok_s_median"] == 1000 / 128.5


def test_decode_stats_need_257_tokens():
    with pytest.raises(RunError, match="256 tokens"):
        decode_stats([1.0] * 256)
