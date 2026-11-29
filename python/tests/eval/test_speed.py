# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval speed --fake against build/ttiom --fake-backend: a one-run and a three-run report checked by several
tests, and the decode statistics alone."""

import json

import numpy as np
import pytest

from ttiom.eval import cli, telemetry
from ttiom.eval.runs import RunError
from ttiom.eval.speed import decode_stats, run_breakdown

from .test_quality import COMMON

RESULTS = (
    "prompt_tokens prefill_tok_s decode_tok_s_median decode_ms_p10 decode_ms_p50 decode_ms_p90 decode_ms_mean "
    "decode_steps hot_share"
).split()
# final.timings.breakdown's fields per phase (docs/ENGINE-JSONL.md § stdout), as per_run[i].breakdown carries them.
COMPONENTS = (
    "device_a_ms device_b_ms device_h_ms dispatch_ms cold_ms promotion_ms engram_ms sync_ms routing_ms sampling_ms "
    "other_ms"
).split()
MISS_PATH = ("stall_ms", "demand_reads", "demand_bytes", "demand_queue_ms", "demand_read_ms")
STREAM = "stream_reads stream_bytes stream_offline_bytes stream_joins stream_stall_ms stream_span_ms".split()
PHASE_COUNTS = (
    "routed_picks hot_picks host_picks offline_picks ssd_demand_bytes ssd_promotion_bytes ssd_prefetch_bytes "
    "ssd_fill_bytes ssd_cache_bytes"
).split()
BREAKDOWN_KEYS = {
    "total_ms",
    *COMPONENTS,
    "writes",
    "readbacks",
    "replays",
    *MISS_PATH,
    "demand_offline_bytes",
    *STREAM,
    *PHASE_COUNTS,
}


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
    assert list(c["results"]) == [*RESULTS, "breakdown", "telemetry", "per_run", "cache_mark"]
    [line] = (tmp / "data" / "eval" / "history.jsonl").read_text().splitlines()
    h = json.loads(line)
    assert h["kind"] == "speed"
    assert (h["engines"], h["fake"]) == (1, True) and isinstance(h["wall_s"], int) and h["wall_s"] >= 0
    assert summary["out"] == str(out) == h["out"]
    assert h["headline"] == {k: c["results"][k] for k in ("prefill_tok_s", "decode_tok_s_median")}
    md = (out / "summary.md").read_text()
    assert "prefill tok/s" in md and "Hot share" in md and "PCIe" in md
    assert "| component | prefill ms | % | decode ms/step | % |" in md
    for name in [*COMPONENTS, "total_ms", "writes", "readbacks", "replays", *MISS_PATH]:
        assert f"| {name} |" in md, name
    assert "| stall_ms | 0.0 | |" in md  # no share of the total: it lies within cold_ms


def test_prompt_tokens_32768_reaches_the_engine_whole(engine_bin, tmp_path):
    code, out = _speed(engine_bin, tmp_path, "--prompt-tokens", "32768")
    assert code == 0
    r = json.loads((out / "summary.json").read_text())["configs"][0]["results"]
    [final] = [e for e in _events(out) if e["type"] == "final"]
    assert r["prompt_tokens"] == 32768 == final["prompt_tokens"]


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
    assert r["per_run"] == [{**{k: r[k] for k in RESULTS}, "breakdown": r["breakdown"], "telemetry": r["telemetry"]}]


def test_breakdown_from_the_final(one):
    _, out, summary = one
    r = summary["configs"][0]["results"]
    [final] = [e for e in _events(out) if e["type"] == "final"]
    bd = final["timings"]["breakdown"]
    [run] = r["per_run"]
    assert set(run["breakdown"]) == {"prefill", "decode"}
    for phase in ("prefill", "decode"):
        assert set(run["breakdown"][phase]) == BREAKDOWN_KEYS, phase
    steps = bd["decode"]["steps"]
    assert steps == 256
    for k in BREAKDOWN_KEYS:
        assert run["breakdown"]["prefill"][k] == bd["prefill"][k], k
        assert run["breakdown"]["decode"][k] == pytest.approx(bd["decode"][k] / steps, rel=1e-12), k
    assert run["breakdown"]["prefill"]["total_ms"] == final["timings"]["prefill_ms"]
    assert run["breakdown"]["decode"]["readbacks"] == pytest.approx(257 / 256)  # the fake: one per sample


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
    for phase in ("prefill", "decode"):
        assert set(r["breakdown"][phase]) == BREAKDOWN_KEYS
        for k in BREAKDOWN_KEYS:
            want = np.median([p["breakdown"][phase][k] for p in r["per_run"]])
            assert r["breakdown"][phase][k] == want, (phase, k)


def test_telemetry_per_run_and_median(three):
    _, out, summary = three
    r = summary["configs"][0]["results"]
    finals = [e for e in _events(out) if e["type"] == "final"]
    assert len(finals) == len(r["per_run"]) == 3
    for p, final in zip(r["per_run"], finals, strict=True):
        assert list(p["telemetry"]) == list(telemetry.FIELDS)
        assert p["telemetry"] == telemetry.telemetry(final)
        assert p["telemetry"]["hot_rate"] == p["hot_share"]
    assert list(r["telemetry"]) == list(telemetry.FIELDS)
    assert r["telemetry"] == telemetry.median([p["telemetry"] for p in r["per_run"]])
    md = (out / "summary.md").read_text().splitlines()
    head = md.index("| field | run 1 | run 2 | run 3 | median |")
    assert md[head - 2] == "Telemetry (per run and median):"
    columns = [(f"run {n}", p["telemetry"]) for n, p in enumerate(r["per_run"], 1)] + [("median", r["telemetry"])]
    assert md[head : head + 23] == telemetry.table(columns)
    assert "| decode_demand_read_ms_mean | n/a | n/a | n/a | n/a |" in md  # the fake makes no demand reads


def test_decode_stats_leave_out_the_first_token():
    ms = [1e6, *range(1, 257)]
    s = decode_stats(ms)
    assert s["decode_ms_p50"] == np.median(range(1, 257)) == 128.5
    assert s["decode_ms_mean"] == 128.5 and s["decode_steps"] == 256
    assert s["decode_tok_s_median"] == 1000 / 128.5


def test_decode_stats_need_257_tokens():
    with pytest.raises(RunError, match="256 tokens"):
        decode_stats([1.0] * 256)


def test_run_breakdown_leaves_out_demand_ms_p50_and_uploading():
    # A latency, not a per-step sum: not divided by the steps; null in one run and a number in another
    # would not take a median over runs[0]'s keys.
    phase = {"steps": 4, "total_ms": 8.0, "demand_read_ms": 2.0, "drives": []}
    final = {
        "timings": {
            "breakdown": {
                "prefill": {**phase, "demand_ms_p50": None, "demand_ms_p50_uploading": None},
                "decode": {**phase, "demand_ms_p50": 1.5, "demand_ms_p50_uploading": 2.5},
                "score": {**phase, "demand_ms_p50": None, "demand_ms_p50_uploading": None},
            }
        }
    }
    b = run_breakdown(final)
    assert b == {
        "prefill": {"total_ms": 8.0, "demand_read_ms": 2.0},
        "decode": {"total_ms": 2.0, "demand_read_ms": 0.5},
    }


def test_cache_mark_is_sent_and_cuts_the_prefill(engine_bin, tmp_path, one):
    code, out = _speed(engine_bin, tmp_path, "--cache-mark", "2000")
    assert code == 0
    assert json.loads((out / "summary.json").read_text())["configs"][0]["results"]["cache_mark"] == 2000
    stderr = [json.loads(line) for line in (out / "default" / "engine.stderr.jsonl").read_text().splitlines()]
    [diag] = [e for e in stderr if e.get("type") == "diag" and "cache" in e]
    assert [2000, "mark"] in diag["cache"]["points"]
    [final] = [e for e in _events(out) if e["type"] == "final"]
    [unmarked] = [e for e in _events(one[1]) if e["type"] == "final"]
    assert one[2]["configs"][0]["results"]["cache_mark"] is None
    assert final["timings"]["breakdown"]["prefill"]["steps"] > unmarked["timings"]["breakdown"]["prefill"]["steps"]


@pytest.mark.parametrize("mark", ["0", "8192"])
def test_cache_mark_outside_the_prompt_is_exit_1(engine_bin, tmp_path, mark):
    code, _ = _speed(engine_bin, tmp_path, "--cache-mark", mark)
    assert code == 1
