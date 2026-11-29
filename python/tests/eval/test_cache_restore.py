# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval cache-restore --fake against build/ttiom --fake-backend: one 2-repeat run checked by several tests, a
--keep-cache run, and the pure helpers."""

import json
import os

import pytest

from ttiom.eval import cache_restore, cli

N = 4096


def _run(engine_bin, tmp, *extra) -> tuple[int, object, object]:
    out, d = tmp / "out", tmp / "c"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        argv = ["cache-restore", "--fake", "--engine", str(engine_bin), "--out", str(out), "--cache-dir", str(d)]
        code = cli.main([*argv, "--prompt-tokens", str(N), *extra])
    return code, out, d


@pytest.fixture(scope="module")
def two(engine_bin, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("restore2")
    code, out, d = _run(engine_bin, tmp, "--repeats", "2")
    assert code == 0
    return tmp, out, d, json.loads((out / "summary.json").read_text())


def test_one_cold_prefill_then_host_and_ssd_restores(two):
    _, _, _, summary = two
    r = summary["results"]
    assert r["cold"]["prompt_tokens"] == N and r["cold"]["prefill_tok_s"] > 0
    assert [x["tier"] for x in r["host"]] == ["host", "host"]
    assert [x["tier"] for x in r["ssd"]] == ["ssd", "ssd"]
    for x in r["host"] + r["ssd"]:
        assert x["cached_tokens"] == N and x["matched_tokens"] >= N
        assert x["wall_ms"] >= 0 and x["restore_ms"] >= 0
    assert all(x["ssd_cache_bytes"] == 0 for x in r["ssd"])  # the fake's SSD reads bypass the reader's byte counts
    assert [x["cost_ms"] for x in r["host"]] == [x["restore_ms"] for x in r["host"]]
    assert [x["cost_ms"] for x in r["ssd"]] == [x["wall_ms"] - x["tokenize_ms"] for x in r["ssd"]]


def test_engines_one_host_and_one_per_ssd_restore(two):
    _, out, _, summary = two
    ready = {}
    for name in ("host", "ssd"):
        lines = (out / name / "engine.stderr.jsonl").read_text().splitlines()
        ready[name] = sum(json.loads(line).get("type") == "ready" for line in lines)
    assert ready == {"host": 1, "ssd": 2}
    machine = {c["name"]: c["machine"] for c in summary["configs"]}
    assert len(machine["host"]["per_run"]) == 1 and len(machine["ssd"]["per_run"]) == 2
    assert {"load1", "io_full_avg60", "nvme_temp_c"} <= machine["ssd"]["per_run"][0]["start"].keys()


def test_report_fields_history_and_dir_removed(two):
    tmp, out, d, summary = two
    r = summary["results"]
    assert r["host_cost_ms_median"] == pytest.approx(sum(x["cost_ms"] for x in r["host"]) / 2)  # of two
    assert r["ssd_cost_ms_median"] == pytest.approx(sum(x["cost_ms"] for x in r["ssd"]) / 2)
    assert r["host_ok"] is (r["host_cost_ms_median"] <= 500) and r["ssd_ok"] is (r["ssd_cost_ms_median"] <= 1500)
    assert summary["cache_dir"]["path"] == str(d) and summary["cache_dir"]["mount"]
    assert summary["cache_dir"]["bytes"] > 0
    assert not d.exists()
    [line] = (tmp / "data" / "eval" / "history.jsonl").read_text().splitlines()
    h = json.loads(line)
    assert h["kind"] == "cache-restore" and h["engines"] == 3
    assert h["headline"] == {k: r[k] for k in ("host_cost_ms_median", "ssd_cost_ms_median")}
    assert "SSD median cost" in (out / "summary.md").read_text()


def test_keep_cache_keeps_the_dir(engine_bin, tmp_path):
    code, _, d = _run(engine_bin, tmp_path, "--repeats", "1", "--keep-cache")
    assert code == 0 and d.is_dir() and any(f.is_file() for f in d.rglob("*"))


def test_prompts_distinct_and_disjoint():
    p0, q, host, ssd = cache_restore.prompts(100_000, 3)
    assert len(p0) == 100_000 and p0[0] == 0 and len(q) == 1024
    assert len(host) == len(ssd) == 3 and all(len(s) == 64 for s in host + ssd)
    assert len({tuple(s) for s in host + ssd}) == 6
    with pytest.raises(ValueError):
        cache_restore.prompts(100, 1000)


def test_drive_of_names_the_mount(tmp_path):
    info = cache_restore.drive_of(tmp_path)
    assert info["path"] == str(tmp_path) and os.path.ismount(info["mount"])
