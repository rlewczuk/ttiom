# SPDX-License-Identifier: Apache-2.0
"""tools/server-acceptance/agent_task.py's no-harness-left check: a harness process running before the run is
named as pre-existing and not counted; one started during the run and left running fails the check. The
"harness" is a symlinked `sleep`; no harness CLI runs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "server-acceptance"))

import agent_task  # noqa: E402
from serverrun import Report  # noqa: E402


@pytest.fixture
def harness(tmp_path):
    exe = tmp_path / "fake-harness"
    exe.symlink_to(shutil.which("sleep"))
    procs: list[subprocess.Popen] = []

    def start() -> subprocess.Popen:
        p = subprocess.Popen([str(exe), "60"])
        procs.append(p)
        return p

    yield str(exe), start
    for p in procs:
        p.kill()
        p.wait()


def check(exe: str, before: set[int]) -> tuple[bool, dict]:
    report = Report(say=lambda _: None)
    ok = agent_task.harness_left_check(report, exe, before)
    return ok, report.results[0]


def test_pre_existing_harness_is_not_counted(harness):
    exe, start = harness
    p1 = start()
    before = agent_task.harness_pids(exe)
    assert p1.pid in before
    ok, r = check(exe, before)
    assert ok and r["check"] == "no-harness-left" and r["result"] == "PASS"
    assert r["detail"].startswith("none; pre-existing, not counted: ")
    assert f'"pid": {p1.pid}' in r["detail"]


def test_harness_left_by_the_run_fails(harness):
    exe, start = harness
    p1 = start()
    before = agent_task.harness_pids(exe)
    p2 = start()
    ok, r = check(exe, before)
    assert not ok and r["result"] == "FAIL"
    left, pre = r["detail"].split("; pre-existing, not counted: ")
    assert left == f'["{exe} 60"]'
    assert f'"pid": {p1.pid}' in pre and f'"pid": {p2.pid}' not in pre


def test_no_harness_running(harness):
    exe, _ = harness
    ok, r = check(exe, agent_task.harness_pids(exe))
    assert ok and r["detail"] == "none"


def test_only_processes_in_the_clone_count(harness, tmp_path):
    exe, start = harness
    before = agent_task.harness_pids(exe)
    start()  # works in the test's cwd, not in the clone
    report = Report(say=lambda _: None)
    clone = tmp_path / "clone"
    clone.mkdir()
    assert agent_task.harness_left_check(report, exe, before, clone)
    assert not agent_task.harness_left_check(report, exe, before, Path.cwd())


def test_omp_config_compacts_without_speculative_summaries():
    harness = agent_task.make_harness("omp", "local", "http://127.0.0.1:1/v1")
    config = harness.home_files[".omp/agent/config.yml"]
    assert config.count("\ncompaction:\n") == 1
    assert "\ncompaction:\n  asyncEnabled: false\n" in config
    assert any("compaction.asyncEnabled: false" in s for s in harness.settings)


def test_opencode_config_compacts_without_background_summaries():
    harness = agent_task.make_harness("opencode", "local", "http://127.0.0.1:1/v1")
    config = json.loads(harness.home_files[".config/opencode/opencode.json"])
    assert config["compaction"] == {"background": False}
    assert any("compaction.background: false" in s for s in harness.settings)
