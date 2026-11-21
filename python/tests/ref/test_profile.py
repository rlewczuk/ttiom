# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref profile trace, build, compare and all (002-ENGINE/PROFILE/PIPELINE)."""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import traceback
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from ttiom.ref import calibration, cli, usage_profile
from ttiom.ref import traces as traces_mod
from ttiom.ref.profile import build, compare, golden, plan, tracing

from . import fake_golden


def write_set(root, lengths, *, decode=None, categories=None, name="test-calibration"):
    """A synthetic Calibration Set in root: document i has lengths[i] ids (i * 1000 + position, mod 129280) and
    decode[i] spans (default none); calibration.json has name and ids_sha256."""
    root.mkdir(parents=True, exist_ok=True)
    decode = decode or {}
    categories = categories or {}
    ids, lines, offset = [], [], 0
    for i, n in enumerate(lengths):
        ids.append((np.arange(n, dtype=np.int64) + i * 1000) % 129_280)
        doc = {
            "index": i,
            "category": categories.get(i, "code" if i % 2 == 0 else "chat"),
            "dataset": "synthetic",
            "row": f"rows.jsonl:{i}",
            "offset": offset,
            "tokens": n,
            "decode": [list(s) for s in decode.get(i, [])],
        }
        lines.append(json.dumps(doc))
        offset += n
    data = np.concatenate(ids).astype("<u4").tobytes() if ids else b""
    (root / "ids.u32").write_bytes(data)
    (root / "documents.jsonl").write_text("".join(line + "\n" for line in lines))
    cal = {"name": name, "ids_sha256": hashlib.sha256(data).hexdigest(), "tokens": offset}
    (root / "calibration.json").write_text(json.dumps(cal))
    return root


def _plan(root, **kw):
    cal = json.loads((root / "calibration.json").read_text())
    return plan.make_plan(calibration.load(root), plan.options(cal, **kw))


def _sessions(p):
    return [[d.session for d in batch] for batch in p.batches]


# plan


def test_plan_batches_whole_documents_in_index_order(tmp_path):
    root = write_set(tmp_path / "cal", [300, 400, 200, 900, 200, 100, 50])
    p = _plan(root, batch_tokens=1000)
    # 300+400+200 = 900; 900 (+200 > 1000); 200+100+50
    assert _sessions(p) == [[0, 1, 2], [3], [4, 5, 6]]
    assert all(sum(d.tokens for d in b) <= 1000 for b in p.batches)


def test_plan_puts_a_document_over_batch_tokens_alone(tmp_path):
    root = write_set(tmp_path / "cal", [300, 1500, 200, 200])
    assert _sessions(_plan(root, batch_tokens=1000)) == [[0], [1], [2, 3]]


def test_plan_covers_every_document_exactly_once(tmp_path):
    lengths = [int(x) for x in np.random.default_rng(1).integers(1, 3000, 200)]
    root = write_set(tmp_path / "cal", lengths)
    p = _plan(root, batch_tokens=4000)
    assert [d.session for b in p.batches for d in b] == list(range(200))
    for b in p.batches:
        assert len(b) == 1 or sum(d.tokens for d in b) <= 4000


def test_plan_refuses_a_document_of_24577_tokens(tmp_path):
    root = write_set(tmp_path / "cal", [100, 24_577])
    with pytest.raises(plan.PlanError, match="document 1.*24577 tokens"):
        _plan(root)
    write_set(tmp_path / "ok", [100, 24_576])
    assert _sessions(_plan(tmp_path / "ok")) == [[0], [1]]


def test_plan_writes_batch_files_and_index(tmp_path):
    root = write_set(tmp_path / "cal", [3, 2, 4], decode={1: [(0, 1)]}, categories={2: "math"})
    p = _plan(root, batch_tokens=5, layers=4)
    traces = tmp_path / "traces"
    plan.write_plan(traces, p)
    assert sorted(x.name for x in (traces / "batches").iterdir()) == ["0000.json", "0001.json"]
    b0 = json.loads((traces / "batches/0000.json").read_text())
    assert b0 == {
        "batch": 0,
        "layers": 4,
        "documents": [
            {"session": 0, "ids": [0, 1, 2], "decode": []},
            {"session": 1, "ids": [1000, 1001], "decode": [[0, 1]]},
        ],
    }
    index = json.loads((traces / "index.json").read_text())
    assert index["files"] == {
        "0000.trace": [
            {"session": 0, "document": 0, "category": "code", "tokens": 3},
            {"session": 1, "document": 1, "category": "chat", "tokens": 2},
        ],
        "0001.trace": [{"session": 2, "document": 2, "category": "math", "tokens": 4}],
    }
    options = index["options"]
    assert options["source"] == "golden" and options["layers"] == 4 and options["limit_tokens"] is None
    assert options["batch_tokens"] == 5 and options["batch_tokens_from"] == "option"
    assert options["ids_sha256"] == json.loads((root / "calibration.json").read_text())["ids_sha256"]
    assert options["calibration"] == "test-calibration"


def test_default_batch_tokens_and_its_rule_are_in_the_options(tmp_path):
    root = write_set(tmp_path / "cal", [10])
    options = _plan(root).options
    assert options["batch_tokens"] == 20_000 and options["batch_tokens_from"] == "default"
    assert options["fixed_s"] == 100 and options["tokens_per_s"] == 100 and "300" in options["batch_rule"]
    assert options["layers"] == 40


def test_limit_tokens_cuts_the_last_document_and_clips_its_spans(tmp_path):
    root = write_set(tmp_path / "cal", [400, 500, 300], decode={1: [(10, 50), (100, 200), (250, 400)]})
    p = _plan(root, limit_tokens=600, batch_tokens=1000)
    docs = [d for b in p.batches for d in b]
    assert [(d.session, d.tokens) for d in docs] == [(0, 400), (1, 200)]
    assert docs[1].decode == ((10, 50), (100, 200)) and docs[1].cut_from == 500
    assert list(docs[1].ids) == list(range(1000, 1200))
    traces = tmp_path / "traces"
    plan.write_plan(traces, p)
    entries = json.loads((traces / "index.json").read_text())["files"]["0000.trace"]
    assert entries[1] == {"session": 1, "document": 1, "category": "chat", "tokens": 200, "cut_from": 500}
    assert json.loads((traces / "batches/0000.json").read_text())["documents"][1]["decode"] == [[10, 50], [100, 200]]


def test_limit_tokens_drops_a_span_the_cut_empties(tmp_path):
    root = write_set(tmp_path / "cal", [100, 100], decode={1: [(10, 20), (50, 60)]})
    doc = _plan(root, limit_tokens=150).batches[0][1]
    assert doc.decode == ((10, 20),)


def test_limit_tokens_plan_is_identical_on_two_runs_and_holds_at_most_n_tokens(tmp_path):
    lengths = [int(x) for x in np.random.default_rng(2).integers(1, 3000, 50)]
    root = write_set(tmp_path / "cal", lengths)
    for name in ("a", "b"):
        plan.write_plan(tmp_path / name, _plan(root, limit_tokens=20_000, batch_tokens=7000, layers=4))
    a, b = tmp_path / "a", tmp_path / "b"
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert all((a / f).read_bytes() == (b / f).read_bytes() for f in files)
    index = json.loads((a / "index.json").read_text())
    batches = {f"{p.stem}.trace": json.loads(p.read_text()) for p in (a / "batches").glob("*.json")}
    assert sum(e["tokens"] for es in index["files"].values() for e in es) == 20_000
    for name, entries in index["files"].items():
        docs = batches[name]["documents"]
        assert [e["session"] for e in entries] == [d["session"] for d in docs]
        assert [e["tokens"] for e in entries] == [len(d["ids"]) for d in docs]
        assert [e["category"] for e in entries] == ["code" if d["session"] % 2 == 0 else "chat" for d in docs]


def _tree(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def test_the_same_options_pass_and_keep_the_plan(tmp_path):
    root = write_set(tmp_path / "cal", [300, 400])
    traces = tmp_path / "traces"
    plan.write_plan(traces, _plan(root))
    before = _tree(traces)
    plan.check_options(traces, _plan(root).options)
    plan.write_plan(traces, _plan(root))
    assert _tree(traces) == before
    assert plan.planned(traces) == [(0, 700)]


def test_plan_leftovers_without_index_are_replaced(tmp_path):
    root = write_set(tmp_path / "cal", [300, 400])
    traces = tmp_path / "traces"
    (traces / "batches.tmp").mkdir(parents=True)
    (traces / "batches.tmp/0007.json").write_text("{}")
    (traces / "batches").mkdir()
    (traces / "batches/0009.json").write_text("{}")
    (traces / "index.json.tmp").write_text("{}")
    plan.write_plan(traces, _plan(root))
    assert sorted(p.name for p in traces.iterdir()) == ["batches", "index.json"]
    assert [p.name for p in (traces / "batches").iterdir()] == ["0000.json"]


# the batch runner, with the fake golden

FAKE = [sys.executable, str(Path(__file__).with_name("fake_golden.py"))]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The fake golden's control (a dict: edit it, then call .save()) and its log; locks in tmp_path/locks."""
    locks = tmp_path / "locks"
    locks.mkdir()
    control = Control(tmp_path / "fake.json", lock_dir=str(locks), log=str(tmp_path / "fake.jsonl"))
    control.save()
    monkeypatch.setenv("FAKE_GOLDEN", str(control.path))
    monkeypatch.setenv("TTIOM_LOCK_DIR", str(locks))
    monkeypatch.delenv("TTIOM_LOCKS_HELD", raising=False)
    return control


class Control(dict):
    def __init__(self, path, **kw):
        super().__init__(kw)
        self.path = path

    def save(self):
        self.path.write_text(json.dumps(self))

    def calls(self):
        log = Path(self["log"])
        lines = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return [c for c in lines if "child" not in c]

    def children(self):
        log = Path(self["log"])
        lines = log.read_text().splitlines() if log.exists() else []
        return [json.loads(line)["child"] for line in lines if '"child"' in line]


def _one_batch(tmp_path, lengths=(5, 7), layers=4):
    root = write_set(tmp_path / "cal", list(lengths))
    traces = tmp_path / "traces"
    plan.write_plan(traces, _plan(root, layers=layers, batch_tokens=1000, limit_tokens=sum(lengths)))
    return traces


def test_batch_command_takes_ram_then_gpu_then_the_timeout(tmp_path):
    argv = golden.batch_command(
        ["G"], tmp_path, Path("b/0003.json"), Path("0003.trace"), 4, lock_wait_s=600, timeout_s=900, kill_after_s=30
    )
    ram, gpu = str(tmp_path / "ram.lock"), str(tmp_path / "gpu.lock")
    assert argv == [
        *("flock", "-E", "75", "-w", "600", ram),
        *("flock", "-E", "75", "-w", "600", gpu),
        *("timeout", "-k", "30", "900"),
        *("G", "trace", "--batch", "b/0003.json", "--out", "0003.trace", "--layers", "4"),
    ]


def _run(traces, fake, **kw):
    argv = golden.batch_command(
        FAKE,
        Path(fake["lock_dir"]),
        traces / "batches/0000.json",
        traces / "0000.trace",
        4,
        lock_wait_s=kw.pop("lock_wait_s", 600),
        timeout_s=kw.pop("timeout_s", 900),
        kill_after_s=5,
    )
    return golden.run_batch(argv, "0000", kill_after_s=5, **kw)


def test_run_batch_runs_the_fake_under_both_locks(tmp_path, fake):
    traces = _one_batch(tmp_path)
    _run(traces, fake, log=lambda s: None)
    assert [c["locks"] for c in fake.calls()] == [[True, True]]
    assert (traces / "0000.trace").is_file() and (traces / "0000.json").is_file()
    assert [h["session"] for kind, h, *_ in traces_mod.read_trace(traces / "0000.trace") if h["layer"] == 0] == [0, 1]


def test_run_batch_retries_a_busy_lock(tmp_path, fake):
    traces = _one_batch(tmp_path)
    holder = subprocess.Popen(["flock", str(Path(fake["lock_dir"]) / "ram.lock"), "sleep", "2.5"])
    try:
        while _free(Path(fake["lock_dir"]))[0]:
            time.sleep(0.02)
        lines = []
        _run(traces, fake, lock_wait_s=1, log=lines.append)
    finally:
        holder.wait()
    assert any("exit 75" in line for line in lines)
    assert len(fake.calls()) == 1 and (traces / "0000.trace").is_file()


def test_run_batch_over_its_timeout_fails_naming_the_batch(tmp_path, fake):
    traces = _one_batch(tmp_path)
    fake["sleep"] = {"0": 30}
    fake.save()
    start = time.monotonic()
    with pytest.raises(golden.RunError, match="batch 0000.*124"):
        _run(traces, fake, timeout_s=1, log=lambda s: None)
    assert time.monotonic() - start < 15


# trace --source golden: the loop, locks and resume


def _free(lock_dir):
    return [
        subprocess.run(["flock", "-n", str(lock_dir / f"{x}.lock"), "true"]).returncode == 0 for x in ("ram", "gpu")
    ]


def _trace(tmp_path, fake=None, *, log=None, **kw):
    kw.setdefault("calibration_dir", tmp_path / "cal")
    kw.setdefault("golden_cmd", FAKE)
    kw.setdefault("kill_after_s", 5)
    lines = [] if log is None else log
    tracing.trace(log=lines.append if log is None else log.append, **kw)
    return lines


def _three(tmp_path):
    write_set(tmp_path / "cal", [400, 300, 500, 200, 450])
    return {"layers": 4, "limit_tokens": 1850, "batch_tokens": 700, "traces": tmp_path / "traces"}


def test_trace_runs_each_batch_under_its_own_locks_and_frees_them_between(tmp_path, fake):
    opts = _three(tmp_path)
    lock_dir = Path(fake["lock_dir"])
    free = []
    tracing.trace(calibration_dir=tmp_path / "cal", golden_cmd=FAKE, log=lambda s: free.append(_free(lock_dir)), **opts)
    calls = fake.calls()
    assert [c["batch"] for c in calls] == [0, 1, 2] and len({c["pid"] for c in calls}) == 3
    assert all(c["locks"] == [True, True] for c in calls)
    assert free and all(f == [True, True] for f in free)
    for n in range(3):
        assert (opts["traces"] / f"{n:04d}.trace").is_file() and (opts["traces"] / f"{n:04d}.json").is_file()


def test_trace_logs_each_batch_and_the_projection(tmp_path, fake):
    lines = _trace(tmp_path, **_three(tmp_path))
    assert any(re.search(r"batch 0000: 700 tokens, lock wait [\d.]+ s.*wall [\d.]+ s", s) for s in lines)
    assert any(re.search(r"tok/s.*2 batches left.*projected", s) for s in lines)


@pytest.mark.parametrize("held", ["ram", "gpu", "device,ram"])
def test_trace_golden_refuses_under_an_outer_lock(tmp_path, fake, monkeypatch, held):
    monkeypatch.setenv("TTIOM_LOCKS_HELD", held)
    opts = _three(tmp_path)
    with pytest.raises(ValueError, match="TTIOM_LOCKS_HELD"):
        _trace(tmp_path, **opts)
    assert not opts["traces"].exists() and fake.calls() == []


def test_trace_resume_skips_complete_batches_and_reruns_a_trace_without_its_sidecar(tmp_path, fake):
    opts = _three(tmp_path)
    _trace(tmp_path, **opts)
    traces = opts["traces"]
    before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")}
    (traces / "0001.json").unlink()
    (traces / "0002.trace").unlink()
    Path(fake["log"]).unlink()
    _trace(tmp_path, **opts)
    assert [c["batch"] for c in fake.calls()] == [1, 2]
    assert {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")} == before
    assert all((traces / f"{n:04d}.{x}").is_file() for n in (1, 2) for x in ("trace", "json"))


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ({"batch_tokens": 999}, "batch_tokens"),
        ({"layers": 3}, "layers"),
        ({"limit_tokens": 2000}, "limit_tokens"),
        ({"source": "ref"}, "source"),
        ({}, "ids_sha256"),
    ],
)
def test_a_second_run_with_changed_options_refuses_and_changes_no_file(tmp_path, fake, change, key):
    opts = _three(tmp_path)
    _trace(tmp_path, **opts)
    before = _tree(opts["traces"])
    if key == "ids_sha256":
        write_set(tmp_path / "cal", [400, 300, 500, 200, 451])
    with pytest.raises(plan.PlanError, match=key):
        _trace(tmp_path, **(opts | change))
    assert _tree(opts["traces"]) == before
    assert [c["batch"] for c in fake.calls()] == [0, 1, 2]


def test_trace_a_failed_batch_stops_the_run_naming_it(tmp_path, fake):
    fake["exit"] = {"1": 3}
    fake.save()
    with pytest.raises(golden.RunError, match="batch 0001.*exited 3.*out of memory"):
        _trace(tmp_path, **_three(tmp_path))
    assert [c["batch"] for c in fake.calls()] == [0, 1]


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def _in_session(sid):
    return [
        int(p.parent.name)
        for p in Path("/proc").glob("[0-9]*/stat")
        if _alive(p.parent.name) and int(p.read_text().rpartition(")")[2].split()[3]) == sid
    ]


class _Forked:
    """A forked child, with the Popen calls the signal test makes."""

    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        if self.returncode is None:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.returncode = os.waitstatus_to_exitcode(status)
        return self.returncode

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"forked driver {self.pid}", timeout)
            time.sleep(0.02)
        return self.returncode

    def send_signal(self, sig):
        os.kill(self.pid, sig)

    def kill(self):
        self.send_signal(signal.SIGKILL)


def _fork_driver(kw, err=None):
    """tracing.trace(**kw) in a child forked from this process, so it does not import torch again (~0.65 s quiet, 2-4
    s under load or cold, in a fresh interpreter): its own process and main thread, golden.signals() as in the CLI,
    exit 128 + signum on a signal, 0 on return, 70 on any other error (traceback to err). Stdout and stderr go to
    err, or are dropped (python/tests/convert/forked.py fork_cli does the same for ttiom-convert)."""
    # The idle BLAS and OpenMP pools of this process make Python warn; the child never enters them.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "This process .* is multi-threaded", DeprecationWarning)
        pid = os.fork()
    if pid:
        return _Forked(pid)
    code = 70
    try:
        target = os.open(err or os.devnull, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        for fd in (1, 2):
            os.dup2(target, fd)
        os.close(target)
        sys.stdout, sys.stderr = open(1, "w", closefd=False), open(2, "w", closefd=False)
        try:
            tracing.trace(**kw)
            code = 0
        except golden.Signalled as e:
            code = 128 + e.signum
    except BaseException:
        with contextlib.suppress(BaseException):
            traceback.print_exc()
    finally:
        with contextlib.suppress(BaseException):
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(code)  # never back into pytest


def _wait_for_child(driver, fake, err, timeout=90):
    """Wait until the fake logs a child (batch 1 started). If the driver exits first or the deadline passes, stop
    the driver (its signal handler kills the batch session) and fail with its exit status, stderr tail, the fake's
    log and the elapsed time."""
    start = time.monotonic()
    while not fake.children() and driver.poll() is None and time.monotonic() - start < timeout:
        time.sleep(0.05)
    if fake.children():
        return
    elapsed = time.monotonic() - start
    rc = driver.poll()
    if rc is None:
        driver.send_signal(signal.SIGTERM)
        try:
            driver.wait(45)
        except subprocess.TimeoutExpired:
            driver.kill()
            driver.wait()
    log = Path(fake["log"])
    pytest.fail(
        f"batch 1 never started after {elapsed:.1f} s; driver "
        + ("still running (stopped now)" if rc is None else f"exited {rc}")
        + f"\n--- driver stderr (tail) ---\n{err.read_text()[-2000:] if err.exists() else '(none)'}"
        + f"\n--- fake log ---\n{log.read_text() if log.exists() else '(none)'}"
    )


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_during_batch_1_of_3_kills_its_processes_and_a_restart_completes_the_run(tmp_path, fake, signum):
    opts = _three(tmp_path)
    fake["sleep"] = {"1": 60}
    fake.save()
    kw = opts | {"calibration_dir": tmp_path / "cal", "golden_cmd": FAKE, "kill_after_s": 5}
    err = tmp_path / "driver.err"
    driver = _fork_driver(kw, err)
    _wait_for_child(driver, fake, err)
    traces = opts["traces"]
    before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")}
    driver.send_signal(signum)
    assert driver.wait(45) == 128 + signum
    calls = fake.calls()
    assert [c["batch"] for c in calls] == [0, 1]
    assert not _in_session(calls[1]["sid"])
    assert not any(_alive(pid) for pid in [calls[1]["pid"], *fake.children()])
    assert (traces / "0001.trace.tmp").exists() and not (traces / "0001.trace").exists()

    fake["sleep"] = {}
    fake.save()
    _trace(tmp_path, **opts)
    assert [c["batch"] for c in fake.calls()] == [0, 1, 1, 2]
    assert {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in traces.glob("0000.*")} == before
    assert not list(traces.glob("*.tmp"))
    assert all((traces / f"{n:04d}.{x}").is_file() for n in (1, 2) for x in ("trace", "json"))


# staging and --finish


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    return data


def _finishes(fake):
    return [c["argv"] for c in fake.calls() if "--finish" in c["argv"]]


def test_a_full_run_stages_and_finishes_once_after_the_last_batch(tmp_path, fake, data_dir):
    write_set(tmp_path / "cal", [400, 300, 500])
    final = _trace_result(tmp_path, batch_tokens=700)
    staging = data_dir / "staging/traces/calibration"
    calls = fake.calls()
    assert [c.get("batch") for c in calls] == [0, 1, None]
    assert calls[-1]["argv"] == ["trace", "--finish", str(staging), "--set", "traces/calibration"]
    assert all(c["argv"][c["argv"].index("--out") + 1].startswith(str(staging)) for c in calls[:-1])
    assert all(c["argv"][-2:] == ["--layers", "40"] for c in calls[:-1])
    assert (staging / "index.json").is_file() and final == data_dir / "refdata/traces/calibration"


def _trace_result(tmp_path, **kw):
    kw.setdefault("calibration_dir", tmp_path / "cal")
    kw.setdefault("golden_cmd", FAKE)
    return tracing.trace(log=lambda s: None, **kw)


@pytest.mark.parametrize("kw", [{"layers": 4}, {"limit_tokens": 500}, {"layers": 40, "limit_tokens": 10_000}])
def test_fast_runs_need_traces_and_never_finish(tmp_path, fake, data_dir, kw):
    write_set(tmp_path / "cal", [400, 300])
    with pytest.raises(ValueError, match="need --traces"):
        _trace_result(tmp_path, **kw)
    _trace_result(tmp_path, traces=tmp_path / "t", **kw)
    assert fake.calls() and _finishes(fake) == []
    assert not (data_dir / "staging").exists()


def test_source_ref_needs_traces(tmp_path, fake, data_dir):
    write_set(tmp_path / "cal", [400])
    with pytest.raises(ValueError, match="need --traces"):
        _trace_result(tmp_path, source="ref")


def test_the_full_run_refuses_traces(tmp_path, fake, data_dir):
    write_set(tmp_path / "cal", [400])
    with pytest.raises(ValueError, match="takes no --traces"):
        _trace_result(tmp_path, traces=tmp_path / "t")
    assert fake.calls() == [] and not (tmp_path / "t").exists()


def test_traces_inside_refdata_are_refused(tmp_path, fake, data_dir):
    write_set(tmp_path / "cal", [400])
    with pytest.raises(ValueError, match="refdata"):
        _trace_result(tmp_path, layers=4, traces=data_dir / "refdata/traces/fast")
    assert not (data_dir / "refdata").exists()


def test_a_finished_dataset_is_reported_done_and_not_touched(tmp_path, fake, data_dir):
    write_set(tmp_path / "cal", [400])
    final = data_dir / "refdata/traces/calibration"
    final.mkdir(parents=True)
    (final / "manifest.json").write_text("{}")
    final.chmod(0o555)
    try:
        lines = []
        tracing.trace(calibration_dir=tmp_path / "cal", golden_cmd=FAKE, log=lines.append)
    finally:
        final.chmod(0o755)
    assert fake.calls() == [] and any("finished" in s for s in lines)
    assert not (data_dir / "staging").exists()


def test_an_interrupted_finish_is_completed(tmp_path, fake, data_dir):
    write_set(tmp_path / "cal", [400])
    final = data_dir / "refdata/traces/calibration"
    final.mkdir(parents=True)
    (final / "manifest.json").write_text("{}")
    _trace_result(tmp_path)
    assert _finishes(fake) == [
        ["trace", "--finish", str(data_dir / "staging/traces/calibration"), "--set", "traces/calibration"]
    ]


# trace --source ref, with a fake Model


class FakeModel:
    """Fires router.picks then router.weights per layer, as [1, T, 6] tensors from fake_golden.picks; records each
    layer's experts as run after the hooks return. Picks of layer 1 come out of rank order, to check they are kept."""

    def __init__(self, n_layers):
        self.n_layers, self.hooks, self.ran, self.prefills = n_layers, [], [], []

    def add_hook(self, fn, points):
        entry = (fn, set(points))
        self.hooks.append(entry)
        return types.SimpleNamespace(remove=lambda: self.hooks.remove(entry))

    def prefill(self, ids, logits="all"):
        assert logits == "none" and ids.shape[0] == 1
        self.prefills.append(ids.shape[1])
        for layer in range(self.n_layers):
            e, w = fake_golden.picks(ids[0].numpy(), layer)
            values = {
                "router.picks": torch.from_numpy(e.astype(np.int64))[None],
                "router.weights": torch.from_numpy(w)[None],
            }
            for point, value in values.items():
                ctx = types.SimpleNamespace(layer=layer, phase="prefill", start_pos=0)
                for fn, points in list(self.hooks):
                    if point in points:
                        fn(ctx, point, value)
            self.ran.append(layer)


def _decoded(path):
    return [
        (h["session"], h["phase"], h["pos"], h["layer"], e.tolist(), w.tolist())
        for kind, h, e, w, *_ in traces_mod.read_trace(path)
    ]


def test_trace_ref_writes_the_hooks_picks_and_stops_after_the_last_layer(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_LOCKS_HELD", "ram")
    monkeypatch.setattr(torch, "set_num_threads", lambda n: monkeypatch.setattr(torch, "get_num_threads", lambda: n))
    write_set(tmp_path / "cal", [5, 7, 4], decode={1: [(2, 5)]})
    models = []

    def factory(layers):
        models.append(FakeModel(6))
        return models[-1]

    traces = tmp_path / "t"
    out = _trace_result(
        tmp_path,
        source="ref",
        layers=4,
        batch_tokens=12,
        traces=traces,
        model_factory=factory,
        threads=2,
        golden_cmd=["false"],
    )
    assert out == traces and len(models) == 1 and models[0].prefills == [5, 7, 4]
    assert max(models[0].ran) == 2, "layer 3's experts ran"
    want = tmp_path / "want.trace"
    with traces_mod.TraceWriter(want, 4) as w:
        for session, n, spans in ((0, 5, []), (1, 7, [(2, 5)])):
            e, g = zip(*(fake_golden.picks(np.arange(n) + session * 1000, layer) for layer in range(4)), strict=True)
            w.document(session, e, g, spans)
    assert _decoded(traces / "0000.trace") == _decoded(want)
    sidecar = json.loads((traces / "0000.json").read_text())
    assert sidecar["tokens"] == 12 and sidecar["threads"] == 2 and len(sidecar["commit"]) >= 7
    assert {"wall_s", "tokens_per_s"} <= sidecar.keys()
    assert sorted(p.name for p in traces.iterdir()) == [
        "0000.json",
        "0000.trace",
        "0001.json",
        "0001.trace",
        "batches",
        "index.json",
    ]


def test_trace_ref_resumes_without_building_a_model_for_complete_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_LOCKS_HELD", "ram")
    write_set(tmp_path / "cal", [5, 7])
    models = []

    def factory(layers):
        models.append(FakeModel(layers))
        return models[-1]

    kw = {"source": "ref", "layers": 2, "batch_tokens": 6, "traces": tmp_path / "t", "model_factory": factory}
    _trace_result(tmp_path, **kw)
    (tmp_path / "t/0001.json").unlink()
    (tmp_path / "t/0000.trace.tmp").write_bytes(b"junk")
    _trace_result(tmp_path, **kw)
    assert [m.prefills for m in models] == [[5, 7], [7]]
    assert not list((tmp_path / "t").glob("*.tmp"))


@pytest.mark.parametrize("held", ["", "device", "gpu"])
def test_trace_ref_refuses_without_the_ram_lock(tmp_path, monkeypatch, held):
    monkeypatch.setenv("TTIOM_LOCKS_HELD", held)
    write_set(tmp_path / "cal", [5])
    with pytest.raises(ValueError, match="device-run --ram"):
        _trace_result(tmp_path, source="ref", traces=tmp_path / "t", model_factory=FakeModel)
    assert not (tmp_path / "t").exists()


def test_threads_is_refused_with_source_golden(tmp_path):
    write_set(tmp_path / "cal", [5])
    with pytest.raises(ValueError, match="--threads"):
        _trace_result(tmp_path, layers=4, traces=tmp_path / "t", threads=4)


# build


def _const_picks(session, n, layer):
    """Session 0 picks experts 0..5, session 1 picks 3..8, others 6 * session + 0..5; plus 100 * layer."""
    first = {0: 0, 1: 3}.get(session, 6 * session)
    experts = np.tile(np.arange(first, first + 6) + 100 * layer, (n, 1)).astype(np.int16)
    return experts, np.full((n, 6), 0.25, np.float32)


def _traced(tmp_path, lengths=(3, 2, 4), layers=2, batch_tokens=5, picks=_const_picks, edit=None):
    """A set planned into tmp_path/traces with its traces written directly; edit(session, experts, weights) may
    change a document's [L][T, 6] arrays (or return new ones) before it is written."""
    write_set(tmp_path / "cal", list(lengths))
    traces = tmp_path / "traces"
    plan.write_plan(traces, _plan(tmp_path / "cal", layers=layers, batch_tokens=batch_tokens, source="ref"))
    for batch_file in sorted((traces / "batches").glob("*.json")):
        batch = json.loads(batch_file.read_text())
        with traces_mod.TraceWriter(traces / f"{batch_file.stem}.trace", layers) as w:
            for d in batch["documents"]:
                e, g = (
                    list(x) for x in zip(*(picks(d["session"], len(d["ids"]), x) for x in range(layers)), strict=True)
                )
                docs = edit(d["session"], e, g) if edit else None
                for e2, g2 in docs or [(e, g)]:
                    w.document(d["session"], e2, g2, d["decode"])
        (traces / f"{batch_file.stem}.json").write_text("{}")
    return traces


def test_build_counts_picks_per_layer_and_expert(tmp_path):
    traces = _traced(tmp_path)
    out = tmp_path / "out"
    build.build(traces, out, tmp_path / "cal")
    profile = usage_profile.check(out / "usage-profile.shipped", layers=2)
    want = np.zeros((2, 384), np.uint64)
    # session 0 (3 tokens): 0..5; session 1 (2 tokens): 3..8; session 2 (4 tokens): 12..17; layer 1 adds 100
    for layer in range(2):
        b = 100 * layer
        want[layer, b + 0 : b + 3] = 3
        want[layer, b + 3 : b + 6] = 5
        want[layer, b + 6 : b + 9] = 2
        want[layer, b + 12 : b + 18] = 4
    assert (profile.counts == want).all()
    assert profile.k == 6 and profile.tokens == 9 and (profile.counts.sum(axis=1) == 6 * 9).all()
    assert profile.source == "test-calibration" and profile.model == "DeepSeek-V4.1-Flash-1017"


def test_build_writes_calibration_json_with_the_profile_and_reruns_byte_identically(tmp_path):
    traces = _traced(tmp_path)
    out = tmp_path / "out"
    build.build(traces, out, tmp_path / "cal")
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["name"] == "test-calibration" and "compare" not in cal
    p = cal["profile"]
    data = (out / "usage-profile.shipped").read_bytes()
    assert p["sha256"] == hashlib.sha256(data).hexdigest()
    assert (p["layers"], p["k"], p["tokens"], p["source"]) == (2, 6, 9, "test-calibration")
    assert p["traces"] == str(traces.resolve()) and p["manifest_sha256"] is None
    # layer 0: 18 experts used of 384; top-32 holds all of them
    assert [x["top32_share"] for x in p["per_layer"]] == [1.0, 1.0]
    counts = usage_profile.read(out / "usage-profile.shipped").counts[0].astype(float)
    assert p["per_layer"][0]["cv"] == pytest.approx(counts.std() / counts.mean(), rel=1e-12)
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    build.build(traces, out, tmp_path / "cal")
    assert {f.name: f.read_bytes() for f in out.iterdir()} == before


def _drop_last(session, e, g):
    if session == 1:
        return [([x[:-1] for x in e], [x[:-1] for x in g])]
    return None


def _twice(session, e, g):
    return [(e, g), (e, g)] if session == 1 else None


def _row(change):
    def edit(session, e, g):
        if session == 2:
            change(e[1][3], g[1][3])
        return None

    return edit


@pytest.mark.parametrize(
    ("edit", "lengths", "where", "what"),
    [
        (_drop_last, (3, 2, 4), "session 1 layer 0 pos 1", "missing"),
        (_twice, (3, 2, 4), "session 1 layer 0 pos 0", "covered 2 times"),
        (_row(lambda e, g: e.__setitem__(5, e[0])), (3, 2, 4), "session 2 layer 1 pos 3", "5 distinct"),
        (_row(lambda e, g: e.__setitem__(0, 384)), (3, 2, 4), "session 2 layer 1 pos 3", "outside 0..383"),
        (_row(lambda e, g: g.__setitem__(0, g[0] + 2e-3)), (3, 2, 4), "session 2 layer 1 pos 3", "sum to 1.502"),
    ],
)
def test_build_fails_naming_session_layer_and_pos(tmp_path, edit, lengths, where, what):
    traces = _traced(tmp_path, lengths=lengths, edit=edit)
    with pytest.raises(build.BuildError, match=rf"{where}.*{what}"):
        build.build(traces, tmp_path / "out", tmp_path / "cal")
    assert not (tmp_path / "out" / "usage-profile.shipped").exists()


def test_build_refuses_the_default_out_for_a_fast_profile(tmp_path, monkeypatch):
    traces = _traced(tmp_path)
    monkeypatch.setattr(build, "DEFAULT_OUT", tmp_path / "shipped")
    with pytest.raises(ValueError, match="40 layers"):
        build.build(traces, None, tmp_path / "cal")
    assert not (tmp_path / "shipped").exists()


# compare


def _profile(out, rows, k=6):
    rows = np.asarray(rows, np.uint64)
    out.mkdir(parents=True, exist_ok=True)
    tokens = int(rows[0].sum()) // k
    usage_profile.write(out / "usage-profile.shipped", usage_profile.UsageProfile(rows, k, tokens, "s", "m"))
    (out / "calibration.json").write_text(json.dumps({"name": "s"}))
    return out


def _strata(path, rows):
    full = np.zeros((43, 384), "<u4")
    full[: len(rows)] = rows
    path.write_bytes(full.tobytes())
    return path


def _compare(tmp_path, profile_rows, strata_rows):
    out = _profile(tmp_path / "out", profile_rows)
    strata = _strata(tmp_path / "strata.bin", strata_rows)
    (tmp_path / "cal").mkdir(exist_ok=True)
    compare.compare(out, strata, tmp_path / "cal")
    return json.loads((tmp_path / "cal/compare.json").read_text()), json.loads((out / "calibration.json").read_text())


EXPERT = np.arange(384)


def test_compare_identical_profiles_give_spearman_and_overlap_1(tmp_path):
    rows = [EXPERT * 6, (EXPERT * 7) % 384 * 6]
    report, cal = _compare(tmp_path, rows, rows)
    assert [x["spearman"] for x in report["layers"]] == [pytest.approx(1, abs=1e-12)] * 2
    assert [x["top32_overlap"] for x in report["layers"]] == [1.0, 1.0]
    assert cal["compare"]["spearman"]["median"] == pytest.approx(1, abs=1e-12)
    assert cal["name"] == "s"


def test_compare_a_reversed_ranking_gives_spearman_minus_1(tmp_path):
    report, cal = _compare(tmp_path, [EXPERT * 6], [383 - EXPERT])
    assert report["layers"][0]["spearman"] == pytest.approx(-1, abs=1e-12)
    assert report["layers"][0]["top32_overlap"] == 0.0
    assert cal["compare"]["spearman"]["minimum"] == pytest.approx(-1, abs=1e-12)


def test_compare_with_ties_matches_the_hand_computed_value(tmp_path):
    # profile: expert i has i // 2 (pairs tied, average ranks 2k + 1.5); Strata: i. With rb = i + 1 and
    # ra = rb + e (e = +-0.5 alternating): sum (ra-m)(rb-m) = n(n^2-1)/12 - 96 = 4718464 = sum (ra-m)^2, so
    # rho = sqrt(4718464 / 4718560).
    report, _ = _compare(tmp_path, [EXPERT // 2 * 6], [EXPERT])
    assert report["layers"][0]["spearman"] == pytest.approx((4718464 / 4718560) ** 0.5, abs=1e-12)
    # top-32 by count, ties by expert index: both are experts 352..383
    assert report["layers"][0]["top32_overlap"] == 1.0


def test_compare_top32_overlap_breaks_ties_by_expert_index(tmp_path):
    # profile: all equal, so its top 32 is experts 0..31; Strata's top 32 is experts 16..47
    strata = np.zeros(384, int)
    strata[16:48] = 5
    report, _ = _compare(tmp_path, [np.full(384, 6)], [strata])
    assert report["layers"][0]["top32_overlap"] == 0.5
    assert report["layers"][0]["spearman"] is None and report["summary"]["constant_layers"] == [0]


def test_compare_refuses_a_wrong_sized_strata_file(tmp_path):
    out = _profile(tmp_path / "out", [EXPERT * 6])
    (tmp_path / "strata.bin").write_bytes(bytes(66_044))
    with pytest.raises(ValueError, match="66044 bytes.*66048"):
        compare.compare(out, tmp_path / "strata.bin", tmp_path)
    assert not (tmp_path / "compare.json").exists()


def test_compare_strata_profile_with_itself(tmp_path):
    strata = Path(compare.STRATA_PROFILE)
    if not strata.is_file():
        pytest.skip(f"{strata} is absent")
    rows = np.frombuffer(strata.read_bytes(), "<u4").reshape(43, 384)[:40].astype(np.uint64)
    assert (rows.sum(axis=1) == 6 * 1_776_873).all()
    out = _profile(tmp_path / "out", rows)
    compare.compare(out, strata, tmp_path)
    report = json.loads((tmp_path / "compare.json").read_text())
    summary = json.loads((out / "calibration.json").read_text())["compare"]
    assert len(report["layers"]) == 40
    assert all(x["spearman"] == pytest.approx(1, abs=1e-12) and x["top32_overlap"] == 1 for x in report["layers"])
    for s in (report["summary"], summary):
        assert s["spearman"]["median"] == pytest.approx(1, abs=1e-12)
        assert s["spearman"]["minimum"] == pytest.approx(1, abs=1e-12)
        assert s["top32_overlap"]["median"] == 1 and s["top32_overlap"]["minimum"] == 1
        assert len(s["spearman"]["layers"]) == 40 and len(s["top32_overlap"]["layers"]) == 40


# the CLI and all


@pytest.fixture
def cli_set(tmp_path, fake, data_dir, monkeypatch):
    """A synthetic set, the fake golden as the module default, and a passing `check` (the synthetic set has none of
    the real set's shares or Teacher texts)."""
    write_set(tmp_path / "cal", [400, 300, 500, 200])
    monkeypatch.setattr(golden, "GOLDEN", FAKE)
    checks = []

    def check(dir, teacher):
        checks.append(dir)
        return calibration.verify.Findings([], 0, 0)

    monkeypatch.setattr(calibration, "check", check)
    _strata(tmp_path / "strata.bin", [EXPERT] * 4)
    return checks


def _all(tmp_path, *extra):
    return cli.main(
        ["profile", "all", "--calibration", str(tmp_path / "cal"), "--layers", "4", "--batch-tokens", "700"]
        + [
            "--traces",
            str(tmp_path / "t"),
            "--out",
            str(tmp_path / "out"),
            "--strata-profile",
            str(tmp_path / "strata.bin"),
        ]
        + list(extra)
    )


def test_all_runs_check_trace_build_and_compare_and_a_rerun_resumes(tmp_path, fake, cli_set):
    assert _all(tmp_path) == 0
    assert cli_set == [tmp_path / "cal"], "fetch is skipped: calibration.json exists"
    assert [c["batch"] for c in fake.calls()] == [0, 1]
    usage_profile.check(tmp_path / "out/usage-profile.shipped", layers=4)
    cal = json.loads((tmp_path / "out/calibration.json").read_text())
    assert cal["profile"]["tokens"] == 1400 and len(cal["compare"]["spearman"]["layers"]) == 4
    assert (tmp_path / "cal/compare.json").is_file()
    assert _all(tmp_path) == 0
    assert [c["batch"] for c in fake.calls()] == [0, 1]


def test_all_stops_when_check_fails(tmp_path, fake, cli_set, monkeypatch):
    monkeypatch.setattr(calibration, "check", lambda dir, teacher: calibration.verify.Findings(["bad"], 1, 0))
    assert _all(tmp_path) == 1
    assert fake.calls() == [] and not (tmp_path / "t").exists()


def test_cli_trace_refuses_changed_options_with_exit_1(tmp_path, fake, cli_set, capsys):
    args = [
        "profile",
        "trace",
        "--calibration",
        str(tmp_path / "cal"),
        "--layers",
        "4",
        "--traces",
        str(tmp_path / "t"),
    ]
    assert cli.main(args) == 0
    assert cli.main([*args, "--batch-tokens", "100"]) == 1
    assert "batch_tokens" in capsys.readouterr().err


def test_cli_build_and_compare(tmp_path, fake, cli_set):
    base = ["--calibration", str(tmp_path / "cal")]
    assert cli.main(["profile", "trace", *base, "--layers", "4", "--traces", str(tmp_path / "t")]) == 0
    assert cli.main(["profile", "build", *base, "--traces", str(tmp_path / "t"), "--out", str(tmp_path / "o")]) == 0
    strata = ["--strata-profile", str(tmp_path / "strata.bin")]
    assert cli.main(["profile", "compare", *base, "--out", str(tmp_path / "o"), *strata]) == 0
    assert "compare" in json.loads((tmp_path / "o/calibration.json").read_text())


# runs on the model (long; § Verification of the plan)

TTIOM_REF = Path(sys.executable).with_name("ttiom-ref")
DEVICE_RUN = golden.CHECKOUT / "scripts" / "device-run"
REAL = pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_LOCK_DIR", "TTIOM_CHECKPOINT_DIR")


def _no_outer_lock():
    if tracing.locks_held() & {"ram", "gpu"}:
        pytest.skip("trace --source golden takes the ram and gpu locks per batch: run this without an outer lock")


def _records(path):
    """Decoded step records: session, phase, pos, layer, picks and gate weights."""
    return [
        (h["session"], h["phase"], h["pos"], h["layer"], e.tolist(), w.tolist())
        for kind, h, e, w, *_ in traces_mod.read_trace(path)
        if kind == "step"
    ]


def _picks(path):
    """{(session, layer): [T, 6] picks}, assembled from the records by pos."""
    rows = {}
    for _kind, h, e, _w, *_ in traces_mod.read_trace(path):
        rows.setdefault((h["session"], h["layer"]), []).append((h["pos"], np.array(e)))
    return {key: np.concatenate([e for _, e in sorted(parts, key=lambda p: p[0])]) for key, parts in rows.items()}


def _run_logged(argv, log, **kw):
    with open(log, "w") as f:
        return subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=f, **kw)


def _golden_pids(batch_file):
    """The pids of the ttiom-golden Python processes (not flock, timeout, bash or uv) running batch_file."""
    pids = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cmdline.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if Path(argv[0]).name.startswith("python") and str(batch_file) in argv and "trace" in argv:
            pids.append(int(cmdline.parent.name))
    return pids


def _stat(traces, names):
    return {n: (os.stat(traces / n).st_ino, os.stat(traces / n).st_mtime_ns, (traces / n).read_bytes()) for n in names}


# Past this many seconds of waiting for other jobs' locks, a profile pytest stops its job and skips with a note: the
# user's choice, Spec § Re-plan answers of 002-ENGINE/PYTEST-MODEL-TIMEOUT. Nothing limits how long another job
# holds ram, so without it these tests' run time would be unbounded.
LOCK_WAIT_BUDGET_S = 3600
STOP_S = 120  # for a job to end after SIGTERM: device-run and profile trace stop their sessions within ~30 s


def _lock_waits(logs, now):
    """(seconds waited, lock names, lines showing it) from the device-run and profile trace lines in logs/*.log,
    as they are at now (time.time()), before the job is stopped.

    - A trace batch's "lock wait N s" is cumulative: it includes the batch's 600 s retries ("a lock stayed busy"),
      so it replaces them. Under 10 s it is the batch's start-up (quiet: ~1 s), not a wait.
    - A wait still running counts until now, from the log's mtime: nothing is written during a wait. That is a
      device-run log ending in "waiting for", or a trace log ending in a batch's "started" or "a lock stayed busy"
      (once it has its locks, scripts/golden writes uv's and torch's warnings to the log)."""
    waits = []  # [seconds, lock, shown line], or None for a retry that a later "lock wait" line includes
    for log in sorted(logs.glob("*.log"), key=lambda p: p.stat().st_mtime):
        lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if line.strip()]
        waiting, retries = None, {}
        for line in lines:
            if m := re.search(r"device-run: waiting for (\w+)\.lock", line):
                waiting = (m[1], line)
                continue
            if m := re.search(r"device-run: (?:(\w+)\.lock busy for|acquired (\w+)\.lock after) (\d+) s", line):
                waiting, s, lock = None, float(m[3]), f"{m[1] or m[2]}.lock"
            elif m := re.search(r"batch (\S+): \d+ tokens, lock wait ([\d.]+) s", line):
                for i in retries.pop(m[1], []):
                    waits[i] = None
                s, lock = float(m[2]), "ram.lock or gpu.lock"
                if s < 10:
                    continue
            elif m := re.search(r"batch (\S+): a lock stayed busy \(exit 75\)", line):
                retries.setdefault(m[1], []).append(len(waits))
                s, lock = golden.LOCK_WAIT_S, "ram.lock or gpu.lock"
            else:
                continue
            if s > 0:
                waits.append((s, lock, f"{log.name}: {line}"))
        s = now - log.stat().st_mtime
        if waiting:
            waits.append((s, f"{waiting[0]}.lock", f"{log.name}: {waiting[1]}, still waiting after {s:.0f} s"))
        elif lines and (m := re.search(r"profile trace: batch (\S+): (?:started|a lock stayed busy)", lines[-1])):
            lock = "ram.lock or gpu.lock"
            waits.append((s, lock, f"{log.name}: batch {m[1]}: waiting for {lock}, {s:.0f} s so far"))
    waits = [w for w in waits if w]
    return sum(s for s, _, _ in waits), sorted({lock for _, lock, _ in waits}), [line for _, _, line in waits]


class _Deadline:
    """A test's wall-clock deadline: its quiet time plus budget_s of lock waits. Past it, the job waited for is
    stopped (SIGTERM, then SIGKILL after STOP_S). The test skips with a note when logs/*.log show waits for other
    jobs' locks that make up its time past the quiet time, and fails otherwise: a slow run of its own must not hide
    behind a skip."""

    def __init__(self, quiet_s, logs, budget_s=LOCK_WAIT_BUDGET_S):
        self.quiet_s, self.budget_s, self.logs = quiet_s, budget_s, logs
        self.start = time.monotonic()
        self.end = self.start + quiet_s + budget_s

    def wait(self, proc, what):
        """proc's exit code, if it ends by the deadline."""
        try:
            return proc.wait(max(0.0, self.end - time.monotonic()))
        except subprocess.TimeoutExpired:
            self._expire(proc, what)

    def poll_until(self, cond, proc, what):
        """Return once cond() holds; fail if proc ends first."""
        while not cond():
            assert proc.poll() is None, f"{what}: exited {proc.returncode}\n{self._tail()}"
            if time.monotonic() > self.end:
                self._expire(proc, what)
            time.sleep(0.05)

    def _tail(self):
        logs = sorted(self.logs.glob("*.log"), key=lambda p: p.stat().st_mtime)
        return f"{logs[-1].name}:\n{logs[-1].read_text(errors='replace')[-2000:]}" if logs else "(no log)"

    def _expire(self, proc, what):
        elapsed = time.monotonic() - self.start
        # before the stop: profile trace writes "stopped by signal 15" to its log, after a wait that is still running
        total, locks, shown = _lock_waits(self.logs, time.time())
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(STOP_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        head = (
            f"{what} not done after {elapsed:.0f} s (deadline {self.quiet_s + self.budget_s} s = {self.quiet_s} s"
            f" + {self.budget_s} s of lock waits)"
        )
        if shown and total >= elapsed - self.quiet_s:
            pytest.skip(
                f"profile pytest timed out: {head}; it waited {total:.0f} s for {', '.join(locks)}, which other jobs"
                f" held: {' | '.join(shown[-3:])}"
            )
        waits = "no wait for another job's lock"
        if shown:
            waits = f"only {total:.0f} s of waits for other jobs' locks ({' | '.join(shown[-3:])})"
        pytest.fail(f"{head}, and its logs show {waits}: the run itself is slow\n{self._tail()}")


def _running(marker):
    """The pids whose command line has marker."""
    pids = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if marker in cmdline.read_bytes().decode(errors="replace").split("\0"):
                pids.append(int(cmdline.parent.name))
        except OSError:
            continue
    return pids


def test_a_profile_deadline_stops_its_job_and_skips_naming_the_lock_wait(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_LOCK_DIR", str(tmp_path))
    monkeypatch.delenv("TTIOM_LOCKS_HELD", raising=False)
    marker = str(tmp_path / "job")
    with open(tmp_path / "ram.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(pytest.skip.Exception) as skipped:
            _run_ram(
                [str(DEVICE_RUN), "--ram", "--wait", "600", "--", "true", marker],
                tmp_path / "job.log",
                _Deadline(1, tmp_path, budget_s=0.5),  # 1 s quiet: device-run's start-up comes before its wait
                "the job",
            )
    note = str(skipped.value)
    assert note.startswith("profile pytest timed out: the job not done after ")
    assert "(deadline 1.5 s = 1 s + 0.5 s of lock waits)" in note
    assert re.search(
        r"it waited \d+ s for ram\.lock, which other jobs held: job\.log: device-run: waiting for ram", note
    )
    assert not _running(marker)


def test_a_profile_deadline_fails_when_its_lock_waits_do_not_make_up_the_overrun(tmp_path):
    # 1 s of waiting, under the 1.5 s overrun; a batch's 0.6 s "lock wait" is its start-up, not a wait
    (tmp_path / "job.log").write_text(
        "device-run: acquired ram.lock after 1 s\n"
        "ttiom-ref profile trace: batch 0000: 10 tokens, lock wait 0.6 s (elapsed - the sidecar's wall_s), wall 1.0 s\n"
    )
    proc = subprocess.Popen(["sleep", "30"])
    with pytest.raises(pytest.fail.Exception, match=r"show only 1 s of waits for other jobs' locks \(job\.log: dev"):
        _Deadline(0, tmp_path, budget_s=1.5).wait(proc, "the job")
    assert proc.poll() == -signal.SIGTERM


def test_the_skip_note_counts_a_retried_golden_wait_once_and_a_running_one_up_to_now(tmp_path):
    t = "ttiom-ref profile trace:"
    (tmp_path / "a1.log").write_text(
        f"{t} batch 0000: started, 1980 tokens\n"
        f"{t} batch 0000: a lock stayed busy (exit 75); retrying\n"
        f"{t} batch 0000: 1980 tokens, lock wait 900.0 s (elapsed - the sidecar's wall_s), wall 8.8 s\n"
        f"{t} batch 0001: started, 1820 tokens\n"
        f"{t} batch 0001: a lock stayed busy (exit 75); retrying\n"
    )
    # batch 0000 of a2 has its locks and runs: its scripts/golden has written to the log
    (tmp_path / "a2.log").write_text(f"{t} batch 0000: started, 1980 tokens\nwarning: `VIRTUAL_ENV=...`\n")
    for name in ("a1.log", "a2.log"):
        os.utime(tmp_path / name, (1000.0, 1000.0))
    total, locks, shown = _lock_waits(tmp_path, now=1100.0)
    # batch 0000's 900 s include its 600 s retry; batch 0001: one 600 s retry, then 100 s since its last line
    assert total == 900 + 600 + 100
    assert locks == ["ram.lock or gpu.lock"]
    assert shown == [
        f"a1.log: {t} batch 0000: 1980 tokens, lock wait 900.0 s (elapsed - the sidecar's wall_s), wall 8.8 s",
        f"a1.log: {t} batch 0001: a lock stayed busy (exit 75); retrying",
        "a1.log: batch 0001: waiting for ram.lock or gpu.lock, 100 s so far",
    ]


def test_a_profile_deadline_reads_a_running_golden_wait_before_the_stop_writes_to_the_log(tmp_path):
    # like profile trace: a batch waits for its locks (nothing written), and SIGTERM writes a last line
    job = (
        "echo 'ttiom-ref profile trace: batch 0000: started, 10 tokens' >&2; sleep 30 &"
        " trap 'echo ttiom-ref profile: stopped by signal 15 >&2; kill $!; exit 143' TERM; wait"
    )
    proc = _run_logged(["bash", "-c", job], tmp_path / "a1.log")
    with pytest.raises(pytest.skip.Exception, match=r"a1\.log: batch 0000: waiting for ram\.lock or gpu\.lock, "):
        _Deadline(0.3, tmp_path, budget_s=0.3).wait(proc, "run a1")
    assert proc.poll() == 143


RESUME_QUIET_S = 900  # quiet runs took 64 s and 300 s


@pytest.mark.model
@REAL
def test_resume_on_the_gpu(tmp_path):
    _no_outer_lock()
    # 2 batches (1980 and 1820 tokens): resuming past a later batch is the same code, covered by
    # test_a_signal_during_batch_1_of_3_... on the fake golden; each batch here waits for the ram and gpu locks
    fast = [str(TTIOM_REF), "profile", "trace", "--layers", "4", "--limit-tokens", "3800", "--batch-tokens", "2000"]
    a, b = tmp_path / "a", tmp_path / "b"
    d = _Deadline(RESUME_QUIET_S, tmp_path)
    proc = _run_logged([*fast, "--traces", str(a)], tmp_path / "a1.log")
    batch_1 = a / "batches" / "0001.json"
    # signal as soon as batch 1's ttiom-golden runs: it builds and loads the model for seconds before it can write
    # 0001.json, so the kill lands inside batch 1 however long a batch takes
    d.poll_until(lambda: _golden_pids(batch_1), proc, "run a1, before batch 1")
    assert not (a / "0001.json").exists()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(STOP_S) == 128 + signal.SIGTERM  # outside the deadline: its TIMEOUT counts 2 x STOP_S
    assert not _golden_pids(batch_1)
    batches = len(list((a / "batches").glob("*.json")))
    assert batches == 2 and not (a / "0001.trace").exists()
    done = sorted(p.name for p in a.glob("0000.*"))
    assert done == ["0000.json", "0000.trace"]
    before = _stat(a, done)

    assert d.wait(_run_logged([*fast, "--traces", str(a)], tmp_path / "a2.log"), "run a2") == 0
    resumed = (tmp_path / "a2.log").read_text()
    assert "batch 0000: started" not in resumed and "batch 0001: started" in resumed
    assert _stat(a, done) == before

    assert d.wait(_run_logged([*fast, "--traces", str(b)], tmp_path / "b.log"), "run b") == 0
    first = (tmp_path / "b.log").read_text()
    assert re.search(r"batch 0000: \d+ tokens, lock wait [\d.]+ s", first)
    assert re.search(rf"[\d.]+ tok/s; {batches - 1} batches left, projected [\d.]+ s", first)
    names = sorted(p.name for p in b.glob("*.trace"))
    assert names == sorted(p.name for p in a.glob("*.trace")) and len(names) == batches
    for name in names:
        assert _records(a / name) == _records(b / name), name
    for traces in (a, b):
        build.build(traces, tmp_path / f"out-{traces.name}")
    counts = [usage_profile.check(tmp_path / f"out-{x}/usage-profile.shipped", layers=4).counts for x in "ab"]
    assert (counts[0] == counts[1]).all()


HOOK = """
import argparse, json, sys
import numpy as np, torch
from ttiom.ref import cli
cal, out, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(threads)
ids = np.fromfile(f"{cal}/ids.u32", dtype="<u4").astype(np.int64)
model = cli.make_model(argparse.Namespace())
picks = {}
model.add_hook(lambda ctx, point, value: picks.__setitem__(ctx.layer, value[0].numpy().copy()), ["router.picks"])
model.prefill(torch.tensor([ids.tolist()]), logits="none")
np.save(out, np.stack([picks[i] for i in range(40)]))
"""


def _one_document_set(root, tokens):
    """The first real document with >= tokens ids and a decode span inside them, cut to tokens, as a set."""
    d = next(d for d in calibration.load() if d.tokens >= tokens and any(s < tokens for s, _ in d.decode))
    root.mkdir()
    data = d.ids[:tokens].astype("<u4").tobytes()
    (root / "ids.u32").write_bytes(data)
    spans = [[s, min(e, tokens)] for s, e in d.decode if s < tokens]
    doc = {"index": 0, "category": d.category, "dataset": d.dataset, "row": d.row, "offset": 0, "tokens": tokens}
    (root / "documents.jsonl").write_text(json.dumps(doc | {"decode": spans}) + "\n")
    name = f"ttiom-calibration-1 document {d.index}, first {tokens}"
    (root / "calibration.json").write_text(json.dumps({"name": name, "ids_sha256": hashlib.sha256(data).hexdigest()}))
    return d.index


def _run_ram(argv, log, deadline, what):
    """Run a device-run --ram job until deadline, again while the ram lock stays busy (exit 75); its stderr goes to
    log."""
    while True:
        with open(log, "a") as f:
            proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=f)
        if (code := deadline.wait(proc, what)) != 75:
            return code


# Past the 128-token sliding window, with a decode span. A REF job then holds the ram lock ~750 s, not ~30 min:
# ~600 s of it is the first prefill's weight load, whatever the length
REF_TOKENS = 256
# A REF or hook job: 746-793 s at load <= 15, over 1200 s at load ~40 on 32 cores (16 threads each, CPU-bound)
REF_JOB_S = 3600
# Both jobs up to their limit, then the golden trace (~30 s): a run without lock waits never reaches the deadline
REF_QUIET_S = 2 * REF_JOB_S + 100


@pytest.mark.model
@REAL
def test_source_ref_equals_the_hook(tmp_path):
    _no_outer_lock()
    cal = tmp_path / "cal"
    index = _one_document_set(cal, REF_TOKENS)
    d = _Deadline(REF_QUIET_S, tmp_path)
    ram = [str(DEVICE_RUN), "--ram", "--timeout", str(REF_JOB_S), "--"]
    trace = [str(TTIOM_REF), "profile", "trace", "--calibration", str(cal)]
    ref = [*ram, *trace, "--source", "ref", "--threads", "16", "--traces", str(tmp_path / "ref")]
    assert _run_ram(ref, tmp_path / "ref.log", d, "REF trace") == 0, (tmp_path / "ref.log").read_text()[-2000:]
    hook = [*ram, sys.executable, "-c", HOOK, str(cal), str(tmp_path / "hook.npy"), "16"]
    assert _run_ram(hook, tmp_path / "hook.log", d, "hook") == 0, (tmp_path / "hook.log").read_text()[-2000:]
    traced = _picks(tmp_path / "ref/0000.trace")
    want = np.load(tmp_path / "hook.npy")
    assert want.shape == (40, REF_TOKENS, 6)
    for layer in range(40):
        assert np.array_equal(traced[(0, layer)], want[layer]), f"layer {layer}"
    assert json.loads((tmp_path / "ref/0000.json").read_text())["threads"] == 16

    gold = [*trace, "--layers", "40", "--traces", str(tmp_path / "golden")]
    assert d.wait(_run_logged(gold, tmp_path / "golden.log"), "golden trace") == 0, (
        tmp_path / "golden.log"
    ).read_text()[-2000:]
    golden_picks = _picks(tmp_path / "golden/0000.trace")
    differ = [
        int((np.sort(traced[(0, layer)], axis=1) != np.sort(golden_picks[(0, layer)], axis=1)).any(axis=1).sum())
        for layer in range(40)
    ]
    print(f"document {index}, {REF_TOKENS} tokens: rows whose picks differ as sets, REF vs golden, per layer: {differ}")


def test_the_profile_entries_timeouts_follow_from_their_deadlines():
    """TIMEOUT = (deadline + the stops after it) / 0.8, rounded up to 100 s: a run that skips at its deadline still
    ends within 80 % of its TIMEOUT. Resume has two stops after its deadline: a1's after the test's own SIGTERM,
    then a2's."""
    cmake = (golden.CHECKOUT / "test" / "CMakeLists.txt").read_text()

    def timeout(name):
        return int(re.search(rf"NAME {name} .*?TIMEOUT (\d+)", cmake, re.S)[1])

    def rounded(s):
        return math.ceil(s / 0.8 / 100) * 100

    assert timeout("pytest_model_profile_resume") == rounded(RESUME_QUIET_S + LOCK_WAIT_BUDGET_S + 2 * STOP_S)
    assert timeout("pytest_model_profile_ref") == rounded(REF_QUIET_S + LOCK_WAIT_BUDGET_S + STOP_S)


@pytest.mark.model
@pytest.mark.ram
@REAL
def test_fast_cpu_run(tmp_path):
    traces = tracing.trace(source="ref", layers=4, limit_tokens=20_000, traces=tmp_path / "traces")
    build.build(traces, tmp_path / "out")
    profile = usage_profile.check(tmp_path / "out/usage-profile.shipped", layers=4)
    assert profile.tokens == 20_000
