# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert build on the mini sources, through build.build, cli.main and the console script. A reference
directory is built once; every scenario works on a copy of it (or of the sources) and compares its bytes with it.
Expected values come from gguf-py's reader, docs/formats.md § Manifest and VERIFY's full check."""

import contextlib
import errno
import functools
import json
import multiprocessing.forkserver
import multiprocessing.synchronize
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import gguf
import numpy as np
import pytest

from ttiom.convert import build, cli, coded, journal, plan, step, testing, verify
from ttiom.convert.gguf import cs_file
from ttiom.convert.plan import ENGRAM_D, ENGRAM_FILE, PACK_D, PACK_FILE, PROFILE_FILE, make_plan
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.convert.testing import LINKED, restore_blocks
from ttiom.ref import usage_profile

from . import forked
from .forked import fork_cli, unlink_semaphores

SHARDS = [verify.shard_name(i) for i in range(4)]
# The narrowest mini shape (hidden is a multiple of IQ_BLOCK) with two experts, and hc_mult 1, the fewest rows of the
# two Engram wkv tensors (hidden * (hc_mult + 1)): a build writes ~53.3 MiB, the D of
# 16 MiB of the Pack and of the Coded Pack and the two wkv tensors (6 MiB each) most of it; ~123 MiB at DEFAULT_SHAPE
# (docs/TESTING_MANUAL.md § Test disk writes).
SHAPE = testing.MiniShape(experts=2, hidden=256, hc_mult=1)
CODED_FILE = "coded-pack.gguf"
FILES = [PACK_FILE, ENGRAM_FILE, *SHARDS, PROFILE_FILE, CODED_FILE]
MANIFEST = "manifest.json"


forkserver_workers = forked.forkserver_workers("ttiom.convert.build")


@pytest.fixture(scope="module", autouse=True)
def without_host_pack():
    """build's own logic, without the host-pack step (test_host.py's): the forked children inherit the switch."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(build, "HOST_PACK", False)
        yield


def _write_sources(root: Path) -> None:
    testing.write_mini_checkpoint(root / "checkpoint", SHAPE)
    testing.write_mini_ista(root / "ista", root / "checkpoint")
    (root / "profile").mkdir()
    testing.write_mini_profile(root / "profile" / PROFILE_FILE, SHAPE, seed=0)


@pytest.fixture(scope="module")
def sources(cached_dir):
    """The mini sources with their mini profile: root/checkpoint, root/ista, root/profile/usage-profile.shipped. Read
    only: written once per machine (cached_dir, ~12 MiB), not once per run."""
    return cached_dir("build-sources", _write_sources, extra=repr(SHAPE))


@pytest.fixture(scope="module")
def mini_plan_(sources):
    return make_plan(Checkpoint(sources / "checkpoint"), Ista(sources / "ista"), sources / "profile" / PROFILE_FILE)


@pytest.fixture(scope="module")
def coded_plan_(sources):
    return coded.make_plan(Checkpoint(sources / "checkpoint"))


@pytest.fixture(scope="module")
def n(mini_plan_, coded_plan_) -> int:
    """The build's items: every Pack, Coded Pack and Engram tensor and every copy."""
    return len(mini_plan_.pack) + len(coded_plan_.entries) + len(mini_plan_.engram) + len(mini_plan_.copies)


def _build_argv(sources: Path, model: Path, *args: str) -> list[str]:
    return [
        "build",
        "--checkpoint-dir",
        str(sources / "checkpoint"),
        "--ista-dir",
        str(sources / "ista"),
        "--model-dir",
        str(model),
        *args,
    ]


def _fork_cli(
    sources: Path, argv: list[str], out: Path | None = None, before: Callable[[], None] = lambda: None
) -> int:
    """forked.fork_cli for a build. The console script would copy the committed 40 × 384 profile, which the full check
    of the mini shape refuses, so the child points PLAN's default profile at the mini one first (the build's profile=
    hook is never a CLI flag)."""

    def child() -> None:
        plan._default_profile = lambda: sources / "profile" / PROFILE_FILE
        before()

    return fork_cli(argv, out, child)


def _reaper(
    pid: int, start: float, waitpid: Callable[[int], int] = lambda pid: os.waitpid(pid, 0)[1]
) -> Callable[[float | None], tuple[int, float] | None]:
    """Reaps the child `pid` in a thread the moment it exits, with `waitpid` (pid -> wait status). Returns a function
    that waits up to `timeout` s (None: without end) and gives (its exit code, seconds from `start` to its exit), or
    None while it still runs. The time is taken at the exit, not at the first wait, so a slow first waiter doesn't
    count in the child's seconds."""
    reaped = []

    def reap() -> None:
        status = waitpid(pid)
        reaped.append((os.waitstatus_to_exitcode(status), time.monotonic() - start))

    thread = threading.Thread(target=reap, name=f"reap-{pid}", daemon=True)
    thread.start()

    def result(timeout: float | None) -> tuple[int, float] | None:
        thread.join(timeout)
        return reaped[0] if reaped else None

    return result


def _load1(path: Path = Path("/proc/loadavg")) -> float | None:
    """The 1-minute load average, or None when it cannot be read."""
    try:
        return float(path.read_text().split()[0])
    except (OSError, IndexError, ValueError):
        return None


def _io_full60(path: Path = Path("/proc/pressure/io")) -> float | None:
    """The I/O pressure: the avg60 of the `full` line of `path`, or None when it cannot be read."""
    try:
        line = next(line for line in path.read_text().splitlines() if line.startswith("full "))
        return float(next(field for field in line.split() if field.startswith("avg60=")).removeprefix("avg60="))
    except (OSError, StopIteration, ValueError):
        return None


@functools.cache
def _physical_cores() -> int | None:
    """The distinct (Core, Socket) pairs, as docs/TESTING_MANUAL.md § Test duration counts them, or None."""
    try:
        out = subprocess.run(["lscpu", "-p=Core,Socket"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return len({line for line in out.splitlines() if line and not line.startswith("#")}) or None


IO_QUIET = 5.0  # the I/O pressure (`full avg60`) a quiet machine stays under


def _quiet(load: float | None, cores: int | None, pressure: float | None) -> bool:
    """A quiet machine (docs/TESTING_MANUAL.md § Test duration): a load under the physical core count and an I/O
    pressure under IO_QUIET. Unknown counts as quiet, so a bound is asserted."""
    load_quiet = load is None or cores is None or load < cores
    return load_quiet and (pressure is None or pressure < IO_QUIET)


# One full build at the floor of the mini shape (SHAPE): ~53.3 MiB, on a line of its own (fixture_writes), shared by 15
# tests.
@pytest.fixture(scope="module")
def reference_build(sources, tmp_path_factory, fixture_writes, request):
    """Starts the reference build: ttiom-convert build --jobs 2 in its own process. Returns a function that waits for
    it and returns (model, its CompletedProcess, seconds, load, pressure), so a test can run while it builds; load is
    the larger 1-minute load and pressure the larger I/O pressure (`full avg60`) of the fork and the first wait (None
    when unreadable). Its bytes go to this fixture's line, not to
    the tests it runs beside."""
    root = tmp_path_factory.mktemp("build-reference")
    model = root / "model"
    argv = _build_argv(sources, model, "--jobs", "2")
    load, pressure = _load1(), _io_full60()
    start = time.monotonic()
    pid = _fork_cli(sources, argv, out=root)
    fixture_writes.measured(pid, root)
    reaped = _reaper(pid, start, lambda pid: fixture_writes.reap(request, pid))
    multiprocessing.forkserver.ensure_running()  # the in-process builds' server starts during the reference build
    done = []

    def wait() -> tuple[Path, subprocess.CompletedProcess, float, float | None, float | None]:
        if not done:
            if (exit := reaped(max(0.0, start + 180 - time.monotonic()))) is None:
                pytest.fail("the reference build ran over 180 s")
            code, seconds = exit
            out, err = (root / "stdout").read_text(), (root / "stderr").read_text()
            loads = [x for x in (load, _load1()) if x is not None]
            pressures = [x for x in (pressure, _io_full60()) if x is not None]
            run = subprocess.CompletedProcess(argv, code, out, err)
            done.append((model, run, seconds, max(loads, default=None), max(pressures, default=None)))
        return done[0]

    try:
        yield wait
    finally:
        if reaped(0) is None:  # a failure, or no test waited for it
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)
            reaped(None)
        unlink_semaphores(pid)


@pytest.fixture(scope="module")
def cli_run(reference_build):
    """The reference build, finished, timed, with its output."""
    return reference_build()


@pytest.fixture(scope="module")
def reference(cli_run):
    """The reference Model Directory."""
    model, run, _, _, _ = cli_run
    assert run.returncode == 0, run.stderr
    return model


@pytest.fixture
def mini_profile(sources, monkeypatch):
    """In-process cli.main copies the mini profile, as _fork_cli's child does."""
    monkeypatch.setattr(plan, "_default_profile", lambda: sources / "profile" / PROFILE_FILE)


def _shape() -> verify.ModelShape:
    return verify.ModelShape(**testing.model_shape(SHAPE))


def test_write_mini_profile_is_a_valid_profile_of_the_mini_shape(tmp_path):
    shape = testing.DEFAULT_SHAPE
    testing.write_mini_profile(tmp_path / "p", shape, seed=3)
    p = usage_profile.check(tmp_path / "p", shape.layers, shape.experts)
    assert (p.counts.shape, p.k, p.source, p.model) == ((4, 8), 2, "ttiom.convert.testing", plan.MODEL_NAME)
    assert (p.counts.sum(axis=1) == p.k * p.tokens).all()
    testing.write_mini_profile(tmp_path / "q", shape, seed=3)
    assert (tmp_path / "p").read_bytes() == (tmp_path / "q").read_bytes()


def _exited(pid: int) -> bool:
    """The child is a zombie or gone (reaped). The reaper may reap it between the open and the read: ESRCH."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (FileNotFoundError, ProcessLookupError):
        return True


def test_a_forked_child_is_timed_to_its_exit_not_to_the_first_wait(tmp_path):
    # Regression (002-ENGINE/CONVERT-BUILD-TESTS-FAST R1-1): the reference build's seconds ran until its first waiter,
    # the SIGKILL test's end, so the 10 s bound timed that test.
    start = time.monotonic()
    pid = _fork_cli(tmp_path, ["-h"])
    reaped = _reaper(pid, start)
    deadline = start + 15
    while not _exited(pid) and time.monotonic() < deadline:
        time.sleep(0.001)
    time.sleep(0.05)  # a slow first waiter
    waited = time.monotonic() - start
    code, seconds = reaped(15)
    assert code == 0
    assert seconds < waited  # a time taken at the wait comes after `waited`


# --- SIGKILL: first, while the reference builds; it needs the reference's bytes only at its end.


def _item_lines(path: Path) -> int:
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        return -1
    lines = text.split(b"\n")[:-1]  # complete lines only
    return sum(1 for line in lines if line.startswith((b"tensor ", b"copy ")))


# Seconds a killed run's child holds before its full check: past any kill the test sends, so a kill after the last item
# line always lands before the manifest, however late; bounded, so an orphaned child (pytest itself killed) exits.
HOLD = 60.0


def _forked_build(sources: Path, model: Path) -> int:
    """cli.main build --jobs 2 in a forked child (_fork_cli) with its output dropped, holding HOLD s before the full
    check (the window for a kill after the last item line). Returns the child's PID."""
    full_check = verify.full_check

    def held(*args, **kwargs):
        time.sleep(HOLD)
        return full_check(*args, **kwargs)

    return _fork_cli(
        sources, _build_argv(sources, model, "--jobs", "2"), before=lambda: setattr(verify, "full_check", held)
    )


def _killed_run(sources: Path, model: Path, at: int, n: int, extra: float, semaphores: list[str]) -> bool:
    """Starts the build and SIGKILLs its process group once the journal holds `at` item lines (plus `extra`
    seconds). A point before the end that the last run already overshot moves to one item past what this run found,
    so every kill lands after the run made progress. False, so the caller draws again, if the build exited, or
    renamed its manifest, before the kill: since the hold before the full check (HOLD), only when the child crashed.
    Unlinks the build's semaphores, adding their names to `semaphores`."""
    before = _item_lines(model / journal.NAME)
    target = max(at, before + 1) if at < n else at
    pid = _forked_build(sources, model)

    def exited() -> bool:
        return os.waitpid(pid, os.WNOHANG) != (0, 0)

    try:
        while _item_lines(model / journal.NAME) < target:
            if exited():
                return False
            time.sleep(0.002)
        time.sleep(extra)
        if exited():
            return False
        os.killpg(pid, signal.SIGKILL)
        return not (model / MANIFEST).exists()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
        semaphores += unlink_semaphores(pid)


# ~53.3 MiB: one full build at the floor of SHAPE, which the killed runs start and the rerun finishes (on disk ~32 MiB
# counted, the first killed child's Pack and Coded Pack headers (D each): its killed workers' bytes are not; on tmpfs
# all of it).
# As pytest_host runs it (tmpfs, eatmydata): 2.08-2.12 s at load 2.6-3.5 (30 runs), 2.93-3.30 s at load 16-27 (10
# runs, 22 CPU spinners) (002-ENGINE/SIGKILL-TEST-SLOW-OUTLIERS). Both killed builds spawn their workers in their own
# process group (a torch import each), so no faster version keeps its coverage (002-ENGINE/CONVERT-BUILD-TESTS-FAST).
@pytest.mark.usefixtures("reference_build")  # started, not waited for
def test_two_sigkills_and_a_rerun_give_the_reference_bytes_redoing_nothing(sources, n, tmp_path, request):
    rng = np.random.default_rng(20261104)
    semaphores = []
    for attempt in range(3):
        model = tmp_path / f"model-{attempt}"
        # One kill per window only this test reaches: mid-conversion (workers in flight) and after the last item line
        # before the manifest. Each build pays ~1.3 s of worker spawn; the torn-line and re-hash tests cover the split.
        points = [*sorted(int(p) for p in rng.choice(n, size=1, replace=False)), n]
        extra = float(rng.uniform(0, 0.3))
        if all(_killed_run(sources, model, p, n, extra if p == n else 0.0, semaphores) for p in points):
            break
    else:
        pytest.fail("a build exited before its kill in 3 attempts")
    held = _item_lines(model / journal.NAME)
    assert not (model / MANIFEST).exists()  # every kill landed before the manifest's rename
    assert semaphores  # the prefix reaches the pool's semaphores, so none of the killed builds' is left
    summary = _build(sources, model)
    # The last kill comes after the last item line, so held is n here; the split of a resume mid-conversion into
    # skipped and converted items is checked by the torn-line and re-hash tests (converted 1).
    assert (summary.skipped, summary.mismatches, summary.converted) == (held, 0, n - held)
    lines = journal.read(model / journal.NAME).lines
    items = [line.key for line in lines if not isinstance(line, journal.Header)]
    assert len(items) == len(set(items)) == n
    _assert_reference(model, request.getfixturevalue("ref_bytes"))


# ~53.3 MiB: one full build at the floor of SHAPE, killed only after its last item line (on disk ~32 MiB counted, as
# for the SIGKILL test above).
def test_a_kill_after_the_last_item_line_lands_before_the_manifest_however_late(sources, n, tmp_path):
    # Regression (002-ENGINE/SIGKILL-TEST-SLOW-OUTLIERS): the child slept 0.4 s before its full check, so a kill more
    # than ~0.44 s after the last item line (quiet) found the manifest, and the SIGKILL test redrew its attempt.
    model, semaphores = tmp_path / "model", []
    assert _killed_run(sources, model, n, n, 0.6, semaphores)
    assert _item_lines(model / journal.NAME) == n
    assert not (model / MANIFEST).exists()


def test_the_directory_holds_the_eight_files_the_manifest_and_the_journal(reference):
    assert sorted(os.listdir(reference)) == sorted([*FILES, MANIFEST, journal.NAME])


def test_gguf_py_lists_every_planned_tensor_at_its_offset(reference, mini_plan_, coded_plan_):
    files = ((PACK_FILE, mini_plan_.pack), (ENGRAM_FILE, mini_plan_.engram), (CODED_FILE, coded_plan_.entries))
    for name, entries in files:
        reader = gguf.GGUFReader(reference / name)
        assert [(t.name, int(t.data_offset)) for t in reader.tensors] == [(e.name, e.offset) for e in entries]


def test_the_pack_is_major_2_without_routed_experts_in_bf16_and_fp32(reference):
    reader = gguf.GGUFReader(reference / PACK_FILE)

    def value(key):
        return reader.get_field(f"ttiom-pack.{key}").contents()

    assert value("version_major") == 2
    assert [t.name for t in reader.tensors if ".ffn.experts." in t.name] == []
    assert set(value("tensor.format")) == {0, 1}
    assert (value("expert.layers"), value("expert.count")) == (SHAPE.layers, SHAPE.experts)


def test_the_manifest_follows_formats_md(reference, sources, mini_plan_):
    m = json.loads((reference / MANIFEST).read_text())
    assert list(m) == ["format", "version", "model", "created", "converter", "checksum", "files"]
    assert (m["format"], m["version"], m["model"]) == ("ttiom-manifest", [1, 1], "DeepSeek-V4.1-Flash-1017")
    assert m["converter"] == plan.converter()
    assert m["checksum"] == {"algorithm": "xxh3-128", "piece_bytes": 268435456}
    assert len(m["created"]) == 20 and m["created"].endswith("Z")
    files = {f["name"]: f for f in m["files"]}
    assert [f["name"] for f in m["files"]] == FILES
    ckpt = sources / "checkpoint"
    for f in m["files"]:
        assert f["size"] == (reference / f["name"]).stat().st_size
    pack_entry, engram_entry, coded_entry = files[PACK_FILE], files[ENGRAM_FILE], files[CODED_FILE]
    for e, d, role, fmt, version in (
        (pack_entry, PACK_D, "device-pack", "ttiom-pack", [2, 0]),
        (engram_entry, ENGRAM_D, "engram", "ttiom-engram", [1, 0]),
        (coded_entry, PACK_D, "coded-pack", "ttiom-coded", [1, 0]),
    ):
        assert (e["role"], e["format"], e["version"], e["covers"], e["header_bytes"]) == (
            role,
            fmt,
            version,
            "header",
            d,
        )
        assert e["checksum"] == cs_file(reference / e["name"], 0, d).hex()
    reader = gguf.GGUFReader(reference / PACK_FILE)
    source_files = reader.get_field("ttiom-pack.source.files").contents()
    used = sorted({source_files[int(i)] for i in reader.get_field("ttiom-pack.tensor.source_file").contents()})
    shards = [s for s in source_files if s in used]
    assert pack_entry["sources"] == [{"name": s, "size": (ckpt / s).stat().st_size, "checksum": None} for s in shards]
    # § Manifest, The Coded Pack's entry: the checkpoint shards that hold the expert matrices, in checkpoint order
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    expert = re.compile(r"layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight")
    expert_shards = sorted({f for name, f in index.items() if expert.fullmatch(name)})
    assert expert_shards and set(expert_shards) <= set(shards)
    assert coded_entry["sources"] == [
        {"name": s, "size": (ckpt / s).stat().st_size, "checksum": None} for s in expert_shards
    ]
    assert list(coded_entry) == list(pack_entry)
    engram_reader = gguf.GGUFReader(reference / ENGRAM_FILE)
    engram_files = engram_reader.get_field("ttiom-engram.source.files").contents()
    assert [s["name"] for s in engram_entry["sources"]] == engram_files
    assert engram_files[-1] == SHARDS[0]
    for s in engram_entry["sources"][:-1]:
        assert s == {"name": s["name"], "size": (ckpt / s["name"]).stat().st_size, "checksum": None}
    shard1 = sources / "ista" / SHARDS[0]
    assert engram_entry["sources"][-1] == {
        "name": SHARDS[0],
        "size": shard1.stat().st_size,
        "checksum": cs_file(shard1).hex(),
    }
    copies = [(s, sources / "ista" / s, "ista-shard", "gguf", [3, 0]) for s in SHARDS]
    copies.append(
        (
            PROFILE_FILE,
            sources / "profile" / PROFILE_FILE,
            "usage-profile",
            "ttiom-usage-profile",
            [usage_profile.VERSION_MAJOR, usage_profile.VERSION_MINOR],
        )
    )
    for name, src, role, fmt, version in copies:
        e, digest = files[name], cs_file(src).hex()
        assert (e["role"], e["format"], e["version"], e["covers"], e["checksum"]) == (
            role,
            fmt,
            version,
            "file",
            digest,
        )
        assert "header_bytes" not in e
        assert e["sources"] == [{"name": src.name, "size": src.stat().st_size, "checksum": digest}]
    verify.full_check(reference, shape=_shape())


def test_a_failing_free_space_check_leaves_model_dir_empty(sources, mini_plan_, coded_plan_, tmp_path, monkeypatch):
    def no_room(planned, model_dir):
        # Room for every output: the Pack, Engram, the copies and the Coded Pack.
        copies = {c.name: c.size for c in mini_plan_.copies}
        sizes = {PACK_FILE: mini_plan_.pack_bytes, ENGRAM_FILE: mini_plan_.engram_bytes, CODED_FILE: coded_plan_.bytes}
        assert planned == sizes | copies
        raise plan.PlanError(f"{model_dir}: no room")

    monkeypatch.setattr(plan, "check_room", no_room)
    model = tmp_path / "model"
    with pytest.raises(plan.PlanError, match="no room"):
        build.build(
            sources / "checkpoint", sources / "ista", model, 2, False, profile=sources / "profile" / PROFILE_FILE
        )
    assert not model.exists() or not os.listdir(model)


def _raise_errno(code: int):
    def fallocate(fd, offset, size):
        raise OSError(code, os.strerror(code))

    return fallocate


# ~16 MiB: the Pack header (D) is written before the reservation fails.
def test_no_room_for_the_reservation_fails_the_build_at_the_headers(sources, tmp_path, monkeypatch):
    monkeypatch.setattr(os, "posix_fallocate", _raise_errno(errno.ENOSPC))
    model = tmp_path / "model"
    with pytest.raises(build.BuildError, match=f"{PACK_FILE}.*{os.strerror(errno.ENOSPC)}"):
        _build(sources, model)
    assert not any(isinstance(line, journal.Header) for line in journal.read(model / journal.NAME).lines)


@pytest.mark.parametrize("code", [errno.EOPNOTSUPP, errno.EINVAL])
def test_an_unsupported_reservation_leaves_the_file_at_its_size(tmp_path, monkeypatch, code):
    path = tmp_path / "file"
    path.write_bytes(b"header")
    os.truncate(path, 1 << 20)
    monkeypatch.setattr(os, "posix_fallocate", _raise_errno(code))
    step.fallocate(path, 1 << 20)
    assert path.stat().st_size == 1 << 20


def test_the_content_checks_pass_on_the_mini_directory(reference, sources):
    from . import checks

    checks.dense(reference, sources / "checkpoint")
    checks.engram_rows(reference, sources / "checkpoint", n=10**9, seed=0)
    checks.hash_tables(reference, sources / "ista")
    checks.copies(reference, sources / "ista", profile=sources / "profile" / PROFILE_FILE)


# --- resume, refuse, restart, up to date: on copies of the reference directory (only the sources' mtimes enter the
# plan hash). A directory killed before its manifest is a copy without manifest.json.


@pytest.fixture(scope="module")
def ref_bytes(reference):
    """name -> cs of the 7 files, and the manifest without `created`."""
    out = {name: cs_file(reference / name) for name in FILES}
    out[MANIFEST] = _manifest(reference)
    return out


def _manifest(model: Path) -> dict:
    m = json.loads((model / MANIFEST).read_text())
    m.pop("created")
    return m


def _assert_reference(model: Path, ref_bytes: dict) -> None:
    assert sorted(os.listdir(model)) == sorted([*FILES, MANIFEST, journal.NAME])
    assert {name: cs_file(model / name) for name in FILES} == {k: v for k, v in ref_bytes.items() if k != MANIFEST}
    assert _manifest(model) == ref_bytes[MANIFEST]


def _snapshot(model: Path) -> dict:
    return {p.name: (cs_file(p), p.stat().st_mtime_ns) for p in sorted(model.iterdir())}


@pytest.fixture(scope="module")
def pristine(reference, ref_bytes):
    """The reference's files over LINKED, name -> (bytes, mtime_ns): what copy_of restores them to. ~53 MiB of RAM for
    the module instead of ~53 MiB written per copy."""
    return {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(reference.iterdir()) if p.stat().st_size > LINKED
    }


@pytest.fixture
def copy_of(reference, ref_bytes, pristine, tmp_path):
    """copy_of(manifest=True) -> a Model Directory of the test's own: the small files copied, the others hard links to
    the reference's, which the test may change in place (a resume rewrites a tensor, _overwrite flips a byte; --restart
    unlinks them first). When the test ends, a changed linked file gets its bytes and mtime back and must match
    ref_bytes again. A full copy wrote ~101 MiB per test (docs/TESTING_MANUAL.md § Test disk writes)."""
    model = tmp_path / "model"

    def make(manifest: bool = True) -> Path:
        model.mkdir()
        for path in sorted(reference.iterdir()):
            if path.name in pristine:
                os.link(path, model / path.name)
            elif manifest or path.name != MANIFEST:
                shutil.copy2(path, model / path.name)
        return model

    yield make
    for name, (want, mtime) in pristine.items():
        path = reference / name
        st = path.stat()
        if (st.st_mtime_ns, st.st_size) != (mtime, len(want)):
            restore_blocks(path, want)
            os.utime(path, ns=(st.st_atime_ns, mtime))
            assert cs_file(path) == ref_bytes[name], f"{name} not restored"


def _build(sources: Path, model: Path, jobs: int = 2, restart: bool = False) -> build.Summary:
    return build.build(
        sources / "checkpoint", sources / "ista", model, jobs, restart, profile=sources / "profile" / PROFILE_FILE
    )


def _journal_lines(model: Path) -> list[str]:
    return (model / journal.NAME).read_text().splitlines(keepends=True)


def _overwrite(model: Path, line: str) -> str:
    """Flips the first byte of the tensor that journal line names; returns '<file>: <tensor>'."""
    _, file, _, name, _ = line.split()
    (t,) = [t for t in gguf.GGUFReader(model / file).tensors if t.name == name]
    offset = int(t.data_offset)
    with open(model / file, "r+b") as f:
        f.seek(offset)
        b = f.read(1)
        f.seek(offset)
        f.write(bytes([b[0] ^ 0xFF]))
    return f"{file}: {name}"


def test_a_changed_source_mtime_refuses_until_restart_which_deletes_every_output(
    sources, tmp_path, copy_of, monkeypatch
):
    # The sources' symlinks show the cached files' mtimes: the changed shard is a copy of its own.
    own = tmp_path / "sources"
    shutil.copytree(sources, own, copy_function=os.symlink)
    model = copy_of()
    shard = min((own / "checkpoint").glob("*.safetensors"), key=lambda p: p.stat().st_size)
    shard.unlink()
    shutil.copy2(sources / "checkpoint" / shard.name, shard)
    os.utime(shard, ns=(shard.stat().st_atime_ns, shard.stat().st_mtime_ns + 10**9))
    before = _snapshot(model)
    with pytest.raises(build.BuildError, match="--restart"):
        _build(own, model)
    assert _snapshot(model) == before

    # --restart: stopped at the room check, right after the outputs went (a rebuild from nothing is the SIGKILL test's).
    def stop(*args):
        raise RuntimeError("stopped")

    monkeypatch.setattr(plan, "check_room", stop)
    with pytest.raises(RuntimeError, match="stopped"):
        _build(own, model, restart=True)
    assert sorted(before) == sorted([*FILES, MANIFEST, journal.NAME])
    assert os.listdir(model) == []  # the 8 files (the Coded Pack among them), the manifest and the journal


def test_a_torn_last_journal_line_is_dropped_and_its_item_redone(sources, ref_bytes, copy_of):
    model = copy_of(manifest=False)
    lines = _journal_lines(model)
    (model / journal.NAME).write_text("".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2])
    summary = _build(sources, model)
    assert (summary.converted, summary.mismatches) == (1, 0)
    _assert_reference(model, ref_bytes)


def test_the_rehash_finds_the_last_tensor_overwritten_and_reconverts_it(sources, ref_bytes, copy_of):
    model = copy_of(manifest=False)
    lines = _journal_lines(model)
    (i,) = [i for i, line in enumerate(lines) if line.startswith(f"tensor {PACK_FILE} ")][:1]
    lines.append(lines.pop(i))  # line order is free: now the last journaled tensor
    (model / journal.NAME).write_text("".join(lines))
    _overwrite(model, lines[-1])
    summary = _build(sources, model)
    assert (summary.rehashed, summary.mismatches, summary.converted) == (2, 1, 1)
    _assert_reference(model, ref_bytes)


def test_a_scale_byte_of_253_fails_the_build_naming_the_tensor_and_range(sources, copy_of, tmp_path):
    # A resume that redoes one Coded Pack tensor from a checkpoint with one scale byte 253: the copied shard keeps its
    # size and mtime, so the plan hash holds. The worker checks the scales before any write, so the Model Directory's
    # files (hard links to the reference's, which copy_of's teardown would quietly restore) stay as they were.
    tensor = "layers.1.ffn.experts.1.w3.scale"
    weight = tensor.removesuffix("scale") + "weight"
    checkpoint = Checkpoint(sources / "checkpoint")
    own = tmp_path / "sources"
    (own / "checkpoint").mkdir(parents=True)
    for p in sorted((sources / "checkpoint").iterdir()):
        os.symlink(p.resolve(), own / "checkpoint" / p.name)
    for d in ("ista", "profile"):
        os.symlink((sources / d).resolve(), own / d)
    info = checkpoint.tensors[tensor]
    shard = own / "checkpoint" / info.file
    shard.unlink()
    shutil.copyfile(sources / "checkpoint" / info.file, shard)
    with open(shard, "r+b") as f:
        f.seek(info.offset + 7)
        f.write(bytes([253]))
    st = (sources / "checkpoint" / info.file).stat()
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))

    model = copy_of(manifest=False)
    lines = _journal_lines(model)
    (line,) = [x for x in lines if x.startswith(f"tensor {CODED_FILE} ") and f" {weight} " in x]
    lines.remove(line)
    (model / journal.NAME).write_text("".join(lines))
    before = {k: v for k, v in _snapshot(model).items() if k != journal.NAME}
    lo = int(checkpoint.read(tensor).min())
    with pytest.raises(ValueError, match=rf"layers\.1\.ffn\.experts\.1\.w3\.weight: scale bytes {lo}\.\.253"):
        _build(own, model)
    assert {k: v for k, v in _snapshot(model).items() if k != journal.NAME} == before
    assert not (model / MANIFEST).exists() and not (model / build.MANIFEST_TMP).exists()


def test_an_early_tensor_overwritten_fails_the_check_then_a_rerun_redoes_it(sources, ref_bytes, copy_of):
    model = copy_of(manifest=False)
    lines = _journal_lines(model)
    early = next(line for line in lines[:-2] if line.startswith(f"tensor {PACK_FILE} "))
    where = _overwrite(model, early)
    with pytest.raises(build.BuildError, match=re.escape(where)):
        _build(sources, model)
    assert not (model / MANIFEST).exists() and not (model / build.MANIFEST_TMP).exists()
    assert early not in _journal_lines(model)
    assert _build(sources, model).converted == 1
    _assert_reference(model, ref_bytes)


def test_a_copy_whose_source_fails_the_check_keeps_its_line_and_asks_for_restart(sources, copy_of):
    # A profile copy the full check refuses (its magic "TTIOM-UX"), journaled as copied intact: the source was bad, so
    # redoing the copy would give the same bytes. Only the full check at the build's end finds it.
    model = copy_of(manifest=False)
    profile = model / PROFILE_FILE
    with open(profile, "r+b") as f:
        f.seek(7)
        f.write(b"X")
    j = journal.read(model / journal.NAME)
    line = journal.Copy(PROFILE_FILE, cs_file(profile))
    journal.rewrite(model / journal.NAME, j.plan_hash, [line if x.key == line.key else x for x in j.lines])
    with pytest.raises(build.BuildError, match=f"{PROFILE_FILE}.*source.*--restart"):
        _build(sources, model)
    assert f"{line.text()}\n" in _journal_lines(model)
    assert not (model / MANIFEST).exists() and not (model / build.MANIFEST_TMP).exists()


@pytest.mark.parametrize("only", [None, CODED_FILE])
def test_model_directory_files_without_a_journal_refuse(sources, copy_of, only):
    model = copy_of()
    (model / journal.NAME).unlink()
    if only is not None:  # that file alone is enough to refuse
        for p in model.iterdir():
            if p.name != only:
                p.unlink()
    before = _snapshot(model)
    assert CODED_FILE in before
    with pytest.raises(build.BuildError, match=f"{only or PACK_FILE} is there but no journal.*--restart"):
        _build(sources, model)
    assert _snapshot(model) == before


def test_a_complete_directory_is_up_to_date_and_untouched(sources, copy_of):
    model = copy_of()
    before = _snapshot(model)
    summary = _build(sources, model)
    assert summary.up_to_date and summary.converted == 0
    assert _snapshot(model) == before


# --- the CLI, progress and summary


# The 10 s bound counts only on a quiet machine, a load under the physical core count and a /proc/pressure/io
# `full avg60` under 5 (docs/TESTING_MANUAL.md § Test duration): the build takes 3.0-4.4 s quiet but 26.6 s at load
# ~28-30, when the other builds here are 10-20x slower too. Under load the fixture's 180 s ceiling still catches a hung
# build (002-ENGINE/CONVERT-CLI-BUILD-10S-UNDER-LOAD).
def test_the_cli_build_exits_0_within_10_s(cli_run):
    _, run, seconds, load, pressure = cli_run
    assert run.returncode == 0, run.stderr
    if _quiet(load, _physical_cores(), pressure):
        assert seconds < 10, f"{seconds:.1f} s at load {load}, io full avg60 {pressure}"


# The real two-line format, `some` first, with a `full` avg60 that differs from `some`'s.
PRESSURE_IO = """\
some avg10=3.10 avg60=7.25 avg300=4.00 total=123456789
full avg10=1.50 avg60=2.43 avg300=1.20 total=98765432
"""


def test_the_build_time_bound_applies_only_on_a_quiet_machine(tmp_path):
    quiet = [(2.0, 16, 1.0), (15.99, 16, 1.0), (None, 16, 1.0), (30.0, None, 1.0), (2.0, 16, 4.99), (2.0, 16, None)]
    assert all(_quiet(load, cores, pressure) for load, cores, pressure in quiet)
    busy = [(16.0, 16, 1.0), (30.5, 16, 1.0), (2.0, 16, 5.0), (2.0, 16, 36.0), (30.0, None, 6.0)]
    assert not any(_quiet(load, cores, pressure) for load, cores, pressure in busy)
    (loadavg := tmp_path / "loadavg").write_text("28.41 30.02 25.00 3/900 123\n")
    assert _load1(loadavg) == 28.41
    loadavg.write_text("busy\n")
    assert _load1(loadavg) is None and _load1(tmp_path / "missing") is None
    (io := tmp_path / "io").write_text(PRESSURE_IO)
    assert _io_full60(io) == 2.43
    for text in ["", PRESSURE_IO.splitlines()[0] + "\n", "full avg10=1.50 avg60=busy avg300=1.20 total=1\n"]:
        io.write_text(text)
        assert _io_full60(io) is None, text
    assert _io_full60(tmp_path / "missing") is None
    if Path("/proc/pressure/io").exists():
        assert isinstance(_io_full60(), float)
    cores = _physical_cores()
    assert isinstance(cores, int) and cores > 0


def _summary(stdout: str) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in stdout.splitlines() if ": " in line)


def test_progress_goes_to_stderr_and_the_summary_to_stdout(cli_run, mini_plan_, coded_plan_, n):
    _, run, _, _, _ = cli_run
    progress = [line for line in run.stderr.splitlines() if line.startswith("ttiom-convert: ")]
    phases = [line.split(": ")[1] for line in progress]
    assert phases[:2] == ["plan", "state"] and phases[-1] == "check"
    n_experts = len(coded_plan_.entries)  # the Coded Pack's
    n_dense = len(mini_plan_.pack)
    counts = f"experts 0/{n_experts}, dense 0/{n_dense}, engram 0/{len(mini_plan_.engram)}, copies 0/5"
    assert counts in progress[0]
    done = f"experts {n_experts}/{n_experts}, dense {n_dense}/{n_dense}"
    assert done in progress[-1] and re.search(
        r"GB, [\d.]+ MB/s, elapsed [\d.]+ s, ETA .*, RSS [\d.]+ GB$", progress[-1]
    )
    s = _summary(run.stdout)
    sizes = dict(item.rsplit(" ", 1) for item in s["files"].split(", "))
    assert sizes == {name: str((cli_run[0] / name).stat().st_size) for name in FILES}
    assert f"{PACK_FILE} bf16" in s["tensors"] and f"{ENGRAM_FILE} I8 2" in s["tensors"]
    assert f"{CODED_FILE} coded {len(coded_plan_.entries)}" in s["tensors"]
    assert s["items"] == f"converted {n}, skipped 0, re-hashed 0, mismatches 0"
    assert re.fullmatch(r"(\w+ [\d.]+ s, )+total [\d.]+ s", s["elapsed"]) and "convert" in s["elapsed"]
    assert re.fullmatch(r"[\d.]+ MB/s", s["throughput"])
    assert float(s["peak RSS"].removesuffix(" GB")) > 0.3  # the parent and its workers, each with torch


def _env(monkeypatch, sources: Path, model: Path) -> None:
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(sources / "checkpoint"))
    monkeypatch.setenv("TTIOM_ISTA_DIR", str(sources / "ista"))
    monkeypatch.setenv("TTIOM_MODEL_DIR", str(model))


# ~53.3 MiB: one full build at --jobs 3, at the floor of SHAPE.
def test_no_subcommand_builds_from_the_env_vars_and_jobs_3_gives_the_same_bytes(
    sources, ref_bytes, tmp_path, monkeypatch, mini_profile, capsys
):
    model = tmp_path / "model"
    _env(monkeypatch, sources, model)
    assert cli.main(["--jobs", "3"]) == 0
    _assert_reference(model, ref_bytes)


def test_flags_win_over_the_env_vars(sources, tmp_path, monkeypatch, mini_profile, capsys, copy_of):
    model = copy_of()
    _env(monkeypatch, tmp_path / "bogus", tmp_path / "bogus-model")
    argv = ["--checkpoint-dir", str(sources / "checkpoint"), "--ista-dir", str(sources / "ista")]
    assert cli.main([*argv, "--model-dir", str(model)]) == 0
    assert capsys.readouterr().out.startswith("up to date\n")
    assert not (tmp_path / "bogus-model").exists()


@pytest.mark.parametrize("name", ["TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR"])
def test_a_dir_without_flag_or_env_var_exits_1_naming_the_var(sources, tmp_path, monkeypatch, capsys, name):
    _env(monkeypatch, sources, tmp_path / "model")
    monkeypatch.delenv(name)
    monkeypatch.setattr(sys, "argv", ["ttiom-convert"])  # the bare console script
    assert cli.main() == 1
    err = capsys.readouterr().err
    assert err.startswith("ttiom-convert: error: ") and name in err
    assert not (tmp_path / "model").exists()


def test_help_and_the_other_subcommands_still_parse(capsys, monkeypatch):
    for name in ("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR"):
        monkeypatch.delenv(name, raising=False)  # so a misread sys.argv fails instead of building from machine.env
    monkeypatch.setattr(sys, "argv", ["ttiom-convert", "--help"])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "build" in out and "strata" in out and "verify" in out
    assert "coded-pack" not in out  # build writes the Coded Pack
    assert cli.main(["coded-pack"]) == 2  # build, which takes no positional argument
    assert cli.main(["build", "--jobs", "0"]) == 2
