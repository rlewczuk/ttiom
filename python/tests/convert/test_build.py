# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert build on the mini sources, through build.build, cli.main and the console script. A reference
directory is built once; every scenario works on a copy of it (or of the sources) and compares its bytes with it.
Expected values come from gguf-py's reader, docs/formats.md § Manifest and VERIFY's full check."""

import _multiprocessing
import contextlib
import errno
import json
import multiprocessing.synchronize
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

import gguf
import numpy as np
import pytest

from ttiom.convert import build, cli, journal, plan, testing, verify
from ttiom.convert.gguf import cs_file
from ttiom.convert.plan import ENGRAM_D, ENGRAM_FILE, PACK_D, PACK_FILE, PROFILE_FILE, make_plan
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.ref import usage_profile

SHARDS = [verify.shard_name(i) for i in range(4)]
FILES = [PACK_FILE, ENGRAM_FILE, *SHARDS, PROFILE_FILE]
MANIFEST = "manifest.json"


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """The mini sources with their mini profile: root/checkpoint, root/ista, root/profile/usage-profile.shipped."""
    root = tmp_path_factory.mktemp("build-sources")
    testing.write_mini_checkpoint(root / "checkpoint")
    testing.write_mini_ista(root / "ista", root / "checkpoint")
    (root / "profile").mkdir()
    testing.write_mini_profile(root / "profile" / PROFILE_FILE, testing.DEFAULT_SHAPE, seed=0)
    return root


@pytest.fixture(scope="module")
def mini_plan_(sources):
    return make_plan(Checkpoint(sources / "checkpoint"), Ista(sources / "ista"), sources / "profile" / PROFILE_FILE)


# cli.main in a process of its own. The console script would copy the committed 40 × 384 profile, which the full
# check of the mini shape refuses, so the driver points PLAN's default profile at the mini one first (the build's
# profile= hook is never a CLI flag).
DRIVER = """
import sys
from pathlib import Path
from ttiom.convert import cli, plan
profile, *argv = sys.argv[1:]
plan._default_profile = lambda: Path(profile)
sys.exit(cli.main(argv))
"""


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


def _cli_argv(sources: Path, model: Path, *args: str) -> list[str]:
    return [sys.executable, "-c", DRIVER, str(sources / "profile" / PROFILE_FILE), *_build_argv(sources, model, *args)]


@pytest.fixture(scope="module")
def cli_run(sources, tmp_path_factory):
    """The reference build: ttiom-convert build --jobs 2 in its own process, timed, with its output."""
    model = tmp_path_factory.mktemp("build-reference") / "model"
    start = time.monotonic()
    run = subprocess.run(_cli_argv(sources, model, "--jobs", "2"), capture_output=True, text=True, timeout=120)
    return model, run, time.monotonic() - start


@pytest.fixture(scope="module")
def reference(cli_run):
    """The reference Model Directory."""
    model, run, _ = cli_run
    assert run.returncode == 0, run.stderr
    return model


@pytest.fixture
def mini_profile(sources, monkeypatch):
    """In-process cli.main copies the mini profile, as DRIVER does."""
    monkeypatch.setattr(plan, "_default_profile", lambda: sources / "profile" / PROFILE_FILE)


def _shape() -> verify.ModelShape:
    return verify.ModelShape(**testing.model_shape())


def test_write_mini_profile_is_a_valid_profile_of_the_mini_shape(tmp_path):
    shape = testing.DEFAULT_SHAPE
    testing.write_mini_profile(tmp_path / "p", shape, seed=3)
    p = usage_profile.check(tmp_path / "p", shape.layers, shape.experts)
    assert (p.counts.shape, p.k, p.source, p.model) == ((4, 8), 2, "ttiom.convert.testing", plan.MODEL_NAME)
    assert (p.counts.sum(axis=1) == p.k * p.tokens).all()
    testing.write_mini_profile(tmp_path / "q", shape, seed=3)
    assert (tmp_path / "p").read_bytes() == (tmp_path / "q").read_bytes()


def test_the_directory_holds_the_seven_files_the_manifest_and_the_journal(reference):
    assert sorted(os.listdir(reference)) == sorted([*FILES, MANIFEST, journal.NAME])


def test_gguf_py_lists_every_planned_tensor_at_its_offset(reference, mini_plan_):
    for name, entries in ((PACK_FILE, mini_plan_.pack), (ENGRAM_FILE, mini_plan_.engram)):
        reader = gguf.GGUFReader(reference / name)
        assert [(t.name, int(t.data_offset)) for t in reader.tensors] == [(e.name, e.offset) for e in entries]


def test_the_manifest_follows_formats_md(reference, sources, mini_plan_):
    m = json.loads((reference / MANIFEST).read_text())
    assert list(m) == ["format", "version", "model", "created", "converter", "checksum", "files"]
    assert (m["format"], m["version"], m["model"]) == ("ttiom-manifest", [1, 0], "DeepSeek-V4.1-Flash-1017")
    assert m["converter"] == plan.converter()
    assert m["checksum"] == {"algorithm": "xxh3-128", "piece_bytes": 268435456}
    assert len(m["created"]) == 20 and m["created"].endswith("Z")
    files = {f["name"]: f for f in m["files"]}
    assert [f["name"] for f in m["files"]] == FILES
    ckpt = sources / "checkpoint"
    for f in m["files"]:
        assert f["size"] == (reference / f["name"]).stat().st_size
    pack_entry, engram_entry = files[PACK_FILE], files[ENGRAM_FILE]
    for e, d, role, fmt in (
        (pack_entry, PACK_D, "device-pack", "ttiom-pack"),
        (engram_entry, ENGRAM_D, "engram", "ttiom-engram"),
    ):
        assert (e["role"], e["format"], e["version"], e["covers"], e["header_bytes"]) == (
            role,
            fmt,
            [1, 0],
            "header",
            d,
        )
        assert e["checksum"] == cs_file(reference / e["name"], 0, d).hex()
    reader = gguf.GGUFReader(reference / PACK_FILE)
    source_files = reader.get_field("ttiom-pack.source.files").contents()
    used = sorted({source_files[int(i)] for i in reader.get_field("ttiom-pack.tensor.source_file").contents()})
    shards = [s for s in source_files if s in used]
    assert pack_entry["sources"] == [{"name": s, "size": (ckpt / s).stat().st_size, "checksum": None} for s in shards]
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


def test_a_failing_free_space_check_leaves_model_dir_empty(sources, tmp_path, monkeypatch):
    def no_room(plan_, model_dir):
        raise plan.PlanError(f"{model_dir}: no room")

    monkeypatch.setattr(plan, "check_free_space", no_room)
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
    build._fallocate(path, 1 << 20)
    assert path.stat().st_size == 1 << 20


def test_the_content_checks_pass_on_the_mini_directory(reference, sources):
    from . import checks

    layers = range(testing.DEFAULT_SHAPE.layers)
    errors = checks.device_variants(reference, sources / "checkpoint", layers)
    assert [(layer, w) for layer, w, *_ in errors] == [(layer, w) for layer in layers for w in ("w1", "w3", "w2")]
    for _, _, fmt, mean, worst in errors:
        assert 0 <= mean <= worst and (worst == 0 if fmt == "bfp8_b" else 0 < worst < 0.5)
    assert {fmt for _, _, fmt, *_ in errors} == {"bfp8_b", "bfp4_b"}
    checks.dense(reference, sources / "checkpoint")
    checks.engram_rows(reference, sources / "checkpoint", n=10**9, seed=0)
    checks.hash_tables(reference, sources / "ista")
    checks.copies(reference, sources / "ista", profile=sources / "profile" / PROFILE_FILE)


# --- resume, refuse, restart, up to date: on copies of the reference directory (copy2 keeps the mtimes, so the
# plan hash still matches). A directory killed before its manifest is a copy without manifest.json.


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


def _copy(reference: Path, tmp_path: Path, manifest: bool = True) -> Path:
    model = tmp_path / "model"
    shutil.copytree(reference, model)
    if not manifest:
        (model / MANIFEST).unlink()
    return model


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


def test_a_changed_source_mtime_refuses_until_restart(reference, sources, ref_bytes, tmp_path):
    own = tmp_path / "sources"
    shutil.copytree(sources, own)
    model = _copy(reference, tmp_path)
    shard = sorted((own / "checkpoint").glob("*.safetensors"))[0]
    os.utime(shard, ns=(shard.stat().st_atime_ns, shard.stat().st_mtime_ns + 10**9))
    before = _snapshot(model)
    with pytest.raises(build.BuildError, match="--restart"):
        _build(own, model)
    assert _snapshot(model) == before
    summary = _build(own, model, jobs=1, restart=True)
    assert summary.converted == len(_journal_lines(model)) - 3  # every item: lines minus line 1 and the 2 headers
    _assert_reference(model, ref_bytes)


def test_a_torn_last_journal_line_is_dropped_and_its_item_redone(reference, sources, ref_bytes, tmp_path):
    model = _copy(reference, tmp_path, manifest=False)
    lines = _journal_lines(model)
    (model / journal.NAME).write_text("".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2])
    summary = _build(sources, model)
    assert (summary.converted, summary.mismatches) == (1, 0)
    _assert_reference(model, ref_bytes)


def test_the_rehash_finds_the_last_tensor_overwritten_and_reconverts_it(reference, sources, ref_bytes, tmp_path):
    model = _copy(reference, tmp_path, manifest=False)
    lines = _journal_lines(model)
    (i,) = [i for i, line in enumerate(lines) if line.startswith(f"tensor {PACK_FILE} ")][:1]
    lines.append(lines.pop(i))  # line order is free: now the last journaled tensor
    (model / journal.NAME).write_text("".join(lines))
    _overwrite(model, lines[-1])
    summary = _build(sources, model)
    assert (summary.rehashed, summary.mismatches, summary.converted) == (2, 1, 1)
    _assert_reference(model, ref_bytes)


def test_an_early_tensor_overwritten_fails_the_check_then_a_rerun_redoes_it(reference, sources, ref_bytes, tmp_path):
    model = _copy(reference, tmp_path, manifest=False)
    lines = _journal_lines(model)
    early = next(line for line in lines[:-2] if line.startswith(f"tensor {PACK_FILE} "))
    where = _overwrite(model, early)
    with pytest.raises(build.BuildError, match=re.escape(where)):
        _build(sources, model)
    assert not (model / MANIFEST).exists() and not (model / build.MANIFEST_TMP).exists()
    assert early not in _journal_lines(model)
    assert _build(sources, model).converted == 1
    _assert_reference(model, ref_bytes)


def test_a_copy_whose_source_fails_the_check_keeps_its_line_and_asks_for_restart(sources, tmp_path):
    # The committed 40-layer profile on the mini sources: copied intact, refused by the full check of the mini shape.
    model = tmp_path / "model"
    with pytest.raises(build.BuildError, match=f"{PROFILE_FILE}.*source.*--restart"):
        build.build(sources / "checkpoint", sources / "ista", model, 2, False)
    assert any(line.startswith(f"copy {PROFILE_FILE} ") for line in _journal_lines(model))
    assert not (model / MANIFEST).exists() and not (model / build.MANIFEST_TMP).exists()


def test_model_directory_files_without_a_journal_refuse(reference, sources, tmp_path):
    model = _copy(reference, tmp_path)
    (model / journal.NAME).unlink()
    before = _snapshot(model)
    with pytest.raises(build.BuildError, match="--restart"):
        _build(sources, model)
    assert _snapshot(model) == before


def test_a_complete_directory_is_up_to_date_and_untouched(reference, sources, tmp_path):
    model = _copy(reference, tmp_path)
    before = _snapshot(model)
    summary = _build(sources, model)
    assert summary.up_to_date and summary.converted == 0
    assert _snapshot(model) == before


# --- the CLI, progress and summary


def test_the_cli_build_exits_0_within_10_s(cli_run):
    model, run, seconds = cli_run
    assert run.returncode == 0, run.stderr
    assert seconds < 10


def _summary(stdout: str) -> dict[str, str]:
    return dict(line.split(": ", 1) for line in stdout.splitlines() if ": " in line)


def test_progress_goes_to_stderr_and_the_summary_to_stdout(cli_run, mini_plan_):
    _, run, _ = cli_run
    progress = [line for line in run.stderr.splitlines() if line.startswith("ttiom-convert: ")]
    phases = [line.split(": ")[1] for line in progress]
    assert phases[:2] == ["plan", "state"] and phases[-1] == "check"
    n_bfp = sum(1 for e in mini_plan_.pack if e.format.name.startswith("bfp"))
    counts = f"experts 0/{n_bfp}, dense 0/{len(mini_plan_.pack) - n_bfp}, engram 0/{len(mini_plan_.engram)}, copies 0/5"
    assert counts in progress[0]
    done = f"experts {n_bfp}/{n_bfp}, dense {len(mini_plan_.pack) - n_bfp}/{len(mini_plan_.pack) - n_bfp}"
    assert done in progress[-1] and re.search(
        r"GB, [\d.]+ MB/s, elapsed [\d.]+ s, ETA .*, RSS [\d.]+ GB$", progress[-1]
    )
    s = _summary(run.stdout)
    sizes = dict(item.rsplit(" ", 1) for item in s["files"].split(", "))
    assert sizes == {name: str((cli_run[0] / name).stat().st_size) for name in FILES}
    assert f"{PACK_FILE} bfp8_b" in s["tensors"] and f"{ENGRAM_FILE} I8 2" in s["tensors"]
    n = len(mini_plan_.pack) + len(mini_plan_.engram) + 5
    assert s["items"] == f"converted {n}, skipped 0, re-hashed 0, mismatches 0"
    assert re.fullmatch(r"(\w+ [\d.]+ s, )+total [\d.]+ s", s["elapsed"]) and "convert" in s["elapsed"]
    assert re.fullmatch(r"[\d.]+ MB/s", s["throughput"])
    assert float(s["peak RSS"].removesuffix(" GB")) > 0.3  # the parent and its workers, each with torch


def _env(monkeypatch, sources: Path, model: Path) -> None:
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(sources / "checkpoint"))
    monkeypatch.setenv("TTIOM_ISTA_DIR", str(sources / "ista"))
    monkeypatch.setenv("TTIOM_MODEL_DIR", str(model))


def test_no_subcommand_builds_from_the_env_vars_and_jobs_3_gives_the_same_bytes(
    sources, ref_bytes, tmp_path, monkeypatch, mini_profile, capsys
):
    model = tmp_path / "model"
    _env(monkeypatch, sources, model)
    assert cli.main(["--jobs", "3"]) == 0
    _assert_reference(model, ref_bytes)


def test_flags_win_over_the_env_vars(reference, sources, tmp_path, monkeypatch, mini_profile, capsys):
    model = _copy(reference, tmp_path)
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
    assert "build" in capsys.readouterr().out
    assert cli.main(["build", "--jobs", "0"]) == 2


# --- SIGKILL


def _item_lines(path: Path) -> int:
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        return -1
    lines = text.split(b"\n")[:-1]  # complete lines only
    return sum(1 for line in lines if line.startswith((b"tensor ", b"copy ")))


# The killed build's resource tracker dies in its process group, so nobody unlinks the named semaphores of its
# spawn-context pool: they would stay in the shared /dev/shm (sem.mp-<random>). The child names them
# mp-ttiomtest-<its pid>-..., and the parent unlinks them after the kill.
SEM_PREFIX = "mp-ttiomtest-"


def _unlink_semaphores(pid: int) -> list[str]:
    names = [path.name.removeprefix("sem.") for path in Path("/dev/shm").glob(f"sem.{SEM_PREFIX}{pid}-*")]
    for name in names:
        with contextlib.suppress(FileNotFoundError):
            _multiprocessing.sem_unlink(f"/{name}")
    return names


def _forked_build(sources: Path, model: Path, delay: float) -> int:
    """cli.main build --jobs 2 in a child forked from this process (no second import of torch), in a process group of
    its own with its output dropped, as DRIVER does but sleeping `delay` s before the full check (the window for a
    kill after the last item line). Returns the child's PID."""
    # The idle BLAS and OpenMP pools of this process make Python warn; the child never enters them: its own side
    # of the build runs numpy, xxhash and Python threads, and its workers are spawned afresh.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "This process .* is multi-threaded", DeprecationWarning)
        pid = os.fork()
    if pid:
        with contextlib.suppress(ProcessLookupError):
            os.setpgid(pid, pid)  # also in the child: the group exists before either side goes on
        return pid
    code = 70
    try:
        os.setpgid(0, 0)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.dup2(null, 2)
        sys.stdout = sys.stderr = open(os.devnull, "w")
        prefix, semlock = f"/{SEM_PREFIX}{os.getpid()}", multiprocessing.synchronize.SemLock
        semlock._make_name = staticmethod(lambda: f"{prefix}-{next(semlock._rand)}")
        plan._default_profile = lambda: sources / "profile" / PROFILE_FILE
        full_check = verify.full_check

        def slow(*args, **kwargs):
            time.sleep(delay)
            return full_check(*args, **kwargs)

        verify.full_check = slow
        code = cli.main(_build_argv(sources, model, "--jobs", "2"))
    finally:
        os._exit(code)  # never back into pytest


def _killed_run(sources: Path, model: Path, at: int, n: int, extra: float, semaphores: list[str]) -> bool:
    """Starts the build and SIGKILLs its process group once the journal holds `at` item lines (plus `extra`
    seconds). A point before the end that the last run already overshot moves to one item past what this run found,
    so every kill lands after the run made progress. False, so the caller draws again, if the build exited, or
    renamed its manifest, before the kill. Unlinks the build's semaphores, adding their names to `semaphores`."""
    before = _item_lines(model / journal.NAME)
    target = max(at, before + 1) if at < n else at
    pid = _forked_build(sources, model, delay=0.4)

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
        semaphores += _unlink_semaphores(pid)


def test_two_sigkills_and_a_rerun_give_the_reference_bytes_redoing_nothing(sources, ref_bytes, mini_plan_, tmp_path):
    n = len(mini_plan_.pack) + len(mini_plan_.engram) + len(mini_plan_.copies)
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
    _assert_reference(model, ref_bytes)
