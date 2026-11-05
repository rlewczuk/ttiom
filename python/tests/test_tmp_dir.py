# SPDX-License-Identifier: Apache-2.0
"""Where plain pytest puts tmp_path: a pytest subprocess with the shipped pytest.ini and conftest.py.

A real subprocess, not pytester: runpytest_subprocess forces --basetemp, and an in-process session would
leave tempfile.tempdir set in this one.
"""

import getpass
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TESTS = Path(__file__).parent
ROOT = TESTS.parent.parent

PRINT_TMP_PATH = """
def test_prints_tmp_path(tmp_path):
    print(f"TMP_PATH={tmp_path}")
"""


def inner_tmp_path(session_dir, **env_values):
    """tmp_path of a test in a pytest session in session_dir, with env_values over a clean environment."""
    session_dir.mkdir()
    (session_dir / "pytest.ini").write_text((ROOT / "pytest.ini").read_text())
    (session_dir / "conftest.py").write_text((TESTS / "conftest.py").read_text())
    (session_dir / "test_inner.py").write_text(PRINT_TMP_PATH)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TTIOM_") and k not in ("TMPDIR", "PYTEST_DEBUG_TEMPROOT", "PYTEST_ADDOPTS")
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-s", "-p", "no:cacheprovider", "test_inner.py"],
        cwd=session_dir,
        env=env | env_values,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    [line] = [line for line in result.stdout.splitlines() if "TMP_PATH=" in line]
    return Path(line.split("TMP_PATH=", 1)[1])


def assert_numbered_under(path, root):
    # pytest's default base temp: <root>/pytest-of-<user>/pytest-<n>/<test dir>
    relative = path.relative_to(root / f"pytest-of-{getpass.getuser()}")
    assert relative.parts[0].startswith("pytest-") and relative.parts[0][len("pytest-") :].isdigit(), path


def test_tmp_dir_of_the_checkout_holds_tmp_path_over_an_inherited_tmpdir(tmp_path):
    # The checkout is ttiom.paths' own (this one's), not the session directory's.
    tmp_dir = tmp_path / "big" / "tmp"
    inherited = tmp_path / "inherited"
    inherited.mkdir()
    path = inner_tmp_path(tmp_path / "session", TTIOM_TMP_DIR=str(tmp_dir), TMPDIR=str(inherited))
    assert_numbered_under(path, tmp_dir / ROOT.name)


def test_tmp_dir_of_the_checkout_stays_for_a_session_under_the_scripts(tmp_path):
    tmp_dir = tmp_path / "big"
    path = inner_tmp_path(tmp_path / "session", TTIOM_TMP_DIR=str(tmp_dir), TMPDIR=str(tmp_dir / ROOT.name))
    assert_numbered_under(path, tmp_dir / ROOT.name)


def test_tmp_dir_unset_leaves_tmp_path_under_tmpdir(tmp_path):
    inherited = tmp_path / "inherited"
    inherited.mkdir()
    path = inner_tmp_path(tmp_path / "session", TMPDIR=str(inherited))
    assert_numbered_under(path, inherited)


# TTIOM_TMP_FAST=1 (set by the ctest pytest_host registration) moves the checkout's temp dir to the
# machine.env key TTIOM_TEST_TMP_DIR (tmpfs), and only when that key is set and non-empty.
def test_fast_flag_and_test_tmp_dir_put_tmp_path_under_the_test_tmp_dir(tmp_path):
    fast = tmp_path / "shm" / "ttiom-tests"
    path = inner_tmp_path(
        tmp_path / "session", TTIOM_TMP_DIR=str(tmp_path / "big"), TTIOM_TEST_TMP_DIR=str(fast), TTIOM_TMP_FAST="1"
    )
    assert_numbered_under(path, fast / ROOT.name)


def test_fast_flag_without_test_tmp_dir_keeps_the_tmp_dir(tmp_path):
    tmp_dir = tmp_path / "big"
    for env in ({}, {"TTIOM_TEST_TMP_DIR": ""}):
        session = tmp_path / f"session{len(env)}"
        path = inner_tmp_path(session, TTIOM_TMP_DIR=str(tmp_dir), TTIOM_TMP_FAST="1", **env)
        assert_numbered_under(path, tmp_dir / ROOT.name)


def test_test_tmp_dir_without_the_fast_flag_keeps_the_tmp_dir(tmp_path):
    tmp_dir = tmp_path / "big"
    fast = tmp_path / "shm"
    path = inner_tmp_path(tmp_path / "session", TTIOM_TMP_DIR=str(tmp_dir), TTIOM_TEST_TMP_DIR=str(fast))
    assert_numbered_under(path, tmp_dir / ROOT.name)
    assert not fast.exists()


def sessions(base):
    root = base / ROOT.name / f"pytest-of-{getpass.getuser()}"
    return sorted(p.name for p in root.iterdir()) if root.is_dir() else []


def test_fast_flag_sweeps_the_dead_sessions_of_the_checkout_and_keeps_the_live_ones(tmp_path, monkeypatch):
    """A ctest TIMEOUT or a kill leaves its session with a .lock that pytest itself keeps for 3 days, and a failed
    session outlives later passing ones: on tmpfs (RAM) the next session removes both."""
    from ttiom import paths

    fast = tmp_path / "shm"
    root = fast / ROOT.name / f"pytest-of-{getpass.getuser()}"
    dead = subprocess.Popen(["true"])
    dead.wait()
    for name, lock in (("pytest-1", None), ("pytest-2", dead.pid), ("pytest-3", os.getpid()), ("pytest-4", "junk")):
        (root / name / "test_x0").mkdir(parents=True)
        if lock is not None:
            (root / name / ".lock").write_text(str(lock))
    # Without a readable PID, only a directory older than a starting session is taken for dead.
    for name in ("pytest-1", "pytest-4"):
        os.utime(root / name, (time.time() - 3600,) * 2)
    (root / "pytest-5").mkdir()
    (root / "pytest-current").symlink_to(root / "pytest-4")
    other = fast / "other-checkout" / f"pytest-of-{getpass.getuser()}" / "pytest-1"
    other.mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("TMPDIR", os.environ.get("TMPDIR", "/tmp"))
    monkeypatch.setenv("TTIOM_TMP_FAST", "1")
    monkeypatch.setenv("TTIOM_TEST_TMP_DIR", str(fast))
    paths.apply_tmp_dir()
    # pytest-current is pytest's own link to the last session: left to it.
    assert sessions(fast) == ["pytest-3", "pytest-5", "pytest-current"]
    assert other.is_dir()


def test_without_the_fast_flag_no_session_is_swept(tmp_path, monkeypatch):
    from ttiom import paths

    disk = tmp_path / "big"
    (disk / ROOT.name / f"pytest-of-{getpass.getuser()}" / "pytest-1").mkdir(parents=True)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setenv("TMPDIR", os.environ.get("TMPDIR", "/tmp"))
    monkeypatch.delenv("TTIOM_TMP_FAST", raising=False)
    monkeypatch.setenv("TTIOM_TMP_DIR", str(disk))
    paths.apply_tmp_dir()
    assert sessions(disk) == ["pytest-1"]
