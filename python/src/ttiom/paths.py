# SPDX-License-Identifier: Apache-2.0
import getpass
import os
import shutil
import tempfile
import time
from pathlib import Path

NAMES = (
    "TTIOM_MODEL_DIR",
    "TTIOM_DATA_DIR",
    "TTIOM_LOCK_DIR",
    "TTIOM_DEVICE_RESET",
    "TTIOM_CHECKPOINT_DIR",
    "TTIOM_ISTA_DIR",
)


class PathNotSet(RuntimeError):
    pass


def get(name: str) -> Path | None:
    if name not in NAMES:
        raise ValueError(f"{name} is not a path option; known: {', '.join(NAMES)}")
    value = os.environ.get(name)
    if not value:
        return None
    return Path(value).expanduser()


def require(name: str) -> Path:
    path = get(name)
    if path is None:
        raise PathNotSet(f'{name} is not set; see README "Path options"')
    return path


def model_dir() -> Path:
    return require("TTIOM_MODEL_DIR")


def data_dir() -> Path:
    return require("TTIOM_DATA_DIR")


def lock_dir() -> Path:
    return require("TTIOM_LOCK_DIR")


def device_reset() -> Path:
    return require("TTIOM_DEVICE_RESET")


def checkpoint_dir() -> Path:
    return require("TTIOM_CHECKPOINT_DIR")


def ista_dir() -> Path:
    return require("TTIOM_ISTA_DIR")


def apply_tmp_dir() -> None:
    """Make this checkout's directory under TTIOM_TMP_DIR (when set and non-empty) this process's temp directory
    (TMPDIR, tempfile), creating it: TTIOM_TMP_DIR/<checkout dir name>, as the scripts do, so that scripts/clean-tmp
    can remove it. The checkout is this file's own (the package is installed editable).

    With TTIOM_TMP_FAST=1 (the ctest pytest_host* entries) and TTIOM_TEST_TMP_DIR set, the base is
    TTIOM_TEST_TMP_DIR instead: tmpfs, so that a big job on TTIOM_TMP_DIR's disk does not stall the tests' I/O. There
    the checkout's dead pytest sessions are removed first, since tmpfs is RAM (_sweep_dead_sessions).

    Not a path option in NAMES: environment only, and the scripts export it as TMPDIR themselves.
    """
    value = os.environ.get("TTIOM_TMP_DIR")
    fast = os.environ.get("TTIOM_TMP_FAST") == "1" and bool(os.environ.get("TTIOM_TEST_TMP_DIR"))
    if fast:
        value = os.environ["TTIOM_TEST_TMP_DIR"]
    if not value:
        return
    path = Path(value).expanduser() / Path(__file__).resolve().parents[3].name
    path.mkdir(parents=True, exist_ok=True)
    if fast:
        _sweep_dead_sessions(path / f"pytest-of-{getpass.getuser()}")
    os.environ["TMPDIR"] = str(path)
    tempfile.tempdir = str(path)


# A session dir without a readable PID in .lock that is younger than this may be a session still starting.
_STARTING_SECONDS = 60


def _sweep_dead_sessions(root: Path) -> None:
    """Remove root's pytest-* session dirs whose .lock names a dead PID, or that have no readable PID and are older
    than _STARTING_SECONDS. pytest keeps a killed or timed-out session (its .lock stays) for 3 days, and a failed one
    past later passing runs under retention policy "failed"; on tmpfs those would pin RAM. A live session (another
    entry of this checkout) is kept; pytest-current, pytest's link, is left to pytest."""
    if not root.is_dir():
        return
    for session in root.glob("pytest-*"):
        if session.is_symlink() or not session.is_dir():
            continue
        try:
            pid = int((session / ".lock").read_text())
        except (OSError, ValueError):
            pid = None
        if pid is None:
            try:
                dead = time.time() - session.stat().st_mtime > _STARTING_SECONDS
            except OSError:
                continue
        else:
            dead = not _alive(pid)
        if dead:
            shutil.rmtree(session, ignore_errors=True)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
