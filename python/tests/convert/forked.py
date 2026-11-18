# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert's CLI in a forked child, for the tests that kill a run, and the forkserver of the in-process builds
(test_build.py, test_coded_pack.py)."""

import _multiprocessing
import contextlib
import multiprocessing.forkserver
import multiprocessing.synchronize
import os
import sys
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest

from ttiom.convert import cli, step

from .mp_addresses import short_unix_addresses

# The killed runs' resource tracker dies in their process group, so nobody unlinks the named semaphores of their
# spawn-context pool: they would stay in the shared /dev/shm (sem.mp-<random>). A forked child names them
# mp-ttiomtest-<its pid>-..., and the parent unlinks them once the child is gone.
SEM_PREFIX = "mp-ttiomtest-"


def forkserver_workers(module: str):
    """A module-scoped autouse fixture: the in-process builds take their workers from a forkserver that imports
    `module` (and torch) once for the test module, instead of spawning interpreters that import it again for every
    build (~0.75 s each, quiet, plus their teardown). The killed runs still spawn, in processes of their own."""

    @pytest.fixture(scope="module", autouse=True, name="forkserver_workers")
    def fixture():
        preload = multiprocessing.forkserver._forkserver._preload_modules
        multiprocessing.set_forkserver_preload([module])  # not pytest's __main__
        # The listener's default address, $TMPDIR/pymp-*/listener-*, is too long for sun_path in a checkout with a
        # long name; the socket is unlinked by _stop(), before its directory goes.
        with short_unix_addresses():
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(step, "START_METHOD", "forkserver")
                yield
            # Private in 3.12; otherwise the idle server, with torch, stays a child of the session and counts in the
            # RSS of later steps' children().
            multiprocessing.forkserver._forkserver._stop()
        multiprocessing.set_forkserver_preload(preload)

    return fixture


def unlink_semaphores(pid: int) -> list[str]:
    names = [path.name.removeprefix("sem.") for path in Path("/dev/shm").glob(f"sem.{SEM_PREFIX}{pid}-*")]
    for name in names:
        with contextlib.suppress(FileNotFoundError):
            _multiprocessing.sem_unlink(f"/{name}")
    return names


def fork_cli(argv: list[str], out: Path | None = None, before: Callable[[], None] = lambda: None) -> int:
    """cli.main(argv) in a child forked from this process (no second import of torch), in a process group of its own,
    with spawned workers as the console script has. Its stdout and stderr go to out/stdout and out/stderr, or are
    dropped; `before` runs in the child just before cli.main. Returns the child's PID."""
    # The idle BLAS and OpenMP pools of this process make Python warn; the child never enters them: its own side
    # of the run uses numpy, xxhash and Python threads, and its workers are spawned afresh.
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
        for fd, name in ((1, "stdout"), (2, "stderr")):
            target = os.open(out / name if out else os.devnull, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.dup2(target, fd)
            os.close(target)
        sys.stdout, sys.stderr = open(1, "w", closefd=False), open(2, "w", closefd=False)
        prefix, semlock = f"/{SEM_PREFIX}{os.getpid()}", multiprocessing.synchronize.SemLock
        semlock._make_name = staticmethod(lambda: f"{prefix}-{next(semlock._rand)}")
        # Spawned: a forkserver's workers would sit outside this process group, where a kill misses them, and
        # outside step.children(), so the peak RSS would miss their memory.
        step.START_METHOD = "spawn"
        before()
        code = cli.main(argv)
    except BaseException:
        with contextlib.suppress(BaseException):
            traceback.print_exc()
    finally:
        with contextlib.suppress(BaseException):
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(code)  # never back into pytest
