# SPDX-License-Identifier: Apache-2.0
"""One golden batch as its own process: flock on ram.lock, then gpu.lock, then timeout, then scripts/golden trace.

The batch runs in its own session. GNU timeout puts itself into a process group of its own, so stopping a batch
signals every process of the session (found in /proc), not one group."""

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[5]
GOLDEN = [str(CHECKOUT / "scripts" / "golden")]
LOCK_WAIT_S, TIMEOUT_S, KILL_AFTER_S = 600, 900, 30
BUSY = 75  # flock -E: a lock stayed busy for lock_wait_s
SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_HINTS = {
    124: "over its timeout",
    137: "killed after its timeout",
    3: "GPU out of memory: plan again with a smaller --batch-tokens in a fresh traces directory",
}


class RunError(ValueError):
    """A batch or --finish failed; the message names the batch."""


class Signalled(BaseException):
    """SIGTERM, SIGINT or SIGHUP arrived; the run stops with exit 128 + signum."""

    def __init__(self, signum: int):
        super().__init__(f"stopped by signal {signum}")
        self.signum = signum


@contextlib.contextmanager
def signals() -> Iterator[None]:
    """Turn SIGTERM, SIGINT and SIGHUP into Signalled while the block runs (main thread only)."""

    def raise_(signum, _frame):
        raise Signalled(signum)

    old = {s: signal.signal(s, raise_) for s in SIGNALS}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def batch_command(
    golden: Sequence[str],
    lock_dir: Path,
    batch_file: Path,
    out: Path,
    layers: int,
    *,
    lock_wait_s: float = LOCK_WAIT_S,
    timeout_s: float = TIMEOUT_S,
    kill_after_s: float = KILL_AFTER_S,
) -> list[str]:
    """The argv of one batch, in the lock order of .cswd/machine.md."""
    flock = [
        arg
        for lock in ("ram", "gpu")
        for arg in ("flock", "-E", str(BUSY), "-w", f"{lock_wait_s:g}", str(Path(lock_dir) / f"{lock}.lock"))
    ]
    timeout = ["timeout", "-k", f"{kill_after_s:g}", f"{timeout_s:g}"]
    trace = ["trace", "--batch", str(batch_file), "--out", str(out), "--layers", str(layers)]
    return [*flock, *timeout, *golden, *trace]


def _session(sid: int) -> list[int]:
    """The live (not zombie) processes of session sid."""
    pids = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rpartition(")")[2].split()
        except OSError:
            continue
        if int(fields[3]) == sid and fields[0] != "Z":
            pids.append(int(stat.parent.name))
    return pids


def kill_session(sid: int, kill_after_s: float) -> None:
    """SIGTERM every process of session sid, then SIGKILL what is left after kill_after_s."""
    for sig, wait in ((signal.SIGTERM, kill_after_s), (signal.SIGKILL, 5.0)):
        for pid in _session(sid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)
        deadline = time.monotonic() + wait
        while _session(sid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if not _session(sid):
            return


def run_batch(
    argv: Sequence[str], batch: str, *, log: Callable[[str], None], kill_after_s: float = KILL_AFTER_S
) -> float:
    """Run one batch, retrying while a lock is busy; the seconds it took, lock waits included. RunError on a failure;
    on any exception (Signalled) the batch's session is killed and waited for first."""
    start = time.monotonic()
    while True:
        proc = subprocess.Popen(argv, start_new_session=True, stdin=subprocess.DEVNULL, stdout=2)
        try:
            code = proc.wait()
        except BaseException:
            kill_session(proc.pid, kill_after_s)
            proc.wait()
            raise
        if code == 0:
            return time.monotonic() - start
        if code != BUSY:
            hint = f" ({_HINTS[code]})" if code in _HINTS else ""
            raise RunError(f"batch {batch}: scripts/golden trace exited {code}{hint}; a rerun resumes from this batch")
        log(f"batch {batch}: a lock stayed busy (exit 75); retrying")


def finish(golden: Sequence[str], staging: Path, rel: str = "traces/calibration") -> None:
    """scripts/golden trace --finish STAGING --set REL, without locks."""
    code = subprocess.run([*golden, "trace", "--finish", str(staging), "--set", rel], stdout=2).returncode
    if code != 0:
        raise RunError(f"scripts/golden trace --finish {staging} --set {rel} exited {code}")
