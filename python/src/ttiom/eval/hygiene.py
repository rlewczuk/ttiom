# SPDX-License-Identifier: Apache-2.0
"""Cold-cache hygiene (Epic spec § Cold-cache hygiene and quiet gate): before an engine start, wait for a quiet machine,
then drop the Model Directory's pages from the page cache; the machine's state at each engine's start and end."""

import datetime
import fnmatch
import os
import stat
import sys as _sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from ttiom.eval import host

# Quiet: docs/PERF.md's validity rule (1-minute load under the 16 physical cores, idle disks) and no busy process.
LOAD1_MAX = 16.0
IO_FULL_AVG60_MAX = 5.0
# A process is a candidate by its program's name (run_final.sh's and abba5.sh's patterns, by name) ...
PROGRAMS = frozenset(
    (
        "ttiom-eval device-run quickcheck fullcheck ctest pytest ninja cc1plus clang++ g++ c++ ttiom-convert "
        "apt-get dpkg"
    ).split()
)
# ... where these run a script or program named by argv[1] (#!/usr/bin/env bash scripts, python scripts).
INTERPRETERS = frozenset(("sh", "bash", "env"))
# A candidate is idle when its whole tree sleeps in these (a device-run waiting in flock), busy otherwise.
WRAPPERS = frozenset(
    "sh bash uv python python3 ttiom-eval device-run quickcheck fullcheck ctest flock sleep timeout".split()
)
ARGS_MAX = 160
# prepare's defaults, read at call time: poll every 30 s, give up after 30 min (run_final.sh's limit).
GATE_LIMIT_S = 1800.0
GATE_POLL_S = 30.0
WAIT_LINE_S = 300.0  # the waiting line's interval


class Check(NamedTuple):
    quiet: bool
    state: dict  # machine_state
    busy: list[str]  # "<pid> <args>", by pid


class GateTimeout(Exception):
    """The machine stayed busy for the gate's whole limit: no engine starts."""

    def __init__(self, waited_s: float, state: dict, busy: list[str]):
        super().__init__(f"gate_timeout: machine not quiet after {waited_s:.0f} s ({_describe(state, busy)})")
        self.waited_s = waited_s
        self.state = state
        self.busy = busy


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _describe(state: dict, busy: list[str]) -> str:
    return (
        f"load1 {_number(state.get('load1'))}, io full avg60 {_number(state.get('io_full_avg60'))}, "
        f"busy: {busy[0] if busy else 'none'}"
    )


def machine_state(proc: Path = Path("/proc"), sys: Path = Path("/sys")) -> dict:
    """time (local ISO, seconds), load1, io_full_avg10, io_full_avg60, cached (bytes), nvme_temp_c ({controller: °C});
    a value not read is None."""
    avg10, avg60 = host.io_full(proc)
    mem = host.meminfo(proc) or {}
    return {
        "time": datetime.datetime.now().astimezone().replace(microsecond=0).isoformat(),
        "load1": host.load1(proc),
        "io_full_avg10": avg10,
        "io_full_avg60": avg60,
        "cached": mem.get("Cached"),
        "nvme_temp_c": host.nvme_temps(sys),
    }


def fadvise_dirs(dirs: Iterable[Path]) -> tuple[int, int]:
    """POSIX_FADV_DONTNEED over every regular file under dirs, each (st_dev, st_ino) once: directory symlinks are not
    followed, a file symlink advises its target, other files are never opened, a file that cannot be opened is
    skipped. Returns (files, bytes)."""
    seen: set[tuple[int, int]] = set()
    files = nbytes = 0
    for d in dirs:
        for top, _, names in os.walk(d, followlinks=False):
            for name in names:
                path = os.path.join(top, name)
                try:
                    st = os.stat(path)
                    if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) in seen:
                        continue
                    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    continue
                finally:
                    os.close(fd)
                seen.add((st.st_dev, st.st_ino))
                files += 1
                nbytes += st.st_size
    return files, nbytes


class _Proc(NamedTuple):
    argv: list[str]
    state: str
    ppid: int
    comm: str


def _read_proc(d: Path) -> _Proc | None:
    """None for a kernel thread, a process that vanished, or files that do not parse."""
    try:
        argv = (d / "cmdline").read_bytes().decode(errors="replace").split("\0")
        if argv and argv[-1] == "":
            argv.pop()
        if not argv:
            return None
        fields = (d / "stat").read_text().rpartition(")")[2].split()
        comm = (d / "comm").read_text().rstrip("\n")
        return _Proc(argv, fields[0], int(fields[1]), comm)
    except (OSError, ValueError, IndexError):
        return None


def _candidate(argv: list[str]) -> bool:
    if any(part.startswith("build") for part in Path(argv[0]).parent.parts):
        return True
    name = os.path.basename(argv[0])
    if name == "cmake" and argv[1:2] == ["--build"]:
        return True
    if (name in INTERPRETERS or fnmatch.fnmatch(name, "python*")) and len(argv) > 1:
        name = os.path.basename(argv[1])
    return name in PROGRAMS


def _tree(pid: int, children: dict[int, list[int]]) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(children.get(p, ()))
    return out


def check(proc: Path = Path("/proc"), sys: Path = Path("/sys"), pid: int | None = None) -> Check:
    """One evaluation of the quiet gate. pid (default: this process), its ancestors and its descendants are never
    candidates. An unreadable load or I/O pressure counts as not quiet."""
    pid = os.getpid() if pid is None else pid
    procs: dict[int, _Proc] = {}
    for d in proc.iterdir():
        if d.name.isdigit() and (p := _read_proc(d)) is not None:
            procs[int(d.name)] = p
    children: dict[int, list[int]] = {}
    for p, info in procs.items():
        children.setdefault(info.ppid, []).append(p)
    excluded = set(_tree(pid, children))
    up = procs[pid].ppid if pid in procs else 0
    while up > 1 and up not in excluded:
        excluded.add(up)
        up = procs[up].ppid if up in procs else 0
    busy = []
    for p in sorted(procs):
        info = procs[p]
        if p in excluded or not _candidate(info.argv):
            continue
        tree = [procs[q] for q in _tree(p, children) if q in procs]
        if all(q.state not in ("R", "D") and q.comm in WRAPPERS for q in tree):
            continue
        busy.append(f"{p} {' '.join(info.argv)[:ARGS_MAX]}")
    state = machine_state(proc, sys)
    load1, avg60 = state["load1"], state["io_full_avg60"]
    quiet = load1 is not None and load1 < LOAD1_MAX and avg60 is not None and avg60 < IO_FULL_AVG60_MAX and not busy
    return Check(quiet, state, busy)


def prepare(
    dirs: Iterable[Path],
    *,
    limit_s: float | None = None,
    poll_s: float | None = None,
    proc: Path = Path("/proc"),
    sys: Path = Path("/sys"),
) -> dict:
    """The quiet gate, polled every poll_s until quiet (else GateTimeout after limit_s), then fadvise_dirs(dirs);
    returns the start state read after the drop, with cold, gate_wait_s, fadvised_files and fadvised_bytes."""
    limit_s = GATE_LIMIT_S if limit_s is None else limit_s
    poll_s = GATE_POLL_S if poll_s is None else poll_s
    t0 = time.monotonic()
    last_line = None
    while True:
        c = check(proc, sys)
        waited = time.monotonic() - t0
        if c.quiet:
            break
        if waited >= limit_s:
            raise GateTimeout(waited, c.state, c.busy)
        if last_line is None or waited - last_line >= WAIT_LINE_S:
            print(f"ttiom-eval: gate: waiting ({_describe(c.state, c.busy)})", file=_sys.stderr, flush=True)
            last_line = waited
        time.sleep(min(poll_s, limit_s - waited))
    files, nbytes = fadvise_dirs(dirs)
    return machine_state(proc, sys) | {
        "cold": True,
        "gate_wait_s": round(waited, 3),
        "fadvised_files": files,
        "fadvised_bytes": nbytes,
    }
