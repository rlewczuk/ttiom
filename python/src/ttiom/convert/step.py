# SPDX-License-Identifier: Apache-2.0
"""The parts of ttiom-convert build (build.py) below its phases: the summary, the items the journal records, the
worker pool, the progress lines and the file helpers."""

import argparse
import dataclasses
import errno
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path

from ttiom.convert import journal, verify
from ttiom.convert.gguf import cs_file
from ttiom.convert.journal import Copy, Tensor
from ttiom.convert.plan import Entry
from ttiom.ref import resources

MANIFEST = verify.MANIFEST
MANIFEST_TMP = ".ttiom-manifest.json.tmp"
DEFAULT_JOBS = 8

# The CLI always spawns its workers (BUILD's spec § Run order 4); tests of the build's logic may set "forkserver".
START_METHOD = "spawn"


class BuildError(ValueError):
    """The build stopped: names the cause, and the file and tensor of a failed check."""


@dataclasses.dataclass
class Summary:
    files: dict[str, int] = dataclasses.field(default_factory=dict)  # name -> size
    tensors: dict[str, int] = dataclasses.field(default_factory=dict)  # "<file> <format>" -> count
    converted: int = 0
    skipped: int = 0
    rehashed: int = 0
    mismatches: int = 0
    written: int = 0  # bytes
    phases: dict[str, float] = dataclasses.field(default_factory=dict)  # seconds
    elapsed: float = 0.0
    peak_rss: int = 0
    up_to_date: bool = False

    def lines(self) -> list[str]:
        files = "files: " + ", ".join(f"{name} {size}" for name, size in self.files.items())
        if self.up_to_date:
            return ["up to date", files]
        return [
            files,
            "tensors: " + ", ".join(f"{k} {v}" for k, v in self.tensors.items()),
            f"items: converted {self.converted}, skipped {self.skipped}, re-hashed {self.rehashed}, "
            f"mismatches {self.mismatches}",
            f"written: {self.written / 1e9:.3f} GB",
            "elapsed: " + ", ".join(f"{k} {v:.2f} s" for k, v in self.phases.items()) + f", total {self.elapsed:.2f} s",
            f"throughput: {self.written / 1e6 / max(self.phases.get('convert', 0.0), 1e-9):.1f} MB/s",
            f"peak RSS: {self.peak_rss / 1e9:.2f} GB",
        ]


def rehash(path: Path, offset: int, size: int) -> bytes:
    """The re-hash task: a top-level function, so the workers run it."""
    return cs_file(path, offset, size)


# Items: what the journal records, one per tensor and copy.


@dataclasses.dataclass(frozen=True)
class Item:
    key: tuple
    kind: str  # experts, dense, engram, copies (the progress counts)
    file: str  # in the Model Directory
    offset: int
    size: int
    entry: Entry | None = None
    copy: object = None  # build's plan.Copy

    def label(self) -> str:
        return f"{self.file}: {self.entry.name}" if self.entry is not None else self.file

    def line(self, digest: bytes) -> journal.Line:
        if self.entry is not None:
            return Tensor(self.file, self.entry.index, self.entry.name, digest)
        return Copy(self.file, digest)


def tensor_item(file: str, e: Entry, kind: str) -> Item:
    return Item(("tensor", file, e.name), kind, file, e.offset, e.bytes, entry=e)


# Progress on stderr.

_PROGRESS_SECONDS = 10.0
_KINDS = ("experts", "dense", "engram", "copies")


class Progress:
    def __init__(self, items: list[Item], usage: resources.Usage, out=None):
        self.total = {k: sum(1 for i in items if i.kind == k) for k in _KINDS}
        self.done = dict.fromkeys(_KINDS, 0)
        self.usage, self.out = usage, out if out is not None else sys.stderr
        self.start = self.last = time.monotonic()
        self.phase, self.written, self.to_write = "", 0, 0  # bytes this run writes

    def item(self, item: Item, written: bool) -> None:
        self.done[item.kind] += 1
        if written:
            self.written += item.size
        self.tick()

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        self.print()

    def tick(self) -> None:
        if time.monotonic() - self.last >= _PROGRESS_SECONDS:
            self.print()

    def print(self) -> None:
        now = time.monotonic()
        self.last, elapsed = now, now - self.start
        rate = self.written / max(elapsed, 1e-9)
        eta = f"{(self.to_write - self.written) / rate:.0f} s" if rate > 0 else "-"
        counts = ", ".join(f"{k} {self.done[k]}/{self.total[k]}" for k in _KINDS)
        print(
            f"ttiom-convert: {self.phase}: {counts}, {self.written / 1e9:.2f} GB, {rate / 1e6:.1f} MB/s, "
            f"elapsed {elapsed:.1f} s, ETA {eta}, RSS {self.usage.peak_rss_anon / 1e9:.2f} GB",
            file=self.out,
            flush=True,
        )


def children() -> list[int]:
    """This process's children (the workers and the resource tracker)."""
    pids = []
    for task in Path("/proc/self/task").iterdir():
        try:
            pids += [int(p) for p in (task / "children").read_text().split()]
        except OSError:
            pass
    return pids


# Files.


def fallocate(path: Path, size: int) -> None:
    """Reserves the planned size on disk and syncs the header; no room (ENOSPC) fails the build here, not hours
    later in a worker's write."""
    fd = os.open(path, os.O_WRONLY)
    try:
        try:
            os.posix_fallocate(fd, 0, size)
        except OSError as e:
            # Unsupported here (glibc emulates most of these): the file already has its size, sparse.
            if e.errno not in (errno.EOPNOTSUPP, errno.EINVAL):
                raise BuildError(f"{path}: reserving {size} B: {e.strerror}") from e
        os.fdatasync(fd)
    finally:
        os.close(fd)


def write_synced(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def dumps(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=2) + "\n").encode()


# The pool.


class Pool:
    """The worker pool of `workers` processes, started by the first run() that has tasks."""

    def __init__(self, workers: int, initargs: tuple, initializer: Callable):
        self.workers, self.initargs, self.initializer, self.executor = workers, initargs, initializer, None

    def run(self, tasks: list[tuple[Item, Callable, tuple]], done: Callable[[Item, bytes], None]) -> None:
        """Runs (item, function, args) tasks in submission order; calls done(item, digest) in the parent as each
        finishes. After a failure, cancels what has not started, still reports what finishes, then raises."""
        if not tasks:
            return
        if self.executor is None:
            self.executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=get_context(START_METHOD),
                initializer=self.initializer,
                initargs=self.initargs,
            )
        futures: dict[Future, Item] = {self.executor.submit(f, *args): item for item, f, args in tasks}
        error: BaseException | None = None
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                if future.cancelled():
                    continue
                item = futures[future]
                exc = future.exception()
                if exc is None:
                    done(item, future.result())
                    continue
                if error is None:
                    error = (
                        BuildError(f"{item.label()}: a worker died ({exc}); see the kernel log for the OOM killer")
                        if isinstance(exc, BrokenProcessPool)
                        else exc
                    )
                    for f in pending:
                        f.cancel()
        if error is not None:
            raise error

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(cancel_futures=True)


def jobs_arg(text: str) -> int:
    """argparse type of --jobs."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r}: expected an integer >= 1")
    return value


def add_jobs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--jobs", type=jobs_arg, default=DEFAULT_JOBS, help=f"worker processes (default {DEFAULT_JOBS})"
    )
