# SPDX-License-Identifier: Apache-2.0
"""The journaled step shared by ttiom-convert build and coded-pack (BUILD's spec § Run order): the parent plans,
keeps the journal and decides everything; spawned worker processes write items and return their digests, so neither
--jobs, the work order nor a kill can change a byte. A subclass supplies the plan, its items and their tasks, the
headers, the patch and the manifest; Step supplies the phases, the journal's resume, refuse and re-hash rules, the
worker pool, the progress lines and the check before the manifest's rename."""

import argparse
import contextlib
import dataclasses
import errno
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path
from typing import NoReturn

from ttiom.convert import journal, verify
from ttiom.convert.gguf import cs_file
from ttiom.convert.journal import Copy, Header, Tensor
from ttiom.convert.plan import Entry
from ttiom.ref import resources

MANIFEST = verify.MANIFEST
MANIFEST_TMP = ".ttiom-manifest.json.tmp"
DEFAULT_JOBS = 8

# The CLI always spawns its workers (BUILD's spec § Run order 4); tests of a step's logic may set "forkserver".
START_METHOD = "spawn"


class BuildError(ValueError):
    """The step stopped: names the cause, and the file and tensor of a failed check."""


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
    """The re-hash task: a top-level function, so any step's workers run it."""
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
    """Reserves the planned size on disk and syncs the header; no room (ENOSPC) fails the step here, not hours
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


# The step.


class Step:
    """One journaled step on the Model Directory `dir`. Subclasses set the class attributes and implement the
    hooks below `run`."""

    NOUN = "step"  # in "this <NOUN>'s plan is ..."
    AFRESH = "write it afresh"  # in "rerun with --restart to <AFRESH>"
    SOURCES = "a source"  # in "(<SOURCES>, the converter or its commit changed)"
    JOURNAL_TMP = journal.TMP

    def __init__(self, model_dir, journal_name: str, jobs: int, summary: Summary, usage: resources.Usage):
        self.dir, self.jobs, self.summary = Path(model_dir).absolute(), jobs, summary
        self.journal_path = self.dir / journal_name
        self.progress = Progress([], usage)
        self.pool: Pool | None = None
        self.lines: list[journal.Line] = []  # the journal's lines after line 1, as on disk
        self.writer: journal.Writer | None = None
        # Set by prepare():
        self.hash: str = ""
        self.shape: verify.ModelShape | None = None
        self.items: list[Item] = []
        self.by_key: dict[tuple, Item] = {}

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Times the phase into the summary; its progress line comes first, but for the plan's, which needs the
        plan's counts and comes last."""
        if name != "plan":
            self.progress.set_phase(name)
        start = time.monotonic()
        try:
            yield
        finally:
            self.summary.phases[name] = self.summary.phases.get(name, 0.0) + time.monotonic() - start

    @contextlib.contextmanager
    def appending(self) -> Iterator[None]:
        self.writer = journal.Writer(self.journal_path)
        try:
            yield
        finally:
            self.writer.close()
            self.writer = None

    def append(self, line: journal.Line) -> None:
        self.writer.append(line)
        self.lines.append(line)

    @property
    def digests(self) -> dict[tuple, bytes]:
        return {line.key: line.digest for line in self.lines if not isinstance(line, Header)}

    def rewrite(self, drop: set[tuple]) -> None:
        self.lines = [line for line in self.lines if line.key not in drop]
        journal.rewrite(self.journal_path, self.hash, self.lines)

    def refuse(self, reason: str) -> NoReturn:
        raise BuildError(f"{self.dir}: {reason}; nothing was changed: rerun with --restart to {self.AFRESH}")

    def run(self, restart: bool) -> None:
        with self.phase("plan"):
            self.prepare()
            self.by_key = {i.key: i for i in self.items}
            self.progress = Progress(self.items, self.progress.usage)
            self.progress.set_phase("plan")
        with self.phase("state"):
            state = self.state(restart)
            if state == "up to date":
                self.summary.up_to_date, self.summary.skipped = True, len(self.items)
                return
            self.check_room()
            if state == "fresh":
                self.dir.mkdir(parents=True, exist_ok=True)
                journal.rewrite(self.journal_path, self.hash, [])
        with self.phase("headers"), self.appending():
            self.headers()
        # Sized once the state is known: the items left to convert, or the re-hash's tasks if more.
        rehashes = min(self.jobs, len(self.digests)) if state == "resume" else 0
        workers = min(self.jobs, max(len(self.items) - len(self.digests), rehashes))
        self.pool = Pool(workers, *self.workers())
        if state == "resume":
            with self.phase("rehash"):
                self.rehash()
        with self.phase("convert"), self.appending():
            self.convert()
        with self.phase("patch"):
            self.patch()
        with self.phase("check"):
            self.check()

    # Hooks.

    def prepare(self) -> None:
        """Plans: sets hash, shape, items (in work order), summary.files and summary.tensors."""
        raise NotImplementedError

    def state(self, restart: bool) -> str:
        """fresh, resume or up to date; refuses touching nothing. The journal's part is resume()."""
        raise NotImplementedError

    def check_room(self) -> None:
        raise NotImplementedError

    def headers(self) -> None:
        """Writes and journals the headers the journal does not have yet."""
        raise NotImplementedError

    def check_lines(self, lines: list[journal.Line]) -> None:
        """Refuses a journal line the plan does not have, or a journaled output not at its planned size."""
        raise NotImplementedError

    def workers(self) -> tuple[tuple, Callable]:
        """The pool's (initargs, initializer)."""
        raise NotImplementedError

    def task(self, item: Item) -> tuple[Callable, tuple]:
        """The worker function and its arguments that write the item and return its digest."""
        raise NotImplementedError

    def patch(self) -> None:
        raise NotImplementedError

    def check(self) -> None:
        """Builds the manifest and installs it with install()."""
        raise NotImplementedError

    def kept(self, e: verify.VerifyError, key: tuple) -> None:
        """Raises if the failed item's journal line must stay (redoing it would give the same bytes)."""

    # The shared parts of the hooks.

    def resume(self, finished: Callable[[], bool], temporaries: tuple[str, ...]) -> str:
        """The journal's part of state(): refuses an unreadable journal, another plan's or lines check_lines
        refuses; then up to date if finished() (which may raise), else resume, with the temporaries and the torn
        last line dropped."""
        name = self.journal_path.name
        try:
            j = journal.read(self.journal_path)
        except (journal.JournalError, OSError) as e:
            self.refuse(f"unreadable journal: {e}")
        if j.plan_hash != self.hash:
            self.refuse(
                f"{name} is of plan {j.plan_hash}, this {self.NOUN}'s is {self.hash} "
                f"({self.SOURCES}, the converter or its commit changed)"
            )
        self.check_lines(j.lines)
        self.lines = list(j.lines)
        if finished():
            return "up to date"
        for tmp in temporaries:
            (self.dir / tmp).unlink(missing_ok=True)
        if j.torn:
            journal.cut_torn(self.journal_path, j)
        return "resume"

    def rehash(self) -> None:
        """Re-hashes the last `jobs` item lines; a mismatch drops the line, so that item is redone."""
        last = [line for line in self.lines if not isinstance(line, Header)][-self.jobs :]
        found: dict[tuple, bytes] = {}
        tasks = []
        for line in last:
            item = self.by_key[line.key]
            tasks.append((item, rehash, (self.dir / item.file, item.offset, item.size)))
        self.pool.run(tasks, lambda item, digest: found.__setitem__(item.key, digest))
        bad = {line.key for line in last if found[line.key] != line.digest}
        self.summary.rehashed, self.summary.mismatches = len(last), len(bad)
        if bad:
            self.rewrite(bad)

    def convert(self) -> None:
        digests = self.digests
        todo = [i for i in self.items if i.key not in digests]
        self.summary.skipped = len(self.items) - len(todo)
        self.progress.to_write = sum(i.size for i in todo)
        for item in self.items:
            if item.key in digests:
                self.progress.item(item, written=False)

        def done(item: Item, digest: bytes) -> None:
            self.append(item.line(digest))
            self.summary.converted += 1
            self.summary.written += item.size
            self.progress.item(item, written=True)

        self.pool.run([(i, *self.task(i)) for i in todo], done)

    def install(self, manifest: dict, files: set[str] | None = None) -> None:
        """manifest written to its temporary, the full check (of `files` only, if given) against it, then the
        rename. A failed item's journal line is dropped, so a rerun redoes it, unless kept() raises."""
        tmp = self.dir / MANIFEST_TMP
        write_synced(tmp, dumps(manifest))
        try:
            verify.full_check(self.dir, manifest=tmp, shape=self.shape, threads=self.jobs, files=files)
        except verify.VerifyError as e:
            tmp.unlink()
            key = ("tensor", e.file, e.tensor) if e.tensor is not None else ("copy", e.file)
            if key not in self.digests:
                raise BuildError(f"{e}; rerun with --restart") from e
            self.kept(e, key)
            self.rewrite({key})
            raise BuildError(f"{e}; its journal line is dropped, so a rerun redoes it if the file was damaged") from e
        os.rename(tmp, self.dir / MANIFEST)
        journal.sync_dir(self.dir)


def run(make: Callable[[Summary, resources.Usage], Step], jobs: int, restart: bool) -> Summary:
    """Runs the step make(summary, usage) gives, sampling the resources of this process and its workers."""
    if jobs < 1:
        raise BuildError(f"jobs {jobs}: expected at least 1")
    summary, start = Summary(), time.monotonic()
    with resources.sample(interval=0.5, pids=children) as usage:
        s = make(summary, usage)
        try:
            s.run(restart)
        finally:
            if s.pool is not None:
                s.pool.close()
    summary.elapsed = time.monotonic() - start
    summary.peak_rss = usage.peak_rss_anon
    return summary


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
