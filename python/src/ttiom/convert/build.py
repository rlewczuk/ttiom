# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert build: the whole Model Directory in one resumable command (BUILD's spec § Run order). The parent
plans, keeps the journal and decides everything; spawned worker processes write items and return their digests, so
neither --jobs, the work order nor a kill can change a byte. step.py holds the items, the worker pool, the progress
lines and the file helpers."""

import argparse
import contextlib
import datetime
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

from ttiom import paths
from ttiom.convert import coded, engram, journal, pack, plan, step, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert.coded import CODED_D, CODED_FILE, CodedPlan
from ttiom.convert.gguf import Hasher, cs_file
from ttiom.convert.journal import Copy, Header, Tensor
from ttiom.convert.plan import ENGRAM_D, ENGRAM_FILE, PACK_D, PACK_FILE, PROFILE_FILE, Entry, Format, Plan
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.convert.step import (
    MANIFEST_TMP,
    BuildError,
    Item,
    Pool,
    Progress,
    Summary,
    dumps,
    fallocate,
    rehash,
    write_synced,
)
from ttiom.ref import resources, usage_profile

MANIFEST = verify.MANIFEST
PHASES = ("plan", "state", "headers", "rehash", "convert", "patch", "check")
_COPY_READ = 1 << 24


# Workers: module globals set once per process by _init; tasks are top-level functions of picklable arguments.

_W: dict = {}


def _init(checkpoint_dir: Path, ista_dir: Path, model_dir: Path) -> None:
    _W["checkpoint"], _W["ista"], _W["model"] = Checkpoint(checkpoint_dir), Ista(ista_dir), Path(model_dir)


def _tensor(file: str, entry: Entry) -> bytes:
    path = _W["model"] / file
    if file == PACK_FILE:
        return pack.write_tensor(path, entry, _W["checkpoint"])
    if file == CODED_FILE:
        return coded.write_tensor(path, entry, _W["checkpoint"])
    return engram.write_tensor(path, entry, _W["checkpoint"], _W["ista"])


def _copy(copy: plan.Copy) -> bytes:
    """The source's bytes into model_dir/<name>, fdatasync'd; returns the source's cs."""
    hasher, done = Hasher(), 0
    with open(copy.path, "rb") as src:
        fd = os.open(_W["model"] / copy.name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            while chunk := src.read(_COPY_READ):
                hasher.update(chunk)
                view = memoryview(chunk)
                while len(view):
                    view = view[os.write(fd, view) :]
                done += len(chunk)
            os.fdatasync(fd)
        finally:
            os.close(fd)
    if done != copy.size:
        raise ValueError(f"{copy.name}: copied {done} B of {copy.path}, the plan has {copy.size} B")
    return hasher.digest()


# Items: what the journal records, one per tensor and copy.


def _items(p: Plan, cp: CodedPlan) -> list[Item]:
    """Every item in work order: the Engram row tables and the ISTA copies, longest first, then the Pack and the
    Coded Pack in plan order, the hash tables and the profile copy."""

    def copy(c: plan.Copy) -> Item:
        return Item(("copy", c.name), "copies", c.name, 0, c.size, copy=c)

    tensor = step.tensor_item
    rows = [tensor(ENGRAM_FILE, e, "engram") for e in p.engram if e.rows is not None]
    tables = [tensor(ENGRAM_FILE, e, "engram") for e in p.engram if e.rows is None]
    shards = [copy(c) for c in p.copies if c.name != PROFILE_FILE]
    profile = [copy(c) for c in p.copies if c.name == PROFILE_FILE]
    bfp = (Format.bfp8_b, Format.bfp4_b)
    packed = [tensor(PACK_FILE, e, "experts" if e.format in bfp else "dense") for e in p.pack]
    coded_items = [tensor(CODED_FILE, e, "experts") for e in cp.entries]
    longest = sorted(rows + shards, key=lambda i: -i.size)
    return longest + packed + coded_items + tables + profile


def _kv(kvs: list[tuple], key: str):
    return next(v for k, _, v, *_ in kvs if k == key)


def _manifest(p: Plan, cp: CodedPlan, model_dir: Path, checkpoint: Checkpoint, digests: dict[tuple, bytes]) -> dict:
    """docs/formats.md § Manifest, its key order as the example."""
    sizes = {name: size for name, size, _ in checkpoint.stat()}

    def checkpoint_source(name: str) -> dict:
        return {"name": name, "size": sizes[name], "checksum": None}

    pack_files = _kv(p.pack_kvs, f"{plan.PACK_ARCH}.source.files")
    used = {e.source_file for e in p.pack}
    pack_sources = [checkpoint_source(f) for i, f in enumerate(pack_files) if i in used]
    copies = {c.name: c for c in p.copies}
    engram_sources = []
    for f in _kv(p.engram_kvs, f"{plan.ENGRAM_ARCH}.source.files"):
        if f in copies:
            engram_sources.append({"name": f, "size": copies[f].size, "checksum": digests[("copy", f)].hex()})
        else:
            engram_sources.append(checkpoint_source(f))

    def gguf_entry(name: str, role: str, arch: str, kvs: list[tuple], d: int, sources: list) -> dict:
        version = [_kv(kvs, f"{arch}.version_major"), _kv(kvs, f"{arch}.version_minor")]
        path = model_dir / name
        return {
            "name": name,
            "role": role,
            "format": arch,
            "version": version,
            "size": path.stat().st_size,
            "checksum": cs_file(path, 0, d).hex(),
            "covers": "header",
            "header_bytes": d,
            "sources": sources,
        }

    def copy_entry(c: plan.Copy) -> dict:
        if c.name == PROFILE_FILE:
            role, fmt, version = (
                "usage-profile",
                "ttiom-usage-profile",
                [usage_profile.VERSION_MAJOR, usage_profile.VERSION_MINOR],
            )
        else:
            role, fmt, version = "ista-shard", "gguf", [3, 0]
        digest = digests[("copy", c.name)].hex()
        return {
            "name": c.name,
            "role": role,
            "format": fmt,
            "version": version,
            "size": c.size,
            "checksum": digest,
            "covers": "file",
            "sources": [{"name": Path(c.path).name, "size": c.size, "checksum": digest}],
        }

    return {
        "format": "ttiom-manifest",
        "version": [1, 1],
        "model": plan.MODEL_NAME,
        "created": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "converter": p.converter,
        "checksum": {"algorithm": "xxh3-128", "piece_bytes": 1 << 28},
        "files": [
            gguf_entry(PACK_FILE, "device-pack", plan.PACK_ARCH, p.pack_kvs, PACK_D, pack_sources),
            gguf_entry(ENGRAM_FILE, "engram", plan.ENGRAM_ARCH, p.engram_kvs, ENGRAM_D, engram_sources),
            *(copy_entry(c) for c in p.copies),
            gguf_entry(
                CODED_FILE, "coded-pack", coded.CODED_ARCH, cp.kvs, CODED_D, [checkpoint_source(f) for f in cp.sources]
            ),
        ],
    }


# The build.


class _Build:
    """One build of the Model Directory `dir`: run() goes through the phases, and every method below it is one of
    them or a part of one."""

    def __init__(self, checkpoint_dir, ista_dir, model_dir, jobs: int, profile, summary: Summary, usage):
        self.checkpoint_dir, self.ista_dir = Path(checkpoint_dir).absolute(), Path(ista_dir).absolute()
        self.dir, self.jobs, self.profile, self.summary = Path(model_dir).absolute(), jobs, profile, summary
        self.journal_path = self.dir / journal.NAME
        self.progress = Progress([], usage)
        self.pool: Pool | None = None
        self.lines: list[journal.Line] = []  # the journal's lines after line 1, as on disk
        self.writer: journal.Writer | None = None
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
        raise BuildError(f"{self.dir}: {reason}; nothing was changed: rerun with --restart to build it afresh")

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
            plan.check_room(self.summary.files, self.dir)
            if state == "fresh":
                self.dir.mkdir(parents=True, exist_ok=True)
                journal.rewrite(self.journal_path, self.hash, [])
        with self.phase("headers"), self.appending():
            self.headers()
        # Sized once the state is known: the items left to convert, or the re-hash's tasks if more.
        rehashes = min(self.jobs, len(self.digests)) if state == "resume" else 0
        workers = min(self.jobs, max(len(self.items) - len(self.digests), rehashes))
        self.pool = Pool(workers, (self.checkpoint_dir, self.ista_dir, self.dir), _init)
        if state == "resume":
            with self.phase("rehash"):
                self.rehash()
        with self.phase("convert"), self.appending():
            self.convert()
        with self.phase("patch"):
            self.patch()
        with self.phase("check"):
            self.install(_manifest(self.plan, self.coded, self.dir, self.checkpoint, self.digests))

    def prepare(self) -> None:
        """Plans: hash, shape, items (in work order), summary.files and summary.tensors."""
        self.checkpoint, self.ista = Checkpoint(self.checkpoint_dir), Ista(self.ista_dir)
        self.plan = plan.make_plan(self.checkpoint, self.ista, self.profile)
        self.coded = coded.make_plan(self.checkpoint, self.plan.converter)
        # plan.py cannot import coded (coded imports plan): the two plans' hashes, hashed together.
        hashes = plan.plan_hash(self.plan, self.checkpoint, self.ista) + coded.plan_hash(self.coded, self.checkpoint)
        self.hash = ttgguf.cs_hex(hashes.encode())
        self.shape = verify.ModelShape(**self.plan.shape)
        self.items = _items(self.plan, self.coded)
        p = self.plan
        self.summary.files = (
            {PACK_FILE: p.pack_bytes, ENGRAM_FILE: p.engram_bytes}
            | {c.name: c.size for c in p.copies}
            | {CODED_FILE: self.coded.bytes}
        )
        tensors: dict[str, int] = {}
        for name in [f"{PACK_FILE} {e.format.name}" for e in p.pack] + [
            f"{ENGRAM_FILE} {e.ggml_type.name}" for e in p.engram
        ]:
            tensors[name] = tensors.get(name, 0) + 1
        tensors[f"{CODED_FILE} coded"] = len(self.coded.entries)
        self.summary.tensors = tensors

    def state(self, restart: bool) -> str:
        """fresh, resume or up to date (spec § Run order, step 1); refuses touching nothing. A resume has dropped
        the temporaries and the torn last line."""
        outputs = [PACK_FILE, ENGRAM_FILE, CODED_FILE, *(c.name for c in self.plan.copies)]
        if restart:
            for name in (MANIFEST, MANIFEST_TMP, journal.NAME, journal.TMP, *outputs):
                (self.dir / name).unlink(missing_ok=True)
            return "fresh"
        if not self.journal_path.exists():
            present = [n for n in (*outputs, MANIFEST, MANIFEST_TMP) if (self.dir / n).exists()]
            if present:
                self.refuse(f"{present[0]} is there but no journal {journal.NAME}")
            return "fresh"
        try:
            j = journal.read(self.journal_path)
        except (journal.JournalError, OSError) as e:
            self.refuse(f"unreadable journal: {e}")
        if j.plan_hash != self.hash:
            self.refuse(
                f"{journal.NAME} is of plan {j.plan_hash}, this build's is {self.hash} "
                "(a source, the converter or its commit changed)"
            )
        self.check_lines(j.lines)
        self.lines = list(j.lines)
        if self.finished():
            return "up to date"
        for tmp in (MANIFEST_TMP, journal.TMP):
            (self.dir / tmp).unlink(missing_ok=True)
        if j.torn:
            journal.cut_torn(self.journal_path, j)
        return "resume"

    def finished(self) -> bool:
        if not (self.dir / MANIFEST).exists():
            return False
        try:
            verify.quick_check(self.dir, shape=self.shape)
        except verify.VerifyError as e:
            raise BuildError(
                f"{e}; the directory has its manifest but fails the quick check: rerun with --restart"
            ) from e
        return True

    def check_lines(self, lines: list[journal.Line]) -> None:
        """Every line names an item of the plan (a tensor of a journaled header, at its index), and every journaled
        output is there at its planned size."""
        headers = {line.file for line in lines if isinstance(line, Header)}
        ggufs = (PACK_FILE, ENGRAM_FILE, CODED_FILE)
        sizes = {PACK_FILE: self.plan.pack_bytes, ENGRAM_FILE: self.plan.engram_bytes, CODED_FILE: self.coded.bytes}
        for line in lines:
            if isinstance(line, Header):
                if line.file not in sizes:
                    self.refuse(f"{journal.NAME}: {line.text()}: no such file in the plan")
                continue
            item = self.by_key.get(line.key)
            if item is None:
                self.refuse(f"{journal.NAME}: {line.text()}: no such item in the plan")
            if isinstance(line, Tensor) and (line.file not in headers or line.index != item.entry.index):
                self.refuse(f"{journal.NAME}: {line.text()}: no header line for {line.file}, or not its index")
            if isinstance(line, Copy):
                sizes[line.name] = item.size
        for name in sorted(sizes):
            if name in headers or name not in ggufs:
                path = self.dir / name
                size = path.stat().st_size if path.is_file() else None
                if size != sizes[name]:
                    found = "missing" if size is None else f"{size} B"
                    self.refuse(f"{name}: journaled, but {found}, the plan has {sizes[name]} B")

    def headers(self) -> None:
        """Writes and journals the headers the journal does not have yet."""
        done = {line.file for line in self.lines if isinstance(line, Header)}
        writers = (
            (PACK_FILE, self.plan.pack_bytes, lambda path: pack.write_header(path, self.plan)),
            (
                ENGRAM_FILE,
                self.plan.engram_bytes,
                lambda path: engram.write_header(path, self.plan, self.checkpoint, self.ista),
            ),
            (CODED_FILE, self.coded.bytes, lambda path: coded.write_header(path, self.coded)),
        )
        for file, size, write in writers:
            if file not in done:
                write(self.dir / file)
                fallocate(self.dir / file, size)
                self.append(Header(file))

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

        def task(item: Item) -> tuple:
            return (_tensor, (item.file, item.entry)) if item.entry is not None else (_copy, (item.copy,))

        self.pool.run([(i, *task(i)) for i in todo], done)

    def patch(self) -> None:
        digests = self.digests
        for file, module in ((PACK_FILE, pack), (ENGRAM_FILE, engram)):
            tensors = {k[2]: d for k, d in digests.items() if k[0] == "tensor" and k[1] == file}
            module.patch_checksums(self.dir / file, self.plan, tensors)
        tensors = {k[2]: d for k, d in digests.items() if k[0] == "tensor" and k[1] == CODED_FILE}
        coded.patch_checksums(self.dir / CODED_FILE, self.coded, tensors)

    def install(self, manifest: dict) -> None:
        """manifest written to its temporary, the full check against it, then the rename. A failed item's journal
        line is dropped, so a rerun redoes it, unless redoing it would give the same bytes: a copy found intact,
        whose source is wrong."""
        tmp = self.dir / MANIFEST_TMP
        write_synced(tmp, dumps(manifest))
        try:
            verify.full_check(self.dir, manifest=tmp, shape=self.shape, threads=self.jobs)
        except verify.VerifyError as e:
            tmp.unlink()
            key = ("tensor", e.file, e.tensor) if e.tensor is not None else ("copy", e.file)
            if key not in self.digests:
                raise BuildError(f"{e}; rerun with --restart") from e
            if key[0] == "copy" and cs_file(self.dir / e.file) == self.digests[key]:
                # Copying again gives the same bytes: the line stays, so a rerun cannot loop on it.
                raise BuildError(
                    f"{e}; the file is an intact copy, so its source is wrong: fix it, then rerun with --restart"
                ) from e
            self.rewrite({key})
            raise BuildError(f"{e}; its journal line is dropped, so a rerun redoes it if the file was damaged") from e
        os.rename(tmp, self.dir / MANIFEST)
        journal.sync_dir(self.dir)


def build(checkpoint_dir, ista_dir, model_dir, jobs: int, restart: bool, *, profile=None) -> Summary:
    """Builds or resumes the Model Directory model_dir from the checkpoint and ISTA's shards; returns once
    manifest.json is in place and the full check passed. `profile` replaces the committed Usage Profile (tests
    only). Raises BuildError (or the PlanError, SourceError or OSError of its cause). Samples the resources of this
    process and its workers."""
    if jobs < 1:
        raise BuildError(f"jobs {jobs}: expected at least 1")
    summary, start = Summary(), time.monotonic()
    with resources.sample(interval=0.5, pids=step.children) as usage:
        b = _Build(checkpoint_dir, ista_dir, model_dir, jobs, profile, summary, usage)
        try:
            b.run(restart)
        finally:
            if b.pool is not None:
                b.pool.close()
    summary.elapsed = time.monotonic() - start
    summary.peak_rss = usage.peak_rss_anon
    return summary


# ttiom-convert build.


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "build or resume the Model Directory (the default subcommand)"
    parser = subparsers.add_parser("build", help=text, description=text)
    for flag, var in (("checkpoint", "TTIOM_CHECKPOINT_DIR"), ("ista", "TTIOM_ISTA_DIR"), ("model", "TTIOM_MODEL_DIR")):
        parser.add_argument(f"--{flag}-dir", type=Path, help=f"default: ${var}")
    step.add_jobs(parser)
    parser.add_argument("--restart", action="store_true", help="delete the outputs and the journal, then build afresh")
    return parser


def run(args: argparse.Namespace) -> int:
    checkpoint_dir = args.checkpoint_dir if args.checkpoint_dir is not None else paths.checkpoint_dir()
    ista_dir = args.ista_dir if args.ista_dir is not None else paths.ista_dir()
    model_dir = args.model_dir if args.model_dir is not None else paths.model_dir()
    summary = build(checkpoint_dir, ista_dir, model_dir, args.jobs, args.restart)
    for line in summary.lines():
        print(line)
    return 0
