# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert host-pack: the Host Pack (docs/formats.md § Host Pack), one record per Routed Expert cut from the
Model Directory's own ISTA shards, added to the directory as § Manifest, Adding the Host Pack says. A step of its own
outside build's plan, on build's plumbing (step.py): the parent plans, keeps the journal .ttiom-host-pack.journal and
decides everything; spawned workers write records and return their digests."""

import argparse
import dataclasses
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import gguf
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom import paths
from ttiom.convert import gguf as ttgguf
from ttiom.convert import journal, plan, step, verify
from ttiom.convert.journal import Header, Tensor
from ttiom.convert.plan import Entry, PlanError
from ttiom.convert.sources import Ista
from ttiom.convert.step import MANIFEST_TMP, BuildError, Progress, Summary

HOST_FILE = "host-pack.gguf"
HOST_ARCH = "ttiom-host"
HOST_D = plan.PACK_D
CHECKSUM_KEY = f"{HOST_ARCH}.tensor.checksum"
JOURNAL = ".ttiom-host-pack.journal"
MANIFEST = verify.MANIFEST
PACK_FILE = plan.PACK_FILE
MATRICES = ("gate", "up", "down")
Q = GGMLQuantizationType
BLOCK = 256  # values per block of each Host Variant type, along K
BLOCK_BYTES = {Q.IQ2_XXS: 66, Q.IQ2_XS: 74, Q.IQ2_S: 82, Q.IQ3_XXS: 98}  # § Host Variants' slice table

# The header writer; the tests set testing.write_hollow_header, which leaves the filler as a file hole.
write_gguf_header = ttgguf.write_header


def pad(x: int) -> int:
    """⌈x / 4096⌉ · 4096, the general pad of § Records (rec + 2,048 holds at the real shape only)."""
    return -(-x // ttgguf.ALIGNMENT) * ttgguf.ALIGNMENT


def _type_name(t) -> str:
    try:
        return Q(int(t)).name
    except ValueError:
        return str(int(t))


@dataclasses.dataclass(frozen=True)
class Layout:
    """§ Records, offsets and example 2, from the layer types alone."""

    experts: int
    matrix_bytes: tuple[tuple[int, int, int], ...]  # per layer: gate, up, down
    rec: tuple[int, ...]  # per layer
    layer_start: tuple[int, ...]  # per layer: off(L, 0), absolute
    file_bytes: int  # D + experts · Σ pad(rec)

    def off(self, layer: int, expert: int) -> int:
        """Absolute offset of expert `expert`'s record of layer `layer`."""
        if not (0 <= layer < len(self.rec) and 0 <= expert < self.experts):
            raise IndexError(f"({layer}, {expert}) outside {len(self.rec)} layers of {self.experts} experts")
        return self.layer_start[layer] + expert * pad(self.rec[layer])


def matrix_bytes(t, hidden: int, intermediate: int) -> int:
    """bytes(T) = N · K / 256 · s(T); gate, up and down have the same N · K."""
    return hidden * (intermediate // BLOCK) * BLOCK_BYTES[Q(int(t))]


def layout(types: Sequence[Sequence], experts: int, hidden: int, intermediate: int) -> Layout:
    """types: per layer (gate, up, down) ggml types. PlanError names the layer whose gate and up differ in type or
    that has a type outside IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS."""
    sizes, recs, starts, at = [], [], [], HOST_D
    for layer, three in enumerate(types):
        for m, t in zip(MATRICES, three, strict=True):
            if int(t) not in {int(x) for x in BLOCK_BYTES}:
                raise PlanError(f"layer {layer}: {m} type {_type_name(t)}, not IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS")
        if int(three[0]) != int(three[1]):
            raise PlanError(f"layer {layer}: gate {_type_name(three[0])} and up {_type_name(three[1])} differ in type")
        b = tuple(matrix_bytes(t, hidden, intermediate) for t in three)
        sizes.append(b)
        recs.append(sum(b))
        starts.append(at)
        at += experts * pad(sum(b))
    return Layout(experts, tuple(sizes), tuple(recs), tuple(starts), at)


@dataclasses.dataclass(frozen=True)
class Slice:
    """One matrix of a record in its ISTA shard (§ Host Variants, slice formula)."""

    shard: str
    offset: int  # absolute
    size: int


@dataclasses.dataclass(frozen=True)
class HostPlan:
    entries: tuple[Entry, ...]  # tensor i = 384 · L + E
    slices: tuple[tuple[Slice, Slice, Slice], ...]  # per entry: gate, up, down
    kvs: list[tuple]
    converter: str
    layout: Layout
    bytes: int  # the file
    header: int  # the header without the filler


def device_keys(path: Path | str) -> dict:
    """The Device Pack's keys the Host Pack copies or is checked against (§ Host Pack, Keys)."""
    reader = gguf.GGUFReader(path)

    def value(key: str):
        field = reader.get_field(key)
        if field is None:
            raise PlanError(f"{Path(path).name}: no key {key}")
        return field.contents()

    a = plan.PACK_ARCH
    return {
        "general.name": value("general.name"),
        "config.hf": value(f"{a}.config.hf"),
        "config.inference": value(f"{a}.config.inference"),
        "expert.layers": value(f"{a}.expert.layers"),
        "expert.count": value(f"{a}.expert.count"),
    }


def _slices(ista: Ista, layer: int, experts: int) -> list[tuple[Slice, Slice, Slice]]:
    out = []
    infos = [ista.tensors[f"blk.{layer}.ffn_{m}_exps.weight"] for m in MATRICES]
    for e in range(experts):
        three = []
        for info in infos:
            k, n = info.ne[0], info.ne[1]
            size = n * (k // BLOCK) * BLOCK_BYTES[info.type]
            three.append(Slice(ista.files[info.shard], info.offset + e * size, size))
        out.append(tuple(three))
    return out


def make_plan(ista: Ista, device: Mapping, checksums: Sequence[bytes], conv: str | None = None) -> HostPlan:
    """The Host Pack of the shards `ista` for the Device Pack whose keys are `device` (device_keys); checksums: the 4
    shards' manifest checksums, in shard order (the fingerprint); conv: the converter string (None: this checkout's)."""
    layers, experts = int(device["expert.layers"]), int(device["expert.count"])
    p = "deepseek41."
    for key, pack_key, want in (("block_count", "layers", layers), ("expert_count", "count", experts)):
        if (found := int(ista.key(p + key))) != want:
            raise PlanError(f"{ista.files[0]}: {p}{key} {found}, the Device Pack's expert.{pack_key} is {want}")
    clamp = [float(x) for x in ista.key(p + "swiglu_clamp_exp")]
    if len(clamp) != layers:
        raise PlanError(f"{ista.files[0]}: {p}swiglu_clamp_exp has {len(clamp)} entries, expected {layers}")
    if len(checksums) != len(ista.files):
        raise PlanError(f"{len(checksums)} shard checksums for {len(ista.files)} shards")
    hidden, intermediate = int(ista.key(p + "embedding_length")), int(ista.key(p + "expert_feed_forward_length"))
    types = [tuple(ista.expert_type(layer, m) for m in MATRICES) for layer in range(layers)]
    lay = layout(types, experts, hidden, intermediate)
    specs, slices = [], []
    for layer in range(layers):
        rec = lay.rec[layer]
        names = tuple(f"blk.{layer}.ffn_{m}_exps.weight" for m in MATRICES)
        for e, three in enumerate(_slices(ista, layer, experts)):
            if tuple(s.size for s in three) != lay.matrix_bytes[layer]:
                raise PlanError(
                    f"{names[0]}: slices of {[s.size for s in three]} B, the layout's {lay.matrix_bytes[layer]}"
                )
            specs.append(
                {
                    "name": f"blk.{layer}.ffn_exps.{e}",
                    "ggml_type": Q.I8,
                    "ne": (rec, 1),
                    "bytes": rec,
                    "sources": names,
                    "source_file": 0,
                }
            )
            slices.append(three)
    entries, size = plan._entries(specs, HOST_D)
    for x in entries:
        layer, e = divmod(x.index, experts)
        assert x.offset == lay.off(layer, e), x.name
    assert size == lay.file_bytes
    conv = plan.converter() if conv is None else conv
    a, V = HOST_ARCH, GGUFValueType
    kvs = [
        ("general.name", V.STRING, device["general.name"]),
        (f"{a}.version_major", V.UINT32, 1),
        (f"{a}.version_minor", V.UINT32, 0),
        (f"{a}.converter", V.STRING, conv),
        (f"{a}.config.hf", V.STRING, device["config.hf"]),
        (f"{a}.config.inference", V.STRING, device["config.inference"]),
        (f"{a}.expert.layers", V.UINT32, layers),
        (f"{a}.expert.count", V.UINT32, experts),
        (f"{a}.block_count", V.UINT32, int(ista.key(p + "block_count"))),
        (f"{a}.expert_used_count", V.UINT32, int(ista.key(p + "expert_used_count"))),
        (f"{a}.swiglu_clamp_exp", V.ARRAY, clamp, V.FLOAT32),
        (f"{a}.layer.types", V.ARRAY, [int(t) for three in types for t in three], V.UINT32),
        (f"{a}.source.files", V.ARRAY, list(ista.files), V.STRING),
        (f"{a}.source.checksum", V.ARRAY, [v for c in checksums for v in ttgguf.lohi(c)], V.UINT64),
        (CHECKSUM_KEY, V.ARRAY, [0] * (2 * len(entries)), V.UINT64),
    ]
    return HostPlan(
        entries=entries,
        slices=tuple(slices),
        kvs=kvs,
        converter=conv,
        layout=lay,
        bytes=size,
        header=plan._header(HOST_ARCH, HOST_D, kvs, entries),
    )


def plan_hash(p: HostPlan, ista: Ista) -> str:
    """The cs_hex over the plan (converter, entries, slices, keys) and the shards' names, sizes and mtimes: what a
    resumed step must find unchanged."""
    doc = {"converter": p.converter, "entries": p.entries, "slices": p.slices, "kvs": p.kvs, "sources": ista.stat()}
    text = json.dumps(plan._jsonable(doc), sort_keys=True, separators=(",", ":"))
    return ttgguf.cs_hex(text.encode("utf-8"))


def write_header(path: Path | str, p: HostPlan) -> None:
    """Creates `path` afresh: the header with zeroed checksums, then sparse zeros up to the planned end."""
    Path(path).unlink(missing_ok=True)
    tensors = [(e.name, e.ggml_type, e.ne, e.bytes) for e in p.entries]
    offsets = write_gguf_header(path, HOST_ARCH, HOST_D, p.kvs, tensors)
    for e, offset in zip(p.entries, offsets, strict=True):
        if offset != e.offset:
            raise ValueError(f"{e.name}: the header puts it at {offset}, the plan at {e.offset}")
    if (end := os.stat(path).st_size) != p.bytes:
        raise ValueError(f"{path}: the file ends at {end}, the plan at {p.bytes}")
    _sync(path)


def _sync(path: Path | str) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        os.fdatasync(fd)
    finally:
        os.close(fd)


def _read(fd: int, offset: int, size: int, what: str) -> bytearray:
    buf, got = bytearray(size), 0
    view = memoryview(buf)
    while got < size:
        n = os.preadv(fd, [view[got:]], offset + got)
        if n == 0:
            raise ValueError(f"{what}: {size - got} bytes missing at {offset + got}")
        got += n
    return buf


def write_record(path: Path | str, entry: Entry, slices: Sequence[Slice], shard_dir: Path | str) -> bytes:
    """Reads the record's 3 slices from the shards in shard_dir and writes them back to back at the entry's offset of
    the existing file; returns the 16-B canonical digest of its rec(L) bytes. Pages are dropped behind the reads and,
    once synced, behind the writes, so a 149 GB pass leaves the page cache alone. Its own descriptors, never
    truncating: records can be written concurrently, and a rewrite is idempotent."""
    if sum(s.size for s in slices) != entry.bytes:
        raise ValueError(f"{entry.name}: slices of {sum(s.size for s in slices)} B, the record has {entry.bytes} B")
    hasher, done = ttgguf.Hasher(), 0
    out = os.open(path, os.O_WRONLY)
    try:
        for s in slices:
            fd = os.open(Path(shard_dir) / s.shard, os.O_RDONLY)
            try:
                data = _read(fd, s.offset, s.size, f"{s.shard}: {entry.name}")
                os.posix_fadvise(fd, s.offset, s.size, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            hasher.update(data)
            view = memoryview(data)
            while len(view):
                n = os.pwrite(out, view, entry.offset + done)
                view, done = view[n:], done + n
        os.fdatasync(out)
        os.posix_fadvise(out, entry.offset, entry.bytes, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(out)
    return hasher.digest()


def patch_checksums(path: Path | str, p: HostPlan, digests: Mapping[str, bytes]) -> None:
    """Writes each record's 16-B canonical digest into the checksum array, in plan order."""
    names = [e.name for e in p.entries]
    missing = [n for n in names if n not in digests]
    extra = sorted(set(digests) - set(names))
    if missing:
        raise ValueError(f"{missing[0]}: no digest ({len(missing)} records without one)")
    if extra:
        raise ValueError(f"{extra[0]}: a digest for no record of the plan ({len(extra)} in all)")
    ttgguf.patch_array(path, CHECKSUM_KEY, [v for n in names for v in ttgguf.lohi(digests[n])])
    _sync(path)


def manifest_entry(model_dir: Path, ista_entries: Sequence[dict]) -> dict:
    """§ Manifest's Host Pack entry, the 4 ISTA shards' entries as its sources."""
    path = model_dir / HOST_FILE
    return {
        "name": HOST_FILE,
        "role": "host-pack",
        "format": HOST_ARCH,
        "version": [1, 0],
        "size": path.stat().st_size,
        "checksum": ttgguf.cs_file(path, 0, HOST_D).hex(),
        "covers": "header",
        "header_bytes": HOST_D,
        "sources": [{"name": e["name"], "size": e["size"], "checksum": e["checksum"]} for e in ista_entries],
    }


# Workers: a module global set once per process by _init; the task is a top-level function of picklable arguments.

_W: dict = {}


def _init(model_dir: Path) -> None:
    _W["model"] = Path(model_dir)


def _record(entry: Entry, slices: tuple[Slice, ...]) -> bytes:
    return write_record(_W["model"] / HOST_FILE, entry, slices, _W["model"])


# The step.


def _without_host(manifest: dict) -> dict:
    """The manifest with no Host Pack entry, `version` and all else as they are."""
    return {**manifest, "files": [f for f in manifest.get("files", []) if f.get("name") != HOST_FILE]}


def _lists_host(manifest: dict) -> bool:
    return any(isinstance(f, dict) and f.get("name") == HOST_FILE for f in manifest.get("files", []))


def _shape(ista: Ista, device: Mapping) -> verify.ModelShape:
    """The ModelShape of the Device Pack's expert counts (device_keys) and the shards' dimensions."""
    p = "deepseek41."
    return verify.ModelShape(
        layers=int(device["expert.layers"]),
        experts=int(device["expert.count"]),
        hidden=int(ista.key(p + "embedding_length")),
        intermediate=int(ista.key(p + "expert_feed_forward_length")),
        ista_tensors=ista.tensor_count,
    )


class _Step(step.Journaled):
    """One host-pack run on the Model Directory `dir`: run() goes through the phases; step.Journaled has the phases
    it shares with build."""

    CHANGES = "a shard, the Device Pack's keys, the converter or its commit changed"

    def __init__(self, model_dir, jobs: int, summary: Summary, usage):
        super().__init__(model_dir, JOURNAL, jobs, summary, usage)

    def read_manifest(self) -> dict:
        path = self.dir / MANIFEST
        if not path.is_file():
            self.refuse(f"no {MANIFEST}: host-pack adds the Host Pack to a finished Model Directory", restart=False)
        try:
            return verify._read_manifest(path)
        except verify.VerifyError as e:
            self.refuse(str(e), restart=False)

    def run(self, restart: bool) -> None:
        with self.phase("plan"):
            manifest = self.read_manifest()
            if restart:
                self.restart(manifest)
                manifest = self.read_manifest()
            if _lists_host(manifest) and self.listed_passes():
                self.summary.up_to_date = True
                self.summary.files = {HOST_FILE: (self.dir / HOST_FILE).stat().st_size}
                return
            self.prepare(manifest)
            self.items = [step.tensor_item(HOST_FILE, e, "experts") for e in self.plan.entries]
            self.by_key = {i.key: i for i in self.items}
            self.progress = Progress(self.items, self.progress.usage)
            self.progress.set_phase("plan")
        with self.phase("state"):
            state = self.state()
            if state == "fresh":
                plan.check_room({HOST_FILE: self.plan.bytes}, self.dir)
                journal.rewrite(self.journal_path, self.hash, [])
        with self.phase("header"), self.appending():
            if not any(isinstance(x, Header) for x in self.lines):
                write_header(self.dir / HOST_FILE, self.plan)
                step.fallocate(self.dir / HOST_FILE, self.plan.bytes)
                self.append(Header(HOST_FILE))
        slices = dict(zip((e.name for e in self.plan.entries), self.plan.slices, strict=True))
        self.work(state, (self.dir,), _init, lambda i: (_record, (i.entry, slices[i.entry.name])))
        with self.phase("patch"):
            patch_checksums(self.dir / HOST_FILE, self.plan, {k[2]: d for k, d in self.digests.items()})
        with self.phase("check"):
            self.install(self.manifest(), files={HOST_FILE})

    def listed_passes(self) -> bool:
        """A listed Host Pack that passes the quick check: up to date. One that fails refuses, with --restart
        advised only when the failure is the Host Pack's."""
        try:
            verify.quick_check(self.dir, shape=_shape(Ista(self.dir), device_keys(self.dir / PACK_FILE)))
        except verify.VerifyError as e:
            if e.file == HOST_FILE:
                raise BuildError(
                    f"{e}; {MANIFEST} lists {HOST_FILE}, which fails the quick check: rerun with --restart"
                ) from e
            raise BuildError(f"{e}; the directory fails the quick check") from e
        return True

    def restart(self, manifest: dict) -> None:
        """--restart: first the manifest without a listed Host Pack entry (atomically), so a killed restart never
        leaves a manifest naming a missing file; then the Host Pack, its journal and the temporaries."""
        if _lists_host(manifest):
            tmp = self.dir / MANIFEST_TMP
            step.write_synced(tmp, step.dumps(_without_host(manifest)))
            os.rename(tmp, self.dir / MANIFEST)
            journal.sync_dir(self.dir)
        for name in (HOST_FILE, JOURNAL, JOURNAL + ".tmp", MANIFEST_TMP):
            (self.dir / name).unlink(missing_ok=True)
        journal.sync_dir(self.dir)

    def prepare(self, manifest: dict) -> None:
        """The input check (the quick check of the manifest without the Host Pack entry: the 4 shard entries, quick
        check step 4), then the plan and its hash."""
        self.ista, device = Ista(self.dir), device_keys(self.dir / PACK_FILE)
        self.shape = _shape(self.ista, device)
        base = _without_host(manifest)
        try:
            verify.quick_check(self.dir, manifest=base, shape=self.shape)
        except verify.VerifyError as e:
            self.refuse(f"the input check failed: {e}", restart=False)
        self.ista_entries = [next(f for f in base["files"] if f["name"] == verify.shard_name(i)) for i in range(4)]
        checksums = [bytes.fromhex(e["checksum"]) for e in self.ista_entries]
        self.plan = make_plan(self.ista, device, checksums)
        self.hash = plan_hash(self.plan, self.ista)
        self.summary.files = {HOST_FILE: self.plan.bytes}
        self.summary.tensors = {f"{HOST_FILE} records": len(self.plan.entries)}

    def state(self) -> str:
        """fresh or resume; refuses touching nothing. A resume has dropped the temporaries and the torn last line."""
        if not self.journal_path.exists():
            if (self.dir / HOST_FILE).exists():
                self.refuse(f"{HOST_FILE} is there but no journal {JOURNAL}")
            (self.dir / MANIFEST_TMP).unlink(missing_ok=True)
            return "fresh"
        j = self.read_journal()
        headers = any(isinstance(x, Header) for x in j.lines)
        for line in j.lines:
            if isinstance(line, Header):
                ok = line.file == HOST_FILE
            else:
                item = self.by_key.get(line.key)
                ok = item is not None and isinstance(line, Tensor) and line.index == item.entry.index and headers
            if not ok:
                self.refuse(f"{JOURNAL}: {line.text()}: no such record of the plan")
        if headers:
            path = self.dir / HOST_FILE
            size = path.stat().st_size if path.is_file() else None
            if size != self.plan.bytes:
                found = "missing" if size is None else f"{size} B"
                self.refuse(f"{HOST_FILE}: journaled, but {found}, the plan has {self.plan.bytes} B")
        return self.resume(j)

    def manifest(self) -> dict:
        """§ Manifest, Adding the Host Pack, step 3: the manifest read again plus the entry, version [1, 2]. The
        install (steps 4-5) fully checks the Host Pack only and quick-checks the directory against it."""
        manifest = {**_without_host(self.read_manifest()), "version": [1, 2]}
        manifest["files"] = [*manifest["files"], manifest_entry(self.dir, self.ista_entries)]
        return manifest


def host_pack(model_dir, jobs: int = step.DEFAULT_JOBS, restart: bool = False) -> Summary:
    """Adds the Host Pack to the finished Model Directory model_dir, or resumes it; returns once manifest.json lists
    it and its checks passed. Raises BuildError (or the PlanError, SourceError or OSError of its cause); any failure
    leaves the old manifest.json in place. Samples the resources of this process and its workers."""
    return step.run_step(lambda summary, usage: _Step(model_dir, jobs, summary, usage), jobs, restart)


# ttiom-convert host-pack.


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "add the Host Pack to a finished Model Directory, or resume it"
    parser = subparsers.add_parser("host-pack", help=text, description=text)
    parser.add_argument("--model-dir", type=Path, help="default: $TTIOM_MODEL_DIR")
    step.add_jobs(parser)
    parser.add_argument(
        "--restart", action="store_true", help=f"delete {HOST_FILE} and its journal (and its manifest entry) first"
    )
    return parser


def run(args: argparse.Namespace) -> int:
    model_dir = args.model_dir if args.model_dir is not None else paths.model_dir()
    for line in host_pack(model_dir, args.jobs, args.restart).lines():
        print(line)
    return 0
