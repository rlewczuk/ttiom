# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert coded-pack: adds the Coded Pack to an existing, complete Model Directory (docs/formats.md § Coded
Pack, § Manifest "Adding the entry"), resumably. As in build, the parent plans, keeps the journal and decides
everything; spawned workers write tensors and return their digests. It writes only coded-pack.gguf, its journal
.ttiom-coded-pack.journal and manifest.json."""

import argparse
import json
import os
from pathlib import Path

from ttiom import paths
from ttiom.convert import coded, journal, plan, step, verify
from ttiom.convert.coded import CODED_D, CODED_FILE
from ttiom.convert.gguf import cs_file
from ttiom.convert.journal import Header, Tensor
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.convert.step import MANIFEST, MANIFEST_TMP, BuildError, Item, Summary
from ttiom.ref import resources

JOURNAL = ".ttiom-coded-pack.journal"
JOURNAL_TMP = JOURNAL + ".tmp"

# Workers: module globals set once per process by _init.

_W: dict = {}


def _init(checkpoint_dir: Path, model_dir: Path) -> None:
    _W["checkpoint"], _W["model"] = Checkpoint(checkpoint_dir), Path(model_dir)


def _tensor(entry: plan.Entry) -> bytes:
    return coded.write_tensor(_W["model"] / CODED_FILE, entry, _W["checkpoint"])


def _without_entry(manifest: dict) -> dict:
    """The manifest with no Coded Pack entry, at version [1, 0] if it had one (§ Manifest, Who writes which version)."""
    files = manifest.get("files")
    if not isinstance(files, list) or not any(isinstance(f, dict) and f.get("name") == CODED_FILE for f in files):
        return manifest
    out = dict(manifest)
    out["files"] = [f for f in files if not (isinstance(f, dict) and f.get("name") == CODED_FILE)]
    out["version"] = [1, 0]
    return out


def _listed(manifest: dict) -> bool:
    return _without_entry(manifest) is not manifest


def _write_atomic(dir: Path, manifest: dict) -> None:
    """manifest.json replaced through its temporary, synced, renamed, the directory synced (§ Model Directory)."""
    tmp = dir / MANIFEST_TMP
    step.write_synced(tmp, step.dumps(manifest))
    os.rename(tmp, dir / MANIFEST)
    journal.sync_dir(dir)


class _Step(step.Step):
    NOUN, AFRESH, SOURCES = "step", "write it afresh", "a checkpoint file"

    def __init__(self, checkpoint_dir, model_dir, jobs: int, summary: Summary, usage: resources.Usage):
        super().__init__(model_dir, JOURNAL, jobs, summary, usage)
        self.checkpoint_dir = Path(checkpoint_dir).absolute()
        self.path = self.dir / CODED_FILE

    def prepare(self) -> None:
        manifest_path = self.dir / MANIFEST
        if not manifest_path.is_file():
            raise BuildError(
                f"{manifest_path}: missing; the coded-pack step adds the Coded Pack to a complete Model Directory: "
                "run ttiom-convert build first"
            )
        self.checkpoint = Checkpoint(self.checkpoint_dir)
        self.plan = coded.make_plan(self.checkpoint)
        self.hash = coded.plan_hash(self.plan, self.checkpoint)
        args = self.checkpoint.args
        self.shape = verify.ModelShape(
            args.n_layers, args.n_routed_experts, args.dim, args.moe_inter_dim, Ista(self.dir).tensor_count
        )
        self.items = [step.tensor_item(CODED_FILE, e, "experts") for e in self.plan.entries]
        self.summary.files = {CODED_FILE: self.plan.bytes}
        self.summary.tensors = {f"{CODED_FILE} coded": len(self.items)}

    def state(self, restart: bool) -> str:
        """fresh, resume or up to date; refuses touching nothing. The input check, the quick check of the manifest
        without the Coded Pack's entry, comes first, so a damaged Coded Pack never blocks --restart. After it,
        self.manifest never lists the Coded Pack unless the state is up to date."""
        self.manifest = json.loads((self.dir / MANIFEST).read_text())
        try:
            verify.quick_check(self.dir, manifest=_without_entry(self.manifest), shape=self.shape)
        except verify.VerifyError as e:
            raise BuildError(f"{e}; the Model Directory fails its quick check, so no Coded Pack is added") from e
        listed = _listed(self.manifest)
        if restart:
            if listed:  # never a manifest naming a missing file, should the restart be killed
                self.manifest = _without_entry(self.manifest)
                _write_atomic(self.dir, self.manifest)
            for name in (CODED_FILE, JOURNAL, JOURNAL_TMP, MANIFEST_TMP):
                (self.dir / name).unlink(missing_ok=True)
            return "fresh"
        if not self.journal_path.exists():
            if self.path.exists() or listed:
                self.refuse(f"{CODED_FILE} is there or listed in {MANIFEST}, but there is no journal {JOURNAL}")
            return "fresh"
        return self.resume(lambda: self.finished(listed), (MANIFEST_TMP, JOURNAL_TMP))

    def finished(self, listed: bool) -> bool:
        if not listed:
            return False
        try:
            verify.quick_check(self.dir, shape=self.shape)
        except verify.VerifyError as e:
            raise BuildError(
                f"{e}; {MANIFEST} lists the Coded Pack, which fails the quick check: rerun with --restart"
            ) from e
        return True

    def check_room(self) -> None:
        plan.check_room({CODED_FILE: self.plan.bytes}, self.dir)

    def check_lines(self, lines: list[journal.Line]) -> None:
        """Every line names the Coded Pack or one of its planned tensors at its index, and a journaled header's file
        is there at its planned size."""
        for line in lines:
            if isinstance(line, Header):
                if line.file != CODED_FILE:
                    self.refuse(f"{JOURNAL}: {line.text()}: no such file in the plan")
                continue
            item = self.by_key.get(line.key)
            if not isinstance(line, Tensor) or item is None or line.index != item.entry.index:
                self.refuse(f"{JOURNAL}: {line.text()}: no such tensor in the plan, or not its index")
        if lines and not any(isinstance(line, Header) for line in lines):
            self.refuse(f"{JOURNAL}: tensor lines but no header line")
        if lines:
            size = self.path.stat().st_size if self.path.is_file() else None
            if size != self.plan.bytes:
                found = "missing" if size is None else f"{size} B"
                self.refuse(f"{CODED_FILE}: journaled, but {found}, the plan has {self.plan.bytes} B")

    def headers(self) -> None:
        if not any(isinstance(line, Header) for line in self.lines):
            coded.write_header(self.path, self.plan)
            step.fallocate(self.path, self.plan.bytes)
            self.append(Header(CODED_FILE))

    def workers(self) -> tuple[tuple, object]:
        return (self.checkpoint_dir, self.dir), _init

    def task(self, item: Item) -> tuple:
        return _tensor, (item.entry,)

    def patch(self) -> None:
        coded.patch_checksums(self.path, self.plan, {k[2]: d for k, d in self.digests.items()})

    def entry(self) -> dict:
        """§ Manifest, The Coded Pack's entry."""
        sizes = {name: size for name, size, _ in self.checkpoint.stat()}
        return {
            "name": CODED_FILE,
            "role": "coded-pack",
            "format": coded.CODED_ARCH,
            "version": [1, 0],
            "size": self.path.stat().st_size,
            "checksum": cs_file(self.path, 0, CODED_D).hex(),
            "covers": "header",
            "header_bytes": CODED_D,
            "sources": [{"name": f, "size": sizes[f], "checksum": None} for f in self.plan.sources],
        }

    def check(self) -> None:
        """§ Manifest, Adding the entry: the entry appended (state() left self.manifest without it), the Coded Pack's
        full check and the directory's quick check against the temporary, then the rename."""
        manifest = dict(self.manifest)
        manifest["files"], manifest["version"] = [*manifest["files"], self.entry()], [1, 1]
        self.install(manifest, files={CODED_FILE})


def coded_pack(checkpoint_dir, model_dir, jobs: int, restart: bool) -> Summary:
    """Adds (or resumes adding) the Coded Pack of the checkpoint in checkpoint_dir to the complete Model Directory
    model_dir; returns once manifest.json lists it and its check passed. Raises BuildError (or the PlanError,
    SourceError or OSError of its cause)."""
    return step.run(lambda summary, usage: _Step(checkpoint_dir, model_dir, jobs, summary, usage), jobs, restart)


# ttiom-convert coded-pack.


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "add the Coded Pack to a complete Model Directory, or resume adding it"
    parser = subparsers.add_parser("coded-pack", help=text, description=text)
    parser.add_argument("--checkpoint-dir", type=Path, help="default: $TTIOM_CHECKPOINT_DIR")
    parser.add_argument("--model-dir", type=Path, help="default: $TTIOM_MODEL_DIR")
    step.add_jobs(parser)
    parser.add_argument(
        "--restart", action="store_true", help="delete the Coded Pack and its journal, then write it afresh"
    )
    return parser


def run(args: argparse.Namespace) -> int:
    checkpoint_dir = args.checkpoint_dir if args.checkpoint_dir is not None else paths.checkpoint_dir()
    model_dir = args.model_dir if args.model_dir is not None else paths.model_dir()
    summary = coded_pack(checkpoint_dir, model_dir, args.jobs, args.restart)
    for line in summary.lines():
        print(line)
    return 0
