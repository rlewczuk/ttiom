# SPDX-License-Identifier: Apache-2.0
"""fetch: the pinned sources -> the Calibration Set (ids.u32, documents.jsonl, calibration.json)."""

import dataclasses
import gzip
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tokenizers

from ttiom.quality.ids import TEXTS_DIR
from ttiom.ref.calibration import adapters, render, sources, verify
from ttiom.ref.calibration.overlap import OVERLAP_METHOD, Grams, teacher_grams, teacher_texts
from ttiom.ref.calibration.reader import default_dir, sha256_file
from ttiom.ref.calibration.render import NO_LINE, SPECIAL, Renderer

DUPLICATE, OVERLAP = "duplicate", "overlap"
DROPS = (adapters.FILTER, SPECIAL, NO_LINE, DUPLICATE, OVERLAP)
LONG = "long"
_PACKAGE_DIR = Path(__file__).resolve().parent


def git_commit() -> tuple[str, bool]:
    """HEAD of the checkout that holds this package, and whether tracked files have uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=_PACKAGE_DIR, capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def visit_order(seed: str, key: str, rows: list[str]) -> list[int]:
    """The indices of rows sorted by sha256("<seed>/<key>/<row>"): independent of the process and of numpy."""
    return sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"{seed}/{key}/{rows[i]}".encode()).digest())


class _Rows:
    """The rows of one source file, read with only the columns the adapter needs."""

    def __init__(self, path: Path, columns: list[str] | None):
        name = path.name
        if name.endswith(".parquet"):
            self._table, self._lines = pq.read_table(path, columns=columns), None
        elif name.endswith((".jsonl.gz", ".json.gz")):
            with gzip.open(path, "rb") as f:
                self._table, self._lines = None, f.read().splitlines()
        elif name.endswith((".jsonl", ".json")):
            self._table, self._lines = None, path.read_bytes().splitlines()
        else:
            raise ValueError(f"{path}: unknown source format")

    def __len__(self) -> int:
        return self._table.num_rows if self._table is not None else len(self._lines)

    def __getitem__(self, n: int) -> dict:
        if self._table is not None:
            return self._table.slice(n, 1).to_pylist()[0]
        return json.loads(self._lines[n])


@dataclasses.dataclass
class _Doc:
    category: str
    dataset: str
    row: str
    ids: np.ndarray
    spans: list[tuple[int, int]]


@dataclasses.dataclass(frozen=True)
class Fetched:
    calibration: dict  # calibration.json's content
    downloaded: int  # bytes


class _Sampler:
    def __init__(self, src: sources.Sources, renderer: Renderer, grams: Grams):
        self.src, self.renderer, self.grams = src, renderer, grams
        self.seen: set[bytes] = set()  # sha256 of the ids of every taken document

    def dataset(self, ds: sources.Dataset, paths: dict[str, Path]) -> tuple[list[_Doc], Counter]:
        if ds.key not in adapters.ADAPTERS:
            raise ValueError(f"dataset {ds.key!r}: no adapter for this key")
        adapter, columns = adapters.ADAPTERS[ds.key], adapters.COLUMNS.get(ds.key)
        files = {f.path: _Rows(paths[f.path], columns) for f in ds.files}
        if ds.files[0].target is not None:  # a bucket per file
            groups = [((f.target, f.stop_gap), [(f.path, n) for n in range(len(files[f.path]))]) for f in ds.files]
        else:
            rows = [(f.path, n) for f in ds.files for n in range(len(files[f.path]))]
            groups = [((ds.target, ds.stop_gap), rows)]
        limits = self.src.limits
        long_lo, long_hi = limits["long_tokens"]
        max_tokens = None if ds.category == LONG else limits["max_tokens"]
        docs, drops = [], Counter(dict.fromkeys(DROPS, 0))
        for (target, stop_gap), rows in groups:
            taken = 0
            for i in visit_order(self.src.seed, ds.key, [f"{p}:{n}" for p, n in rows]):
                if target - taken < stop_gap:
                    break
                path, n = rows[i]
                sample = adapter(files[path][n], ds.filters)
                out = sample if isinstance(sample, str) else self.renderer.render(sample, ds.thinking_mode, max_tokens)
                if isinstance(out, str):
                    drops[out] += 1
                    continue
                ids, spans = out.ids, out.spans
                outside = ds.category == LONG and not long_lo <= len(ids) <= long_hi
                if outside or self.renderer.violations(ds.category, ids, spans):
                    drops[adapters.FILTER] += 1
                    continue
                digest = hashlib.sha256(ids.tobytes()).digest()
                if digest in self.seen:
                    drops[DUPLICATE] += 1
                    continue
                if self.grams.shared(ids):
                    drops[OVERLAP] += 1
                    continue
                if taken + len(ids) > target:
                    continue
                self.seen.add(digest)
                taken += len(ids)
                docs.append(_Doc(ds.category, ds.key, f"{path}:{n}", ids, spans))
        return docs, drops


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _language(ds: sources.Dataset, row: str) -> str | None:
    path = row.rsplit(":", 1)[0]
    return next((f.language for f in ds.files if f.path == path), None)


def fetch(
    sources_path: Path = sources.COMMITTED,
    out_dir: Path | None = None,
    renderer: Renderer | None = None,
    teacher_dir: Path = TEXTS_DIR,
) -> Fetched:
    """Downloads the pinned files into out_dir/sources, samples the set and writes it to out_dir; ValueError when a
    file does not match its pin or the set misses a limit of the sources file. out_dir defaults to
    $TTIOM_DATA_DIR/calibration, renderer to render.production()."""
    src = sources.load(sources_path)
    out_dir = Path(out_dir) if out_dir is not None else default_dir()
    renderer = renderer or render.production()
    out_dir.mkdir(parents=True, exist_ok=True)
    grams = teacher_grams(teacher_dir, renderer)
    sampler, downloaded = _Sampler(src, renderer, grams), 0
    docs: dict[str, list[_Doc]] = {}
    drops: dict[str, Counter] = {}
    for ds in src.datasets:  # download every file first, so a bad pin fails before the long part
        for f in ds.files:
            downloaded += sources.fetch_file(f, out_dir / "sources")[1]
    for category in src.categories:
        for ds in (d for d in src.datasets if d.category == category):
            paths = {f.path: out_dir / "sources" / f.repo / f.path for f in ds.files}
            docs[ds.key], drops[ds.key] = sampler.dataset(ds, paths)  # its tables are freed on return
    ordered = [d for category in src.categories for ds in src.datasets if ds.category == category for d in docs[ds.key]]
    ids = np.concatenate([d.ids for d in ordered]) if ordered else np.zeros(0, np.uint32)
    ids_bytes = ids.astype("<u4").tobytes()
    lines, offset = [], 0
    for index, d in enumerate(ordered):
        doc = {"index": index, "category": d.category, "dataset": d.dataset, "row": d.row, "offset": offset}
        doc |= {"tokens": len(d.ids), "decode": [list(s) for s in d.spans]}
        lines.append(json.dumps(doc) + "\n")
        offset += len(d.ids)
    commit, dirty = git_commit()
    total = len(ids)
    targets = sum(src.categories.values())
    by_cat = Counter()
    for d in ordered:
        by_cat[d.category] += len(d.ids)
    languages = Counter()
    for ds in src.datasets:
        for d in docs[ds.key]:
            if (lang := _language(ds, d.row)) is not None:
                languages[lang] += len(d.ids)
    calibration = {
        "name": src.name,
        "seed": src.seed,
        "sources_sha256": src.sha256,
        "ids_sha256": hashlib.sha256(ids_bytes).hexdigest(),
        "tokenizer_sha256": sha256_file(renderer.tokenizer.path),
        "tokenizers_version": tokenizers.__version__,
        "commit": commit,
        "dirty": dirty,
        "tokens": total,
        "limits": src.limits,
        "categories": {
            c: {
                "target_share": t / targets,
                "target": t,
                "tokens": by_cat[c],
                "share": by_cat[c] / total if total else 0,
            }
            for c, t in src.categories.items()
        },
        "languages": dict(languages),
        "datasets": {
            ds.key: {
                "category": ds.category,
                "repo": ds.repo,
                "revision": ds.revision,
                "license": list(ds.license),
                "url": ds.url,
                "provenance": ds.provenance,
                "filters": ds.filters,
                "thinking_mode": ds.thinking_mode,
                "files": [
                    {"path": f.path, "size": f.size, "sha256": f.sha256}
                    | ({"language": f.language} if f.language else {})
                    for f in ds.files
                ],
                "documents": len(docs[ds.key]),
                "tokens": sum(len(d.ids) for d in docs[ds.key]),
                "drops": dict(drops[ds.key]),
            }
            for ds in src.datasets
        },
        "overlap": {
            "method": OVERLAP_METHOD,
            "teacher": [{"file": f.name, "sha256": sha256_file(f)} for f in teacher_texts(teacher_dir)],
            "dropped": sum(d[OVERLAP] for d in drops.values()),
        },
    }
    problems = verify.set_problems(calibration)
    if problems:
        raise ValueError("the sampled set misses its limits: " + "; ".join(problems))
    _write_atomic(out_dir / "ids.u32", ids_bytes)
    _write_atomic(out_dir / "documents.jsonl", "".join(lines).encode())
    _write_atomic(out_dir / "calibration.json", (json.dumps(calibration, indent=1) + "\n").encode())
    return Fetched(calibration, downloaded)
