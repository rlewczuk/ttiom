# SPDX-License-Identifier: Apache-2.0
"""The Teacher rows: teacher.tsv, its .seg.json and manifest.json, from the golden teacher-* prefill logits (DeepSeek's
model.py on the RTX 5090) or from REF on a checkpoint. Both sources share the row code."""

import hashlib
import json
import os
from pathlib import Path

import torch

from ttiom.quality.rows import Row, rows_from_logits, write_rows
from ttiom.ref import dump, golden, resources
from ttiom.ref.model import Model, Rounding
from ttiom.ref.weights import CheckpointSource


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _logits_file(name: str) -> str:
    return f"model/real/teacher-{name}/prefill/top.safetensors"


def from_golden(segments: dict[str, list[int]]) -> tuple[dict[str, list[Row]], dict]:
    """Each segment's rows from refdata's teacher-<segment>, whose ids must equal the segment's and whose decode[0]
    must equal the argmax of its last position; plus the manifest's logits sha256s, read from refdata's SHA256SUMS."""
    rows = {}
    for name, ids in segments.items():
        info = golden.golden_prompt(f"teacher-{name}")
        if info["ids"] != ids:
            raise ValueError(f"{name}: the ids differ from the golden teacher-{name} ids")
        logits = golden.load(f"teacher-{name}", "prefill", "top")["logits"]
        if logits.size(0) != len(ids):
            raise ValueError(f"teacher-{name}: {logits.size(0)} logits rows for {len(ids)} ids")
        last = int(logits[-1].argmax())  # the first maximum: ties to the lower id
        if info["decode"][:1] != [last]:
            raise ValueError(f"teacher-{name}: decode {info['decode'][:1]} is not the last position's argmax {last}")
        rows[name] = rows_from_logits(ids, logits)
        del logits
    sums = {}
    for line in (golden.refdata_dir() / "SHA256SUMS").read_text().splitlines():
        sha, rel = line.split(None, 1)
        sums[rel] = sha
    return rows, {"logits_sha256": {name: sums[_logits_file(name)] for name in segments}}


def from_ref(segments: dict[str, list[int]], checkpoint: Path) -> tuple[dict[str, list[Row]], dict]:
    """The rows of REF on `checkpoint` with the official rounding, all segments as one batch prefill (so they must
    have one length); plus the manifest's checkpoint config sha256, rounding, peak RssAnon and wall time."""
    if len({len(ids) for ids in segments.values()}) != 1:
        raise ValueError("--source ref needs segments of one length")
    rounding = Rounding.official()
    with resources.sample() as usage:
        model = Model(CheckpointSource(checkpoint), rounding=rounding)
        logits = model.prefill(torch.tensor(list(segments.values())), logits="all")
        rows = {name: rows_from_logits(ids, logits[i]) for i, (name, ids) in enumerate(segments.items())}
        del logits
    return rows, {
        "checkpoint_config_sha256": _sha256(checkpoint / "inference" / "config.json"),
        "rounding": dump.rounding_name(rounding),
        "peak_rss_anon": usage.peak_rss_anon,
        "wall_seconds": round(usage.wall_s, 1),
    }


def write(out: Path, source: str, ids_file: Path, rows: dict[str, list[Row]], extra: dict) -> None:
    """teacher.tsv, its .seg.json and manifest.json in `out`, each written as .tmp and renamed, the manifest last."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": source,
        "commit": dump.commit(),
        "set_ids_sha256": _sha256(ids_file),
        "torch": torch.__version__,
        **extra,
    }
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    write_rows(out / "teacher.tsv", rows)
    os.replace(tmp, out / "manifest.json")
