# SPDX-License-Identifier: Apache-2.0
"""The batch plan of a trace run: its options, the batch files batches/NNNN.json and index.json.

The plan is written once, at a run's first start; a later run with other options refuses before it changes a file."""

import dataclasses
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ttiom.ref.calibration import Document

LAYERS = 40
MAX_DOCUMENT_TOKENS = 24_576  # about the longest prompt the RTX 5090 runs with managed memory (PROFILE spec)
# The default --batch-tokens keeps a batch's lock time near 300 s, model build included (GOLDEN-TRACE v-002's
# sidecars: a fixed cost of 82-97 s and about 120 tok/s, rounded to 100 s and 100 tok/s for long documents).
FIXED_S, TOKENS_PER_S = 100, 100
DEFAULT_BATCH_TOKENS = (300 - FIXED_S) * TOKENS_PER_S
BATCH_RULE = {
    "batch_rule": "(300 s - fixed_s) * tokens_per_s",
    "fixed_s": FIXED_S,
    "tokens_per_s": TOKENS_PER_S,
    "batch_rule_inputs": "002-ENGINE/PROFILE/GOLDEN-TRACE v-002.md: c1 and a 4-document batch's sidecars",
}
LIMIT_RULE = (
    "the first documents in index order up to limit_tokens; the last is cut to fill exactly limit_tokens, "
    "its decode spans clipped to [s, min(e, cut)), empty spans dropped"
)
INDEX, BATCHES = "index.json", "batches"


class PlanError(ValueError):
    """A plan that cannot be made, or one that differs from the plan already written."""


@dataclasses.dataclass(frozen=True)
class Planned:
    """A document as traced: its ids and decode spans, cut when cut_from (its full length) is not None."""

    session: int
    category: str
    ids: np.ndarray
    decode: tuple[tuple[int, int], ...]
    cut_from: int | None = None

    @property
    def tokens(self) -> int:
        return len(self.ids)


@dataclasses.dataclass(frozen=True)
class Plan:
    options: dict
    batches: list[list[Planned]]


def name(batch: int) -> str:
    return f"{batch:04d}"


def options(
    calibration_json: dict,
    *,
    source: str = "golden",
    layers: int | None = None,
    limit_tokens: int | None = None,
    batch_tokens: int | None = None,
) -> dict:
    """The options of a plan, as index.json records and a rerun compares them."""
    return {
        "source": source,
        "layers": LAYERS if layers is None else int(layers),
        "limit_tokens": limit_tokens,
        "limit_rule": LIMIT_RULE,
        "batch_tokens": DEFAULT_BATCH_TOKENS if batch_tokens is None else int(batch_tokens),
        "batch_tokens_from": "default" if batch_tokens is None else "option",
        **BATCH_RULE,
        "max_document_tokens": MAX_DOCUMENT_TOKENS,
        "calibration": calibration_json["name"],
        "ids_sha256": calibration_json["ids_sha256"],
    }


def _selected(docs: Sequence[Document], limit: int | None) -> list[Planned]:
    out, total = [], 0
    for d in docs:
        if limit is not None and total + d.tokens > limit:
            cut = limit - total
            if cut > 0:
                spans = tuple((s, min(e, cut)) for s, e in d.decode if s < cut)
                out.append(Planned(d.index, d.category, d.ids[:cut], spans, d.tokens))
            break
        out.append(Planned(d.index, d.category, d.ids, tuple(d.decode)))
        total += d.tokens
    return out


def make_plan(docs: Sequence[Document], options: dict) -> Plan:
    """Whole documents in index order, at most batch_tokens per batch; a larger document is alone in its batch."""
    batches: list[list[Planned]] = []
    current, tokens = [], 0
    for d in _selected(docs, options["limit_tokens"]):
        if d.tokens > MAX_DOCUMENT_TOKENS:
            raise PlanError(f"document {d.session} has {d.tokens} tokens, over {MAX_DOCUMENT_TOKENS}")
        if current and tokens + d.tokens > options["batch_tokens"]:
            batches.append(current)
            current, tokens = [], 0
        current.append(d)
        tokens += d.tokens
    if current:
        batches.append(current)
    if not batches:
        raise PlanError("no documents to trace")
    return Plan(options, batches)


def _batch_file(n: int, layers: int, docs: list[Planned]) -> dict:
    return {
        "batch": n,
        "layers": layers,
        "documents": [
            {"session": d.session, "ids": [int(x) for x in d.ids], "decode": [list(s) for s in d.decode]} for d in docs
        ],
    }


def _entry(d: Planned) -> dict:
    entry = {"session": d.session, "document": d.session, "category": d.category, "tokens": d.tokens}
    return entry | ({"cut_from": d.cut_from} if d.cut_from is not None else {})


def _index(plan: Plan) -> dict:
    files = {f"{name(n)}.trace": [_entry(d) for d in docs] for n, docs in enumerate(plan.batches)}
    return {"files": files, "options": plan.options}


def read_index(traces: Path | str) -> dict | None:
    path = Path(traces) / INDEX
    return json.loads(path.read_text()) if path.is_file() else None


def check_options(traces: Path | str, options: dict) -> None:
    """PlanError naming each option that differs from the plan written in traces; nothing when there is none."""
    index = read_index(traces)
    if index is None:
        return
    old = index["options"]
    differ = sorted(k for k in old.keys() | options.keys() if old.get(k) != options.get(k))
    if differ:
        what = "; ".join(f"{k} {old.get(k)!r} -> {options.get(k)!r}" for k in differ)
        raise PlanError(f"{traces} was planned with other options: {what}; use another --traces directory")


def write_plan(traces: Path | str, plan: Plan) -> None:
    """Write the plan into traces unless index.json is there (check_options compares it). batches.tmp/ and
    index.json.tmp are written, then renamed, index.json last; leftovers of an unfinished write are replaced."""
    traces = Path(traces)
    if (traces / INDEX).is_file():
        return
    traces.mkdir(parents=True, exist_ok=True)
    started = sorted(p.name for p in traces.iterdir() if p.suffix == ".trace")
    if started:
        raise PlanError(f"{traces} holds traces {started[:3]} but no {INDEX}: not a plan this command wrote")
    for p in (traces / f"{BATCHES}.tmp", traces / BATCHES):
        shutil.rmtree(p, ignore_errors=True)
    tmp = traces / f"{BATCHES}.tmp"
    tmp.mkdir()
    layers = plan.options["layers"]
    for n, docs in enumerate(plan.batches):
        (tmp / f"{name(n)}.json").write_text(json.dumps(_batch_file(n, layers, docs)) + "\n")
    (traces / f"{INDEX}.tmp").write_text(json.dumps(_index(plan), indent=1) + "\n")
    os.replace(tmp, traces / BATCHES)
    os.replace(traces / f"{INDEX}.tmp", traces / INDEX)


def planned(traces: Path | str) -> list[tuple[int, int]]:
    """(batch, tokens) of every planned batch of traces' index.json, in order."""
    index = read_index(traces)
    if index is None:
        raise PlanError(f"{traces}: no {INDEX}")
    return [(int(Path(f).stem), sum(e["tokens"] for e in es)) for f, es in sorted(index["files"].items())]
