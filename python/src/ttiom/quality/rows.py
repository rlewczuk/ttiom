# SPDX-License-Identifier: Apache-2.0
"""Strata's quality rows (the row writer of Strata's src/dsv41/ds4_main.cpp L1121-1147, read as tools/quant_quality.py
read_run reads them): one tab-separated line per scored position, `pos`, `target`, logp(target), `argmax`,
logp(argmax), argmax==target, logp(eos), logp(target without eos), then 64 `id:logp` fields, natural log, `%.6f`.
Beside it, <path>.seg.json gives each segment's line range."""

import dataclasses
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

TOPK = 64
FIELDS = 8 + TOPK
NO_EOS = -1e30  # the logp(eos) field when eos is outside the vocabulary
CHUNK = 128  # positions per float64 log-softmax, ~130 MB at the real vocabulary


@dataclasses.dataclass(frozen=True)
class Row:
    pos: int
    target: int
    logp_target: float
    argmax: int
    logp_argmax: float
    logp_eos: float | None  # None: eos is outside the vocabulary
    top64: tuple[tuple[int, float], ...]  # (id, logp) by logit, descending; ties to the lower id


def _top_ids(x: torch.Tensor) -> torch.Tensor:
    """The first TOPK ids of each row of x in the order of a stable descending sort (logit descending, ties to the
    lower id), without sorting the whole vocabulary: topk picks the candidates; a row where more ids than TOPK reach
    the TOPK-th value (a tie at the cut) takes the full sort."""
    k = min(TOPK, x.size(-1))
    cand = torch.topk(x, k, dim=-1).indices.sort(dim=-1).values  # ids ascending, so the stable sort keeps lower first
    order = cand.gather(-1, torch.sort(x.gather(-1, cand), dim=-1, descending=True, stable=True).indices)
    tied = (x >= x.gather(-1, order[:, -1:])).sum(-1) > k
    if tied.any():
        order[tied] = torch.sort(x[tied], dim=-1, descending=True, stable=True).indices[:, :k]
    return order


def rows_from_logits(ids: Sequence[int], logits: torch.Tensor, eos: int = 1) -> list[Row]:
    """The rows of positions 0 … len(ids) - 2, from logits [≥ len(ids) - 1, V] (row p predicts ids[p + 1]).
    log-softmax over the full vocabulary in float64."""
    n = len(ids) - 1
    if logits.dim() != 2 or logits.size(0) < n:
        raise ValueError(f"logits {tuple(logits.shape)}: need [{n}, V] or more rows for {len(ids)} ids")
    vocab = logits.size(1)
    rows = []
    for start in range(0, n, CHUNK):
        x = logits[start : min(start + CHUNK, n)]
        lp = x.double()
        lp = lp - lp.logsumexp(-1, keepdim=True)
        order = _top_ids(x)
        top_lp = lp.gather(-1, order).tolist()
        targets = torch.tensor(ids[start + 1 : start + 1 + x.size(0)])
        lt = lp.gather(-1, targets[:, None]).squeeze(-1).tolist()
        le = lp[:, eos].tolist() if 0 <= eos < vocab else [None] * x.size(0)
        for j, (top_ids, top_lps) in enumerate(zip(order.tolist(), top_lp, strict=True)):
            top = tuple(zip(top_ids, top_lps, strict=True))
            rows.append(Row(start + j, int(targets[j]), lt[j], top[0][0], top[0][1], le[j], top))
    return rows


def _line(r: Row, eos: int) -> str:
    le = NO_EOS if r.logp_eos is None else r.logp_eos
    lt = r.logp_target
    # logp(target) with eos left out of the distribution (ds4_main.cpp L1135)
    lt_ne = lt if r.target == eos else math.log(max(1e-300, math.exp(lt) / max(1e-300, 1.0 - math.exp(le))))
    flag = int(r.argmax == r.target)
    head = f"{r.pos}\t{r.target}\t{lt:.6f}\t{r.argmax}\t{r.logp_argmax:.6f}\t{flag}\t{le:.6f}\t{lt_ne:.6f}"
    return head + "".join(f"\t{i}:{lp:.6f}" for i, lp in r.top64) + "\n"


def write_rows(path: Path | str, segments: Mapping[str, Sequence[Row]], eos: int = 1) -> None:
    """Writes the segments' rows in order to `path` and their line ranges to <path>.seg.json, each through a .tmp file
    renamed into place. ppl and top1 come from the unrounded logps, as ds4_main.cpp computes them."""
    path = Path(path)
    seg_path = Path(f"{path}.seg.json")
    entries, line = [], 0
    with open(f"{path}.tmp", "w") as out:
        for name, rows in segments.items():
            nll, top1 = 0.0, 0
            for r in rows:
                out.write(_line(r, eos))
                nll -= r.logp_target
                top1 += r.argmax == r.target
            n = len(rows)
            ppl, frac = math.exp(nll / max(1, n)), top1 / max(1, n)
            entries.append(
                f'{{"name": "{name}", "first_line": {line}, "end_line": {line + n}, "n": {n}, '
                f'"ppl": {ppl:.6f}, "top1": {frac:.6f}}}'
            )
            line += n
    Path(f"{seg_path}.tmp").write_text('{"segments": [' + ", ".join(entries) + "]}\n")
    os.replace(f"{path}.tmp", path)
    os.replace(f"{seg_path}.tmp", seg_path)


def read_rows(path: Path | str) -> dict[str, dict[int, Row]]:
    """A rows file and its .seg.json -> {segment: {pos: Row}}. Lines with fewer than 72 fields are skipped, as
    read_run skips them; logp(eos) of exactly -1e30 comes back as None."""
    lines = Path(path).read_text().splitlines()
    out: dict[str, dict[int, Row]] = {}
    for s in json.loads(Path(f"{path}.seg.json").read_text())["segments"]:
        seg: dict[int, Row] = {}
        for line in lines[s["first_line"] : s["end_line"]]:
            f = line.split("\t")
            if len(f) < FIELDS:
                continue
            top = tuple((int(i), float(lp)) for i, lp in (z.split(":") for z in f[8:FIELDS]))
            le = float(f[6])
            seg[int(f[0])] = Row(
                int(f[0]), int(f[1]), float(f[2]), int(f[3]), float(f[4]), None if le == NO_EOS else le, top
            )
        out[s["name"]] = seg
    return out
