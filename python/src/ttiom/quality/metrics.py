# SPDX-License-Identifier: Apache-2.0
"""Strata's compare (tools/quant_quality.py L279-320) in float64 numpy: top-1 agreement, KL(Teacher || run) over the
Teacher's top 64 and the perplexity of each, per segment and for `all`."""

import math

import numpy as np

from ttiom.quality.rows import Row


class TargetMismatch(ValueError):
    pass


def _segment(name: str, teacher: dict[int, Row], run: dict[int, Row]) -> tuple[int, int, float, float, np.ndarray]:
    """(n, agree, nll of the Teacher, nll of the run, the KL of each position) over the shared positions."""
    pos = sorted(set(teacher) & set(run))
    if not pos:
        return 0, 0, 0.0, 0.0, np.zeros(0)
    t = [teacher[q] for q in pos]
    r = [run[q] for q in pos]
    for q, a, b in zip(pos, t, r, strict=True):
        if a.target != b.target:
            raise TargetMismatch(f"{name} pos {q}: target {a.target} != {b.target} (not the same text)")
    t_ids = np.array([[i for i, _ in x.top64] for x in t])
    t_lp = np.array([[lp for _, lp in x.top64] for x in t])
    r_ids = np.array([[i for i, _ in x.top64] for x in r])
    r_lp = np.array([[lp for _, lp in x.top64] for x in r])
    # the run's logp of each Teacher token: its last listing (as dict() keeps it), else the run's lowest logp
    match = t_ids[:, :, None] == r_ids[:, None, :]
    last = match.shape[2] - 1 - np.argmax(match[:, :, ::-1], axis=2)
    mapped = np.where(match.any(axis=2), np.take_along_axis(r_lp, last, axis=1), r_lp.min(axis=1, keepdims=True))
    pr, pa = np.exp(t_lp), np.exp(mapped)
    pr, pa = pr / pr.sum(axis=1, keepdims=True), pa / pa.sum(axis=1, keepdims=True)
    terms = np.where(pr > 0, pr * np.log(np.where(pr > 0, pr, 1.0) / pa), 0.0)
    kls = terms.sum(axis=1)
    agree = sum(a.argmax == b.argmax for a, b in zip(t, r, strict=True))
    nll_t = -float(np.sum([x.logp_target for x in t]))
    nll_r = -float(np.sum([x.logp_target for x in r]))
    return len(pos), int(agree), nll_t, nll_r, kls


def compare(teacher: dict[str, dict[int, Row]], run: dict[str, dict[int, Row]]) -> dict:
    """read_rows' Teacher and run -> Strata's compare result: per segment of the Teacher (in its order) that shares
    positions with the run `positions`, `top1`, `kl`, `ppl_ref` (the Teacher's), `ppl`; then `all`, with `kl_p99`.
    A position whose targets differ raises TargetMismatch."""
    res: dict = {}
    every, n_all, agree_all, nll_t_all, nll_r_all, kl_all = [], 0, 0, 0.0, 0.0, 0.0
    for name, rows in teacher.items():
        n, agree, nll_t, nll_r, kls = _segment(name, rows, run.get(name, {}))
        if n:
            kl = float(kls.sum())
            res[name] = {
                "positions": n,
                "top1": agree / n,
                "kl": kl / n,
                "ppl_ref": math.exp(nll_t / n),
                "ppl": math.exp(nll_r / n),
            }
            kl_all += kl
        every.append(kls)
        n_all += n
        agree_all += agree
        nll_t_all += nll_t
        nll_r_all += nll_r
    kls = np.sort(np.concatenate(every)) if every else np.zeros(0)
    d = max(n_all, 1)
    res["all"] = {
        "positions": n_all,
        "top1": agree_all / d,
        "kl": kl_all / d,
        "kl_p99": float(kls[int(0.99 * (len(kls) - 1))]) if len(kls) else float("nan"),
        "ppl_ref": math.exp(nll_t_all / d),
        "ppl": math.exp(nll_r_all / d),
    }
    return res
