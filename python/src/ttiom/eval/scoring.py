# SPDX-License-Identifier: Apache-2.0
"""Score requests to Strata rows (Epic spec § Strata rows): EVAL maps events to TEACHER's Row, rows.py writes them."""

import time
from collections.abc import Mapping, Sequence

from ttiom.client import Engine
from ttiom.eval.runs import RunError
from ttiom.quality.rows import Row


def row(event: dict) -> Row:
    return Row(
        event["pos"],
        event["target"],
        event["logp"],
        event["argmax"],
        event["logp_argmax"],
        event["logp_eos"],
        tuple((int(i), float(lp)) for i, lp in event["top"]),
    )


def score_segments(
    engine: Engine, segments: Mapping[str, Sequence[int]], timeout: float | None = None, finals: list | None = None
) -> dict[str, list[Row]]:
    """One score request per segment, in order, all within timeout seconds. A request whose positions are not
    exactly 0 … len - 2 raises RunError. Each request's final is appended to finals when given."""
    deadline = None if timeout is None else time.monotonic() + timeout
    out = {}
    for name, ids in segments.items():
        left = None if deadline is None else max(0.0, deadline - time.monotonic())
        score = engine.score(ids, timeout=left)
        events = score.events  # sorted by pos
        if finals is not None:
            finals.append(score.final)
        got = [e["pos"] for e in events]
        if got != list(range(len(ids) - 1)):
            raise RunError(f"segment {name}: {len(got)} score rows for {len(ids)} ids, need positions 0-{len(ids) - 2}")
        out[name] = [row(e) for e in events]
    return out
