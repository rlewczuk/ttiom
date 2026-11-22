# SPDX-License-Identifier: Apache-2.0
"""A final event's streaming counters as 21 flat fields (docs/PERF.md § Telemetry): Hot, Host and Offline pick rates
for the request and per phase, SSD bytes per token, demand read and queue means, stall times. Each value is a float, or
None when an input field is absent (an older build) or the divisor is 0."""

import numpy as np

PICKS = ("hot", "host", "offline")
CLASSES = ("demand", "promotion", "prefetch")
PHASES = ("decode", "prefill")  # decode first, as the tables show them
FIELDS = (
    *(f"{p}_rate" for p in PICKS),
    *(
        name
        for phase in PHASES
        for name in (
            *(f"{phase}_{p}_rate" for p in PICKS),
            *(f"{phase}_ssd_{c}_bytes_per_token" for c in CLASSES),
            f"{phase}_demand_read_ms_mean",
            f"{phase}_demand_queue_ms_mean",
        )
    ),
    "decode_stall_ms_per_step",
    "prefill_stall_ms",
)
# The rate fields and their (numerator, divisor) paths in a final: what pooled() sums.
RATES = {
    **{f"{p}_rate": (("stats", f"{p}_picks"), ("stats", "routed_picks")) for p in PICKS},
    **{
        f"{phase}_{p}_rate": (
            ("timings", "breakdown", phase, f"{p}_picks"),
            ("timings", "breakdown", phase, "routed_picks"),
        )
        for phase in PHASES
        for p in PICKS
    },
}


def _get(d: dict, path: tuple):
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def _ratio(num, div) -> float | None:
    return None if num is None or div is None or div == 0 else float(num / div)


def telemetry(final: dict) -> dict:
    """The 21 FIELDS of one final event, in order; a missing key at any level gives None."""
    t = {k: _ratio(_get(final, n), _get(final, d)) for k, (n, d) in RATES.items()}
    out = {k: t.get(k) for k in FIELDS}
    for phase in PHASES:
        bd = ("timings", "breakdown", phase)
        tokens = _get(final, (*bd, "steps")) if phase == "decode" else _get(final, ("prompt_tokens",))
        for c in CLASSES:
            out[f"{phase}_ssd_{c}_bytes_per_token"] = _ratio(_get(final, (*bd, f"ssd_{c}_bytes")), tokens)
        reads = _get(final, (*bd, "demand_reads"))
        out[f"{phase}_demand_read_ms_mean"] = _ratio(_get(final, (*bd, "demand_read_ms")), reads)
        out[f"{phase}_demand_queue_ms_mean"] = _ratio(_get(final, (*bd, "demand_queue_ms")), reads)
    dec = ("timings", "breakdown", "decode")
    out["decode_stall_ms_per_step"] = _ratio(_get(final, (*dec, "stall_ms")), _get(final, (*dec, "steps")))
    stall = _get(final, ("timings", "breakdown", "prefill", "stall_ms"))
    out["prefill_stall_ms"] = None if stall is None else float(stall)
    return out


def median(rows: list[dict]) -> dict:
    """Per field the median over the rows; None if any row's is None."""
    out = {}
    for k in FIELDS:
        values = [r[k] for r in rows]
        out[k] = None if any(v is None for v in values) else float(np.median(values))
    return out


def pooled(finals: list[dict]) -> dict:
    """The rate fields from the finals' summed picks (None if any final lacks a field or no pick was routed), every
    other field the median of the per-final values."""
    out = median([telemetry(f) for f in finals])
    for k, (n, d) in RATES.items():
        nums, divs = [_get(f, n) for f in finals], [_get(f, d) for f in finals]
        out[k] = None if any(v is None for v in (*nums, *divs)) else _ratio(sum(nums), sum(divs))
    return out


def fmt(field: str, value: float | None) -> str:
    """A field's value with its unit: rates in %, bytes per token in MB (10^6 B), the rest in ms; None as n/a."""
    if field not in FIELDS:
        raise ValueError(f"{field!r} is not a telemetry field")
    if value is None:
        return "n/a"
    if field.endswith("_rate"):
        return f"{100 * value:.1f}%"
    if field.endswith("_bytes_per_token"):
        return f"{value / 1e6:.1f} MB"
    return f"{value:.2f} ms"


def table(columns: list[tuple[str, dict]]) -> list[str]:
    """A markdown table: one row per field, one column per (name, telemetry dict)."""
    return [
        "| field | " + " | ".join(name for name, _ in columns) + " |",
        "|---|" + "---|" * len(columns),
        *(f"| {k} | " + " | ".join(fmt(k, t[k]) for _, t in columns) + " |" for k in FIELDS),
    ]
