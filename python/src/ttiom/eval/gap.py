# SPDX-License-Identifier: Apache-2.0
"""scripts/overlap-gap: the per-layer overlap gap of decode (docs/PERF.md § Overlap gap).

For each decode layer step L < 39 of a normal run's routing trace:
    gap = layer_ms(L) − (A_{L+1} + max(B_L, cpu_ms(L)))
with A and B the per-layer medians of a reference run's decode `perf_layers` diag (perf.sync_segments). Both runs
are made with reproducible=true, so their picks match step for step. The normal run's `perf_events` diag
(perf.layer_events), if present, gives the Step Thread's event medians.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ttiom.ref.traces import DECODE, read_trace

LAYERS = 40


def _diag(report: Path, key: str, phase: str = "decode") -> dict | None:
    """The `key` diag of `phase` in a speed report dir's (or a stderr file's) engine stderr: the last one."""
    path = report if report.is_file() else report / "default" / "engine.stderr.jsonl"
    found = None
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "diag" and key in event and event[key].get("phase") == phase:
            found = event[key]
    return found


def decode_steps(trace: Path) -> dict[int, list[tuple[float, float]]]:
    """Per layer, the (layer_ms, cpu_ms) of every one-row decode step record, in file order."""
    out: dict[int, list[tuple[float, float]]] = {layer: [] for layer in range(LAYERS)}
    for record in read_trace(trace):
        if record[0] != "step":
            continue
        h = record[1]
        if h["phase"] == DECODE and h["tokens"] == 1 and h["layer"] < LAYERS:
            out[h["layer"]].append((h["layer_ms"], h["cpu_ms"]))
    return out


def summarize(reference: Path, trace: Path, events: Path | None = None) -> dict:
    layers_diag = _diag(reference, "perf_layers")
    if layers_diag is None:
        raise ValueError(f"{reference}: no decode perf_layers diag (run it with perf.sync_segments=true)")
    a = np.asarray(layers_diag["a_ms"], float)
    b = np.asarray(layers_diag["b_ms"], float)
    steps = decode_steps(trace)
    per_layer, all_gaps, all_layer_ms, all_cpu_ms = [], [], [], []
    for layer in range(LAYERS - 1):
        rows = np.asarray(steps[layer], float).reshape(-1, 2)
        if len(rows) == 0:
            raise ValueError(f"{trace}: no decode step records of layer {layer}")
        layer_ms, cpu_ms = rows[:, 0], rows[:, 1]
        gaps = layer_ms - (a[layer + 1] + np.maximum(b[layer], cpu_ms))
        all_gaps.append(gaps)
        all_layer_ms.append(layer_ms)
        all_cpu_ms.append(cpu_ms)
        per_layer.append(
            {
                "layer": layer,
                "steps": len(rows),
                "gap_ms": float(np.median(gaps)),
                "layer_ms": float(np.median(layer_ms)),
                "cpu_ms": float(np.median(cpu_ms)),
                "a_next_ms": float(a[layer + 1]),
                "b_ms": float(b[layer]),
            }
        )
    out = {
        "gap_ms": float(np.median(np.concatenate(all_gaps))),
        "max_layer_gap_ms": max(p["gap_ms"] for p in per_layer),
        "layer_ms": float(np.median(np.concatenate(all_layer_ms))),
        "cpu_ms": float(np.median(np.concatenate(all_cpu_ms))),
        "a_ms": float(np.median(a[1:])),
        "b_ms": float(np.median(b[: LAYERS - 1])),
        "layers": per_layer,
    }
    if events is not None:
        diag = _diag(events, "perf_events")
        if diag is not None:
            medians = diag["median"]
            names = [n for n, v in medians.items() if v is not None]
            names.sort(key=lambda n: medians[n])
            out["events"] = [
                {"event": n, "ms": medians[n], "delta_ms": medians[n] - (medians[names[i - 1]] if i else 0.0)}
                for i, n in enumerate(names)
            ]
    return out


def format_text(s: dict) -> str:
    lines = [
        f"median gap over all decode layer steps (L < 39): {s['gap_ms']:.3f} ms; largest layer median "
        f"{s['max_layer_gap_ms']:.3f} ms",
        f"inputs' medians: layer_ms {s['layer_ms']:.3f}, cpu_ms {s['cpu_ms']:.3f}, A_(L+1) {s['a_ms']:.3f}, "
        f"B_L {s['b_ms']:.3f}",
        "",
        "layer  steps  gap_ms  layer_ms  cpu_ms  A_(L+1)    B_L",
    ]
    for p in s["layers"]:
        lines.append(
            f"{p['layer']:5d}  {p['steps']:5d}  {p['gap_ms']:6.3f}  {p['layer_ms']:8.3f}  {p['cpu_ms']:6.3f}  "
            f"{p['a_next_ms']:7.3f}  {p['b_ms']:5.3f}"
        )
    if "events" in s:
        lines += ["", "event (median ms after L1 landed, all layers)  ms  delta"]
        for e in s["events"]:
            lines.append(f"  {e['event']:<16} {e['ms']:7.3f}  {e['delta_ms']:+7.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="overlap-gap", description=__doc__.split("\n\n")[0])
    parser.add_argument("--reference", type=Path, required=True, help="the perf.sync_segments run's report dir")
    parser.add_argument("--trace", type=Path, required=True, help="the normal run's placement.trace file")
    parser.add_argument("--events", type=Path, help="the normal run's report dir (its perf_events diag)")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)
    try:
        s = summarize(args.reference, args.trace, args.events)
    except (OSError, ValueError) as e:
        print(f"overlap-gap: {e}", file=sys.stderr)
        return 2
    print(json.dumps(s, indent=1) if args.json else format_text(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
