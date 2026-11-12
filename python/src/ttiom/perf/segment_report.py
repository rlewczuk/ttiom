# SPDX-License-Identifier: Apache-2.0
"""The tables of a segment_profile run directory (docs/PERF.md § Decode segments).

    uv run --project python python -m ttiom.perf.segment_report <dir> [--baseline <dir>] [--top 30]

Joins tt-metal's per-program report (profiler/.logs/cpp_device_perf_report.csv) with the runner's segments.json:
each measured read (phase) names its rows of the report and its (trace, replay session) pairs, and each segment its
trace id, so every program maps to one (segment, idx) or the run is rejected. Writes ops.csv and segments.csv into
the run directory and prints them, sorted by share.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPORT = Path("profiler") / ".logs" / "cpp_device_perf_report.csv"
TRACY_OPS = "tracy_ops_data.csv"
HOST_ZONES = "host_zones.csv"
STAGE_PREFIX = "ttiom.stage."
PROFILER_ZONES = "/tt_metal/impl/profiler/"  # in the source file of the device profiler's own zones
# The op attributes describe_op() keeps (substrings of their names): fidelity, memory configs, dtypes.
ATTR_KEYS = ("fidelity", "compute_kernel_config", "mem_config", "memory_config", "dtype")


class ReportError(Exception):
    """A run directory the tables cannot be made from (exit 1)."""


@dataclass
class Segment:
    name: str
    cls: str
    layer: int
    layer_kind: str
    trace_id: int
    selected: bool


@dataclass
class Instance:
    """One profiled program of a measured phase."""

    mode: str  # "step" or "replay"
    segment: str
    rep: int  # the step, or the replay within its segment's phase
    idx: int  # position in the segment
    call: int  # GLOBAL CALL COUNT: the program's runtime id from its capture
    op: str
    cores: int
    device_ns: float
    gap_ns: float | None  # None: not available (the read's first program, a replay's first op)


@dataclass
class Run:
    path: Path
    config: dict
    segments: dict[str, Segment]  # by name, in step order
    phases: list[dict]
    instances: list[Instance] = field(default_factory=list)


def _num(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


def load_run(path: Path) -> Run:
    config = json.loads((path / "config.json").read_text())
    data = json.loads((path / "segments.json").read_text())
    segments = {
        s["name"]: Segment(s["name"], s["class"], s["layer"], s["layer_kind"], s["trace_id"], s["selected"])
        for s in data["segments"]
    }
    run = Run(path, config, segments, data["phases"])
    if config.get("profiler", True):
        run.instances = attribute(run, read_report(path / REPORT))
    return run


def read_report(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ReportError(f"no {path}: was the run profiled?")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def attribute(run: Run, rows: list[dict[str, str]]) -> list[Instance]:
    """Every row of a measured phase to (segment, rep, idx); ReportError naming the unmatched ones."""
    by_trace = {s.trace_id: s for s in run.segments.values()}
    instances: list[Instance] = []
    unmatched: list[str] = []
    for phase in run.phases:
        if phase["mode"] not in ("step", "replay"):
            continue
        first, end = phase["rows"]
        sessions = {tuple(p) for p in phase["sessions"]}
        groups: dict[tuple[int, int], list[tuple[int, dict[str, str]]]] = defaultdict(list)
        for i in range(first, end):
            row = rows[i]
            trace, session = row["METAL TRACE ID"].strip(), row["METAL TRACE REPLAY SESSION ID"].strip()
            key = (int(trace), int(session)) if trace and session else None
            if key is None or key not in sessions or key[0] not in by_trace:
                unmatched.append(
                    f"row {i} ({phase['name']}): {row['OP NAME'] or '?'} call {row['GLOBAL CALL COUNT']}"
                    f" trace {trace or '-'} session {session or '-'}"
                )
                continue
            if phase["mode"] == "replay" and by_trace[key[0]].name != phase["segment"]:
                unmatched.append(f"row {i} ({phase['name']}): trace {trace} is {by_trace[key[0]].name}")
                continue
            groups[key].append((i, row))
        # The read's first program by start cycle has no previous one: tt-metal writes 0 there.
        starts = [(_num(rows[i]["DEVICE KERNEL START CYCLE"]) or 0, i) for i in range(first, end)]
        first_of_read = min(starts)[1] if starts else None
        replay_of = {key: n for n, key in enumerate(sorted(groups))}  # replays of one segment, by session
        for key, members in groups.items():
            seg = by_trace[key[0]]
            members.sort(key=lambda m: int(m[1]["GLOBAL CALL COUNT"]))
            for idx, (i, row) in enumerate(members):
                gap = _num(row["OP TO OP LATENCY [ns]"])
                if i == first_of_read or (phase["mode"] == "replay" and idx == 0):
                    gap = None
                elif gap is None:
                    gap = 0.0  # tt-metal leaves it empty when the program started before the previous one ended
                instances.append(
                    Instance(
                        mode=phase["mode"],
                        segment=seg.name,
                        rep=phase["step"] if phase["mode"] == "step" else replay_of[key],
                        idx=idx,
                        call=int(row["GLOBAL CALL COUNT"]),
                        op=row["OP NAME"],
                        cores=int(row["CORE COUNT"] or 0),
                        device_ns=_num(row["DEVICE KERNEL DURATION [ns]"]) or 0.0,
                        gap_ns=gap,
                    )
                )
    if unmatched:
        shown = "\n  ".join(unmatched[:20])
        more = f"\n  ... and {len(unmatched) - 20} more" if len(unmatched) > 20 else ""
        raise ReportError(f"{len(unmatched)} unmatched programs:\n  {shown}{more}")
    return instances


# --- Tracy: op attributes (TT_DNN_DEVICE_OP messages) and stages (ttiom.stage.* zones around their op zones) ---


def export_tracy(path: Path, config: dict, wait_s: float = 120.0) -> None:
    """tracy-csvexport of run.tracy into host_zones.csv and tracy_ops_data.csv, once tracy-capture has ended."""
    if (path / HOST_ZONES).is_file() and (path / TRACY_OPS).is_file():
        return
    pid = config.get("tracy_capture_pid")
    deadline = time.monotonic() + wait_s
    while pid and Path(f"/proc/{pid}").exists() and time.monotonic() < deadline:
        try:
            if b"tracy-capture" not in Path(f"/proc/{pid}/cmdline").read_bytes():
                break
        except OSError:
            break
        time.sleep(0.5)
    trace = path / "run.tracy"
    if not trace.is_file():
        raise ReportError(f"no {trace}: tracy-capture did not write it (see {path / 'tracy-capture.log'})")
    exe = Path(os.environ.get("TRACY_BIN_DIR", "")) / "tracy-csvexport"
    if not exe.is_file():
        raise ReportError(f"no {exe}: set TRACY_BIN_DIR (machine.env)")
    # Every zone but the profiler's own (its reads of the device markers: ~99 % of the zones, 21 GB for the default
    # selection), which run only inside the runner's reads, never in a gap.
    with (path / HOST_ZONES).open("w") as out:
        export = subprocess.Popen([str(exe), "-u", str(trace)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        subprocess.run(["grep", "-v", "-F", PROFILER_ZONES], stdin=export.stdout, stdout=out, check=False)
        export.stdout.close()
        if export.wait() != 0:
            raise ReportError(f"{exe} -u {trace} failed")
    with (path / TRACY_OPS).open("w") as out:
        subprocess.run([str(exe), "-m", "-s", ";", str(trace)], stdout=out, stderr=subprocess.DEVNULL, check=True)


def _tensor(t: dict) -> str:
    shape = t.get("shape", {})
    dims = "x".join(str(shape.get(k, "?")).split("[")[0] for k in ("W", "Z", "Y", "X"))
    storage = t.get("storage_type")
    mem = storage.get("memory_config", {}) if isinstance(storage, dict) else {}
    where = "/".join(v for v in (mem.get("buffer_type"), mem.get("memory_layout")) if v)
    return " ".join(v for v in (dims, t.get("dtype"), t.get("layout"), where) if v)


def describe_op(data: dict) -> str:
    """Shapes, dtypes, layouts and memory of the inputs and outputs, and the attributes ATTR_KEYS names."""
    parts = []
    if data.get("input_tensors"):
        parts.append("in " + ", ".join(_tensor(t) for t in data["input_tensors"]))
    if data.get("output_tensors"):
        parts.append("out " + ", ".join(_tensor(t) for t in data["output_tensors"]))
    attrs = data.get("attributes") or {}
    keep = {k: v for k, v in attrs.items() if any(w in k.lower() for w in ATTR_KEYS)}
    parts += [f"{k}={v}" for k, v in sorted(keep.items())]
    return "; ".join(parts)


def read_op_attrs(path: Path) -> dict[int, str]:
    """GLOBAL CALL COUNT → describe_op() of its own TT_DNN_DEVICE_OP message. A cached op's message names only its
    op_hash, and the hash leaves the shapes out: such a call gets "cached: shapes of call <n>", n the first call with
    that hash's full message, and no entry when there is none."""
    attrs: dict[int, str] = {}
    first_call: dict[tuple[int, int], int] = {}  # (device_id, op_hash) → the call of its first full message
    with path.open(newline="") as f:
        for rec in csv.DictReader(f, delimiter=";", quotechar="`"):
            msg = rec.get("MessageName") or ""
            if "TT_DNN_DEVICE_OP" not in msg:
                continue
            head, sep, body = msg.partition(" ->\n")
            if sep:
                try:
                    data = json.loads(body)
                except json.JSONDecodeError:
                    continue
                call = int(data["global_call_count"])
                first_call.setdefault((int(data["device_id"]), int(data["op_hash"])), call)
                attrs[call] = describe_op(data)
            else:
                fields = head.split(":", 1)[-1].split(",")
                if len(fields) < 5:
                    continue
                n = first_call.get((int(fields[2]), int(fields[1])))
                if n is not None:
                    attrs[int(fields[4])] = f"cached: shapes of call {n}"
    return attrs


def read_stages(path: Path) -> dict[int, str]:
    """Op id → the ttiom.stage.<name> zone that encloses its TT_DNN_DEVICE_OP zone (text "id:<op id>") on the same
    thread; the innermost one when they nest."""
    stages: dict[str, list[tuple[int, int, str]]] = defaultdict(list)  # thread → (start, end, stage)
    ops: list[tuple[str, int, int]] = []  # (thread, start, op id)
    with path.open(newline="") as f:
        for rec in csv.DictReader(f):
            name, text = rec.get("name") or "", (rec.get("zone_text") or "").strip('"')
            start, length = int(rec["ns_since_start"]), int(rec["exec_time_ns"])
            if name.startswith(STAGE_PREFIX):
                stages[rec["thread"]].append((start, start + length, name[len(STAGE_PREFIX) :]))
            elif name == "TT_DNN_DEVICE_OP" and text.startswith("id:"):
                ops.append((rec["thread"], start, int(text[3:])))
    out: dict[int, str] = {}
    for thread, start, op_id in ops:
        around = [s for s in stages.get(thread, ()) if s[0] <= start <= s[1]]
        if around:
            out[op_id] = min(around, key=lambda s: s[1] - s[0])[2]
    return out


# --- Tables ---


def median(values: list[float]) -> float:
    return statistics.median(values)


@dataclass
class OpRow:
    mode: str
    segment: Segment
    idx: int
    op: str
    stage: str
    cores: int
    attrs: str
    device_us: float
    gap_us: float | None
    share: float = 0.0


@dataclass
class SegRow:
    mode: str
    segment: Segment
    ops: int
    device_us: float
    gap_us: float  # Σ of the inner gaps (idx > 0)
    gap_before_us: float | None  # step mode: the host gap before the first op
    wall_us: float | None = None  # replay: median wall
    wall_best_us: float | None = None
    base_wall_us: float | None = None
    base_wall_best_us: float | None = None
    share: float = 0.0

    @property
    def total_us(self) -> float:
        return self.device_us + self.gap_us + (self.gap_before_us or 0.0)

    @property
    def host_us(self) -> float | None:
        """Replay mode: the median wall less Σ device and Σ gap, i.e. the host's launch of the trace and the Finish
        round trip around it."""
        if self.mode != "replay" or not self.ops or self.wall_us is None:
            return None
        return self.wall_us - self.device_us - self.gap_us


# The replay check (002-ENGINE/PERF/TOOLS plan decision 13): Σ device + Σ gap within the larger of these of the wall.
WALL_TOLERANCE, WALL_TOLERANCE_US = 0.10, 50.0


def wall_check(segs: list[SegRow]) -> tuple[list[float], list[SegRow]]:
    """The host overheads of the replayed segments, and those whose Σ device + Σ gap is off their wall by more than
    max(10 %, 50 µs)."""
    rows = [r for r in segs if r.host_us is not None]
    off = [r for r in rows if abs(r.host_us) > max(WALL_TOLERANCE * r.wall_us, WALL_TOLERANCE_US)]
    return [r.host_us for r in rows], off


def op_rows(run: Run, attrs: dict[int, str], stages: dict[int, str]) -> list[OpRow]:
    """The median over reps of each (mode, segment, idx); share of the step (step mode) or segment (replay mode)."""
    groups: dict[tuple[str, str, int], list[Instance]] = defaultdict(list)
    for inst in run.instances:
        groups[(inst.mode, inst.segment, inst.idx)].append(inst)
    rows = []
    for (mode, seg, idx), insts in groups.items():
        gaps = [i.gap_ns for i in insts if i.gap_ns is not None]
        first = insts[0]
        rows.append(
            OpRow(
                mode=mode,
                segment=run.segments[seg],
                idx=idx,
                op=first.op,
                stage=stages.get(first.call, ""),
                cores=first.cores,
                attrs=attrs.get(first.call, ""),
                device_us=median([i.device_ns for i in insts]) / 1000,
                gap_us=median(gaps) / 1000 if gaps else None,
            )
        )
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for r in rows:
        key = (r.mode, "step" if r.mode == "step" else r.segment.name)
        totals[key] += r.device_us + (r.gap_us or 0.0)
    for r in rows:
        total = totals[(r.mode, "step" if r.mode == "step" else r.segment.name)]
        r.share = (r.device_us + (r.gap_us or 0.0)) / total if total else 0.0
    order = list(run.segments)
    rows.sort(key=lambda r: (r.mode, order.index(r.segment.name), r.idx))
    return rows


def replay_walls(run: Run) -> dict[str, list[float]]:
    return {p["segment"]: p["wall_ms"] for p in run.phases if p["mode"] == "replay"}


def step_walls(run: Run) -> list[float]:
    return [p["wall_ms"] for p in run.phases if p["mode"] == "step"]


def segment_rows(run: Run, ops: list[OpRow], baseline: Run | None) -> list[SegRow]:
    by_seg: dict[tuple[str, str], list[OpRow]] = defaultdict(list)
    for r in ops:
        by_seg[(r.mode, r.segment.name)].append(r)
    walls, base = replay_walls(run), replay_walls(baseline) if baseline else {}
    if not run.instances:  # profiler off: the walls alone
        for name in walls:
            by_seg[("replay", name)] = []
    rows = []
    for (mode, name), members in by_seg.items():
        members.sort(key=lambda r: r.idx)
        row = SegRow(
            mode=mode,
            segment=run.segments[name],
            ops=len(members),
            device_us=sum(r.device_us for r in members),
            gap_us=sum(r.gap_us or 0.0 for r in members if r.idx > 0),
            gap_before_us=members[0].gap_us if mode == "step" and members else None,
        )
        if mode == "replay":
            w = [x * 1000 for x in walls.get(name, [])]
            b = [x * 1000 for x in base.get(name, [])]
            row.wall_us, row.wall_best_us = (median(w), min(w)) if w else (None, None)
            row.base_wall_us, row.base_wall_best_us = (median(b), min(b)) if b else (None, None)
        rows.append(row)
    step_total = sum(r.total_us for r in rows if r.mode == "step")
    for r in rows:
        if r.mode == "step":
            r.share = r.total_us / step_total if step_total else 0.0
    replay_sum = sum(r.total_us for r in rows if r.mode == "replay")
    for r in rows:
        if r.mode == "replay":
            r.share = r.total_us / replay_sum if replay_sum else 0.0
    order = list(run.segments)
    rows.sort(key=lambda r: (r.mode, order.index(r.segment.name)))
    return rows


@dataclass
class Totals:
    per_class: dict[tuple[str, str], tuple[int, float, float]]  # (mode, class) → (segments, Σ device, Σ gaps)
    step_us: float | None  # replay: Σ over the 81 segments, measured or scaled
    step_scaled: bool
    step_mode_us: float | None  # step mode: the step's Σ device + Σ gap (with the gaps before segments)
    step_wall_ms: tuple[float, float] | None  # (median, best) of the step walls


def totals(run: Run, segs: list[SegRow]) -> Totals:
    per_class: dict[tuple[str, str], tuple[int, float, float]] = {}
    for r in segs:
        key = (r.mode, r.segment.cls)
        n, d, g = per_class.get(key, (0, 0.0, 0.0))
        per_class[key] = (n + 1, d + r.device_us, g + r.gap_us + (r.gap_before_us or 0.0))
    replay = {r.segment.name: r.device_us + r.gap_us for r in segs if r.mode == "replay" and r.ops}
    step_us, scaled = None, False
    if replay:
        by_kind: dict[tuple[str, str], list[float]] = defaultdict(list)
        by_class: dict[str, list[float]] = defaultdict(list)
        for name, t in replay.items():
            s = run.segments[name]
            by_kind[(s.cls, s.layer_kind)].append(t)
            by_class[s.cls].append(t)
        step_us = 0.0
        for s in run.segments.values():
            if s.name in replay:
                step_us += replay[s.name]
            elif by_kind.get((s.cls, s.layer_kind)):
                step_us, scaled = step_us + statistics.mean(by_kind[(s.cls, s.layer_kind)]), True
            elif by_class.get(s.cls):
                step_us, scaled = step_us + statistics.mean(by_class[s.cls]), True
            else:
                step_us, scaled = None, True
                break
    all_steps = [r for r in segs if r.mode == "step"]
    walls = step_walls(run)
    return Totals(
        per_class=per_class,
        step_us=step_us,
        step_scaled=scaled,
        step_mode_us=sum(r.total_us for r in all_steps) if all_steps else None,
        step_wall_ms=(median(walls), min(walls)) if walls else None,
    )


def _f(v: float | None, digits: int = 2) -> str:
    return "" if v is None else f"{v:.{digits}f}"


OPS_COLUMNS = [
    "mode",
    "segment",
    "layer",
    "layer_kind",
    "idx",
    "op",
    "stage",
    "cores",
    "attrs",
    "device_us",
    "gap_us",
    "share",
]
SEG_COLUMNS = [
    "mode",
    "segment",
    "class",
    "layer",
    "layer_kind",
    "ops",
    "device_us",
    "gap_us",
    "gap_before_us",
    "wall_us",
    "wall_best_us",
    "host_us",
    "base_wall_us",
    "base_wall_best_us",
    "share",
]


def op_record(r: OpRow) -> list[str]:
    s = r.segment
    return [
        r.mode,
        s.name,
        str(s.layer),
        s.layer_kind,
        str(r.idx),
        r.op,
        r.stage,
        str(r.cores),
        r.attrs,
        _f(r.device_us, 3),
        _f(r.gap_us, 3),
        _f(r.share, 4),
    ]


def seg_record(r: SegRow) -> list[str]:
    s = r.segment
    return [
        r.mode,
        s.name,
        s.cls,
        str(s.layer),
        s.layer_kind,
        str(r.ops),
        _f(r.device_us, 1),
        _f(r.gap_us, 1),
        _f(r.gap_before_us, 1),
        _f(r.wall_us, 1),
        _f(r.wall_best_us, 1),
        _f(r.host_us, 1),
        _f(r.base_wall_us, 1),
        _f(r.base_wall_best_us, 1),
        _f(r.share, 4),
    ]


def write_csv(path: Path, columns: list[str], records: list[list[str]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(records)


def print_table(title: str, columns: list[str], records: list[list[str]], out) -> None:
    print(f"\n{title}", file=out)
    if not records:
        print("  (none)", file=out)
        return
    clipped = [[v if len(v) <= 60 else v[:57] + "..." for v in rec] for rec in records]
    widths = [max(len(c), *(len(rec[k]) for rec in clipped)) for k, c in enumerate(columns)]
    print("  " + "  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)), file=out)
    for rec in clipped:
        print("  " + "  ".join(v.ljust(w) for v, w in zip(rec, widths, strict=True)), file=out)


def report(path: Path, baseline_path: Path | None, top: int, out=None) -> int:
    out = out or sys.stdout
    run = load_run(path)
    baseline = load_run(baseline_path) if baseline_path else None
    attrs: dict[int, str] = {}
    stages: dict[int, str] = {}
    if run.config.get("tracy") and run.instances:
        export_tracy(path, run.config)
        attrs = read_op_attrs(path / TRACY_OPS)
        stages = read_stages(path / HOST_ZONES)
    ops = op_rows(run, attrs, stages)
    segs = segment_rows(run, ops, baseline)
    t = totals(run, segs)
    write_csv(path / "ops.csv", OPS_COLUMNS, [op_record(r) for r in ops])
    write_csv(path / "segments.csv", SEG_COLUMNS, [seg_record(r) for r in segs])

    cfg = run.config
    print(
        f"segment_report {path}: ttiom {cfg.get('ttiom_commit')}, tt-metal {cfg.get('tt_metal_version')}, "
        f"{cfg.get('build_type')}, profiler {'on' if cfg.get('profiler') else 'off'}, segments {cfg.get('segments')}",
        file=out,
    )
    print(f"  load: start {cfg.get('load_start')}; end {cfg.get('load_end')}", file=out)
    if baseline:
        bc = baseline.config
        print(f"  baseline {baseline_path}: profiler {'on' if bc.get('profiler') else 'off'}", file=out)
    for mode in ("replay", "step"):
        rows = sorted((r for r in ops if r.mode == mode), key=lambda r: -r.share)[:top]
        share_of = "its segment" if mode == "replay" else "the step"
        print_table(
            f"ops, {mode} mode (share of {share_of}; top {top})", OPS_COLUMNS, [op_record(r) for r in rows], out
        )
    for mode in ("replay", "step"):
        rows = sorted((r for r in segs if r.mode == mode), key=lambda r: -r.share)[:top]
        print_table(f"segments, {mode} mode (top {top})", SEG_COLUMNS, [seg_record(r) for r in rows], out)
    overheads, off = wall_check(segs)
    if overheads:
        print(
            f"\nreplay host overhead (median wall - Σ device - Σ gap: the trace launch and the Finish): median "
            f"{median(overheads):.1f} µs, {min(overheads):.1f} to {max(overheads):.1f} over {len(overheads)} segments",
            file=out,
        )
        if off:
            names = ", ".join(f"{r.segment.name} ({r.host_us:.1f} of {r.wall_us:.1f} µs)" for r in off)
            print(f"Σ device + Σ gap NOT within max(10 %, 50 µs) of the wall: {names}", file=out)
        else:
            print(f"Σ device + Σ gap within max(10 %, 50 µs) of the wall: all {len(overheads)} segments", file=out)
    print("\ntotals per class: mode class segments device_us gap_us (gaps before segments included)", file=out)
    for (mode, cls), (n, d, g) in sorted(t.per_class.items()):
        print(f"  {mode} {cls} {n} {d:.1f} {g:.1f}", file=out)
    if t.step_us is not None:
        mark = " (scaled per layer kind from the selection)" if t.step_scaled else " (all 81 segments measured)"
        print(f"whole step from replays: {t.step_us / 1000:.3f} ms{mark}", file=out)
    if t.step_mode_us is not None:
        print(f"whole step in step mode: device + gaps {t.step_mode_us / 1000:.3f} ms", file=out)
    if t.step_wall_ms:
        print(f"step wall: median {t.step_wall_ms[0]:.3f} ms, best {t.step_wall_ms[1]:.3f} ms", file=out)
    if baseline:
        bw = step_walls(baseline)
        if bw:
            print(f"baseline step wall: median {median(bw):.3f} ms, best {min(bw):.3f} ms", file=out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttiom.perf.segment_report", description=__doc__.split("\n")[0])
    parser.add_argument("dir", type=Path, help="a segment_profile run directory")
    parser.add_argument("--baseline", type=Path, help="the same selection's run with --profiler off")
    parser.add_argument("--top", type=int, default=30, help="rows per printed table (default 30)")
    args = parser.parse_args(argv)
    try:
        return report(args.dir, args.baseline, args.top)
    except ReportError as e:
        print(f"segment_report: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
