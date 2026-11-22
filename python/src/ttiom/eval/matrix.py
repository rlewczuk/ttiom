# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval matrix: speed, batch-speed and quality over cells of cores x cap x Host Form, each cell x kind the kind's
own code under --cold, its cap and cores, and one row per cell (BENCH-HARNESS/MATRIX spec). The report is built from
the cell directories on disk after every cell x kind, so a resumed or stopped matrix has the same report as a fresh
one."""

import argparse
import dataclasses
import datetime
import json
import statistics
import sys
from pathlib import Path

from ttiom import paths
from ttiom.eval import batch, telemetry
from ttiom.eval.report import append_history, header_from, header_lines, history_line, wall_s, write_text
from ttiom.eval.runs import claim_dir

# cli imports this module for COMMANDS, so cli is imported inside the functions that need it.

KINDS = ("speed", "batch-speed", "quality")
CORES = (8, 16)
FORMS = ("iq2_xs", "mxfp4")
DEFAULTS = {
    "cores": ",".join(map(str, CORES)),
    "caps": "64,128,default",
    "host_forms": ",".join(FORMS),
    "kinds": ",".join(KINDS),
}


@dataclasses.dataclass(frozen=True)
class Cell:
    cores: int
    cap: int | str  # GiB or "default"
    form: str

    @property
    def name(self) -> str:
        return f"{self.cores}c-{self.cap}-{self.form}"


@dataclasses.dataclass(frozen=True)
class Planned:
    cell: Cell
    kind: str
    dir: Path  # <out>/<cell>/<kind>
    argv: list[str]
    engines: int


# --- the options


def _list(item, what: str):
    """An argparse type for a comma list of `item`s, none repeated."""

    def parse(text: str) -> tuple:
        values = tuple(item(x) for x in text.split(","))
        if len(set(values)) != len(values):
            raise argparse.ArgumentTypeError(f"a repeated {what} in {text!r}")
        return values

    return parse


def _cores(text: str) -> int:
    if text not in ("8", "16"):
        raise argparse.ArgumentTypeError(f"{text!r} is not 8 or 16")
    return int(text)


def _cap(text: str) -> int | str:
    from ttiom.eval import cli

    return cli._cap_gib(text)


def _form(text: str) -> str:
    if text not in FORMS:
        raise argparse.ArgumentTypeError(f"{text!r} is not one of {', '.join(FORMS)}")
    return text


def _kind(text: str) -> str:
    if text not in KINDS:
        raise argparse.ArgumentTypeError(f"{text!r} is not one of {', '.join(KINDS)}")
    return text


def _cell(text: str) -> Cell:
    parts = text.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"{text!r} is not CORES:CAP:FORM")
    return Cell(_cores(parts[0]), _cap(parts[1]), _form(parts[2]))


def _speed_runs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    # --cores, --caps and --host-forms default to None, so that run can tell them given next to --cells.
    parser.add_argument(
        "--cores", metavar="8,16", type=_list(_cores, "core count"), help=f"default {DEFAULTS['cores']}"
    )
    parser.add_argument(
        "--caps", metavar="N|default,...", type=_list(_cap, "cap"), help=f"GiB caps, default {DEFAULTS['caps']}"
    )
    parser.add_argument(
        "--host-forms", metavar="FORM,...", type=_list(_form, "form"), help=f"default {DEFAULTS['host_forms']}"
    )
    parser.add_argument(
        "--kinds",
        metavar="KIND,...",
        type=_list(_kind, "kind"),
        default=KINDS,
        help=f"each cell's kinds, in this order (default {DEFAULTS['kinds']})",
    )
    parser.add_argument(
        "--cells",
        metavar="C:CAP:FORM,...",
        type=_list(_cell, "cell"),
        help="the cells in this order, e.g. 8:64:iq2_xs,16:default:mxfp4 (not with --cores, --caps, --host-forms)",
    )
    parser.add_argument("--speed-runs", metavar="N", type=_speed_runs, default=3, help="speed --runs (default 3)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, its engines and an estimate; no run")


# --- the plan


def cells(args: argparse.Namespace) -> list[Cell]:
    if args.cells is not None:
        return list(args.cells)
    cores = args.cores or CORES
    caps = args.caps or _list(_cap, "cap")(DEFAULTS["caps"])
    forms = args.host_forms or FORMS
    return [Cell(c, cap, f) for c in cores for cap in caps for f in forms]


def engines(kind: str, speed_runs: int) -> int:
    return {"speed": speed_runs, "batch-speed": len(batch.SPEED_CONFIGS), "quality": 1}[kind]


def plan(args: argparse.Namespace, out: Path | None) -> list[Planned]:
    """Every cell x kind in order with its argv (plan decision 3): --cold, the kind option, the cell's cap and cores,
    the common options, every --set, then host.form=mxfp4 for an mxfp4 cell (last, so it wins)."""
    out = Path("<out>") if out is None else out
    common = []
    for option, value in (("--model-dir", args.model_dir), ("--engine", args.engine), ("--config", args.config)):
        if value is not None:
            common += [option, str(value)]
    if args.timeout is not None:
        common += ["--timeout", str(args.timeout)]
    if args.fake:
        common.append("--fake")
    options = {"speed": ["--runs", str(args.speed_runs)], "batch-speed": [], "quality": ["--configs", "default"]}
    planned = []
    for cell in cells(args):
        for kind in args.kinds:
            d = out / cell.name / kind
            argv = [kind, "--out", str(d), "--cold", *options[kind], "--cap-gib", str(cell.cap)]
            argv += ["--cores", str(cell.cores), *common]
            for kv in args.set:
                argv += ["--set", kv]
            if cell.form == "mxfp4":
                argv += ["--set", "host.form=mxfp4"]
            planned.append(Planned(cell, kind, d, argv, engines(kind, args.speed_runs)))
    return planned


# --- --dry-run


def estimate(planned: list[Planned], history: list[dict]) -> dict:
    """Per planned kind: the median seconds per engine over the kind's non-fake history lines with wall_s, times the
    plan's engines of that kind; None without such lines."""
    out = {}
    for kind in dict.fromkeys(p.kind for p in planned):
        per = [
            h["wall_s"] / h["engines"]
            for h in history
            if h.get("kind") == kind and not h.get("fake") and h.get("wall_s") is not None and h.get("engines")
        ]
        n = sum(p.engines for p in planned if p.kind == kind)
        out[kind] = statistics.median(per) * n if per else None
    return out


def _history() -> list[dict]:
    try:
        path = paths.data_dir() / "eval" / "history.jsonl"
        text = path.read_text()
    except (paths.PathNotSet, OSError):
        return []
    lines = []
    for line in text.splitlines():
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return lines


def _dry_run(args: argparse.Namespace) -> int:
    out = args.out
    if out is None:
        try:
            out = paths.data_dir() / "eval" / f"{_now():%Y%m%d-%H%M%S}-matrix"
        except paths.PathNotSet:
            out = None
    planned = plan(args, out)
    for p in planned:
        print(f"{p.cell.name}/{p.kind} {p.dir} ({p.engines} engine{'s' if p.engines > 1 else ''})")
    total = sum(p.engines for p in planned)
    by_kind = {k: sum(p.engines for p in planned if p.kind == k) for k in args.kinds}
    print(f"engines: {total}")
    print("engines by kind: " + ", ".join(f"{k} {n}" for k, n in by_kind.items()))
    est = estimate(planned, _history())
    for kind, s in est.items():
        print(f"estimate {kind}: " + ("no estimate" if s is None else f"{s:.0f} s ({s / 3600:.1f} h)"))
    known = [s for s in est.values() if s is not None]
    missing = [k for k, s in est.items() if s is None]
    if known:
        line = f"estimate total: {sum(known):.0f} s ({sum(known) / 3600:.1f} h)"
        print(line + (f", without {', '.join(missing)}" if missing else ""))
    return 0


# --- reading the cell directories


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def read_kinds(cell_dir: Path, kinds: list[str]) -> dict:
    """Per kind, its current directory: {status, reason, out, wall_s} plus the summary (ok) as `_summary`. ok with a
    summary.json, else failed.json's reason and message, else not_run."""
    out = {}
    for kind in kinds:
        d = cell_dir / kind
        summary = _read_json(d / "summary.json")
        if summary is not None:
            out[kind] = {"status": "ok", "reason": None, "out": str(d), "wall_s": wall_s(summary), "_summary": summary}
            continue
        failed = _read_json(d / "failed.json")
        if failed is not None:
            out[kind] = {
                "status": failed["reason"],
                "reason": failed["message"],
                "out": str(d),
                "wall_s": wall_s(failed),
                "_summary": None,
            }
            continue
        out[kind] = {"status": "not_run", "reason": None, "out": str(d), "wall_s": None, "_summary": None}
    return out


def _config(summary: dict | None, name: str) -> dict:
    return next((c for c in (summary or {}).get("configs", []) if c.get("name") == name), {})


def _results(kinds: dict, kind: str, config: str) -> dict:
    return _config((kinds.get(kind) or {}).get("_summary"), config).get("results") or {}


def _tsv_temps(path: Path) -> list[float]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    if not lines:
        return []
    header = lines[0].split("\t")
    cols = [i for i, c in enumerate(header) if c.endswith("_temp")]
    temps = []
    for line in lines[1:]:
        fields = line.split("\t")
        for i in cols:
            if i < len(fields) and fields[i]:
                try:
                    temps.append(float(fields[i]))
                except ValueError:
                    pass
    return temps


def _states(machine: dict | None) -> list[dict]:
    if not machine:
        return []
    states = [machine.get("start"), machine.get("end")]
    for r in machine.get("per_run") or []:
        states += [r.get("start"), r.get("end")]
    return [s for s in states if s]


def row(cell_dir: Path, kinds: dict) -> dict:
    """The row's non-telemetry columns (spec § Report, plan decisions 4, 5, 7) from read_kinds' result."""
    configs = [c for k in kinds.values() for c in (k["_summary"] or {}).get("configs", [])]
    memories = [c["memory"] for c in configs if c.get("memory")]
    machines = [c["machine"] for c in configs if c.get("machine")]
    ratios = [m["peak_rss"] / m["cap_bytes"] for m in memories if m.get("peak_rss") is not None and m.get("cap_bytes")]
    ledgers = [m["ledger_ratio"] for m in memories if m.get("ledger_ratio") is not None]
    honoured = [m.get("cap_honoured") for m in memories]
    if not honoured or None in honoured and False not in honoured:
        cap_honoured = None
    else:
        cap_honoured = False not in honoured
    oom = sum(1 for m in memories for r in m.get("per_run") or [] if r.get("oom_killed"))
    for kind in kinds:
        dirs = [cell_dir / kind, *cell_dir.glob(f"{kind}.failed-*")]
        oom += sum(1 for d in dirs if (_read_json(d / "failed.json") or {}).get("reason") == "oom_killed")
    temps = [t for kind in kinds for t in (x for p in (cell_dir / kind).glob("*/memory.tsv") for x in _tsv_temps(p))]
    temps += [t for m in machines for s in _states(m) for t in (s.get("nvme_temp_c") or {}).values() if t is not None]
    loads = [
        r["end"]["load1"] for m in machines for r in m.get("per_run") or [] if r.get("end", {}).get("load1") is not None
    ]
    walls = [k["wall_s"] for k in kinds.values() if k["wall_s"] is not None]
    failed = [f"{kind}: {k['status']}" for kind, k in kinds.items() if k["status"] != "ok"]
    speed = _results(kinds, "speed", "default")
    s1, s32 = _results(kinds, "batch-speed", "sessions-1"), _results(kinds, "batch-speed", "sessions-32")
    quality = _results(kinds, "quality", "default")
    return {
        "decode_tok_s": speed.get("decode_tok_s_median"),
        "prefill_tok_s": speed.get("prefill_tok_s"),
        "ttft_ms_p50_1": s1.get("ttft_ms_p50"),
        "ttft_ms_p50_32": s32.get("ttft_ms_p50"),
        "aggregate_tok_s_32": s32.get("aggregate_tok_s"),
        "kl": quality.get("kl"),
        "top1": quality.get("top1"),
        "nll": quality.get("nll"),
        "peak_rss_ratio": max(ratios, default=None),
        "ledger_ratio": max(ledgers, key=lambda x: abs(x - 1), default=None),
        "cap_honoured": cap_honoured,
        "oom_kills": oom,
        "max_drive_temp_c": max(temps, default=None),
        "load1_end_max": max(loads, default=None),
        "wall_s": sum(walls) if walls else None,
        "status": ", ".join(failed) or "ok",
    }


def report_cells(out: Path, planned: list[Planned]) -> tuple[list[dict], list[dict]]:
    """summary.json's cells in plan order, and the ok kinds' summaries in plan order (for the header)."""
    by_cell: dict[str, tuple[Cell, list[str]]] = {}
    for p in planned:
        by_cell.setdefault(p.cell.name, (p.cell, []))[1].append(p.kind)
    result, oks = [], []
    for name, (cell, kinds) in by_cell.items():
        read = read_kinds(out / name, kinds)
        oks += [k["_summary"] for k in read.values() if k["_summary"] is not None]
        speed = _results(read, "speed", "default")
        result.append(
            {
                "name": name,
                "cores": cell.cores,
                "cap": cell.cap,
                "host_form": cell.form,
                "kinds": {k: {x: v for x, v in r.items() if x != "_summary"} for k, r in read.items()},
                "row": row(out / name, read),
                "telemetry": speed.get("telemetry"),
            }
        )
    return result, oks


# --- summary.md


def _num(value, f: str, scale: float = 1) -> str:
    return "n/a" if value is None else format(value / scale, f)


def _pair(a: str, b: str) -> str:
    return "n/a" if a == b == "n/a" else f"{a} ({b})"


COLUMNS = (
    "cores", "cap", "Host Form", "decode tok/s", "prefill tok/s", "TTFT p50 s (1)", "TTFT p50 s (32)",
    "aggregate tok/s (32)", "KL", "top-1", "NLL", "Hot", "Host Cache", "Offline", "SSD MB/tok demand",
    "SSD MB/tok Promotion", "SSD MB/tok prefetch", "stall ms/step (prefill s)", "demand read ms (queue ms)",
    "peak RSS ÷ cap", "ledger ratio", "cap honoured", "OOM kills", "max drive °C", "max end load1", "wall min",
    "status",
)  # fmt: skip


def _md_row(c: dict) -> str:
    r, t = c["row"], c["telemetry"] or {}

    def f(field: str) -> str:
        return telemetry.fmt(field, t.get(field))

    def rate(tier: str) -> str:
        return _pair(f(f"decode_{tier}_rate"), f(f"prefill_{tier}_rate"))

    stall = t.get("prefill_stall_ms")
    honoured = "n/a" if r["cap_honoured"] is None else "yes" if r["cap_honoured"] else "no"
    cells = [
        str(c["cores"]),
        str(c["cap"]),
        c["host_form"],
        _num(r["decode_tok_s"], ".2f"),
        _num(r["prefill_tok_s"], ".1f"),
        _num(r["ttft_ms_p50_1"], ".1f", 1000),
        _num(r["ttft_ms_p50_32"], ".1f", 1000),
        _num(r["aggregate_tok_s_32"], ".2f"),
        _num(r["kl"], ".5f"),
        _num(r["top1"], ".2%"),
        _num(r["nll"], ".4f"),
        rate("hot"),
        rate("host"),
        rate("offline"),
        *(f(f"decode_ssd_{k}_bytes_per_token") for k in telemetry.CLASSES),
        _pair(f("decode_stall_ms_per_step"), _num(stall, ".2f", 1000) + ("" if stall is None else " s")),
        _pair(f("decode_demand_read_ms_mean"), f("decode_demand_queue_ms_mean")),
        _num(r["peak_rss_ratio"], ".3f"),
        _num(r["ledger_ratio"], ".3f"),
        honoured,
        str(r["oom_kills"]),
        _num(r["max_drive_temp_c"], ".0f"),
        _num(r["load1_end_max"], ".2f"),
        _num(r["wall_s"], ".1f", 60),
        r["status"],
    ]
    return "| " + " | ".join(x.replace("|", "\\|") for x in cells) + " |"


def md_table(cells_: list[dict]) -> list[str]:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS), *(_md_row(c) for c in cells_)]
    failures = [
        f"- {c['name']} {kind}: {k['status']}" + (f": {k['reason']}" if k["reason"] else "")
        for c in cells_
        for kind, k in c["kinds"].items()
        if k["status"] != "ok"
    ]
    return [*lines, *([""] + failures if failures else [])]


# --- the run


def _now() -> datetime.datetime:
    return datetime.datetime.now().astimezone().replace(microsecond=0)


def _report(args, out: Path, planned: list[Planned], started: datetime.datetime) -> dict:
    cells_, oks = report_cells(out, planned)
    names = list(dict.fromkeys(p.cell.name for p in planned))
    summary = {
        "kind": "matrix",
        "started": started.isoformat(),
        "finished": _now().isoformat(),
        **header_from(oks),
        "overrides": list(args.set),
        "out": str(out),
        "plan": {
            "cells": names,
            "kinds": list(args.kinds),
            "speed_runs": args.speed_runs,
            "engines": sum(p.engines for p in planned),
        },
        "cells": cells_,
    }
    write_text(out / "summary.json", json.dumps(summary, indent=1) + "\n")
    md = header_lines(summary)
    md[0] = "# ttiom-eval matrix"
    write_text(out / "summary.md", "\n".join([*md, "", *md_table(cells_)]) + "\n")
    return summary


def _set_aside(d: Path) -> None:
    """An existing directory without summary.json renamed to <kind>.failed-<n>, the first free n."""
    n = 1
    while (d.parent / f"{d.name}.failed-{n}").exists():
        n += 1
    d.rename(d.parent / f"{d.name}.failed-{n}")


def run(args: argparse.Namespace) -> int:
    from ttiom.eval import cli

    given = [o for o, v in (("--cores", args.cores), ("--caps", args.caps), ("--host-forms", args.host_forms)) if v]
    if args.cells is not None and given:
        print(f"ttiom-eval matrix: error: --cells excludes {', '.join(given)}", file=sys.stderr)
        return 2
    if args.dry_run:
        return _dry_run(args)
    started = _now()
    out = args.out or claim_dir(paths.data_dir() / "eval", f"{started:%Y%m%d-%H%M%S}-matrix")
    out.mkdir(parents=True, exist_ok=True)
    planned = plan(args, out)
    ran = []
    for p in planned:
        if (p.dir / "summary.json").is_file():
            continue  # resume: its numbers are read from it
        if p.dir.exists():
            _set_aside(p.dir)
        outcome = cli.run_kind(p.argv, p.dir)
        ran.append(p)
        print(f"{p.cell.name}/{p.kind}: {outcome.status}")
        _report(args, out, planned, started)
    summary = _report(args, out, planned, started)
    ok = all(c["row"]["status"] == "ok" for c in summary["cells"])
    headline = {
        c["name"]: {"decode_tok_s": c["row"]["decode_tok_s"], "status": c["row"]["status"]} for c in summary["cells"]
    }
    append_history(history_line(summary, headline, engines=sum(p.engines for p in ran), fake=args.fake))
    print(f"wrote {out}")
    return 0 if ok else 1
