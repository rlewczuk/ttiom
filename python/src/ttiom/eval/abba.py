# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval abba: one kind run as A, B, B, A per round, each run the kind's own code on one fresh cold engine, and
the paired gain of arm B over arm A with the same-arm noise (BENCH-HARNESS/ABBA spec)."""

import argparse
import dataclasses
import datetime
import json
import statistics as stats
from pathlib import Path

from ttiom import paths
from ttiom.eval import telemetry
from ttiom.eval.report import BUILD_KEYS, append_history, header_lines, history_line, write_text
from ttiom.eval.runs import claim_dir

# cli imports this module for COMMANDS, so cli is imported inside the functions that need it.

KINDS = ("speed", "batch-speed", "quality")
SLOTS = ((1, "A"), (2, "B"), (3, "B"), (4, "A"))
# Each run is one engine: the kind's option that keeps it to one configuration.
KIND_OPTIONS = {
    "speed": ("--runs", "1"),
    "batch-speed": ("--sessions", "32"),
    "quality": ("--configs", "default"),
}
# Per kind: the configuration the metrics come from, and its metrics with their direction (+1: higher is better).
METRICS = {
    "speed": ("default", (("decode_tok_s_median", 1), ("prefill_tok_s", 1))),
    "batch-speed": ("sessions-32", (("aggregate_tok_s", 1),)),
    "quality": ("default", (("kl", -1), ("top1", 1))),
}
METRIC_FORMAT = {"kl": ".5f", "top1": ".4f"}  # the rest .2f
# summary.md's telemetry columns of a run (none for quality); decision 8: the demand read and queue means after the
# stall columns.
TELEMETRY_COLUMNS = (
    ("Hot", "decode_hot_rate"),
    ("Host Cache", "decode_host_rate"),
    ("Offline", "decode_offline_rate"),
    ("stall ms/step", "decode_stall_ms_per_step"),
    ("prefill stall", "prefill_stall_ms"),
    ("read ms", "decode_demand_read_ms_mean"),
    ("queue ms", "decode_demand_queue_ms_mean"),
    ("SSD demand/tok", "decode_ssd_demand_bytes_per_token"),
    ("SSD promotion/tok", "decode_ssd_promotion_bytes_per_token"),
    ("SSD prefetch/tok", "decode_ssd_prefetch_bytes_per_token"),
)


def _rounds(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from ttiom.eval import cli

    parser.add_argument("--kind", required=True, choices=KINDS, help="the kind each run runs")
    parser.add_argument("--rounds", metavar="N", type=_rounds, default=2, help="rounds of A, B, B, A (default 2)")
    for arm in ("a", "b"):
        up = arm.upper()
        parser.add_argument(
            f"--{arm}",
            metavar="K=V",
            type=cli._key_value,
            action="append",
            default=[],
            help=f"an engine key of arm {up}, after the common --set ones (repeatable)",
        )
        parser.add_argument(f"--{arm}-engine", metavar="FILE", type=Path, help=f"arm {up}'s engine (default: --engine)")
        parser.add_argument(
            f"--{arm}-model-dir", metavar="DIR", type=Path, help=f"arm {up}'s Model Directory (default: --model-dir)"
        )


@dataclasses.dataclass(frozen=True)
class Planned:
    round: int
    slot: int
    arm: str
    name: str  # its directory under out: r<round>-<slot>-<arm>
    argv: list[str]


def arms(args: argparse.Namespace) -> dict:
    """{A, B: {engine, model_dir, keys}}: each arm's engine and Model Directory (else the common ones) and keys."""

    def arm(a: str) -> dict:
        engine = getattr(args, f"{a}_engine") or args.engine
        model_dir = getattr(args, f"{a}_model_dir") or args.model_dir
        return {
            "engine": None if engine is None else str(engine),
            "model_dir": None if model_dir is None else str(model_dir),
            "keys": list(getattr(args, a)),
        }

    return {"A": arm("a"), "B": arm("b")}


def plan(args: argparse.Namespace, out: Path) -> list[Planned]:
    """The runs in order, each with its kind's argv: --cold and the kind option, the cell and common options, the arm's
    engine and Model Directory, every common --set, then the arm's keys (last, so they win)."""
    common = []
    if args.cap_gib is not None:
        common += ["--cap-gib", str(args.cap_gib)]
    common += ["--cores", str(args.cores)]
    if args.config is not None:
        common += ["--config", str(args.config)]
    if args.timeout is not None:
        common += ["--timeout", str(args.timeout)]
    if args.fake:
        common.append("--fake")
    out_arms = arms(args)
    runs = []
    for k in range(1, args.rounds + 1):
        for slot, arm in SLOTS:
            a = out_arms[arm]
            name = f"r{k}-{slot}-{arm}"
            argv = [args.kind, "--out", str(out / name), "--cold", *KIND_OPTIONS[args.kind], *common]
            if a["engine"] is not None:
                argv += ["--engine", a["engine"]]
            if a["model_dir"] is not None:
                argv += ["--model-dir", a["model_dir"]]
            for kv in [*args.set, *a["keys"]]:
                argv += ["--set", kv]
            runs.append(Planned(k, slot, arm, name, argv))
    return runs


# --- the statistics


def _config(kind: str, summary: dict) -> dict | None:
    name = METRICS[kind][0]
    return next((c for c in summary.get("configs", []) if c.get("name") == name), None)


def metrics(kind: str, summary: dict) -> dict:
    """The kind's metrics from a run's summary.json; None when missing."""
    results = (_config(kind, summary) or {}).get("results") or {}
    return {m: results.get(m) for m, _ in METRICS[kind][1]}


def statistics(kind: str, rounds: list[dict]) -> dict:
    """rounds: per round {slot: metrics}. Per metric over the complete rounds (all four slots): the round ratios
    r = ((B1 + B2) / (A1 + A2))^d, gain = median(r) - 1, noise = the largest |X1 - X2| / mean(X1, X2) of either arm in
    any round, beyond_noise = |gain| > noise. No complete round, or a None value in one: gain, noise and beyond_noise
    are null."""
    complete = [r for r in rounds if all(s in r for s, _ in SLOTS)]
    out = {}
    for metric, d in METRICS[kind][1]:
        values = [[r[s].get(metric) for s, _ in SLOTS] for r in complete]
        if not values or any(v is None for row in values for v in row):
            out[metric] = {"direction": d, "ratios": [], "gain": None, "noise": None, "beyond_noise": None}
            continue
        ratios = [((b1 + b2) / (a1 + a2)) ** d for a1, b1, b2, a2 in values]
        gain = stats.median(ratios) - 1
        noise = max(
            abs(x1 - x2) / ((x1 + x2) / 2) if x1 + x2 else 0.0
            for a1, b1, b2, a2 in values
            for x1, x2 in ((a1, a2), (b1, b2))
        )
        out[metric] = {
            "direction": d,
            "ratios": ratios,
            "gain": gain,
            "noise": noise,
            "beyond_noise": abs(gain) > noise,
        }
    return out


# --- the run loop and the report


def _now() -> datetime.datetime:
    return datetime.datetime.now().astimezone().replace(microsecond=0)


def _entry(kind: str, p: Planned, out: Path, outcome) -> tuple[dict, dict | None]:
    """A run's summary.json entry, and its kind summary (None when the run failed)."""
    entry = {
        "round": p.round,
        "slot": p.slot,
        "arm": p.arm,
        "out": str(out / p.name),
        "status": outcome.status,
        "reason": outcome.reason,
        "started": outcome.started,
        "finished": outcome.finished,
        "metrics": None,
        **({} if kind == "quality" else {"telemetry": None}),
        "memory": None,
        "machine": None,
    }
    if outcome.status != "ok":
        return entry, None
    summary = json.loads((out / p.name / "summary.json").read_text())
    config = _config(kind, summary) or {}
    entry["metrics"] = metrics(kind, summary)
    if kind != "quality":
        entry["telemetry"] = (config.get("results") or {}).get("telemetry")
    entry["memory"] = config.get("memory")
    entry["machine"] = config.get("machine")
    return entry, summary


def _fmt_metric(metric: str, value) -> str:
    return "n/a" if value is None else format(value, METRIC_FORMAT.get(metric, ".2f"))


def _load1(machine: dict | None) -> str:
    if not machine:
        return "n/a"
    return "→".join(
        "n/a" if (s or {}).get("load1") is None else f"{s['load1']:.2f}" for s in (machine["start"], machine["end"])
    )


def _runs_table(kind: str, runs: list[dict]) -> list[str]:
    names = [m for m, _ in METRICS[kind][1]]
    columns = ["round", "slot", "arm", "directory", "started", "load1", "status", *names]
    if kind != "quality":
        columns += [c for c, _ in TELEMETRY_COLUMNS]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in runs:
        status = r["status"] if r["reason"] is None else f"{r['status']}: {r['reason']}"
        cells = [str(r["round"]), str(r["slot"]), r["arm"], Path(r["out"]).name, r["started"][11:19]]
        cells += [_load1(r["machine"]), status.replace("|", "\\|")]
        cells += [_fmt_metric(m, (r["metrics"] or {}).get(m)) for m in names]
        if kind != "quality":
            t = r["telemetry"] or {}
            cells += [telemetry.fmt(f, t.get(f)) for _, f in TELEMETRY_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _statistics_table(statistics_: dict) -> list[str]:
    def num(v, f: str) -> str:
        return "n/a" if v is None else format(v, f)

    lines = ["| metric | direction | round ratios | gain | noise | beyond noise |", "|---|---|---|---|---|---|"]
    for metric, s in statistics_.items():
        ratios = ", ".join(f"{r:.4f}" for r in s["ratios"]) or "n/a"
        beyond = "n/a" if s["beyond_noise"] is None else str(s["beyond_noise"]).lower()
        direction = "higher is better" if s["direction"] > 0 else "lower is better"
        lines.append(
            f"| {metric} | {direction} | {ratios} | {num(s['gain'], '+.4f')} | {num(s['noise'], '.4f')} | {beyond} |"
        )
    return lines


def _header(kinds: list[dict]) -> dict:
    """The common header's keys from the first completed run's summary.json; host.memlock_ok the AND over the runs.
    All None when no run completed."""
    if not kinds:
        return {"engine_cmd": None, **dict.fromkeys(BUILD_KEYS), "model_dir": None, "manifest": None, "host": None}
    first = kinds[0]
    host = {**first["host"], "memlock_ok": all(k["host"]["memlock_ok"] for k in kinds)}
    return {
        "engine_cmd": first["engine_cmd"],
        **{k: first.get(k) for k in BUILD_KEYS},
        "model_dir": first["model_dir"],
        "manifest": first["manifest"],
        "host": host,
    }


def run(args: argparse.Namespace) -> int:
    from ttiom.eval import cli

    started = _now()
    out = args.out or claim_dir(paths.data_dir() / "eval", f"{started:%Y%m%d-%H%M%S}-abba")
    out.mkdir(parents=True, exist_ok=True)
    entries, kinds, rounds = [], [], {}
    for p in plan(args, out):
        outcome = cli.run_kind(p.argv, out / p.name)
        entry, summary = _entry(args.kind, p, out, outcome)
        entries.append(entry)
        if summary is None:
            break  # a run that is not ok ends the invocation
        kinds.append(summary)
        rounds.setdefault(p.round, {})[p.slot] = entry["metrics"]
    statistics_ = statistics(args.kind, [rounds[k] for k in sorted(rounds)])
    cell = {"cap_gib": args.cap_gib, "cores": args.cores}
    summary = {
        "kind": "abba",
        "started": started.isoformat(),
        "finished": _now().isoformat(),
        **_header(kinds),
        "overrides": list(args.set),
        "out": str(out),
        "abba": {"kind": args.kind, "rounds": args.rounds, "arms": arms(args), "cell": cell},
        "runs": entries,
        "statistics": statistics_,
    }
    write_text(out / "summary.json", json.dumps(summary, indent=1) + "\n")
    cap = "none" if args.cap_gib is None else args.cap_gib if args.cap_gib == "default" else f"{args.cap_gib} GiB"
    md = [*header_lines(summary)]
    md[0] = f"# ttiom-eval abba ({args.kind}, {args.rounds} round{'s' if args.rounds > 1 else ''})"
    for name, a in summary["abba"]["arms"].items():
        md.append(
            f"- arm {name}: engine {a['engine'] or 'build/ttiom'}, model {a['model_dir'] or 'default'}, "
            f"keys {' '.join(a['keys']) or 'none'}"
        )
    md += [f"- cell: cap {cap}, cores {args.cores}", "", "Runs:", "", *_runs_table(args.kind, entries)]
    md += ["", "Statistics (positive gain: B is better):", "", *_statistics_table(statistics_)]
    write_text(out / "summary.md", "\n".join(md) + "\n")
    ok = all(e["status"] == "ok" for e in entries) and len(entries) == 4 * args.rounds
    for metric, s in statistics_.items():
        g = "n/a" if s["gain"] is None else f"{s['gain']:+.4f}"
        n = "n/a" if s["noise"] is None else f"{s['noise']:.4f}"
        print(f"{metric:22s} gain {g}  noise {n}  beyond noise {s['beyond_noise']}")
    print(f"wrote {out}")
    if not ok:
        return 1
    headline = {m: {k: s[k] for k in ("gain", "noise", "beyond_noise")} for m, s in statistics_.items()}
    append_history(history_line(summary, headline))
    return 0
