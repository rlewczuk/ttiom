# SPDX-License-Identifier: Apache-2.0
"""A run's report (Epic spec § Reports): <out>/summary.json, <out>/summary.md and one line of
$TTIOM_DATA_DIR/eval/history.jsonl, written once after the last configuration."""

import datetime
import hashlib
import json
import os
import shlex
from pathlib import Path

from ttiom import paths
from ttiom.eval import host
from ttiom.eval.runs import Session

BUILD_KEYS = ("ttiom_commit", "ttiom_dirty", "tt_metal_commit")


def write_text(path: Path, text: str) -> None:
    """Through <path>.tmp renamed into place."""
    tmp = Path(f"{path}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def manifest(model_dir: Path | None) -> dict | None:
    """The converter version and the sha256 of <model_dir>/manifest.json; None without one."""
    if model_dir is None:
        return None
    try:
        raw = (model_dir / "manifest.json").read_bytes()
    except OSError:
        return None
    return {"converter": json.loads(raw).get("converter"), "sha256": hashlib.sha256(raw).hexdigest()}


def host_facts(memlock_ok: bool) -> dict:
    speed, width = host.pcie_link()
    return {
        "cpu": host.cpu(),
        "ram_gib": host.ram_gib(),
        "pcie_speed": speed,
        "pcie_width": width,
        "memlock_ok": memlock_ok,
    }


def machine(session: Session, name: str) -> dict | None:
    """The machine states of config `name`'s engine runs: the first run's start, the last run's end, and each run's."""
    runs = [r.machine for r in session.records if r.name == name and r.machine is not None]
    if not runs:
        return None
    return {"start": runs[0]["start"], "end": runs[-1]["end"], "per_run": runs}


def _machine_line(name: str, m: dict) -> str:
    start, end = m["start"], m["end"]

    def pair(key: str, fmt: str, scale: float = 1) -> str:
        return "→".join("n/a" if s.get(key) is None else format(s[key] / scale, fmt) for s in (start, end))

    def hottest(s: dict) -> str:
        temps = s.get("nvme_temp_c")
        return f"{max(temps.values()):.0f}" if temps else "n/a"

    wait = "n/a" if start.get("gate_wait_s") is None else f"{start['gate_wait_s']:.1f}"
    return (
        f"- machine {name}: load1 {pair('load1', '.2f')}, io full avg60 {pair('io_full_avg60', '.2f')}, "
        f"Cached {pair('cached', '.1f', 2**30)} GiB, NVMe max {hottest(start)}→{hottest(end)} °C, "
        f"cold {'true' if start.get('cold') else 'false'}, gate wait {wait} s"
    )


def memory(session: Session, name: str) -> dict | None:
    """The memory objects of config `name`'s engine runs folded: the max peaks, the first run's ledger total, the
    ledger ratio farthest from 1, any OOM kill, cap_honoured false if any is, else null if any is, else true."""
    runs = [r.memory for r in session.records if r.name == name and r.memory is not None]
    if not runs:
        return None

    def peak(key: str):
        return max((r[key] for r in runs if r[key] is not None), default=None)

    ratios = [r["ledger_ratio"] for r in runs if r["ledger_ratio"] is not None]
    honoured = [r["cap_honoured"] for r in runs]
    return {
        "cap_bytes": runs[0]["cap_bytes"],
        "memory_max": runs[0]["memory_max"],
        "peak_rss": peak("peak_rss"),
        "peak_anon": peak("peak_anon"),
        "ledger_total": runs[0]["ledger_total"],
        "ledger_ratio": max(ratios, key=lambda x: abs(x - 1), default=None),
        "oom_killed": any(r["oom_killed"] for r in runs),
        "cap_honoured": False if False in honoured else None if None in honoured else True,
        "per_run": runs,
    }


def _memory_line(name: str, m: dict) -> str:
    def gib(value) -> str:
        return "n/a" if value is None else f"{value / 2**30:.1f} GiB"

    share = "n/a" if m["peak_rss"] is None or not m["cap_bytes"] else f"{100 * m['peak_rss'] / m['cap_bytes']:.1f}%"
    ratio = "n/a" if m["ledger_ratio"] is None else f"{m['ledger_ratio']:.3f}"
    honoured = "n/a" if m["cap_honoured"] is None else str(m["cap_honoured"]).lower()
    return (
        f"- memory {name}: cap {gib(m['cap_bytes'])}, peak RSS {gib(m['peak_rss'])} ({share} of cap), "
        f"peak anon {gib(m['peak_anon'])}, ledger ratio {ratio}, OOM {str(m['oom_killed']).lower()}, "
        f"cap honoured {honoured}"
    )


def write_report(
    session: Session, configs: list[dict], headline: dict, table: list[str], extra: dict | None = None
) -> dict:
    """configs: [{name, config, results}]; headline: the history line's numbers; table: the kind's summary.md lines;
    extra: the kind's own summary.json keys, after the common ones. Commits come from the first engine run's config
    event. Returns the summary."""
    build = session.records[0].config["build"]
    configs = [{**c, "machine": machine(session, c["name"]), "memory": memory(session, c["name"])} for c in configs]
    summary = {
        "kind": session.kind,
        "started": session.started.isoformat(),
        "finished": datetime.datetime.now().astimezone().replace(microsecond=0).isoformat(),
        "engine_cmd": shlex.join(session.records[0].argv),
        **{k: build.get(k) for k in BUILD_KEYS},
        "model_dir": None if session.model_dir is None else str(session.model_dir),
        "manifest": manifest(session.model_dir),
        "host": host_facts(session.memlock_ok()),
        "overrides": session.overrides,
        "out": str(session.out),
        "configs": configs,
        **(extra or {}),
    }
    write_text(session.out / "summary.json", json.dumps(summary, indent=1) + "\n")
    md = [
        *header_lines(summary),
        *(_machine_line(c["name"], c["machine"]) for c in configs if c["machine"] is not None),
        *(_memory_line(c["name"], c["memory"]) for c in configs if c["memory"] is not None),
        "",
        *table,
    ]
    write_text(session.out / "summary.md", "\n".join(md) + "\n")
    append_history(history_line(summary, headline, engines=len(session.records), fake=session.fake))
    return summary


def header_from(kinds: list[dict]) -> dict:
    """The common header's keys from the first completed kind run's summary.json (abba, matrix); host.memlock_ok the
    AND over the runs. All None when no run completed."""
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


def header_lines(summary: dict) -> list[str]:
    """summary.md's first lines from a summary's header keys; a summary without an engine run (abba's whose first run
    failed) has host and engine_cmd None."""
    h = summary["host"]
    if h is None:
        host_line = "- host unknown (no run completed)"
    else:
        pcie = "unknown" if h["pcie_speed"] is None else f"{h['pcie_speed']} x{h['pcie_width']}"
        locked = "locked" if h["memlock_ok"] else "unlocked"
        host_line = f"- host {h['cpu']}, {h['ram_gib']} GiB, PCIe {pcie}, Host Cache {locked}"
    return [
        f"# ttiom-eval {summary['kind']}",
        "",
        f"- started {summary['started']}, finished {summary['finished']}",
        f"- ttiom {summary['ttiom_commit']}{' (dirty)' if summary['ttiom_dirty'] else ''}, "
        f"tt-metal {summary['tt_metal_commit']}",
        f"- model {summary['model_dir'] or '(fake)'}",
        host_line,
        f"- overrides: {' '.join(summary['overrides']) or 'none'}",
        f"- engine: `{summary['engine_cmd']}`",
    ]


def wall_s(summary: dict) -> int:
    """A summary's finished - started, in whole seconds."""
    started, finished = (datetime.datetime.fromisoformat(summary[k]) for k in ("started", "finished"))
    return int((finished - started).total_seconds())


def history_line(summary: dict, headline: dict, *, engines: int, fake: bool) -> dict:
    """engines: the engine runs of the invocation; with wall_s, what matrix --dry-run's estimate reads."""
    return {
        "kind": summary["kind"],
        "started": summary["started"],
        **{k: summary[k] for k in BUILD_KEYS},
        "overrides": summary["overrides"],
        "out": summary["out"],
        "wall_s": wall_s(summary),
        "engines": engines,
        "fake": fake,
        "headline": headline,
    }


def append_history(line: dict) -> None:
    """One line of $TTIOM_DATA_DIR/eval/history.jsonl."""
    history = paths.data_dir() / "eval" / "history.jsonl"
    history.parent.mkdir(parents=True, exist_ok=True)
    with open(history, "a") as f:
        f.write(json.dumps(line) + "\n")
