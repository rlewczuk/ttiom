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


def write_report(session: Session, configs: list[dict], headline: dict, table: list[str]) -> dict:
    """configs: [{name, config, results}]; headline: the history line's numbers; table: the kind's summary.md lines.
    Commits come from the first engine run's config event. Returns the summary."""
    build = session.records[0].config["build"]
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
    }
    write_text(session.out / "summary.json", json.dumps(summary, indent=1) + "\n")
    h = summary["host"]
    pcie = "unknown" if h["pcie_speed"] is None else f"{h['pcie_speed']} x{h['pcie_width']}"
    md = [
        f"# ttiom-eval {session.kind}",
        "",
        f"- started {summary['started']}, finished {summary['finished']}",
        f"- ttiom {summary['ttiom_commit']}{' (dirty)' if summary['ttiom_dirty'] else ''}, "
        f"tt-metal {summary['tt_metal_commit']}",
        f"- model {summary['model_dir'] or '(fake)'}",
        f"- host {h['cpu']}, {h['ram_gib']} GiB, PCIe {pcie}, Host Cache {'locked' if h['memlock_ok'] else 'unlocked'}",
        f"- overrides: {' '.join(session.overrides) or 'none'}",
        f"- engine: `{summary['engine_cmd']}`",
        "",
        *table,
    ]
    write_text(session.out / "summary.md", "\n".join(md) + "\n")
    line = {
        "kind": session.kind,
        "started": summary["started"],
        **{k: summary[k] for k in BUILD_KEYS},
        "overrides": session.overrides,
        "out": str(session.out),
        "headline": headline,
    }
    history = paths.data_dir() / "eval" / "history.jsonl"
    history.parent.mkdir(parents=True, exist_ok=True)
    with open(history, "a") as f:
        f.write(json.dumps(line) + "\n")
    return summary
