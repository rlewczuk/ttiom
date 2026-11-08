# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval quality: TEACHER's segments scored in two configurations and compared with the Teacher rows."""

import argparse
import contextlib
import io
from pathlib import Path

from ttiom import paths
from ttiom.eval.report import write_report
from ttiom.eval.runs import RunError, Session, fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.quality import cli as quality_cli
from ttiom.quality import ids
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows, write_rows

CONFIGS = {
    "default": (),
    "cpu-repro": (("reproducible", True), ("cache.budget_mib", 0)),  # Epic plan decision 12
}
STRATA_KL = 0.107  # Strata's KL on the same set, shown for information
KEYS = ("positions", "kl", "top1", "ppl", "ppl_teacher")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ids", metavar="FILE", type=Path, default=ids.TEXTS_DIR / "set.ids.json", help="the ids file")
    parser.add_argument("--teacher", metavar="FILE", type=Path, help="default: $TTIOM_DATA_DIR/teacher/teacher.tsv")


def _results(c: dict) -> dict:
    """metrics.compare's result in summary.json's names."""

    def keys(v: dict) -> dict:
        return {k: v["ppl_ref" if k == "ppl_teacher" else k] for k in KEYS}

    return {
        **keys(c["all"]),
        "kl_p99": c["all"]["kl_p99"],
        "segments": {name: keys(v) for name, v in c.items() if name != "all"},
    }


def _compare_text(teacher: Path, rows: Path) -> str:
    """The stdout of `ttiom-quality compare --segments TEACHER RUN`."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = quality_cli.main(["compare", "--segments", str(teacher), str(rows)])
    if code != 0:
        raise RunError(f"ttiom-quality compare {teacher} {rows} exited with {code}")
    return text.getvalue()


def _table(configs: list[dict]) -> list[str]:
    lines = ["| config | KL | KL p99 | top-1 | PPL | PPL Teacher |", "|---|---|---|---|---|---|"]
    for c in configs:
        r = c["results"]
        kl = f"{r['kl']:.5f}" + (f" (Strata {STRATA_KL})" if c["name"] == "default" else "")
        lines.append(
            f"| {c['name']} | {kl} | {r['kl_p99']:.4f} | {100 * r['top1']:.2f}% | {r['ppl']:.3f} | "
            f"{r['ppl_teacher']:.3f} |"
        )
    return lines


def run(args: argparse.Namespace) -> int:
    session = Session("quality", args)
    segments = ids.read_ids(args.ids)
    if args.fake:
        segments = {name: fake_ids(s) for name, s in segments.items()}
    expected = sum(len(s) - 1 for s in segments.values())  # 4,995 for TEACHER's set
    teacher_path = args.teacher or paths.data_dir() / "teacher" / "teacher.tsv"
    teacher = read_rows(teacher_path)  # before any engine starts: a missing Teacher fails at once
    configs = []
    for name, keys in CONFIGS.items():
        with session.engine(name, keys) as r:
            rows = score_segments(r.engine, segments, timeout=r.left())
            config = r.engine.config["config"]
        if (n := sum(len(x) for x in rows.values())) != expected:
            raise RunError(f"{name}: {n} rows, expected {expected}")
        path = session.out / name / "run.tsv"
        write_rows(path, rows)
        results = _results(compare(teacher, read_rows(path)))
        (session.out / name / "compare.txt").write_text(_compare_text(teacher_path, path))
        configs.append({"name": name, "config": config, "results": results})
    headline = {c["name"]: {"kl": c["results"]["kl"], "top1": c["results"]["top1"]} for c in configs}
    summary = write_report(session, configs, headline, _table(configs))
    for c in summary["configs"]:
        r = c["results"]
        print(f"{c['name']:10s} KL {r['kl']:.5f}  top-1 {100 * r['top1']:.2f}%  PPL {r['ppl']:.3f}")
    print(f"wrote {session.out}")
    return 0
