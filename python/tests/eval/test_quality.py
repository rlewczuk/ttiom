# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval quality --fake against build/ttiom --fake-backend: one run, its report tree checked by several tests."""

import contextlib
import io
import json
import math
import shlex
from pathlib import Path

import pytest

from ttiom.client import Engine
from ttiom.eval import cli, quality
from ttiom.eval.runs import fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.quality import cli as quality_cli
from ttiom.quality.ids import SEGMENTS
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows, write_rows

from .conftest import OLD_V1_HEAD, V1_SCORE, T, write_stub

CONFIGS = ("default", "cpu-repro")
SETS = ["fake.salt=7", "placement.profile.shipped_only=false"]
COMMON = (
    "kind started finished engine_cmd ttiom_commit ttiom_dirty tt_metal_commit model_dir manifest host overrides "
    "out configs"
).split()


def _ids_file(path: Path) -> Path:
    # Strata's format; ids beyond the fake vocabulary, so that --fake's mapping is exercised
    segs = [{"name": name, "ids": [1000 * k + 37 * i for i in range(60)]} for k, name in enumerate(SEGMENTS)]
    path.write_text(json.dumps({"version": "v1", "seg_tokens": 60, "segments": segs}))
    return path


@pytest.fixture(scope="module")
def run(engine_bin, tmp_path_factory):
    """(exit code, tmp dir, ids file, teacher rows, out dir): a fake Teacher (salt 0) and one quality run (salt 7)."""
    tmp = tmp_path_factory.mktemp("quality")
    ids = _ids_file(tmp / "ids.json")
    teacher = tmp / "teacher.tsv"
    segments = {s["name"]: fake_ids(s["ids"]) for s in json.loads(ids.read_text())["segments"]}
    with Engine(engine=engine_bin, fake=True) as engine:
        engine.wait_ready(T)
        write_rows(teacher, score_segments(engine, segments, timeout=T))
    out = tmp / "out"
    argv = ["quality", "--fake", "--ids", str(ids), "--teacher", str(teacher), "--out", str(out)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        code = cli.main(argv + [x for s in SETS for x in ("--set", s)])
    return code, tmp, ids, teacher, out


@pytest.fixture(scope="module")
def summary(run):
    assert run[0] == 0
    return json.loads((run[4] / "summary.json").read_text())


def test_report_tree(run):
    code, _, _, _, out = run
    assert code == 0
    assert (out / "summary.json").is_file() and (out / "summary.md").is_file()
    for name in CONFIGS:
        for f in ("engine.stderr.jsonl", "run.tsv", "run.tsv.seg.json", "compare.txt"):
            assert (out / name / f).is_file(), f"{name}/{f}"
        assert len((out / name / "run.tsv").read_text().splitlines()) == 5 * 59
    assert not list(out.rglob("*.tmp"))


def test_effective_configs(summary):
    configs = {c["name"]: c["config"] for c in summary["configs"]}
    assert list(configs) == list(CONFIGS)
    assert configs["cpu-repro"]["reproducible"] is True and configs["cpu-repro"]["cache.budget_mib"] == 0
    assert configs["default"]["reproducible"] is False
    for config in configs.values():
        assert config["placement.profile.shipped_only"] is True  # also after --set ...=false
        assert config["fake.salt"] == 7
    assert summary["overrides"] == SETS


def test_compare_txt_and_results(run, summary):
    _, _, _, teacher, out = run
    for c in summary["configs"]:
        rows = out / c["name"] / "run.tsv"
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            assert quality_cli.main(["compare", "--segments", str(teacher), str(rows)]) == 0
        assert (out / c["name"] / "compare.txt").read_text() == text.getvalue()
        ref = compare(read_rows(teacher), read_rows(rows))
        a = ref["all"]
        nll = {s: (c["results"] if s == "all" else c["results"]["segments"][s]) for s in ref}
        assert c["results"] == {
            "positions": a["positions"],
            "kl": a["kl"],
            "top1": a["top1"],
            "ppl": a["ppl"],
            "ppl_teacher": a["ppl_ref"],
            "nll": nll["all"]["nll"],
            "nll_teacher": nll["all"]["nll_teacher"],
            "kl_p99": a["kl_p99"],
            "skipped_share": 0.0,  # the fake backend skips nothing
            "substituted_share": 0.0,
            "segments": {
                s: {
                    "positions": v["positions"],
                    "kl": v["kl"],
                    "top1": v["top1"],
                    "ppl": v["ppl"],
                    "ppl_teacher": v["ppl_ref"],
                    "nll": nll[s]["nll"],
                    "nll_teacher": nll[s]["nll_teacher"],
                }
                for s, v in ref.items()
                if s != "all"
            },
        }
        for s, v in ref.items():  # the teacher-forced NLL: ln PPL, for `all` and each segment
            assert abs(nll[s]["nll"] - math.log(v["ppl"])) <= 1e-12 and nll[s]["nll"] > 0, s
            assert abs(nll[s]["nll_teacher"] - math.log(v["ppl_ref"])) <= 1e-12, s
        assert list(c["results"]["segments"]) == list(SEGMENTS)
        assert a["positions"] == 5 * 59 and a["kl"] > 0  # salt 7 against the Teacher's salt 0


def test_summary_common_keys(run, summary):
    out = run[4]
    assert set(COMMON) <= set(summary)
    assert summary["kind"] == "quality" and summary["model_dir"] is None and summary["manifest"] is None
    assert set(summary["host"]) == {"cpu", "ram_gib", "pcie_speed", "pcie_width", "memlock_ok"}
    assert summary["host"]["memlock_ok"] is True
    config_event = json.loads((out / "default" / "engine.stderr.jsonl").read_text().splitlines()[0])
    assert config_event["type"] == "config"
    for key in ("ttiom_commit", "ttiom_dirty", "tt_metal_commit"):
        assert summary[key] == config_event["build"][key]
    argv = shlex.split(summary["engine_cmd"])
    assert argv[-3:] == ["--set", "placement.profile.shipped_only=true", "--fake-backend"]
    assert summary["started"] <= summary["finished"]
    md = (out / "summary.md").read_text()
    assert "default" in md and "cpu-repro" in md and "0.107" in md


def test_history_line(run, summary):
    lines = (run[1] / "data" / "eval" / "history.jsonl").read_text().splitlines()
    assert len(lines) == 1
    h = json.loads(lines[0])
    assert h["kind"] == "quality" and h["started"] == summary["started"] and h["overrides"] == SETS
    for key in ("ttiom_commit", "ttiom_dirty", "tt_metal_commit"):
        assert h[key] == summary[key]
    assert h["out"] == str(run[4])
    assert h["headline"] == {
        c["name"]: {"kl": c["results"]["kl"], "top1": c["results"]["top1"]} for c in summary["configs"]
    }


def test_short_answer_fails(run, short_engine, tmp_path, monkeypatch, capsys):
    _, _, ids, teacher, _ = run
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    argv = ["quality", "--fake", "--engine", str(short_engine), "--ids", str(ids), "--teacher", str(teacher)]
    assert cli.main(argv + ["--out", str(out), "--timeout", "30"]) == 1
    assert "score rows" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()
    assert not (out / "summary.json").exists()


def test_a_protocol_1_build(run, tmp_path, monkeypatch):
    """The pre-Epic build speaks protocol 1, whose finals have no skip counters: served, with 0 skip shares."""
    _, _, ids, teacher, _ = run
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    stub = write_stub(tmp_path / "v1-engine", V1_SCORE, head=OLD_V1_HEAD)
    argv = ["quality", "--fake", "--engine", str(stub), "--ids", str(ids), "--teacher", str(teacher)]
    assert cli.main(argv + ["--out", str(out), "--timeout", "30"]) == 0
    configs = json.loads((out / "summary.json").read_text())["configs"]
    assert [c["name"] for c in configs] == list(CONFIGS)
    for c in configs:
        r = c["results"]
        assert r["positions"] == 5 * 59 and r["skipped_share"] == 0.0 and r["substituted_share"] == 0.0


def test_configs_default_alone(run, engine_bin, tmp_path, monkeypatch):
    _, _, ids, teacher, _ = run
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    argv = ["quality", "--fake", "--engine", str(engine_bin), "--ids", str(ids), "--teacher", str(teacher)]
    assert cli.main([*argv, "--out", str(out), "--configs", "default"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert [c["name"] for c in summary["configs"]] == ["default"]
    [h] = (tmp_path / "data" / "eval" / "history.jsonl").read_text().splitlines()
    assert list(json.loads(h)["headline"]) == ["default"]
    stderr = (out / "default" / "engine.stderr.jsonl").read_text().splitlines()
    assert sum(json.loads(line)["type"] == "ready" for line in stderr) == 1
    assert not (out / "cpu-repro").exists()


@pytest.mark.parametrize("names", ["nope", "default,default", "", "default,", "cpu-repro,nope"])
def test_configs_usage_errors(names, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    assert cli.main(["quality", "--fake", "--out", str(out), "--configs", names]) == 2
    assert "--configs" in capsys.readouterr().err
    assert not (out / "summary.json").exists() and not (tmp_path / "data").exists()


def test_configs_run_in_configs_order():
    assert quality.configs_arg("cpu-repro,default") == ("default", "cpu-repro")
    assert quality.configs_arg("cpu-repro") == ("cpu-repro",)


def _config(name, **extra) -> dict:
    results = {"kl": 0.08, "kl_p99": 0.9, "top1": 0.88, "ppl": 3.3, "ppl_teacher": 3.2, "nll": 1.23456}
    return {"name": name, "results": {**results, "nll_teacher": 1.16325, "skipped_share": 0.0, **extra}}


def test_table_shows_nll_and_the_skipped_share():
    lines = quality._table([_config("default"), _config("cpu-repro", skipped_share=0.12345)])
    assert lines[0] == "| config | KL | KL p99 | top-1 | PPL | PPL Teacher | NLL | NLL Teacher | skipped |"
    assert lines[1] == "|---|---|---|---|---|---|---|---|---|"
    assert (
        lines[2] == "| default | 0.08000 (Strata 0.107) | 0.9000 | 88.00% | 3.300 | 3.200 | 1.2346 | 1.1632 | 0.00% |"
    )
    assert lines[3].endswith("| 1.2346 | 1.1632 | 12.35% |")


def test_shares_over_the_finals_routed_picks():
    c = {"all": {"positions": 1, "kl": 0.0, "top1": 1.0, "kl_p99": 0.0, "ppl": 2.0, "ppl_ref": 2.0}}
    finals = [
        {"stats": {"routed_picks": 600, "skipped_picks": 30, "substituted_picks": 6}},
        {"stats": {"routed_picks": 400, "skipped_picks": 20, "substituted_picks": 4}},
    ]
    r = quality._results(c, finals)
    assert r["skipped_share"] == 0.05 and r["substituted_share"] == 0.01
    assert r["nll"] == math.log(2.0)
    zero = [{"stats": {"routed_picks": 0, "skipped_picks": 0, "substituted_picks": 0}}]
    assert quality._results(c, zero)["skipped_share"] == 0.0 and quality._results(c, [])["substituted_share"] == 0.0
    # Protocol 1's stats have no skip counters: a build without the skip rule skips nothing.
    v1 = [{"stats": {"routed_picks": 600, "hot_picks": 1, "promotions": 0, "promotion_failures": 0, "evictions": 0}}]
    r = quality._results(c, v1)
    assert r["skipped_share"] == 0.0 and r["substituted_share"] == 0.0
