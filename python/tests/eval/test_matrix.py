# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval matrix (BENCH-HARNESS/MATRIX spec): the plan and its argvs, the usage errors, --dry-run and its estimate,
a cell's row from fixture files, and matrix end to end --fake against build/ttiom --fake-backend (resume, a failing
cell, OOM and gate timeout)."""

import dataclasses
import json
import statistics

import pytest

from ttiom.client import Engine
from ttiom.eval import cli, hygiene, scope
from ttiom.eval.runs import fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.quality import ids as quality_ids
from ttiom.quality.rows import write_rows

from .conftest import T
from .test_quality import _ids_file

ROW = (
    "decode_tok_s prefill_tok_s ttft_ms_p50_1 ttft_ms_p50_32 aggregate_tok_s_32 kl top1 nll peak_rss_ratio "
    "ledger_ratio cap_honoured oom_kills max_drive_temp_c load1_end_max wall_s status"
).split()


def _args(*argv):
    return cli.parser().parse_args(["matrix", *argv])


def _plan(tmp_path, *argv) -> list:
    from ttiom.eval import matrix

    return matrix.plan(_args(*argv), tmp_path)


# --- the plan and its argvs


def test_default_plan_is_12_cells_by_3_kinds_in_order(tmp_path):
    p = _plan(tmp_path)
    cells = list(dict.fromkeys(x.cell.name for x in p))
    assert cells == [
        f"{c}c-{cap}-{form}" for c in (8, 16) for cap in (64, 128, "default") for form in ("iq2_xs", "mxfp4")
    ]
    assert [x.kind for x in p[:3]] == ["speed", "batch-speed", "quality"]
    assert [(x.cell.name, x.kind) for x in p] == [(c, k) for c in cells for k in ("speed", "batch-speed", "quality")]
    assert all(x.dir == tmp_path / x.cell.name / x.kind for x in p)
    assert sum(x.engines for x in p) == 84
    assert sum(x.engines for x in _plan(tmp_path, "--speed-runs", "1")) == 60


def test_cells_and_kinds_keep_their_order(tmp_path):
    p = _plan(tmp_path, "--cells", "16:default:mxfp4,8:64:iq2_xs", "--kinds", "quality,speed")
    assert [(x.cell.name, x.kind) for x in p] == [
        ("16c-default-mxfp4", "quality"), ("16c-default-mxfp4", "speed"),
        ("8c-64-iq2_xs", "quality"), ("8c-64-iq2_xs", "speed"),
    ]  # fmt: skip
    p = _plan(tmp_path, "--cores", "16", "--caps", "default,64", "--host-forms", "mxfp4", "--kinds", "speed")
    assert [x.cell.name for x in p] == ["16c-default-mxfp4", "16c-64-mxfp4"]


def test_argvs(tmp_path):
    common = ["--cells", "8:64:iq2_xs,16:default:mxfp4", "--speed-runs", "2", "--set", "a.b=1", "--set", "c.d=2"]
    common += ["--model-dir", "/m", "--engine", "/e", "--config", "/c.json", "--timeout", "99", "--fake"]
    p = _plan(tmp_path, *common)
    by = {(x.cell.name, x.kind): x.argv for x in p}
    rest = ["--model-dir", "/m", "--engine", "/e", "--config", "/c.json", "--timeout", "99", "--fake"]
    sets = ["--set", "a.b=1", "--set", "c.d=2"]
    d = tmp_path / "8c-64-iq2_xs"
    assert by["8c-64-iq2_xs", "speed"] == [
        "speed", "--out", str(d / "speed"), "--cold", "--runs", "2", "--cap-gib", "64", "--cores", "8", *rest, *sets,
        "--set", "host.form=iq2_xs",
    ]  # fmt: skip
    assert by["8c-64-iq2_xs", "batch-speed"][:8] == ["batch-speed", "--out", str(d / "batch-speed"), "--cold",
                                                     "--cap-gib", "64", "--cores", "8"]  # fmt: skip
    assert by["8c-64-iq2_xs", "quality"][4:6] == ["--configs", "default"]
    for (cell, _), argv in by.items():
        assert "--cold" in argv
        form = cell.rsplit("-", 1)[1]  # every cell names its form last, so the hardware table's row does not pick it
        assert argv[-6:] == [*sets, "--set", f"host.form={form}"]
        assert sum(a.startswith("host.form") for a in argv) == 1
        args = cli.parser().parse_args(argv)  # a valid argv of its kind
        assert args.cold and args.cap_gib == (64 if cell.startswith("8c") else "default")
        assert args.cores == (8 if cell.startswith("8c") else 16) and args.timeout == 99
    # without the options, none is passed; each kind keeps its own --timeout
    [x] = _plan(tmp_path, "--cells", "16:128:iq2_xs", "--kinds", "quality")
    assert x.argv[4:] == ["--configs", "default", "--cap-gib", "128", "--cores", "16", "--set", "host.form=iq2_xs"]
    assert cli.parser().parse_args(x.argv).timeout == cli.COMMANDS["quality"].timeout_s


@pytest.mark.parametrize(
    "argv",
    [
        ["--cells", "8:64"],
        ["--cells", "8:64:iq2_xs:x"],
        ["--cells", "8:64:iq2_xs,8:64:iq2_xs"],
        ["--cells", "12:64:iq2_xs"],
        ["--cells", "8:0:iq2_xs"],
        ["--cells", "8:big:iq2_xs"],
        ["--cells", "8:64:q4"],
        ["--cells", "8:64:iq2_xs", "--cores", "8"],
        ["--cells", "8:64:iq2_xs", "--caps", "64"],
        ["--cells", "8:64:iq2_xs", "--host-forms", "mxfp4"],
        ["--cores", "12"],
        ["--cores", "8,8"],
        ["--caps", "64,-1"],
        ["--caps", "64,64"],
        ["--host-forms", "iq2_xs,q4"],
        ["--kinds", "speed,repro"],
        ["--kinds", "speed,speed"],
        ["--speed-runs", "0"],
        ["--cap-gib", "64"],
    ],
)
def test_usage_errors(argv, tmp_path):
    assert cli.main(["matrix", *argv, "--dry-run", "--out", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()


# --- --dry-run and its estimate


def _line(kind, wall_s, engines, fake=False, **extra):
    return {"kind": kind, "wall_s": wall_s, "engines": engines, "fake": fake, **extra}


def test_estimate_from_history():
    from ttiom.eval import matrix

    history = [
        _line("speed", 300, 1),
        _line("speed", 900, 3),  # 300 per engine
        _line("speed", 1000, 2),  # 500
        _line("speed", 1, 1, fake=True),  # not counted
        {"kind": "speed", "started": "old"},  # no wall_s: skipped
        _line("quality", 600, 2),
        _line("abba", 5000, 4),
    ]
    p = matrix.plan(_args("--cells", "8:64:iq2_xs,16:64:iq2_xs"), None)  # speed 3 + 3, batch-speed 3 + 3, quality 2
    est = matrix.estimate(p, history)
    assert est == {"speed": pytest.approx(6 * 300), "batch-speed": None, "quality": pytest.approx(2 * 300)}


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    assert cli.main(["matrix", "--dry-run"]) == 0
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert sum(1 for line in lines if line.startswith(("8c-", "16c-"))) == 36
    assert lines[0].startswith("8c-64-iq2_xs/speed ") and lines[1].startswith("8c-64-iq2_xs/batch-speed ")
    assert lines[35].startswith("16c-default-mxfp4/quality ")
    assert "engines: 84" in text and "speed: no estimate" in text
    assert not (tmp_path / "data").exists()
    # with --out, the directories are its; --cells narrows; --speed-runs 1
    out = tmp_path / "out"
    argv = ["matrix", "--dry-run", "--out", str(out), "--cells", "16:default:iq2_xs", "--speed-runs", "1"]
    assert cli.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:2] for line in lines[:3]] == [
        ["16c-default-iq2_xs/speed", str(out / "16c-default-iq2_xs" / "speed")],
        ["16c-default-iq2_xs/batch-speed", str(out / "16c-default-iq2_xs" / "batch-speed")],
        ["16c-default-iq2_xs/quality", str(out / "16c-default-iq2_xs" / "quality")],
    ]
    assert "engines: 5" in lines
    assert not out.exists() and not (tmp_path / "data").exists()


def test_dry_run_estimate_from_the_history_file(tmp_path, monkeypatch, capsys):
    history = tmp_path / "data" / "eval" / "history.jsonl"
    history.parent.mkdir(parents=True)
    lines = [_line("speed", 280, 1), _line("speed", 520, 2), _line("speed", 900, 3), _line("batch-speed", 900, 3)]
    history.write_text("".join(json.dumps(x) + "\n" for x in lines))
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    assert cli.main(["matrix", "--dry-run", "--cells", "8:128:iq2_xs,16:default:iq2_xs", "--kinds", "speed"]) == 0
    text = capsys.readouterr().out
    expected = 6 * statistics.median([280, 260, 300])  # 1,680 s by hand
    assert f"estimate speed: {expected:.0f} s" in text
    assert history.read_text().count("\n") == 4  # nothing appended


# --- a cell's row from fixture files


def _memory(peak, cap, ratio, honoured, oom=False):
    return {"cap_bytes": cap, "peak_rss": peak, "ledger_ratio": ratio, "cap_honoured": honoured, "oom_killed": oom}


def _machine(*end_loads, temp=40):
    state = {"load1": 1.0, "nvme_temp_c": {"nvme0": temp}}
    per_run = [{"start": state, "end": {**state, "load1": x}} for x in end_loads]
    return {"start": per_run[0]["start"], "end": per_run[-1]["end"], "per_run": per_run}


def _summary(d, configs, started="2026-11-22T10:00:00+01:00", finished="2026-11-22T10:05:00+01:00"):
    d.mkdir(parents=True)
    summary = {"kind": d.name, "started": started, "finished": finished, "configs": configs}
    (d / "summary.json").write_text(json.dumps(summary))


def _memory_tsv(path, temps):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "run\tt\tVmRSS\tload1\tnvme0_temp\tnvme1_temp",
        *(f"1\t{i}\t5\t1\t{a}\t{b}" for i, (a, b) in enumerate(temps)),
    ]
    path.write_text("\n".join(rows) + "\n")


def test_row_from_fixture_files(tmp_path):
    from ttiom.eval import matrix

    cell = tmp_path / "8c-64-iq2_xs"
    speed_results = {"decode_tok_s_median": 7.9, "prefill_tok_s": 55.0, "telemetry": {"decode_hot_rate": 0.5}}
    speed_mem = {**_memory(60, 100, 1.02, True), "per_run": [_memory(60, 100, 1.02, True, oom=False)]}
    _summary(cell / "speed", [{"name": "default", "results": speed_results, "memory": speed_mem,
                               "machine": _machine(3.0, 17.5, temp=51)}])  # fmt: skip
    batch = [
        {"name": "sessions-1", "results": {"ttft_ms_p50": 900.0, "aggregate_tok_s": 7.0},
         "memory": _memory(80, 100, 0.95, True), "machine": _machine(2.0)},
        {"name": "sessions-8", "results": {"ttft_ms_p50": 1.0, "aggregate_tok_s": 1.0},
         "memory": _memory(90, 100, 1.01, None), "machine": _machine(4.0)},
        {"name": "sessions-32", "results": {"ttft_ms_p50": 30000.0, "aggregate_tok_s": 40.0},
         "memory": _memory(70, 100, 0.99, True), "machine": _machine(5.0, temp=70)},
    ]  # fmt: skip
    _summary(cell / "batch-speed", batch, finished="2026-11-22T10:10:00+01:00")  # 600 s
    _memory_tsv(cell / "batch-speed" / "sessions-8" / "memory.tsv", [(44, 45), (46, 63), ("", 47)])
    _memory_tsv(cell / "speed" / "default" / "memory.tsv", [(40, 41)])
    # quality failed twice: an OOM kill renamed by a resume, then a gate timeout now
    for d, reason in ((cell / "quality.failed-1", "oom_killed"), (cell / "quality", "gate_timeout")):
        d.mkdir()
        failed = {"reason": reason, "message": "m", "started": "2026-11-22T10:00:00+01:00",
                  "finished": "2026-11-22T10:00:30+01:00"}  # fmt: skip
        (d / "failed.json").write_text(json.dumps(failed))
    _memory_tsv(cell / "quality.failed-1" / "default" / "memory.tsv", [(99, 99)])  # not a current directory
    kinds = matrix.read_kinds(cell, ["speed", "batch-speed", "quality"])
    assert {k: v["status"] for k, v in kinds.items()} == {"speed": "ok", "batch-speed": "ok", "quality": "gate_timeout"}
    assert kinds["quality"]["reason"] == "m" and kinds["quality"]["wall_s"] == 30
    row = matrix.row(cell, kinds)
    assert list(row) == ROW
    assert row["decode_tok_s"] == 7.9 and row["prefill_tok_s"] == 55.0
    assert (row["ttft_ms_p50_1"], row["ttft_ms_p50_32"], row["aggregate_tok_s_32"]) == (900.0, 30000.0, 40.0)
    assert (row["kl"], row["top1"], row["nll"]) == (None, None, None)
    assert row["peak_rss_ratio"] == pytest.approx(0.9)  # sessions-8's 90 / 100
    assert row["ledger_ratio"] == 0.95  # farthest from 1 among 1.02, 0.95, 1.01, 0.99
    assert row["cap_honoured"] is None  # sessions-8 has null, none false
    assert row["oom_kills"] == 1  # the renamed quality run's
    assert (
        row["max_drive_temp_c"] == 70
    )  # machine of sessions-32 beats memory.tsv's 63; quality.failed-1's 99 is not current
    assert row["load1_end_max"] == 17.5
    assert row["wall_s"] == 300 + 600 + 30
    assert row["status"] == "quality: gate_timeout"
    # a cap_honoured false wins; all true is true; no memory object is null
    batch[1]["memory"] = _memory(90, 100, 1.01, False)
    (cell / "batch-speed" / "summary.json").write_text(json.dumps({"started": "2026-11-22T10:00:00+01:00",
                                                                    "finished": "2026-11-22T10:00:00+01:00",
                                                                    "configs": batch}))  # fmt: skip
    assert matrix.row(cell, matrix.read_kinds(cell, ["speed", "batch-speed"]))["cap_honoured"] is False
    assert matrix.row(cell, matrix.read_kinds(cell, ["speed"]))["cap_honoured"] is True
    empty = matrix.row(tmp_path / "none", matrix.read_kinds(tmp_path / "none", ["speed"]))
    assert empty["cap_honoured"] is None and empty["status"] == "speed: not_run" and empty["wall_s"] is None
    assert empty["oom_kills"] == 0 and empty["max_drive_temp_c"] is None


# --- end to end --fake


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """$TTIOM_DATA_DIR, and a small set.ids.json for quality's default --ids; no Teacher (no engine started)."""
    d = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(d))
    texts = tmp_path / "texts"
    texts.mkdir()
    _ids_file(texts / "set.ids.json")
    monkeypatch.setattr(quality_ids, "TEXTS_DIR", texts)
    return d


@pytest.fixture
def data(engine_bin, data_dir, tmp_path):
    """data_dir with a fake Teacher, for the quality kind."""
    (data_dir / "teacher").mkdir(parents=True)
    ids = tmp_path / "texts" / "set.ids.json"
    segments = {s["name"]: fake_ids(s["ids"]) for s in json.loads(ids.read_text())["segments"]}
    with Engine(engine=engine_bin, fake=True) as engine:
        engine.wait_ready(T)
        write_rows(data_dir / "teacher" / "teacher.tsv", score_segments(engine, segments, timeout=T))
    return data_dir


def _matrix(engine_bin, tmp_path, *argv) -> tuple[int, object]:
    out = tmp_path / "out"
    return cli.main(["matrix", "--fake", "--engine", str(engine_bin), "--out", str(out), "--timeout", "30", *argv]), out


def _history(data) -> list[dict]:
    path = data / "eval" / "history.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _counting(monkeypatch, kind: str, before=None) -> list:
    """Wraps the kind's run: each call's --out is appended; `before(n)` may raise on the n-th call."""
    calls = []
    run = cli.COMMANDS[kind].run

    def counted(args):
        calls.append(args.out)
        if before is not None:
            before(len(calls))
        return run(args)

    monkeypatch.setitem(cli.COMMANDS, kind, dataclasses.replace(cli.COMMANDS[kind], run=counted))
    return calls


def test_matrix_end_to_end(engine_bin, tmp_path, data_dir, quiet_machine, fake_systemd):
    from ttiom.eval import telemetry

    cells = "8:64:iq2_xs,16:default:iq2_xs"
    code, out = _matrix(engine_bin, tmp_path, "--cells", cells, "--kinds", "speed", "--speed-runs", "1")
    assert code == 0
    names = ["8c-64-iq2_xs", "16c-default-iq2_xs"]
    assert sorted(p.name for p in out.iterdir()) == sorted([*names, "summary.json", "summary.md"])
    for name in names:
        s = json.loads((out / name / "speed" / "summary.json").read_text())
        assert s["kind"] == "speed" and s["configs"][0]["machine"]["start"]["cold"] is True
        assert s["configs"][0]["config"]["host.form"] == "iq2_xs"  # not the hardware row's mxfp4 at 16 / default
    summary = json.loads((out / "summary.json").read_text())
    assert summary["kind"] == "matrix" and summary["ttiom_commit"] is not None and summary["host"] is not None
    assert summary["plan"] == {"cells": names, "kinds": ["speed"], "speed_runs": 1, "engines": 2}
    c8, c16 = summary["cells"]
    assert (c8["name"], c8["cores"], c8["cap"], c8["host_form"]) == ("8c-64-iq2_xs", 8, 64, "iq2_xs")
    assert (c16["cores"], c16["cap"]) == (16, "default")
    for c in summary["cells"]:
        assert list(c["row"]) == ROW and c["row"]["status"] == "ok"
        assert set(c["kinds"]) == {"speed"}
        k = c["kinds"]["speed"]
        assert k["status"] == "ok" and k["reason"] is None and k["out"] == str(out / c["name"] / "speed")
        assert isinstance(k["wall_s"], int)
        assert c["row"]["decode_tok_s"] > 0
        assert c["row"]["cap_honoured"] is None  # --fake has no memory_ledger
        assert c["row"]["oom_kills"] == 0 and c["row"]["load1_end_max"] is not None
        assert list(c["telemetry"]) == list(telemetry.FIELDS)
    md = (out / "summary.md").read_text().splitlines()
    assert md[0] == "# ttiom-eval matrix"
    head = next(i for i, line in enumerate(md) if line.startswith("| cores | cap | Host Form |"))
    assert [line.split(" | ")[:3] for line in md[head + 2 : head + 4]] == [["| 8", "64", "iq2_xs"],
                                                                        ["| 16", "default", "iq2_xs"]]  # fmt: skip
    assert len(md) == head + 4  # one row per cell, no failures below
    history = _history(data_dir)
    assert [h["kind"] for h in history] == ["speed", "speed", "matrix"]
    assert all({"wall_s", "engines", "fake"} <= set(h) and h["fake"] is True for h in history)
    assert history[-1]["engines"] == 2
    assert history[-1]["headline"] == {n: {"decode_tok_s": c["row"]["decode_tok_s"], "status": "ok"}
                                       for n, c in zip(names, summary["cells"], strict=True)}  # fmt: skip


def test_matrix_end_to_end_speed_and_quality(engine_bin, tmp_path, data, quiet_machine, fake_systemd):
    # One cell × both kinds; two cells × two kinds follow the plan's order (test_cells_and_kinds_keep_their_order).
    code, out = _matrix(engine_bin, tmp_path, "--cells", "8:64:iq2_xs", "--kinds", "speed,quality", "--speed-runs", "1")
    assert code == 0
    for kind in ("speed", "quality"):
        s = json.loads((out / "8c-64-iq2_xs" / kind / "summary.json").read_text())
        assert s["kind"] == kind and s["configs"][0]["machine"]["start"]["cold"] is True
    [q] = json.loads((out / "8c-64-iq2_xs" / "quality" / "summary.json").read_text())["configs"]
    assert q["name"] == "default" and q["results"]["positions"] == 5 * 59  # the small set reached the kind
    summary = json.loads((out / "summary.json").read_text())
    assert summary["plan"]["kinds"] == ["speed", "quality"] and summary["plan"]["engines"] == 2
    [c] = summary["cells"]
    assert {kind: k["status"] for kind, k in c["kinds"].items()} == {"speed": "ok", "quality": "ok"}
    assert c["row"]["status"] == "ok" and c["row"]["decode_tok_s"] > 0 and c["row"]["kl"] is not None
    history = _history(data)
    assert [h["kind"] for h in history] == ["speed", "quality", "matrix"]
    assert history[-1]["engines"] == 2


def test_matrix_resume(engine_bin, tmp_path, data_dir, quiet_machine, fake_systemd):
    argv = ["--cells", "16:default:iq2_xs", "--kinds", "speed", "--speed-runs", "1"]
    code, out = _matrix(engine_bin, tmp_path, *argv)
    assert code == 0
    cell = out / "16c-default-iq2_xs"
    first = (cell / "speed" / "summary.json").read_text()
    with pytest.MonkeyPatch.context() as mp:
        calls = _counting(mp, "speed")
        assert _matrix(engine_bin, tmp_path, *argv)[0] == 0
        assert calls == []  # no engine started
        assert (cell / "speed" / "summary.json").read_text() == first
        (cell / "speed" / "summary.json").unlink()
        assert _matrix(engine_bin, tmp_path, *argv)[0] == 0
        assert calls == [cell / "speed"]
    assert sorted(p.name for p in cell.iterdir()) == ["speed", "speed.failed-1"]
    assert (cell / "speed.failed-1" / "summary.md").is_file()  # the old directory kept as it was
    assert (cell / "speed" / "summary.json").is_file()
    assert [h["kind"] for h in _history(data_dir)] == ["speed", "matrix", "matrix", "speed", "matrix"]
    assert [h["engines"] for h in _history(data_dir) if h["kind"] == "matrix"] == [1, 0, 1]


def test_matrix_failing_cell_then_the_next(
    engine_bin, tmp_path, data_dir, monkeypatch, capsys, quiet_machine, fake_systemd
):
    # The first cell's engine fails at startup for real (an unknown key, bad_config); the mxfp4 cell after it runs
    # (host.form is known since HOST-TIER/MXFP4-KERNEL).
    run = cli.COMMANDS["speed"].run
    calls = []

    def first_bad_config(args):
        calls.append(args.out)
        if len(calls) == 1:
            args.set = [*args.set, "matrix_test.unknown=1"]
        return run(args)

    monkeypatch.setitem(cli.COMMANDS, "speed", dataclasses.replace(cli.COMMANDS["speed"], run=first_bad_config))
    argv = ["--cells", "16:default:iq2_xs,16:default:mxfp4", "--kinds", "speed", "--speed-runs", "1"]
    code, out = _matrix(engine_bin, tmp_path, *argv)
    assert code == 1 and len(calls) == 2
    failed = json.loads((out / "16c-default-iq2_xs" / "speed" / "failed.json").read_text())
    assert failed["reason"] == "error" and "matrix_test.unknown" in failed["message"]
    summary = json.loads((out / "summary.json").read_text())
    iq, mx = summary["cells"]
    assert iq["kinds"]["speed"]["status"] == "error" and iq["row"]["status"] == "speed: error"
    assert iq["row"]["decode_tok_s"] is None and iq["telemetry"] is None
    assert mx["kinds"]["speed"]["status"] == "ok" and mx["row"]["status"] == "ok"
    md = (out / "summary.md").read_text()
    assert "| speed: error |" in md and "- 16c-default-iq2_xs speed: error: " in md
    assert [h["kind"] for h in _history(data_dir)] == ["speed", "matrix"]  # the line also on exit 1
    assert _history(data_dir)[-1]["headline"]["16c-default-iq2_xs"] == {"decode_tok_s": None, "status": "speed: error"}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (scope.OomKilled("default", "u", {"cap_bytes": None}), "oom_killed"),
        (hygiene.GateTimeout(1800, {}, []), "gate_timeout"),
    ],
)
def test_matrix_oom_and_gate_timeout(
    engine_bin, tmp_path, data_dir, monkeypatch, quiet_machine, fake_systemd, error, status
):
    def first_fails(n):
        if n == 1:
            raise error

    calls = _counting(monkeypatch, "speed", first_fails)
    argv = ["--cells", "16:64:iq2_xs,16:default:iq2_xs", "--kinds", "speed", "--speed-runs", "1"]
    code, out = _matrix(engine_bin, tmp_path, *argv)
    assert code == 1 and len(calls) == 2
    first, second = json.loads((out / "summary.json").read_text())["cells"]
    assert first["kinds"]["speed"]["status"] == status and second["kinds"]["speed"]["status"] == "ok"
    assert first["row"]["oom_kills"] == (1 if status == "oom_killed" else 0)


def test_matrix_every_cell_gate_timeout_exits_1_also_on_resume(
    engine_bin, tmp_path, data_dir, monkeypatch, quiet_machine, fake_systemd
):
    # every cell × kind gate_timeout exits 1, on a fresh and on a resumed --out
    def always(n):
        raise hygiene.GateTimeout(1800, {}, [])

    calls = _counting(monkeypatch, "speed", always)
    argv = ["--cells", "8:128:iq2_xs,16:default:iq2_xs", "--kinds", "speed", "--speed-runs", "1"]
    for invocation in (1, 2):
        code, out = _matrix(engine_bin, tmp_path, *argv)
        assert code == 1 and len(calls) == 2 * invocation
        cells = json.loads((out / "summary.json").read_text())["cells"]
        assert [c["row"]["status"] for c in cells] == ["speed: gate_timeout"] * 2
    assert (out / "8c-128-iq2_xs" / "speed.failed-1" / "failed.json").is_file()
