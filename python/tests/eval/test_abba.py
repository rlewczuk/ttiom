# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval abba (BENCH-HARNESS/ABBA spec): the kind helper's outcomes, the run plan and its argvs, the statistics on
given values, and abba end to end --fake against build/ttiom --fake-backend."""

import dataclasses
import json

import pytest

from ttiom.client import EngineError
from ttiom.eval import cli, hygiene, scope

from .conftest import OLD_V1_HEAD, SPEED, write_stub

# --- the kind helper (cli.run_kind)


def _replace_run(monkeypatch, kind: str, fake) -> None:
    monkeypatch.setitem(cli.COMMANDS, kind, dataclasses.replace(cli.COMMANDS[kind], run=fake))


def _writes_summary(code: int = 0):
    def run(args):
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text("{}\n")
        return code

    return run


def _raises(e: BaseException):
    def run(args):
        raise e

    return run


@pytest.mark.parametrize(
    ("run", "status", "reason"),
    [
        (_writes_summary(), "ok", None),
        (_raises(scope.OomKilled("default", "u", {"cap_bytes": None})), "oom_killed", "OOM-killed in u.scope"),
        (_raises(hygiene.GateTimeout(1800, {}, [])), "gate_timeout", "machine not quiet after 1800 s"),
        (_raises(EngineError(1, [])), "error", "exited with 1"),
        (_raises(TimeoutError("the deadline passed")), "error", "the deadline passed"),
        (lambda args: 0, "error", "no summary.json"),  # returned 0 but wrote nothing
        (_writes_summary(1), "error", "exit 1"),
    ],
)
def test_kind_outcomes(tmp_path, monkeypatch, capsys, run, status, reason):
    _replace_run(monkeypatch, "speed", run)
    out = tmp_path / "r1-1-A"
    outcome = cli.run_kind(["speed", "--fake", "--out", str(out)], out)
    assert outcome.status == status
    assert outcome.started <= outcome.finished and outcome.started[10] == "T"
    failed = out / "failed.json"
    if status == "ok":
        assert outcome.reason is None and not failed.exists()
        assert capsys.readouterr().err == ""
        return
    assert reason in outcome.reason and "\n" not in outcome.reason
    assert json.loads(failed.read_text()) == {
        "reason": status,
        "message": outcome.reason,
        "started": outcome.started,
        "finished": outcome.finished,
    }
    assert f"ttiom-eval: error: {outcome.reason}" in capsys.readouterr().err


def test_kind_usage_error_is_an_error(tmp_path):
    out = tmp_path / "x"
    outcome = cli.run_kind(["speed", "--out", str(out), "--runs", "0"], out)
    assert (outcome.status, outcome.reason) == ("error", "usage error (exit 2)")
    assert json.loads((out / "failed.json").read_text())["reason"] == "error"


# --- the plan and its argvs


def _plan(tmp_path, *argv) -> list:
    from ttiom.eval import abba

    return abba.plan(cli.parser().parse_args(["abba", *argv]), tmp_path)


def test_plan_runs_a_b_b_a_per_round(tmp_path):
    p = _plan(tmp_path, "--kind", "speed", "--rounds", "2")
    assert [r.name for r in p] == [
        "r1-1-A", "r1-2-B", "r1-3-B", "r1-4-A", "r2-1-A", "r2-2-B", "r2-3-B", "r2-4-A",
    ]  # fmt: skip
    assert [(r.round, r.slot, r.arm) for r in p[:4]] == [(1, 1, "A"), (1, 2, "B"), (1, 3, "B"), (1, 4, "A")]
    assert all(r.argv[:5] == ["speed", "--out", str(tmp_path / r.name), "--cold", "--runs"] for r in p)
    assert len(_plan(tmp_path, "--kind", "speed")) == 8  # default 2 rounds


def test_plan_argvs_of_each_arm(tmp_path):
    common = ["--kind", "speed", "--rounds", "1", "--set", "x.common=1", "--engine", "/e", "--model-dir", "/m"]
    arms = ["--a", "a.k=1", "--b", "b.k=2", "--b", "b.j=3", "--a-engine", "/ea", "--b-model-dir", "/mb"]
    a, b, _, _ = _plan(tmp_path, *common, *arms, "--cap-gib", "64", "--cores", "8", "--timeout", "99", "--fake")
    assert a.argv == [
        "speed", "--out", str(tmp_path / "r1-1-A"), "--cold", "--runs", "1",
        "--cap-gib", "64", "--cores", "8", "--timeout", "99", "--fake",
        "--engine", "/ea", "--model-dir", "/m", "--set", "x.common=1", "--set", "a.k=1",
    ]  # fmt: skip
    assert b.argv[b.argv.index("--fake") + 1 :] == [
        "--engine", "/e", "--model-dir", "/mb", "--set", "x.common=1", "--set", "b.k=2", "--set", "b.j=3",
    ]  # fmt: skip
    # without the options, none is passed but --cores; the kinds' own --timeout default applies
    [a, *_] = _plan(tmp_path, "--kind", "speed", "--rounds", "1")
    assert a.argv[6:] == ["--cores", "16"]
    assert cli.parser().parse_args(a.argv).timeout == cli.COMMANDS["speed"].timeout_s


def test_plan_arm_args_go_last_and_only_on_their_arm(tmp_path):
    p = _plan(tmp_path, "--kind", "speed", "--set", "x=1", "--b", "b.k=2", "--b-arg=--cache-mark=2000", "--a-arg=-v")
    for r in p:
        if r.arm == "B":
            assert r.argv[-3:] == ["--set", "b.k=2", "--cache-mark=2000"]
            assert cli.parser().parse_args(r.argv).cache_mark == 2000
        else:
            assert r.argv[-1] == "-v" and "--cache-mark=2000" not in r.argv


@pytest.mark.parametrize(
    ("kind", "option"),
    [("speed", ["--runs", "1"]), ("batch-speed", ["--sessions", "32"]), ("quality", ["--configs", "default"])],
)
def test_plan_kind_options(tmp_path, kind, option):
    [a, *_] = _plan(tmp_path, "--kind", kind, "--rounds", "1")
    assert a.argv[:6] == [kind, "--out", str(tmp_path / "r1-1-A"), "--cold", *option]
    cli.parser().parse_args(a.argv)  # a valid argv of its kind


@pytest.mark.parametrize(
    "argv",
    [
        ["--kind", "speed", "--rounds", "0"],
        ["--kind", "speed", "--a", "novalue"],
        ["--kind", "speed", "--b", "novalue"],
        ["--kind", "repro"],
        [],
    ],
)
def test_usage_errors(argv):
    assert cli.main(["abba", *argv]) == 2


# --- the statistics on given values


def _round(kind_metric: str, a1, b1, b2, a2) -> dict:
    return {1: {kind_metric: a1}, 2: {kind_metric: b1}, 3: {kind_metric: b2}, 4: {kind_metric: a2}}


def _stats(kind: str, metric: str, rounds: list[tuple]) -> dict:
    from ttiom.eval import abba

    rows = [_round(metric, *r) for r in rounds]
    return abba.statistics(kind, [{s: {metric: m[metric]} for s, m in r.items()} for r in rows])[metric]


def test_statistic_worked_example():
    s = _stats("speed", "decode_tok_s_median", [(10.0, 10.6, 10.5, 10.2)])
    assert s["direction"] == 1
    assert s["ratios"] == [pytest.approx(21.1 / 20.2)]
    assert s["gain"] == pytest.approx(0.0446, abs=5e-4)
    assert s["noise"] == pytest.approx(0.0198, abs=5e-4)
    assert s["noise"] == pytest.approx(0.2 / 10.1)  # arm A's, larger than B's 0.1 / 10.55
    assert s["beyond_noise"] is True


def test_statistic_median_of_two_rounds():
    # A = 1, 1; B = 1.02, 1.02 → r 1.02; B = 1.06, 1.06 → r 1.06: the median of two is their mean
    s = _stats("speed", "prefill_tok_s", [(1.0, 1.02, 1.02, 1.0), (2.0, 2.12, 2.12, 2.0)])
    assert s["ratios"] == [pytest.approx(1.02), pytest.approx(1.06)]
    assert s["gain"] == pytest.approx(0.04, abs=1e-9)
    assert s["noise"] == 0.0 and s["beyond_noise"] is True


def test_statistic_lower_is_better_for_kl():
    s = _stats("quality", "kl", [(0.080, 0.078, 0.079, 0.082)])
    assert s["direction"] == -1
    assert s["ratios"] == [pytest.approx(0.162 / 0.157)]
    assert s["gain"] == pytest.approx(0.0318, abs=5e-4)


def test_statistic_none_metric_is_null():
    s = _stats("speed", "decode_tok_s_median", [(10.0, None, 10.5, 10.2)])
    assert (s["gain"], s["noise"], s["beyond_noise"]) == (None, None, None)


def test_statistics_only_over_complete_rounds():
    from ttiom.eval import abba

    full = {s: {"decode_tok_s_median": 10.0, "prefill_tok_s": 100.0} for s in (1, 2, 3, 4)}
    part = {1: full[1], 2: full[2]}
    stats = abba.statistics("speed", [full, part])
    assert list(stats) == ["decode_tok_s_median", "prefill_tok_s"]
    assert stats["prefill_tok_s"]["ratios"] == [1.0] and stats["prefill_tok_s"]["gain"] == 0.0
    none = abba.statistics("speed", [part])["prefill_tok_s"]
    assert (none["ratios"], none["gain"], none["noise"], none["beyond_noise"]) == ([], None, None, None)


def test_metrics_from_a_kind_summary():
    from ttiom.eval import abba

    batch = {"configs": [{"name": "sessions-32", "results": {"aggregate_tok_s": 7.5}}]}
    assert abba.metrics("batch-speed", batch) == {"aggregate_tok_s": 7.5}
    quality = {"configs": [{"name": "default", "results": {"kl": 0.08, "top1": 0.9}}]}
    assert abba.metrics("quality", quality) == {"kl": 0.08, "top1": 0.9}
    assert abba.metrics("speed", {"configs": []}) == {"decode_tok_s_median": None, "prefill_tok_s": None}


# --- end to end --fake


def _abba(engine_bin, tmp_path, monkeypatch, *extra) -> tuple[int, object]:
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    out = tmp_path / "out"
    argv = ["abba", "--kind", "speed", "--rounds", "1", "--fake", "--cap-gib", "1", "--engine", str(engine_bin)]
    return cli.main([*argv, "--out", str(out), "--timeout", "30", *extra]), out


def _history(tmp_path) -> list[dict]:
    path = tmp_path / "data" / "eval" / "history.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_abba_speed_end_to_end(engine_bin, tmp_path, monkeypatch, quiet_machine, fake_systemd):
    from ttiom.eval import abba, telemetry

    code, out = _abba(engine_bin, tmp_path, monkeypatch, "--b", "host.decode_spin_us=5000")
    assert code == 0
    names = ["r1-1-A", "r1-2-B", "r1-3-B", "r1-4-A"]
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == sorted(names)
    for name in names:
        kind = json.loads((out / name / "summary.json").read_text())
        assert kind["kind"] == "speed" and kind["out"] == str(out / name)
        [config] = kind["configs"]
        assert config["machine"]["start"]["cold"] is True
        assert (config["config"]["host.decode_spin_us"] == 5000) == name.endswith("B")  # the arm's key reached it
    summary = json.loads((out / "summary.json").read_text())
    assert summary["kind"] == "abba" and summary["ttiom_commit"] is not None
    assert summary["abba"]["kind"] == "speed" and summary["abba"]["rounds"] == 1
    assert summary["abba"]["arms"]["B"]["keys"] == ["host.decode_spin_us=5000"]
    runs = summary["runs"]
    assert [(r["round"], r["slot"], r["arm"], r["status"]) for r in runs] == [
        (1, 1, "A", "ok"), (1, 2, "B", "ok"), (1, 3, "B", "ok"), (1, 4, "A", "ok"),
    ]  # fmt: skip
    for r in runs:
        assert r["reason"] is None and r["out"] == str(out / f"r{r['round']}-{r['slot']}-{r['arm']}")
        assert set(r["metrics"]) == {"decode_tok_s_median", "prefill_tok_s"}
        assert all(v > 0 for v in r["metrics"].values())
        assert list(r["telemetry"]) == list(telemetry.FIELDS)
        assert r["memory"]["cap_bytes"] == 2**30 and r["memory"]["oom_killed"] is False
        assert {"start", "end"} <= set(r["machine"])
    st = summary["statistics"]
    assert list(st) == ["decode_tok_s_median", "prefill_tok_s"]
    for s in st.values():
        assert len(s["ratios"]) == 1 and s["gain"] == pytest.approx(s["ratios"][0] - 1)
        assert s["noise"] >= 0 and s["beyond_noise"] == (abs(s["gain"]) > s["noise"])
    md = (out / "summary.md").read_text().splitlines()
    head = next(i for i, line in enumerate(md) if line.startswith("| round | slot | arm |"))
    assert [line.split(" | ")[3] for line in md[head + 2 : head + 6]] == names
    assert "| decode_tok_s_median | prefill_tok_s | Hot | Host Cache | Offline |" in md[head]
    assert md[head + 2 : head + 6] == abba._runs_table("speed", runs)[2:]
    stat = next(i for i, line in enumerate(md) if line.startswith("| metric | direction |"))
    assert [line.split(" | ")[0] for line in md[stat + 2 : stat + 4]] == ["| decode_tok_s_median", "| prefill_tok_s"]
    assert any(line.startswith("- arm B: ") and "host.decode_spin_us=5000" in line for line in md)
    history = _history(tmp_path)
    assert [h["kind"] for h in history] == ["speed"] * 4 + ["abba"]
    assert [(h["engines"], h["fake"]) for h in history] == [(1, True)] * 4 + [(4, True)]
    assert all(isinstance(h["wall_s"], int) and h["wall_s"] >= 0 for h in history)
    assert set(history[-1]["headline"]) == {"decode_tok_s_median", "prefill_tok_s"}
    assert set(history[-1]["headline"]["prefill_tok_s"]) == {"gain", "noise", "beyond_noise"}


def test_abba_speed_with_a_protocol_1_build_as_a(engine_bin, tmp_path, monkeypatch, quiet_machine, fake_systemd):
    """The pre-Epic build (98dea9f) speaks protocol 1 and reports none of the telemetry counters: A on a stub like it,
    B on build/ttiom --fake-backend, completes a round."""
    from ttiom.eval import abba

    old = write_stub(tmp_path / "v1-engine", SPEED, head=OLD_V1_HEAD)
    code, out = _abba(engine_bin, tmp_path, monkeypatch, "--a-engine", str(old))
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["abba"]["arms"]["A"]["engine"] == str(old)
    assert summary["abba"]["arms"]["B"]["engine"] == str(engine_bin)
    runs = summary["runs"]
    assert [(r["arm"], r["status"]) for r in runs] == [("A", "ok"), ("B", "ok"), ("B", "ok"), ("A", "ok")]
    for r in runs:
        assert all(v > 0 for v in r["metrics"].values())
        assert (r["telemetry"]["decode_host_rate"] is None) == (r["arm"] == "A")
    assert all(len(s["ratios"]) == 1 for s in summary["statistics"].values())
    first = abba._runs_table("speed", runs)[2]  # r1-1-A: its Host Cache and Offline columns n/a
    assert first.startswith("| 1 | 1 | A |") and "n/a" in first and first in (out / "summary.md").read_text()


def test_abba_stops_at_a_failed_run(engine_bin, tmp_path, monkeypatch, capsys, quiet_machine, fake_systemd):
    calls = []
    speed_run = cli.COMMANDS["speed"].run

    def third_is_oom_killed(args):
        calls.append(args.out)
        if len(calls) == 3:
            raise scope.OomKilled("default", "u", {"cap_bytes": None})
        return speed_run(args)

    _replace_run(monkeypatch, "speed", third_is_oom_killed)
    code, out = _abba(engine_bin, tmp_path, monkeypatch)
    assert code == 1 and len(calls) == 3
    assert not (out / "r1-4-A").exists()
    summary = json.loads((out / "summary.json").read_text())
    runs = summary["runs"]
    assert [r["status"] for r in runs] == ["ok", "ok", "oom_killed"]
    assert "OOM-killed in u.scope" in runs[2]["reason"] and runs[2]["metrics"] is None
    assert json.loads((out / "r1-3-B" / "failed.json").read_text())["reason"] == "oom_killed"
    for s in summary["statistics"].values():
        assert (s["ratios"], s["gain"], s["noise"], s["beyond_noise"]) == ([], None, None, None)
    md = (out / "summary.md").read_text()
    assert "| oom_killed: engine run default: OOM-killed in u.scope |" in md
    assert [h["kind"] for h in _history(tmp_path)] == ["speed", "speed"]  # no abba line
