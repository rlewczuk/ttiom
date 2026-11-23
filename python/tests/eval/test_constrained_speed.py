# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval constrained-speed: the figures, the criterion and the mask table on hand-made finals, then one --fake
run (build/ttiom-server for the captures, build/ttiom --fake-backend for the engines)."""

import json

import pytest

from ttiom.client import Token
from ttiom.eval import cli
from ttiom.eval.constrained_speed import criterion, mask_table, run_figures

from .conftest import ENGINE, ROOT

SERVER = ROOT / "build" / "ttiom-server"


def _final(completion=200, decode_tok_s=10.0, mask_ms=0.0, grammar_ms=0.0, finish="stop") -> dict:
    decode = {"sampling_ms": 1.5, "sync_ms": 2.5, "device_h_ms": 3.5, "steps": completion}
    return {
        "finish_reason": finish,
        "completion_tokens": completion,
        "timings": {
            "decode_tok_s": decode_tok_s,
            "mask_ms": mask_ms,
            "grammar_ms": grammar_ms,
            "breakdown": {"decode": decode, "prefill": {}, "score": {}},
        },
    }


def test_run_figures_reads_the_final_and_the_special_tokens():
    tokens = [Token(1, "a", 1.0), Token(2, "</think>", 1.0, True), Token(3, "<｜DSML｜", 1.0, True)]
    f = run_figures(_final(completion=64, decode_tok_s=9.5, mask_ms=640.0, grammar_ms=0.2), tokens)
    assert f == {
        "decode_tok_s": 9.5,
        "mask_ms": 640.0,
        "grammar_ms": 0.2,
        "sampling_ms": 1.5,
        "sync_ms": 2.5,
        "device_h_ms": 3.5,
        "completion_tokens": 64,
        "finish_reason": "stop",
        "counted": True,
        "think_end": True,
        "calls": True,
    }


def test_run_figures_counting_and_plain_text_lookalikes():
    # 63 tokens do not count; "</think>" as plain text of a non-special token is not the end of the reasoning.
    f = run_figures(_final(completion=63), [Token(1, "</think>", 1.0), Token(2, "｜DSML｜", 1.0)])
    assert (f["counted"], f["think_end"], f["calls"]) == (False, False, False)


def _runs(rates: list[float], counted: bool = True) -> list[dict]:
    return [{"decode_tok_s": r, "counted": counted} for r in rates]


def test_criterion_boundary_at_095():
    c = criterion(_runs([10.0, 10.0, 9.0, 11.0]), _runs([9.5, 9.5, 9.0, 10.0]))
    assert (c["u"], c["c"], c["ratio"], c["pass"]) == (10.0, 9.5, pytest.approx(0.95), True)
    assert c["counted"] == {"u": [4, 4], "c": [4, 4]}
    c = criterion(_runs([10.0, 10.0]), _runs([9.49, 9.49]))
    assert c["pass"] is False


def test_criterion_medians_over_counted_runs_and_two_per_side():
    # The uncounted run is left out of the median; one counted run per side is not enough.
    c = criterion(_runs([10.0, 10.0]) + _runs([1.0], counted=False), _runs([10.0, 10.0]))
    assert (c["u"], c["pass"], c["counted"]["u"]) == (10.0, True, [2, 3])
    c = criterion(_runs([10.0]) + _runs([10.0], counted=False), _runs([10.0, 10.0]))
    assert c["pass"] is False
    assert criterion([], [])["pass"] is False and criterion([], [])["ratio"] is None


def test_mask_table_per_row_and_per_step():
    finals = [_final(completion=100, mask_ms=m) for m in (100.0, 200.0, 300.0, 400.0)]
    finals.append(_final(completion=0, mask_ms=0.0))  # no token: no row
    rows = mask_table([(4, finals)])
    assert len(rows) == 1
    r = rows[0]
    assert r["k"] == 4 and r["per_row"] == [1.0, 2.0, 3.0, 4.0]
    assert r["median"] == 2.5 and r["p90"] == pytest.approx(3.7) and r["per_step"] == 10.0


# --- one --fake run


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    for path in (SERVER, ENGINE):
        if not path.is_file():
            pytest.skip(f"{path.relative_to(ROOT)} is missing: cmake --build build --target ttiom ttiom-server")
    tmp = tmp_path_factory.mktemp("constrained-speed")
    out = tmp / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        code = cli.main(["constrained-speed", "--fake", "--runs", "1", "--out", str(out)])
    assert code == 0
    return out, json.loads((out / "summary.json").read_text())


def test_fake_run_engines_phases_and_lines(fake_run):
    out, summary = fake_run
    assert summary["kind"] == "constrained-speed"
    assert [c["name"] for c in summary["configs"]] == ["sessions-1", "sessions-8", "sessions-32"]
    one = summary["configs"][0]["results"]
    for name in ("tool", "json"):
        line = json.loads((out / "capture" / f"{name}-line.json").read_text())
        assert line["type"] == "generate" and "grammar" in line and "id" not in line
        phases = one["requests"][name]["phases"]
        assert [p["phase"] for p in phases] == ["U", "C", "C", "U"]
        assert all(len(p["runs"]) == 1 for p in phases)
        for p in phases:
            constrained = p["phase"] == "C"
            assert all((r["grammar_ms"] > 0) == constrained for r in p["runs"])
    sent = [json.loads(x) for x in (out / "sessions-1" / "runs.jsonl").read_text().splitlines()]
    for name in ("tool", "json"):
        u = [r["line"] for r in sent if r["request"] == name and r["phase"] == "U"]
        c = [r["line"] for r in sent if r["request"] == name and r["phase"] == "C"]
        assert u and c and all("grammar" not in x for x in u) and all("grammar" in x for x in c)
        assert {k: v for k, v in c[0].items() if k != "grammar"} == u[-1]  # the same line but for grammar
    assert [m["k"] for m in summary["mask"]] == [1, 8, 32]
    k8 = summary["configs"][1]["results"]
    assert len(k8["c"]) == 8 and len(k8["u"]) == 8 and k8["c"][0]["seed"] == 1 and k8["c"][7]["seed"] == 8


def test_fake_run_summary_md(fake_run):
    out, _ = fake_run
    md = (out / "summary.md").read_text()
    assert md.startswith("# ttiom-eval constrained-speed")
    assert "- machine: start load1 " in md
    assert "- tool: median U " in md and "- json: median U " in md
    assert "| tool | C | 1 |" in md and "| json | U | 2 |" in md
    assert "| K | Requests | mask ms/row median | p90 | per step (K x median) |" in md
    assert "| 32 | 32 |" in md and "GRAMMAR" in md
