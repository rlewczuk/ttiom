# SPDX-License-Identifier: Apache-2.0
"""scripts/overlap-gap's summary (ttiom.eval.gap) on a hand-written trace and stderr, gaps computed by hand."""

import json
import struct

import pytest

from ttiom.eval import gap
from ttiom.ref import traces

LAYERS = 40


def _step(phase: int, layer: int, tokens: int, cpu_ms: float, layer_ms: float) -> bytes:
    k = 1
    n = tokens * k
    size = (40 + 6 * n + 7) // 8 * 8
    bits = [struct.unpack("<I", struct.pack("<f", v))[0] for v in (cpu_ms, 0.0, layer_ms)]
    fixed = traces._STEP_FIXED.pack(size, traces.STEP_TYPE, phase, 2, 0, 1, tokens, layer, k, *bits)
    return fixed + bytes(size - 40)


def _write_trace(path, steps) -> None:
    header = traces._FILE_HEADER.pack(traces.MAGIC, 1, 0, 128, 0, LAYERS, 384, 0, b"m", b"test")
    path.write_bytes(header + b"".join(steps))


@pytest.fixture
def runs(tmp_path):
    # Reference: A_L = 5 + L/10, B_L = 1.
    ref = tmp_path / "ref"
    (ref / "default").mkdir(parents=True)
    a = [5 + layer / 10 for layer in range(LAYERS)]
    layers = {"phase": "decode", "steps": 2, "a_ms": a, "b_ms": [1.0] * LAYERS, "h_ms": 3.0}
    prefill = dict(layers, phase="prefill", a_ms=[99.0] * LAYERS)
    (ref / "default" / "engine.stderr.jsonl").write_text(
        "\n".join(json.dumps({"type": "diag", "id": "x", "perf_layers": p}) for p in (prefill, layers)) + "\nnot json\n"
    )
    # Normal run: two decode steps; step 1 cpu 0.5 (B wins), step 2 cpu 2.0 (Cold wins); a prefill record ignored.
    steps = [_step(traces.PREFILL, 0, 4, 9.0, 99.0)]
    for cpu, extra in ((0.5, 0.2), (2.0, 0.4)):
        for layer in range(LAYERS):
            steps.append(_step(traces.DECODE, layer, 1, cpu, a[(layer + 1) % LAYERS] + max(1.0, cpu) + extra))
    trace = tmp_path / "run.trace"
    _write_trace(trace, steps)
    normal = tmp_path / "normal"
    (normal / "default").mkdir(parents=True)
    medians = {"picks": 0.1, "split": 0.15, "b_enqueued": 0.4}
    events = {"phase": "decode", "steps": 2, "layers": {}, "median": dict(medians, l3_written=None)}
    (normal / "default" / "engine.stderr.jsonl").write_text(json.dumps({"type": "diag", "perf_events": events}))
    return ref, trace, normal


def test_gap_per_layer_and_overall(runs):
    ref, trace, normal = runs
    s = gap.summarize(ref, trace, normal)
    assert len(s["layers"]) == LAYERS - 1
    for p in s["layers"]:
        assert p["steps"] == 2
        assert p["gap_ms"] == pytest.approx(0.3, abs=1e-5)  # median of 0.2 and 0.4
        assert p["b_ms"] == 1.0
    assert s["layers"][3]["a_next_ms"] == pytest.approx(5.4)
    assert s["gap_ms"] == pytest.approx(0.3, abs=1e-5)
    assert s["max_layer_gap_ms"] == pytest.approx(0.3, abs=1e-5)
    assert s["cpu_ms"] == pytest.approx(1.25)
    assert [e["event"] for e in s["events"]] == ["picks", "split", "b_enqueued"]
    assert s["events"][2]["delta_ms"] == pytest.approx(0.25)


def test_cli_text_and_json(runs, capsys):
    ref, trace, normal = runs
    assert gap.main(["--reference", str(ref), "--trace", str(trace), "--events", str(normal)]) == 0
    text = capsys.readouterr().out
    assert "median gap over all decode layer steps (L < 39): 0.300 ms" in text
    assert gap.main(["--reference", str(ref), "--trace", str(trace), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["gap_ms"] == pytest.approx(0.3, abs=1e-5)


def test_missing_reference_diag(runs, tmp_path, capsys):
    _, trace, normal = runs
    assert gap.main(["--reference", str(normal), "--trace", str(trace)]) == 2
    assert "no decode perf_layers" in capsys.readouterr().err
