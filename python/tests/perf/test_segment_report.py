# SPDX-License-Identifier: Apache-2.0
"""segment_report on a hand-written run directory (data/segment_profile; its profiler-off twin: segment_profile_off).

The fixture: segments A_0 (3 ops), B_0 (2), A_1 (2, not selected) and H (2); one warm-up read, 2 steps, then 3 replays
each of A_0, B_0 and H. Its report has tt-metal's real header (cpp_device_perf_report.csv of a segment_profile run).
Every expected value below is worked out by hand from the numbers in the fixture; ns in the report, µs in the tables.
"""

import csv
import json
import shutil
from pathlib import Path

import pytest

from ttiom.perf import segment_report as sr

DATA = Path(__file__).parent / "data"


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    shutil.copytree(DATA / "segment_profile", tmp_path / "run")
    return tmp_path / "run"


def ops_by(rows, mode):
    return {(r.segment.name, r.idx): r for r in rows if r.mode == mode}


def test_every_program_of_a_measured_phase_is_attributed(run_dir):
    run = sr.load_run(run_dir)
    # 2 steps × 9 ops, 3 replays × (3 + 2 + 2) ops; the warm-up reads' 1 + 1 + 9 rows are not measured.
    assert len(run.instances) == 18 + 21
    a0_step1 = sorted(
        (i for i in run.instances if i.mode == "step" and i.rep == 1 and i.segment == "A_0"), key=lambda i: i.idx
    )
    assert [(i.idx, i.call, i.op, i.device_ns) for i in a0_step1] == [
        (0, 101, "MatmulDeviceOperation", 1200),
        (1, 102, "LayerNormDeviceOperation", 2200),
        (2, 103, "BinaryNgDeviceOperation", 3000),
    ]
    assert sorted({i.rep for i in run.instances if i.mode == "replay" and i.segment == "H"}) == [0, 1, 2]


def test_replay_medians_inner_gaps_and_shares_of_the_segment(run_dir):
    ops = ops_by(sr.op_rows(sr.load_run(run_dir), {}, {}), "replay")
    # A_0 devices (1000, 1000, 1100), (2000, 2100, 2000), (3000, 3100, 2900); inner gaps (100, 200, 100) and
    # (100, 100, 400).
    assert ops[("A_0", 0)].device_us == pytest.approx(1.0)
    assert ops[("A_0", 0)].gap_us is None  # a replay's first op: its gap is the previous replay's launch and Finish
    assert ops[("A_0", 1)].device_us == pytest.approx(2.0)
    assert ops[("A_0", 1)].gap_us == pytest.approx(0.1)
    assert ops[("A_0", 2)].device_us == pytest.approx(3.0)
    assert ops[("A_0", 2)].gap_us == pytest.approx(0.1)
    # Segment total 1.0 + 2.1 + 3.1 = 6.2.
    assert ops[("A_0", 0)].share == pytest.approx(1.0 / 6.2)
    assert ops[("A_0", 1)].share == pytest.approx(2.1 / 6.2)
    assert ops[("A_0", 2)].share == pytest.approx(0.5)
    # H: 4.0, then 6.0 + 0.2; total 10.2.
    assert ops[("H", 1)].share == pytest.approx(6.2 / 10.2)


def test_step_medians_gaps_before_segments_and_shares_of_the_step(run_dir):
    ops = ops_by(sr.op_rows(sr.load_run(run_dir), {}, {}), "step")
    assert ops[("A_0", 0)].device_us == pytest.approx(1.1)  # (1000, 1200)
    assert ops[("A_0", 0)].gap_us is None  # the read's first program
    assert ops[("A_0", 1)].gap_us == pytest.approx(0.2)  # (100, 300)
    assert ops[("B_0", 0)].gap_us == pytest.approx(6.0)  # the host gap before B_0: (5000, 7000)
    assert ops[("H", 0)].gap_us == pytest.approx(8.0)  # (7000, 9000)
    assert ops[("H", 1)].device_us == pytest.approx(6.2)  # (6000, 6400)
    # The step: Σ device 20.8 + Σ gaps 17.9 = 38.7.
    assert ops[("H", 0)].share == pytest.approx(12.0 / 38.7)
    assert ops[("A_0", 0)].share == pytest.approx(1.1 / 38.7)
    assert sum(r.share for r in ops.values()) == pytest.approx(1.0)


def test_segment_totals_walls_and_baseline(run_dir):
    run = sr.load_run(run_dir)
    segs = sr.segment_rows(run, sr.op_rows(run, {}, {}), sr.load_run(DATA / "segment_profile_off"))
    replay = {r.segment.name: r for r in segs if r.mode == "replay"}
    a0 = replay["A_0"]
    assert (a0.ops, a0.device_us, a0.gap_us, a0.gap_before_us) == (3, pytest.approx(6.0), pytest.approx(0.2), None)
    assert (a0.wall_us, a0.wall_best_us) == (pytest.approx(6.8), pytest.approx(6.5))  # walls 7.0, 6.5, 6.8 µs
    assert (a0.base_wall_us, a0.base_wall_best_us) == (pytest.approx(5.8), pytest.approx(5.5))  # off: 6.0, 5.5, 5.8
    b0 = replay["B_0"]
    assert (b0.device_us, b0.gap_us, b0.wall_us, b0.wall_best_us) == (
        pytest.approx(1.2),
        pytest.approx(0.05),
        pytest.approx(1.6),
        pytest.approx(1.5),
    )
    assert (b0.base_wall_us, b0.base_wall_best_us) == (pytest.approx(1.2), pytest.approx(1.1))
    assert replay["H"].base_wall_us == pytest.approx(9.9)
    # Shares among the replayed segments: 6.2, 1.25, 10.2 of 17.65.
    assert a0.share == pytest.approx(6.2 / 17.65)
    step = {r.segment.name: r for r in segs if r.mode == "step"}
    assert (step["B_0"].device_us, step["B_0"].gap_us, step["B_0"].gap_before_us) == (
        pytest.approx(1.3),
        pytest.approx(0.1),
        pytest.approx(6.0),
    )
    assert step["A_0"].gap_before_us is None
    assert step["H"].share == pytest.approx(18.5 / 38.7)  # 10.2 + 0.3 + 8.0


def test_class_totals_and_the_whole_step(run_dir):
    run = sr.load_run(run_dir)
    t = sr.totals(run, sr.segment_rows(run, sr.op_rows(run, {}, {}), None))
    assert t.per_class[("replay", "A")] == (1, pytest.approx(6.0), pytest.approx(0.2))
    assert t.per_class[("replay", "B")] == (1, pytest.approx(1.2), pytest.approx(0.05))
    assert t.per_class[("replay", "H")] == (1, pytest.approx(10.0), pytest.approx(0.2))
    # Step mode: A_0 and A_1 (device 6.2 + 3.1; gaps 0.3 + 0.2 + 3.0 before A_1).
    assert t.per_class[("step", "A")] == (2, pytest.approx(9.3), pytest.approx(3.5))
    # From the replays: A_0 6.2 + B_0 1.25 + H 10.2, and A_1 (not replayed) scaled from A_0, the same class and the
    # window kind: 6.2.
    assert t.step_us == pytest.approx(23.85)
    assert t.step_scaled
    assert t.step_mode_us == pytest.approx(38.7)
    assert t.step_wall_ms == (pytest.approx(0.045), pytest.approx(0.04))


def test_attrs_and_stages_from_tracy(run_dir):
    attrs = sr.read_op_attrs(run_dir / sr.TRACY_OPS)
    assert attrs[101] == (
        "in 1x1x32x5120 BFLOAT16 TILE DRAM/INTERLEAVED; out 1x1x32x1024 BFLOAT8_B TILE L1/WIDTH_SHARDED; "
        "math_fidelity=HiFi2"
    )
    assert attrs[103] == "cached: shapes of call 101"  # a cached op: its op_hash's first message is call 101
    assert attrs[102].endswith("; compute_kernel_config=x; output_mem_config=L1")
    assert 201 not in attrs  # its op_hash has no message with the JSON
    stages = sr.read_stages(run_dir / sr.HOST_ZONES)
    assert stages == {101: "hc_attn", 102: "attention", 201: "router"}  # 103 runs on another thread


def _full_op(call: int, rows: int) -> str:
    data = {
        "global_call_count": call,
        "op_code": "BinaryNgDeviceOperation",
        "input_tensors": [
            {
                "storage_type": {
                    "device_id": 0,
                    "memory_config": {"buffer_type": "DRAM", "memory_layout": "INTERLEAVED"},
                },
                "shape": {"W": "1[1]", "Z": "1[1]", "Y": f"{rows}[{rows}]", "X": "20480[20480]"},
                "layout": "TILE",
                "dtype": "FLOAT32",
            }
        ],
        "device_id": 0,
        "op_hash": 77,
    }
    return f'`TT_DNN_DEVICE_OP: "BinaryNgDeviceOperation", 77, 0, false, {call} ->\n{json.dumps(data, indent=4)}`;100\n'


def test_attrs_of_calls_sharing_an_op_hash(tmp_path):
    # Two full messages with one op_hash and two shapes (the chunk's and the decode's), then a cached one.
    path = tmp_path / sr.TRACY_OPS
    path.write_text(
        "MessageName;total_ns\n"
        + _full_op(7, 2048)
        + _full_op(9, 32)
        + '`TT_DNN_DEVICE_OP: "BinaryNgDeviceOperation", 77, 0, true, 11`;100\n'
    )
    assert sr.read_op_attrs(path) == {
        7: "in 1x1x2048x20480 FLOAT32 TILE DRAM/INTERLEAVED",
        9: "in 1x1x32x20480 FLOAT32 TILE DRAM/INTERLEAVED",
        11: "cached: shapes of call 7",
    }


def test_cli_writes_both_tables(run_dir, capsys):
    assert sr.main([str(run_dir), "--baseline", str(DATA / "segment_profile_off")]) == 0
    with (run_dir / "ops.csv").open() as f:
        ops = list(csv.DictReader(f))
    assert list(ops[0]) == sr.OPS_COLUMNS
    a0 = next(r for r in ops if r["mode"] == "replay" and r["segment"] == "A_0" and r["idx"] == "0")
    assert (a0["op"], a0["stage"], a0["layer_kind"], a0["device_us"], a0["gap_us"]) == (
        "MatmulDeviceOperation",
        "hc_attn",
        "window",
        "1.000",
        "",
    )
    with (run_dir / "segments.csv").open() as f:
        segs = list(csv.DictReader(f))
    h = next(r for r in segs if r["mode"] == "replay" and r["segment"] == "H")
    assert (h["wall_us"], h["wall_best_us"], h["base_wall_us"], h["base_wall_best_us"]) == (
        "11.0",
        "10.5",
        "9.9",
        "9.5",
    )
    out = capsys.readouterr().out
    assert "whole step from replays: 0.024 ms (scaled per layer kind from the selection)" in out
    assert "baseline step wall: median 0.033 ms, best 0.030 ms" in out


def test_top_caps_each_printed_table(run_dir, capsys):
    assert sr.main([str(run_dir), "--top", "2"]) == 0
    out = capsys.readouterr().out
    section = out.split("ops, step mode")[1].split("\n\n")[0].splitlines()
    assert len(section) == 1 + 1 + 2  # title, header, 2 rows
    # Sorted by share: H's first op (12.0 of 38.7), then one of 6.5 (B_0's first, H's second); A_1's 4.1 is cut.
    assert section[2].split()[1:5] == ["H", "40", "head", "0"]
    assert section[3].split()[1] in ("B_0", "H")


def test_unmatched_programs_fail_naming_them(run_dir, capsys):
    data = json.loads((run_dir / "segments.json").read_text())
    step0 = next(p for p in data["phases"] if p["name"] == "step 0")
    step0["sessions"].remove([1, 2])  # B_0's session of step 0: its 2 programs match nothing
    (run_dir / "segments.json").write_text(json.dumps(data))
    with pytest.raises(sr.ReportError, match="2 unmatched programs") as e:
        sr.load_run(run_dir)
    assert "MatmulDeviceOperation call 201 trace 1 session 2" in str(e.value)
    assert sr.main([str(run_dir)]) == 1
    assert "unmatched" in capsys.readouterr().err


def test_host_overhead_and_the_wall_check(run_dir, capsys):
    run = sr.load_run(run_dir)
    segs = sr.segment_rows(run, sr.op_rows(run, {}, {}), None)
    replay = {r.segment.name: r for r in segs if r.mode == "replay"}
    # Median wall − Σ device − Σ gap: A_0 6.8 − 6.2, B_0 1.6 − 1.25, H 11.0 − 10.2.
    assert replay["A_0"].host_us == pytest.approx(0.6)
    assert replay["B_0"].host_us == pytest.approx(0.35)
    assert replay["H"].host_us == pytest.approx(0.8)
    assert [r.host_us for r in segs if r.mode == "step"] == [None] * 4
    overheads, off = sr.wall_check(segs)
    assert sorted(overheads) == [pytest.approx(0.35), pytest.approx(0.6), pytest.approx(0.8)]
    assert off == []
    assert sr.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert (
        "replay host overhead (median wall - Σ device - Σ gap: the trace launch and the Finish): median 0.6 µs" in out
    )
    assert "within max(10 %, 50 µs) of the wall: all 3 segments" in out


def test_the_wall_check_takes_the_larger_of_10_percent_and_50_us(run_dir, capsys):
    data = json.loads((run_dir / "segments.json").read_text())
    walls = {p["segment"]: p for p in data["phases"] if p["mode"] == "replay"}
    walls["B_0"]["wall_ms"] = [0.05235] * 3  # 52.35 − 1.25 = 51.1 µs over: more than 50 µs and than 10 %
    walls["H"]["wall_ms"] = [0.0598] * 3  # 59.8 − 10.2 = 49.6 µs: over 10 % but under 50 µs, so within
    walls["A_0"]["wall_ms"] = [0.0075] * 3  # 7.5 − 6.2 = 1.3 µs: over 10 % but under 50 µs
    (run_dir / "segments.json").write_text(json.dumps(data))
    run = sr.load_run(run_dir)
    _, off = sr.wall_check(sr.segment_rows(run, sr.op_rows(run, {}, {}), None))
    assert [r.segment.name for r in off] == ["B_0"]
    assert sr.main([str(run_dir)]) == 0
    assert "NOT within max(10 %, 50 µs) of the wall: B_0 (51.1 of 52.4 µs)" in capsys.readouterr().out
