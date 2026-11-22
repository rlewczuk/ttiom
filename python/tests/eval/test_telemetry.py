# SPDX-License-Identifier: Apache-2.0
"""ttiom.eval.telemetry on fixture finals: the recorded 64 GiB run of docs/PERF.md § Offline miss path, the same with
hand-set PHASE-COUNTERS fields, a final from before OFFLINE-MISS, and zero divisors."""

import copy

import pytest

from ttiom.eval import telemetry
from ttiom.eval.telemetry import FIELDS

ORDER = (
    "hot_rate host_rate offline_rate "
    "decode_hot_rate decode_host_rate decode_offline_rate "
    "decode_ssd_demand_bytes_per_token decode_ssd_promotion_bytes_per_token decode_ssd_prefetch_bytes_per_token "
    "decode_demand_read_ms_mean decode_demand_queue_ms_mean "
    "prefill_hot_rate prefill_host_rate prefill_offline_rate "
    "prefill_ssd_demand_bytes_per_token prefill_ssd_promotion_bytes_per_token prefill_ssd_prefetch_bytes_per_token "
    "prefill_demand_read_ms_mean prefill_demand_queue_ms_mean "
    "decode_stall_ms_per_step prefill_stall_ms"
).split()

# The final of $TTIOM_DATA_DIR/eval/offline-miss-engine-caps-64g-20261121-135530/default/events.jsonl, trimmed to the
# fields telemetry() reads.
RECORDED = {
    "type": "final",
    "prompt_tokens": 8192,
    "stats": {
        "routed_picks": 2027520,
        "hot_picks": 162353,
        "host_picks": 911569,
        "offline_picks": 953598,
        "stall_ms": 337407.7445200012,
    },
    "timings": {
        "breakdown": {
            "prefill": {
                "steps": 4,
                "stall_ms": 222745.99119,
                "demand_reads": 29001,
                "demand_queue_ms": 1800377.822566079,
                "demand_read_ms": 215786.75654460676,
            },
            "decode": {
                "steps": 256,
                "stall_ms": 114661.75333000117,
                "demand_reads": 14328,
                "demand_queue_ms": 82946.95447839331,
                "demand_read_ms": 103591.17896133102,
            },
        }
    },
}
PHASE_FIELDS = {
    "decode": {
        "routed_picks": 100000,
        "hot_picks": 20000,
        "host_picks": 50000,
        "offline_picks": 30000,
        "ssd_demand_bytes": 256 * 10**6,
        "ssd_promotion_bytes": 64 * 10**6,
        "ssd_prefetch_bytes": 32 * 10**6,
    },
    "prefill": {
        "routed_picks": 400000,
        "hot_picks": 40000,
        "host_picks": 160000,
        "offline_picks": 200000,
        "ssd_demand_bytes": 8192 * 10**6,
        "ssd_promotion_bytes": 4096 * 10**6,
        "ssd_prefetch_bytes": 0,
    },
}
PRE_OFFLINE_MISS = {
    "type": "final",
    "prompt_tokens": 8192,
    "stats": {"routed_picks": 2027520, "hot_picks": 1500000},
    "timings": {"breakdown": {"prefill": {"steps": 4, "total_ms": 60000.0}, "decode": {"steps": 256, "total_ms": 3e4}}},
}


def _with_phases() -> dict:
    f = copy.deepcopy(RECORDED)
    for phase, fields in PHASE_FIELDS.items():
        f["timings"]["breakdown"][phase].update(fields)
    return f


def test_fields_in_order():
    assert list(FIELDS) == ORDER and len(FIELDS) == 21
    for f in (RECORDED, _with_phases(), PRE_OFFLINE_MISS, {}):
        t = telemetry.telemetry(f)
        assert list(t) == ORDER
        assert all(v is None or type(v) is float for v in t.values())


def test_recorded_final():
    t = telemetry.telemetry(RECORDED)
    assert t["hot_rate"] == pytest.approx(0.08007, abs=1e-5)
    assert t["host_rate"] == pytest.approx(0.44960, abs=1e-5)
    assert t["offline_rate"] == pytest.approx(0.47033, abs=1e-5)
    assert t["decode_demand_read_ms_mean"] == pytest.approx(7.23, abs=0.005)
    assert t["decode_demand_queue_ms_mean"] == pytest.approx(5.79, abs=0.005)
    assert t["decode_stall_ms_per_step"] == pytest.approx(447.9, abs=0.05)
    assert t["prefill_demand_read_ms_mean"] == pytest.approx(215786.75654460676 / 29001, rel=1e-9)
    assert t["prefill_demand_queue_ms_mean"] == pytest.approx(1800377.822566079 / 29001, rel=1e-9)
    assert t["prefill_stall_ms"] == 222745.99119
    phase = [k for k in FIELDS if k.startswith(("decode_", "prefill_")) and k.endswith(("_rate", "_per_token"))]
    assert len(phase) == 12
    for k in phase:
        assert t[k] is None, k
        assert telemetry.fmt(k, t[k]) == "n/a"


def test_with_phase_counters():
    t = telemetry.telemetry(_with_phases())
    want = {
        "hot_rate": 162353 / 2027520,
        "host_rate": 911569 / 2027520,
        "offline_rate": 953598 / 2027520,
        "decode_hot_rate": 20000 / 100000,
        "decode_host_rate": 50000 / 100000,
        "decode_offline_rate": 30000 / 100000,
        "decode_ssd_demand_bytes_per_token": 256e6 / 256,
        "decode_ssd_promotion_bytes_per_token": 64e6 / 256,
        "decode_ssd_prefetch_bytes_per_token": 32e6 / 256,
        "decode_demand_read_ms_mean": 103591.17896133102 / 14328,
        "decode_demand_queue_ms_mean": 82946.95447839331 / 14328,
        "prefill_hot_rate": 40000 / 400000,
        "prefill_host_rate": 160000 / 400000,
        "prefill_offline_rate": 200000 / 400000,
        "prefill_ssd_demand_bytes_per_token": 8192e6 / 8192,
        "prefill_ssd_promotion_bytes_per_token": 4096e6 / 8192,
        "prefill_ssd_prefetch_bytes_per_token": 0.0,
        "prefill_demand_read_ms_mean": 215786.75654460676 / 29001,
        "prefill_demand_queue_ms_mean": 1800377.822566079 / 29001,
        "decode_stall_ms_per_step": 114661.75333000117 / 256,
        "prefill_stall_ms": 222745.99119,
    }
    assert list(want) == ORDER
    for k, v in want.items():
        assert t[k] is not None and t[k] == pytest.approx(v, rel=1e-9), k


def test_before_offline_miss():
    t = telemetry.telemetry(PRE_OFFLINE_MISS)
    assert t["hot_rate"] == pytest.approx(1500000 / 2027520, rel=1e-9)
    assert all(v is None for k, v in t.items() if k != "hot_rate")


def test_zero_divisors():
    f = _with_phases()
    bd = f["timings"]["breakdown"]
    f["stats"]["routed_picks"] = 0
    bd["decode"].update(steps=0, routed_picks=0, demand_reads=0)
    bd["prefill"].update(routed_picks=0, demand_reads=0)
    f["prompt_tokens"] = 0
    t = telemetry.telemetry(f)
    assert all(v is None for k, v in t.items() if k != "prefill_stall_ms")
    assert t["prefill_stall_ms"] == 222745.99119


def test_median():
    rows = [dict.fromkeys(FIELDS, 1.0), dict.fromkeys(FIELDS, 3.0), dict.fromkeys(FIELDS, 8.0)]
    rows[1]["host_rate"] = None
    m = telemetry.median(rows)
    assert list(m) == ORDER
    assert m["host_rate"] is None
    assert all(v == 3.0 for k, v in m.items() if k != "host_rate")
    assert telemetry.median(rows[:1]) == {**rows[0]}
    assert telemetry.median([dict.fromkeys(FIELDS, 1.0), dict.fromkeys(FIELDS, 2.0)])["hot_rate"] == 1.5


def test_pooled_rates_from_summed_picks():
    a, b = _with_phases(), _with_phases()
    a["stats"].update(routed_picks=100, hot_picks=10, host_picks=40, offline_picks=50)
    b["stats"].update(routed_picks=1000, hot_picks=500, host_picks=300, offline_picks=200)
    b["timings"]["breakdown"]["decode"].update(
        routed_picks=300000, hot_picks=150000, host_picks=0, offline_picks=150000
    )
    b["timings"]["breakdown"]["decode"]["demand_read_ms"] = 3 * 103591.17896133102
    p = telemetry.pooled([a, b])
    assert list(p) == ORDER
    assert p["hot_rate"] == pytest.approx(510 / 1100, rel=1e-12)
    assert telemetry.median([telemetry.telemetry(a), telemetry.telemetry(b)])["hot_rate"] == pytest.approx(0.3)
    assert p["host_rate"] == pytest.approx(340 / 1100, rel=1e-12)
    assert p["offline_rate"] == pytest.approx(250 / 1100, rel=1e-12)
    assert p["decode_hot_rate"] == pytest.approx(170000 / 400000, rel=1e-12)
    assert p["decode_host_rate"] == pytest.approx(50000 / 400000, rel=1e-12)
    assert p["prefill_hot_rate"] == pytest.approx(0.1, rel=1e-12)
    # every other field the median of the per-final values
    assert p["decode_demand_read_ms_mean"] == pytest.approx(2 * 103591.17896133102 / 14328, rel=1e-12)
    assert p["decode_stall_ms_per_step"] == pytest.approx(114661.75333000117 / 256, rel=1e-12)


def test_pooled_none_and_zero():
    t = telemetry.pooled([RECORDED, PRE_OFFLINE_MISS])
    assert t["hot_rate"] == pytest.approx((162353 + 1500000) / (2 * 2027520), rel=1e-12)
    assert t["host_rate"] is None and t["decode_hot_rate"] is None and t["decode_stall_ms_per_step"] is None
    zero = copy.deepcopy(PRE_OFFLINE_MISS)
    zero["stats"].update(routed_picks=0, hot_picks=0)
    assert telemetry.pooled([zero, zero])["hot_rate"] is None


def test_fmt():
    assert telemetry.fmt("hot_rate", 0.0800747) == "8.0%"
    assert telemetry.fmt("decode_offline_rate", 1.0) == "100.0%"
    assert telemetry.fmt("decode_ssd_demand_bytes_per_token", 534.2e6) == "534.2 MB"
    assert telemetry.fmt("prefill_ssd_prefetch_bytes_per_token", 0.0) == "0.0 MB"
    assert telemetry.fmt("decode_demand_read_ms_mean", 7.22998) == "7.23 ms"
    assert telemetry.fmt("prefill_stall_ms", 222745.99119) == "222745.99 ms"
    assert telemetry.fmt("decode_stall_ms_per_step", None) == "n/a"
    with pytest.raises(ValueError, match="hot_share"):
        telemetry.fmt("hot_share", 0.5)


def test_table():
    a, b = telemetry.telemetry(RECORDED), telemetry.telemetry(PRE_OFFLINE_MISS)
    lines = telemetry.table([("run 1", a), ("median", b)])
    assert lines[:2] == ["| field | run 1 | median |", "|---|---|---|"]
    assert len(lines) == 2 + 21
    assert [line.split(" | ")[0][2:] for line in lines[2:]] == ORDER
    assert lines[2] == "| hot_rate | 8.0% | 74.0% |"
    assert "| decode_demand_read_ms_mean | 7.23 ms | n/a |" in lines
    assert "| decode_hot_rate | n/a | n/a |" in lines
