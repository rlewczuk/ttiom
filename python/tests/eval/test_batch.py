# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval batch-speed and batch-quality (002-ENGINE/BATCH/TESTS): the committed prompt set against spec § Prompts,
the speed arithmetic on hand-made timestamps, and both reports --fake against build/ttiom --fake-backend."""

import argparse
import hashlib
import json
import threading
import time
from collections import Counter

import pytest

from ttiom.eval import batch, prompt, telemetry
from ttiom.eval.batch import Timeline
from ttiom.eval.runs import RunError

from .conftest import BATCH_V1, BATCH_V1_TOKENS, OLD_V1_HEAD, write_stub

# --- the prompt set


def test_the_committed_file_is_the_formula():
    data = json.loads(batch.PROMPTS.read_text())
    assert data["version"] == "v1"
    assert data["sha256"] == hashlib.sha256(prompt.IDS.read_bytes()).hexdigest()
    assert batch.PROMPTS.read_text() == batch.prompts_json()
    lengths = [e["tokens"] for e in data["prompts"]]
    assert len(lengths) == 32 == len(set(lengths))
    assert (min(lengths), max(lengths), sum(lengths)) == (100, 2000, 33585)
    assert [e["start_s"] for e in data["prompts"]] == list(range(32))
    # i = 3 by hand: tokens 100 + ⌊1900 · 7 / 31⌋ = 529, offset 3063 mod 7664
    assert data["prompts"][3] == {"tokens": 529, "offset": 3063, "start_s": 3}


def test_prompts_are_bos_then_the_speed_prompt_slice():
    ps = batch.read_prompts()
    ids = prompt.read_prompt()
    assert [len(p) for p in ps] == [e["tokens"] for e in batch.entries()]
    assert ps[3] == [0, *ids[3064:3592]]
    assert all(p[0] == prompt.BOS for p in ps)


def _write(tmp_path, data) -> object:
    path = tmp_path / "batch-prompts.json"
    path.write_text(json.dumps(data))
    return path


def test_a_changed_entry_raises(tmp_path):
    data = json.loads(batch.PROMPTS.read_text())
    data["prompts"][5]["offset"] += 1
    with pytest.raises(RunError, match="formula"):
        batch.read_prompts(_write(tmp_path, data))


def test_a_changed_sha_raises(tmp_path):
    data = json.loads(batch.PROMPTS.read_text())
    data["sha256"] = "0" * 64
    with pytest.raises(RunError, match="sha256"):
        batch.read_prompts(_write(tmp_path, data))


def test_a_changed_ids_file_raises(tmp_path):
    ids = tmp_path / "ids.json"
    ids.write_bytes(prompt.IDS.read_bytes() + b"\n")
    with pytest.raises(RunError, match="sha256"):
        batch.read_prompts(ids_path=ids)


# --- the arithmetic

# A: written at 0 s, tokens at 1-5 s; B: written at 0.5 s, tokens at 2.5, 3.5, 4.5 and 6 s. W = (2.5, 5.5]: A's
# tokens at 3, 4, 5 (ms 20, 30, 40), B's at 3.5, 4.5 (ms 5, 15).
A = Timeline(0.0, [1.0, 2.0, 3.0, 4.0, 5.0], [1000, 10, 20, 30, 40], 5.5, {})
B = Timeline(0.5, [2.5, 3.5, 4.5, 6.0], [2000, 5, 15, 25], 6.5, {})


def test_window_from_the_last_first_token_to_the_first_final():
    assert batch.window([A, B]) == (2.5, 5.5)


def test_speed_figures_by_hand():
    f = batch.speed_figures([A, B], min_tokens=2)
    assert f["aggregate_tok_s"] == pytest.approx(5 / 3)
    assert f["per_session"]["window_tokens"] == [3, 2]
    assert f["per_session"]["tok_s"] == pytest.approx([1000 / 30, 1000 / 10])
    assert f["session_tok_s_median"] == pytest.approx((1000 / 30 + 100) / 2)
    # pooled ms 5, 15, 20, 30, 40: p10 = 5 + 0.4 · 10, p90 = 30 + 0.6 · 10
    assert (f["decode_ms_p10"], f["decode_ms_p50"], f["decode_ms_p90"]) == pytest.approx((9, 20, 36))
    assert f["per_session"]["ttft_ms"] == pytest.approx([1000, 2000])
    assert (f["ttft_ms_p50"], f["ttft_ms_max"]) == pytest.approx((1500, 2000))
    assert f["window_s"] == 3.0
    assert f["decode_ms_p99"] == pytest.approx(30 + 0.96 * 10)  # rank 0.99 · 4 = 3.96 of 5, 15, 20, 30, 40
    # before W's start (2.5): A's second token at 2.0 s (B's first is its prefill): its 10 ms alone
    assert f["chunk_stall_ms_p99"] == pytest.approx(10)


def test_chunk_stall_by_hand():
    # C's tokens after its first at 1.0 and 1.5 s precede W's start (2.5 s), with A's at 2.0 s: ms 100, 300 and 10;
    # p99 = 100 + 0.98 · 200. One session: no token after its first precedes its own first; none.
    c = Timeline(0.0, [0.5, 1.0, 1.5, 3.0, 4.0], [500, 100, 300, 7, 8], 6.0, {})
    assert batch.chunk_stall_ms([A, B, c], batch.window([A, B, c])) == [10, 100, 300]
    assert batch.speed_figures([A, B, c], min_tokens=2)["chunk_stall_ms_p99"] == pytest.approx(296)
    assert batch.speed_figures([A], min_tokens=2)["chunk_stall_ms_p99"] is None


def test_min_window_tokens_scale_with_tokens():
    assert batch.min_window_tokens(batch.SPEED_TOKENS) == batch.MIN_WINDOW_TOKENS == 128
    assert batch.min_window_tokens(256) == 32
    assert batch.min_window_tokens(16) == 2
    assert batch.min_window_tokens(1) == 1


def test_a_short_window_names_the_session():
    with pytest.raises(RunError, match="session 1: 2 tokens in the window, fewer than 3"):
        batch.speed_figures([A, B], min_tokens=3)
    assert batch.MIN_WINDOW_TOKENS == 128
    with pytest.raises(RunError, match="fewer than 128"):
        batch.speed_figures([A, B])


def test_hot_share():
    s = [{"stats": {"hot_picks": 3, "routed_picks": 4}}, {"stats": {"hot_picks": 1, "routed_picks": 12}}]
    assert batch.hot_share(s) == 4 / 16
    assert batch.hot_share([{"stats": {"hot_picks": 0, "routed_picks": 0}}]) is None


def _final(prompt_tokens, ssd, steps, demand, stream, offline, total_ms, other_ms):
    """A final with the fields stream_figures reads: `ssd` the stats' bytes per class, the rest decode's."""
    decode = {
        "steps": steps,
        "demand_bytes": demand,
        "stream_bytes": stream,
        "demand_offline_bytes": offline,
        "total_ms": total_ms,
        "other_ms": other_ms,
    }
    stats = {f"ssd_{c}_bytes": ssd.get(c, 0) for c in batch.SSD_CLASSES}
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": steps,
        "stats": stats,
        "timings": {"breakdown": {"decode": decode}},
    }


def test_stream_figures_by_hand():
    # Two Sessions in shared 32-row steps: each final counts the steps' bytes whole and its ssd_* engine-wide.
    a = _final(10, {"demand": 900, "prefetch": 100}, 4, 4000, 400, 3000, 1200.0, 400.0)
    b = _final(30, {"demand": 600}, 2, 2000, 0, 2000, 900.0, 100.0)
    f = batch.stream_figures([a, b], rate_bps=1000.0)
    assert f["ssd_bytes_per_token"] == 1000 / (10 + 4 + 30 + 2)  # the longest-lived request's bytes, every token
    assert f["decode_demand_bytes_per_step"] == (3600 + 2000) / 6
    assert f["demand_ratio"] == pytest.approx(5600 / 5000)
    # (1200 − 400) / 4 = 200 and (900 − 100) / 2 = 400 ms a step; 900 and 1000 B a step at 1000 B/s: 950 ms
    assert f["step_time_ratio"] == pytest.approx(300 / 950)
    none = batch.stream_figures([_final(5, {}, 3, 0, 0, 0, 3.0, 3.0)], rate_bps=None)  # the fake's finals
    assert none == {
        "ssd_bytes_per_token": 0.0,
        "decode_demand_bytes_per_step": 0.0,
        "demand_ratio": None,
        "step_time_ratio": None,
    }


def test_stream_figures_count_cache_bytes_and_finals_without_them():
    # SSD-READS' Prompt Cache reads count with the expert reads; a final from before them has no ssd_cache_bytes.
    a = _final(10, {"demand": 900, "cache": 500}, 4, 4000, 400, 3000, 1200.0, 400.0)
    assert batch.stream_figures([a], rate_bps=1000.0)["ssd_bytes_per_token"] == 1400 / 14
    del a["stats"]["ssd_cache_bytes"]
    assert batch.stream_figures([a], rate_bps=1000.0)["ssd_bytes_per_token"] == 900 / 14


def test_stream_figures_of_a_protocol_1_build():
    # Protocol 1's finals: stats with its 5 counters only, decode's breakdown without the SSD bytes.
    stats = {"routed_picks": 2, "hot_picks": 1, "promotions": 0, "promotion_failures": 0, "evictions": 0}
    final = {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "stats": stats,
        "timings": {"breakdown": {"decode": {"steps": 3, "total_ms": 3.0, "other_ms": 1.0}}},
    }
    assert batch.stream_figures([final, final], rate_bps=1000.0) == {
        "ssd_bytes_per_token": None,
        "decode_demand_bytes_per_step": None,
        "demand_ratio": None,
        "step_time_ratio": None,
    }


def test_reader_rate():
    def diag(*rates):
        return {"reader": {"drives": [{"rate_bps": r} for r in rates]}}

    assert batch.reader_rate([{"type": "config"}, diag(1.0), diag(2.0, 3.0)]) == 5.0  # the last diag
    assert batch.reader_rate([diag(2.0, None)]) is None  # a drive without calibration
    assert batch.reader_rate([{"type": "ready"}]) is None


# --- the reports --fake

SPEED_RESULTS = [*batch.SPEED_KEYS, "per_session", "telemetry"]
QUALITY_RESULTS = {*batch.QUALITY_KEYS, "segments"}


def _cli(tmp, argv) -> int:
    from ttiom.eval import cli

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        return cli.main(argv)


@pytest.fixture(scope="module")
def speed(engine_bin, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("batch-speed")
    out = tmp / "out"
    # 1 ms a step, so that the client's stamps follow the engine's steps
    argv = ["batch-speed", "--fake", "--engine", str(engine_bin), "--out", str(out), "--set", "fake.step_ms=1"]
    assert _cli(tmp, argv) == 0
    return tmp, out, json.loads((out / "summary.json").read_text())


def test_batch_speed_report(speed):
    tmp, out, summary = speed
    assert summary["kind"] == "batch-speed"
    assert [c["name"] for c in summary["configs"]] == ["sessions-1", "sessions-8", "sessions-32"]
    for c, (n, context) in zip(summary["configs"], batch.SPEED_CONFIGS, strict=True):
        r = c["results"]
        assert list(r) == SPEED_RESULTS
        assert (r["sessions"], r["context_length"]) == (n, context)
        assert (c["config"]["sessions"], c["config"]["context_length"]) == (n, context)
        assert c["config"]["placement.profile.shipped_only"] is True
        assert (r["kv_mib"], r["cache_slots"]) == (0.0, 0)  # the fake's ready
        assert all(len(v) == n for v in r["per_session"].values())
        assert min(r["per_session"]["window_tokens"]) >= batch.MIN_WINDOW_TOKENS
        assert r["decode_ms_p10"] <= r["decode_ms_p50"] <= r["decode_ms_p90"]
        assert r["ttft_ms_p50"] <= r["ttft_ms_max"] and r["aggregate_tok_s"] > 0
        assert 0 <= r["hot_share"] <= 1
        assert list(r["telemetry"]) == list(telemetry.FIELDS)
        assert r["telemetry"]["hot_rate"] == r["hot_share"]  # both Σ hot ÷ Σ routed over the requests
        assert (out / c["name"] / "engine.stderr.jsonl").is_file()
    [line] = (tmp / "data" / "eval" / "history.jsonl").read_text().splitlines()
    assert json.loads(line)["kind"] == "batch-speed"
    md = (out / "summary.md").read_text().splitlines()
    assert "| 32 | 4096 |" in "\n".join(md)
    head = md.index("| field | sessions-1 | sessions-8 | sessions-32 |")
    assert md[head - 2] == "Telemetry (each configuration's requests pooled):"
    columns = [(c["name"], c["results"]["telemetry"]) for c in summary["configs"]]
    assert md[head : head + 23] == telemetry.table(columns)


def test_batch_speed_sessions_selects_configurations(engine_bin, tmp_path):
    out = tmp_path / "out"
    argv = ["batch-speed", "--fake", "--engine", str(engine_bin), "--out", str(out), "--set", "fake.step_ms=1"]
    assert _cli(tmp_path, [*argv, "--sessions", "1"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert [c["name"] for c in summary["configs"]] == ["sessions-1"]
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["sessions-1"]
    assert "| field | sessions-1 |" in (out / "summary.md").read_text()


def test_batch_speed_tokens(engine_bin, tmp_path):
    out = tmp_path / "out"
    argv = ["batch-speed", "--fake", "--engine", str(engine_bin), "--out", str(out), "--set", "fake.step_ms=1"]
    assert _cli(tmp_path, [*argv, "--sessions", "1,8", "--tokens", "16"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    for c in summary["configs"]:
        r = c["results"]
        assert list(r) == SPEED_RESULTS
        assert min(r["per_session"]["window_tokens"]) >= batch.min_window_tokens(16)
        assert r["decode_ms_p50"] <= r["decode_ms_p99"]
    one, eight = (c["results"] for c in summary["configs"])
    assert one["chunk_stall_ms_p99"] is None
    for r in (one, eight):  # the fake has no reader and no Offline pick
        assert (r["ssd_bytes_per_token"], r["decode_demand_bytes_per_step"]) == (0.0, 0.0)
        assert (r["demand_ratio"], r["step_time_ratio"]) == (None, None)
    for t in summary["configs"][0]["results"]["per_session"]["window_tokens"]:
        assert t <= 15  # 16 tokens, the first outside W
    from ttiom.eval import cli

    for bad in ("0", "x"):
        assert cli.main(["batch-speed", "--fake", "--tokens", bad]) == 2
    assert eight["sessions"] == 8


def test_batch_speed_window_ignores_client_thread_lag(engine_bin, tmp_path, monkeypatch):
    """Under CPU contention a client thread wakes late. Session 0's first token is read 50 ms late here: W is still
    the engine's. And every request is written from the caller's thread before any token is read: a thread per
    request let one write land tens of ms after the others, starting its session after the others' last tokens."""
    from ttiom.client import Engine, Generation

    caller, seen = threading.get_ident(), []
    write, next_ = Engine._write, Generation.__next__

    def logged_write(self, message):
        seen.append(("write", threading.get_ident()))
        write(self, message)

    def lagging(self):
        if self.id == "s0" and ("next", "s0") not in seen:
            time.sleep(0.05)
        seen.append(("next", self.id))
        return next_(self)

    monkeypatch.setattr(Engine, "_write", logged_write)
    monkeypatch.setattr(Generation, "__next__", lagging)
    out = tmp_path / "out"
    argv = ["batch-speed", "--fake", "--engine", str(engine_bin), "--out", str(out), "--set", "fake.step_ms=1"]
    assert _cli(tmp_path, [*argv, "--sessions", "8", "--tokens", "16"]) == 0
    first_next = seen.index(next(e for e in seen if e[0] == "next"))
    assert seen[:first_next] == [("write", caller)] * 8
    [c] = json.loads((out / "summary.json").read_text())["configs"]
    assert min(c["results"]["per_session"]["window_tokens"]) >= batch.min_window_tokens(16)


def test_batch_speed_on_a_protocol_1_build(tmp_path):
    """The pre-Epic build speaks protocol 1, without the SSD counters: served, its SSD figures n/a."""
    out = tmp_path / "out"
    stub = write_stub(tmp_path / "v1-engine", BATCH_V1, head=OLD_V1_HEAD)
    argv = ["batch-speed", "--fake", "--engine", str(stub), "--out", str(out), "--sessions", "32"]
    assert _cli(tmp_path, [*argv, "--tokens", str(BATCH_V1_TOKENS), "--timeout", "30"]) == 0
    [c] = json.loads((out / "summary.json").read_text())["configs"]
    r = c["results"]
    assert r["sessions"] == 32 and r["aggregate_tok_s"] > 0 and r["hot_share"] == 0.5
    assert min(r["per_session"]["window_tokens"]) >= batch.min_window_tokens(BATCH_V1_TOKENS)
    for k in ("ssd_bytes_per_token", "decode_demand_bytes_per_step", "demand_ratio", "step_time_ratio"):
        assert r[k] is None, k
    assert "| n/a | n/a | n/a | n/a |" in (out / "summary.md").read_text()


def test_batch_speed_sessions_argument():
    assert batch.sessions_arg("32,1") == (1, 32)  # in SPEED_CONFIGS order
    assert batch.sessions_arg("8") == (8,)
    for bad in ("4", "1,1", "", "x", "1,"):
        with pytest.raises(argparse.ArgumentTypeError):
            batch.sessions_arg(bad)
    from ttiom.eval import cli

    for bad in ("4", "1,1"):
        assert cli.main(["batch-speed", "--fake", "--sessions", bad]) == 2


def _ids_file(path):
    from ttiom.quality.ids import SEGMENTS

    segs = [{"name": name, "ids": [1000 * k + 37 * i for i in range(60)]} for k, name in enumerate(SEGMENTS)]
    path.write_text(json.dumps({"version": "v1", "seg_tokens": 60, "segments": segs}))
    return path


@pytest.fixture(scope="module")
def quality(engine_bin, tmp_path_factory):
    from ttiom.client import Engine
    from ttiom.eval.runs import fake_ids
    from ttiom.eval.scoring import score_segments
    from ttiom.quality.rows import write_rows

    from .conftest import T

    tmp = tmp_path_factory.mktemp("batch-quality")
    ids = _ids_file(tmp / "ids.json")
    teacher = tmp / "teacher.tsv"
    segments = {s["name"]: fake_ids(s["ids"]) for s in json.loads(ids.read_text())["segments"]}
    with Engine(engine=engine_bin, fake=True) as engine:
        engine.wait_ready(T)
        write_rows(teacher, score_segments(engine, segments, timeout=T))
    out = tmp / "out"
    argv = ["batch-quality", "--fake", "--engine", str(engine_bin), "--ids", str(ids), "--teacher", str(teacher)]
    # 16-token generators at 1 ms a step, so that some end `length` and are replaced while the scores run; whether
    # any is still live for stop() to cancel is timing, so the Generators tests below check replacement and cancel
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batch, "GENERATOR_TOKENS", 16)
        assert _cli(tmp, [*argv, "--out", str(out), "--set", "fake.salt=7", "--set", "fake.step_ms=1"]) == 0
    return out, json.loads((out / "summary.json").read_text())


def test_batch_quality_report(quality):
    out, summary = quality
    assert summary["kind"] == "batch-quality"
    configs = {c["name"]: c for c in summary["configs"]}
    assert list(configs) == ["one-session", "idle", "loaded"]
    assert configs["one-session"]["config"]["sessions"] == 1
    for name in ("idle", "loaded"):
        assert (configs[name]["config"]["sessions"], configs[name]["config"]["context_length"]) == (32, 4096)
    for name, c in configs.items():
        r = c["results"]
        assert QUALITY_RESULTS <= set(r), name
        assert r["positions"] == 5 * 59 and r["kl"] > 0  # salt 7 against the salt-0 Teacher
        assert 0 <= r["hot_share"] <= 1
        for f in ("engine.stderr.jsonl", "run.tsv", "compare.txt"):
            assert (out / name / f).is_file(), f"{name}/{f}"
        if name == "one-session":
            assert "vs_one_session" not in r
        else:
            one = configs["one-session"]["results"]
            assert r["vs_one_session"] == {"kl": r["kl"] - one["kl"], "hot_share": r["hot_share"] - one["hot_share"]}
    loaded = configs["loaded"]["results"]
    finishes = loaded["generator_finishes"]
    assert set(finishes) <= {"length", "cancel"} and sum(finishes.values()) == loaded["generators"]
    assert loaded["generators"] > batch.GENERATORS  # replaced on their finals
    assert 0 <= loaded["generator_hot_share"] <= 1
    md = (out / "summary.md").read_text()
    assert "| loaded |" in md and "generations" in md


# --- the generators against build/ttiom --fake-backend


@pytest.fixture
def generators(engine_bin):
    """Generators on a fake engine of 32 sessions at 1 ms a step, with a run deadline of T."""
    import time

    from ttiom.client import Engine
    from ttiom.eval.runs import Run

    from .conftest import T

    started = []
    with Engine(engine=engine_bin, fake=True, sets=[("sessions", 32), ("fake.step_ms", 1)]) as engine:
        engine.wait_ready(T)
        run = Run("loaded", engine, time.monotonic() + T)

        def start():
            started.append(batch.Generators(run, batch._cut_prompts(True)))
            return started[-1]

        yield start
        engine.close(timeout=0)  # a failed test's generations end on the engine's exit, not on their 100 s
        for gens in started:
            for t in gens._threads:
                t.join(T)


def _until(predicate, what):
    import time

    from .conftest import T

    deadline = time.monotonic() + T
    while not predicate():
        assert time.monotonic() < deadline, what
        time.sleep(0.005)


def test_generators_replace_each_generation_on_its_final(generators, monkeypatch):
    monkeypatch.setattr(batch, "GENERATOR_TOKENS", 4)
    gens = generators()
    _until(lambda: gens.generations > 2 * gens.count, f"{gens.generations} generations, no replacement")
    gens.stop()
    finishes = Counter(f["finish_reason"] for f in gens.finals)
    assert set(finishes) <= {"length", "cancel"} and sum(finishes.values()) == gens.generations
    assert finishes["length"] >= gens.generations - gens.count  # only the live ones may end cancel


def test_generators_stop_cancels_every_live_generation(generators, monkeypatch):
    import threading

    from .conftest import T

    # 100,000 tokens at 1 ms a step take 100 s: none ends before stop(), so each final is stop()'s cancel; none
    # of the threads reaches _body's own stop check, which only a new generation passes
    monkeypatch.setattr(batch, "GENERATOR_TOKENS", 100_000)
    gens = generators()
    gens.wait_started()
    stopper = threading.Thread(target=gens.stop)
    stopper.start()
    stopper.join(T / 2)  # without the cancels, stop() waits until the generations time out at the run's deadline
    assert not stopper.is_alive(), "stop() did not end the live generations"
    assert gens.generations == gens.count
    assert [f["finish_reason"] for f in gens.finals] == ["cancel"] * gens.count
