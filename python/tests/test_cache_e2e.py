# SPDX-License-Identifier: Apache-2.0
"""tools/server-acceptance/cache_report.py's computations (006-CACHE/E2E spec § Measures) on hand-made server log
lines, and serverrun's engine command and restart log append. No server, engine or harness runs."""

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "server-acceptance"))

import cache_e2e  # noqa: E402
import cache_report as cr  # noqa: E402
import serverrun  # noqa: E402

SYSTEM = {"role": "system", "content": "You are a coding agent."}
TOOLS = [{"type": "function", "function": {"name": "read"}}]


class Log:
    """Builds the server log lines of Requests: traffic in/out, access, cache, and the cache records."""

    def __init__(self):
        self.lines: list[dict] = []
        self.conn = 0

    def req(
        self,
        t,
        prompt,
        cached,
        completion=10,
        matched=None,
        path="/v1/chat/completions",
        system=SYSTEM,
        tools=TOOLS,
        entry="sid:a",
        brk=None,
        tier="host",
    ):
        self.conn += 1
        rid = f"b-{self.conn}"
        if path.startswith("/v1/responses"):
            body = {"instructions": system["content"], "input": [{"role": "user", "content": "x"}], "tools": tools}
        else:
            body = {"messages": [system, {"role": "user", "content": "x"}], "tools": tools}
        matched = cached if matched is None else matched
        self.lines += [
            {
                "t": t,
                "type": "traffic",
                "conn": self.conn,
                "dir": "in",
                "method": "POST",
                "path": path,
                "body": json.dumps(body),
            },
            {"t": t, "type": "traffic", "conn": self.conn, "dir": "out", "status": 200},
            {
                "t": t + 1,
                "type": "cache",
                "id": rid,
                "entry": entry,
                "prompt_tokens": prompt,
                "matched_tokens": matched,
                "cached_tokens": cached,
                "recomputed_tokens": matched - cached,
                "tier": tier,
            },
            {
                "t": t + 1,
                "type": "access",
                "conn": self.conn,
                "id": rid,
                "method": "POST",
                "path": path,
                "status": 200,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cached_tokens": cached,
                "cache_tier": tier,
                "restore_ms": 5.0,
            },
        ]
        if brk:
            self.lines.append({"t": t, "type": "cache_break", "id": rid, "entry": entry} | brk)
        return rid

    def mismatch(self, rid, position, cause="eos"):
        self.lines.append({"t": 0, "type": "render_mismatch", "id": rid, "position": position, "cause": cause})


def prompts(*spans):
    """events.jsonl prompt windows: (label, t0, t1)."""
    out = []
    for label, t0, t1 in spans:
        out += [{"t": t0, "event": "prompt_start", "prompt": label}, {"t": t1, "event": "prompt_end", "prompt": label}]
    return sorted(out, key=lambda e: e["t"])


def by_n(result, n):
    return result["requests"][n - 1]


def test_classes_and_hit_ratio():
    log = Log()
    log.req(10, 1000, 0)  # 1: the first main, not counted
    log.req(20, 1200, 1100)  # 2: main
    log.req(30, 300, 0, system={"role": "system", "content": "Write a title."}, tools=None)  # 3: side
    log.req(
        40,
        1400,
        1300,
        system={"role": "system", "content": "now 12:01"},
        brk={"kind": "break", "cause": "system_edited"},
    )  # 4: main by system_edited
    log.req(50, 500, 0, path="/v1/responses/compact")  # 5: side
    log.req(60, 1600, 1500)  # 6: post-compaction (after compact_end)
    log.req(70, 1700, 800, brk={"kind": "break", "cause": "history_compacted"})  # 7: post-compaction
    log.req(80, 1800, 1700, brk={"kind": "break", "cause": "history_compacted"})  # 8: main, little dropped
    events = prompts(("p1", 5, 45), ("p2", 59, 90)) + [
        {"t": 48, "event": "compact_start"},
        {"t": 55, "event": "compact_end"},
    ]
    result = cr.analyze(log.lines, sorted(events, key=lambda e: e["t"]), [], [])
    assert [r["cls"] for r in result["requests"]] == [
        "main",
        "main",
        "side",
        "main",
        "side",
        "post-compaction",
        "post-compaction",
        "main",
    ]
    assert by_n(result, 5)["prompt"] == "compact"
    h = result["hit_ratio"]
    assert (h["requests"], h["prompt"], h["cached"]) == (3, 4400, 4100)
    assert h["ratio"] == pytest.approx(4100 / 4400) and h["ok"]
    assert result["ratios"]["post-compaction"]["ratio"] == pytest.approx(2300 / 3300)
    assert result["ratios"]["side"]["prompt"] == 800
    assert [c["n"] for c in result["compaction"]] == [5, 6, 7]


def test_hit_ratio_below_threshold_fails():
    log = Log()
    log.req(10, 1000, 0)
    log.req(20, 2000, 1000)
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), [], [])
    assert result["hit_ratio"]["ratio"] == 0.5 and not result["hit_ratio"]["ok"]


def test_recomputed_and_causes_in_rank_order():
    log = Log()
    a = log.req(10, 1000, 0)  # end position 1009
    log.req(20, 1200, 900, matched=1000, brk={"kind": "break", "cause": "tool_result_edited", "point": {}})  # rank 1
    c = log.req(30, 1400, 1100, matched=1250)  # rank 3: no point at the end of #2 (1209) in the GET after #2
    d = log.req(40, 1600, 1300, matched=1400)  # rank 2: #3 had a render_mismatch
    log.mismatch(c, 1350)
    e = log.req(50, 1800, 1500, matched=1550)  # rank 3 evicted: #4's point at 1520 gone after #5
    f = log.req(60, 2000, 1800, matched=1850)  # rank 4: points fine, still recomputed
    gets = [
        {"id": a, "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": 1009}]}}},
        {"id": "b-2", "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": 900}]}}},
        {"id": c, "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": 1409}]}}},
        {"id": d, "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": 1520}, {"position": 1609}]}}},
        {"id": e, "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": 1609}, {"position": 1809}]}}},
        {"id": f, "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": 1809}]}}},
    ]
    result = cr.analyze(log.lines, prompts(("p1", 0, 70)), gets, [])
    rc = result["recomputed"]
    assert rc["sum"] == 100 + 150 + 100 + 50 + 50
    causes = {x["n"]: x["cause"] for x in rc["requests"]}
    assert causes[2]["rank"] == 1 and causes[2]["cause"] == "break:break:tool_result_edited"
    assert causes[2]["usual_side"] == "harness"
    assert causes[3] == {"rank": 3, "cause": "point_missing", "position": 1209, "usual_side": "ttiom"}
    assert causes[4]["rank"] == 2 and causes[4]["cause"] == "render_mismatch:eos"
    assert causes[5] == {"rank": 3, "cause": "point_evicted", "position": 1520, "usual_side": "ttiom"}
    assert causes[6]["cause"] == "unknown" and causes[6]["rank"] == 4
    assert 1 not in causes


def test_fork_expectation_with_and_without_render_mismatch():
    log = Log()
    log.req(10, 1000, 0, completion=101)
    p15 = log.req(20, 3000, 2900, completion=201)
    log.req(30, 3500, 3400)
    events = prompts(("p1", 0, 15), ("p15", 18, 25), ("p16", 28, 35))
    reqs = cr.requests(log.lines)
    cr.assign_prompts(reqs, events)
    cr.classify(reqs, events)
    assert cr.fork_expectation(reqs, "p15", log.lines)["P"] == 3200
    log.mismatch(p15, 3157)
    out = cr.fork_expectation(reqs, "p15", log.lines)
    assert (out["P"], out["D"], out["from"]) == (3156, 3157, "render_mismatch")
    log.lines[-1]["position"] = 3150
    assert cr.fork_expectation(reqs, "p15", log.lines)["P"] == 3150
    # docs/ENGINE-JSONL.md, the point at D: H for D = H (an odd H keeps its prompt_end point), F for D at or past F
    log.lines[-1]["position"] = 3001
    assert cr.fork_expectation(reqs, "p15", log.lines)["P"] == 3000
    odd = Log()
    odd.req(10, 1000, 0, completion=101)
    q = odd.req(20, 3001, 2900, completion=200)  # H = 3001, F = 3200
    odd.mismatch(q, 3001)
    oreqs = cr.requests(odd.lines)
    cr.assign_prompts(oreqs, events)
    cr.classify(oreqs, events)
    assert cr.fork_expectation(oreqs, "p15", odd.lines)["P"] == 3001
    odd.lines[-1]["position"] = 3300
    assert cr.fork_expectation(oreqs, "p15", odd.lines)["P"] == 3200
    # an odd D below F that the Entry lists as a point is used as it is
    odd.lines[-1]["position"] = 3101
    gets = [{"id": q, "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": 3101}]}}}]
    assert cr.fork_expectation(oreqs, "p15", odd.lines, gets)["P"] == 3101
    assert cr.fork_expectation(oreqs, "p15", odd.lines)["P"] == 3100


def stats(host, ssd):
    return {"tiers": {"host": {"used_bytes": host}, "ssd": {"used_bytes": ssd}}}


def fork_run(fork_cached, shared, exclusive, after_total):
    log = Log()
    log.req(10, 1000, 0, completion=100)
    log.req(20, 2100, 2000, completion=200)  # p2: end position 2299 = P
    fid = log.req(30, 2500, fork_cached, entry="sid:f")
    events = prompts(("p1", 0, 15), ("p2", 18, 25), ("f1", 28, 35)) + [
        {"t": 26, "event": "fork", "parent_prompt": "p2"},
        {"t": 27, "event": "fork_before", "stats": stats(10_000_000, 4_000_000)},
    ]
    gets = [
        {
            "id": fid,
            "entry": "sid:f",
            "stats": stats(after_total, 0),
            "entries": {"sid:f": {"bytes": {"shared": shared, "exclusive": exclusive}, "points": []}},
        }
    ]
    names = ["abc-512-1000.blk", "def-1024-1000.blk"]
    return cr.analyze(log.lines, sorted(events, key=lambda e: e["t"]), gets, names)["fork"]


def test_fork_byte_checks_pass():
    f = fork_run(fork_cached=2300, shared=4 * 1000, exclusive=500, after_total=14_001_000)
    assert f["P"] == 2299 and f["first"] == 3 and f["entry"] == "sid:f"
    assert f["cached_ok"] and f["shared_ok"] and f["growth_ok"]
    assert (f["shared_min"], f["growth"], f["growth_max"]) == (4000, 1000, 1500)


def test_fork_byte_checks_fail():
    f = fork_run(fork_cached=2000, shared=3999, exclusive=500, after_total=14_001_501)
    assert not f["cached_ok"] and not f["shared_ok"] and not f["growth_ok"]


def test_block_size_needs_one_size():
    assert cr.block_size(["a-512-7.blk", "b-0-7.blk"]) == 7
    assert cr.block_size(["a-512-7.blk", "b-0-8.blk"]) is None
    assert cr.block_size([]) is None


def test_pause_gap_under_7200_fails_and_cached_check():
    log = Log()
    log.req(10, 1000, 0, completion=100)
    log.req(20, 2000, 1900, completion=100)  # prev main: ends at t 21
    log.req(7000, 2500, 2000)  # post-pause, arrives 6979 s after
    events = prompts(("p1", 0, 25), ("p2", 6990, 7010)) + [
        {"t": 30, "event": "pause_start"},
        {"t": 6990, "event": "pause_end"},
    ]
    result = cr.analyze(log.lines, sorted(events, key=lambda e: e["t"]), [], [])
    p = result["pause"]
    assert by_n(result, 3)["cls"] == "post-pause"
    assert p["gap_s"] == pytest.approx(6979) and not p["gap_ok"]
    assert p["cached_min"] == pytest.approx(0.9 * 2100) and p["cached_ok"]


def test_restart_post_request():
    log = Log()
    log.req(10, 1000, 0, path="/v1/responses")
    log.req(20, 2000, 1900, path="/v1/responses", completion=100)
    log.req(200, 2500, 1000, path="/v1/responses", tier="ssd")
    events = prompts(("p1", 0, 25), ("p2", 150, 210)) + [
        {"t": 30, "event": "restart_start"},
        {"t": 140, "event": "restart_end"},
    ]
    r = cr.analyze(log.lines, sorted(events, key=lambda e: e["t"]), [], [])["restart"]
    assert r["post"] == 3 and r["tier"] == "ssd" and not r["cached_ok"]


def test_engine_command_scope_and_timeout():
    sample = ["scripts/device-run", "--device", "--ram", "--timeout", "604800", "--", "build/ttiom"]
    assert serverrun.engine_command(sample, 18000, None) == [
        "scripts/device-run",
        "--device",
        "--ram",
        "--timeout",
        "18000",
        "--",
        "build/ttiom",
    ]
    assert serverrun.engine_command(sample, 600, 150) == [
        "scripts/device-run",
        "--device",
        "--ram",
        "--timeout",
        "600",
        "--",
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "-p",
        "MemoryMax=150G",
        "--",
        "build/ttiom",
    ]


def test_restart_appends_to_the_log(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(serverrun, "SERVER", Path(sys.executable))
    monkeypatch.setattr(serverrun, "ENGINE", Path(sys.executable))
    run = serverrun.Run("restart-test", fake=True, root="cache-e2e")
    assert run.dir.parent == tmp_path / "cache-e2e"
    n = iter(range(10))
    script = (
        "import json, signal, sys, time; print(json.dumps({'t': 0, 'type': 'mark', 'n': %d}), flush=True); "
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); time.sleep(30)"
    )
    monkeypatch.setattr(run, "command", lambda: [sys.executable, "-c", script % next(n)])
    monkeypatch.setattr(run, "wait_ready", lambda: None)
    run.start()
    deadline = time.monotonic() + 10
    while not run.log_lines("mark") and time.monotonic() < deadline:
        time.sleep(0.05)
    run.restart()
    while len(run.log_lines("mark")) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    run.stop()
    assert [m["n"] for m in run.log_lines("mark")] == [0, 1]
    assert len(run.state["stops"]) == 2 and all(s["status"] == 0 for s in run.state["stops"])
    assert json.loads(run.config_path.read_text())["engine"]["command"][1] == "--fake-backend"


# -- cache_e2e's pure helpers, on lines the dry runs recorded (2026-11-29) ------------------------------------------

OMP_USER_ENTRY = {
    "type": "message",
    "id": "cded57b8",
    "parentId": "4defe87c",
    "message": {"role": "user", "content": [{"type": "text", "text": cache_e2e.prompt_text("p1")}]},
}
OMP_REMINDER_ENTRY = {"type": "custom", "customType": "date-cwd-reminder", "id": "4defe87c", "parentId": "4b212fb2"}
OPENCODE_LINE = (
    '{"type":"step_start","timestamp":1795970463269,"sessionID":"ses_dd7d18b6effeFxEJVB1HleiRp4","part":{"id":'
    '"prt_2282e7625001fpBRhDPCA2DPdq","sessionID":"ses_dd7d18b6effeFxEJVB1HleiRp4","messageID":'
    '"msg_2282e75d6001tFH7yS7jFtHGZ5","type":"step-start"}}'
)


def test_user_entry_id_finds_the_prompts_entry():
    entries = [OMP_REMINDER_ENTRY, OMP_USER_ENTRY, {"type": "message", "id": "x", "message": {"role": "assistant"}}]
    assert cache_e2e.user_entry_id(entries, cache_e2e.prompt_text("p1")) == "cded57b8"
    assert cache_e2e.user_entry_id(entries, cache_e2e.prompt_text("p16")) is None


def test_opencode_session_ids_in_order():
    fork = OPENCODE_LINE.replace("ses_dd7d18b6effeFxEJVB1HleiRp4", "ses_new")
    assert cache_e2e.opencode_session_ids(OPENCODE_LINE + "\nnot json\n" + fork) == [
        "ses_dd7d18b6effeFxEJVB1HleiRp4",
        "ses_new",
    ]


def test_chunk_joiner_reassembles_a_frame():
    import base64

    whole = json.dumps({"type": "agent_end", "messages": ["x" * 50]}).encode()
    parts = [whole[:20], whole[20:]]
    j = cache_e2e.ChunkJoiner()
    frames = [
        {"type": "rpc_chunk", "chunkId": "rpc-1", "index": i, "count": 2, "data": base64.b64encode(b).decode()}
        for i, b in enumerate(parts)
    ]
    assert j.push(frames[0]) is None
    assert j.push(frames[1]) == json.loads(whole)
    assert j.push({"type": "turn_end"}) == {"type": "turn_end"}


def test_parse_parts():
    assert cache_e2e.parse_parts("omp-chat", "p1-2,pause,fork") == [
        ("p1-2", ["p1", "p2"]),
        ("pause", []),
        ("fork", ["f1", "f2"]),
    ]
    with pytest.raises(ValueError):
        cache_e2e.parse_parts("opencode", "restart")
    with pytest.raises(ValueError):
        cache_e2e.parse_parts("opencode", "p0-3")


def test_external_connects_ignore_loopback():
    trace = (
        '1 connect(19, {sa_family=AF_INET, sin_port=htons(53), sin_addr=inet_addr("127.0.0.53")}, 16) = 0\n'
        '1 connect(19, {sa_family=AF_INET, sin_port=htons(443), sin_addr=inet_addr("104.18.10.66")}, 16) = 0\n'
        '2 connect(20, {sa_family=AF_INET6, sin6_port=htons(443), inet_pton(AF_INET6, "2606:4700::6812:a42", '
        "&sin6_addr)}, 28) = -1 EINPROGRESS\n"
        '3 connect(5, {sa_family=AF_UNIX, sun_path="/var/run/nscd/socket"}, 110) = -1\n'
        '4 connect(7, {sa_family=AF_INET, sin_port=htons(41000), sin_addr=inet_addr("127.0.0.1")}, 16) = 0\n'
    )
    assert cache_e2e.external_connects(trace) == ["104.18.10.66", "2606:4700::6812:a42"]


def test_an_odd_cut_costs_one_token():
    log = Log()
    log.req(10, 8861, 0, completion=41)  # omp-responses #1: the next prompt leaves its output at once
    log.req(20, 9564, 8860, matched=8861)
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), [], [])
    assert result["recomputed"]["requests"][0]["cause"] == {
        "rank": 3,
        "cause": "odd_cut",
        "position": 8860,
        "usual_side": "inherent",
    }


def points_get(rid, *positions):
    return {"id": rid, "entry": "sid:a", "entries": {"sid:a": {"points": [{"position": p} for p in positions]}}}


def test_a_one_token_loss_at_a_restore_point_is_not_an_odd_cut():
    """The end of generation F is a point at any parity, and an odd point the Entry lists is exact: one token lost at
    either is ttiom's (a missing or unused point), not the point rule's."""
    log = Log()
    a = log.req(10, 1000, 0, completion=10)  # F = 1009, odd
    log.req(20, 1200, 1008, matched=1009)  # matched at F, the GET after #1 lists F
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), [points_get(a, 1009)], [])
    assert result["recomputed"]["requests"][0]["cause"] == {"rank": 4, "cause": "unknown", "usual_side": "ttiom"}
    # F missing from the GET: point_missing
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), [points_get(a, 998)], [])
    assert result["recomputed"]["requests"][0]["cause"] == {
        "rank": 3,
        "cause": "point_missing",
        "position": 1009,
        "usual_side": "ttiom",
    }
    # an odd match below F at a point the previous GET lists
    log = Log()
    a = log.req(10, 1000, 0, completion=10)
    log.req(20, 1200, 998, matched=999)
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), [points_get(a, 999, 1009)], [])
    assert result["recomputed"]["requests"][0]["cause"]["cause"] == "unknown"
    # the same match with no point there is the odd cut
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), [points_get(a, 997, 1009)], [])
    assert result["recomputed"]["requests"][0]["cause"]["cause"] == "odd_cut"


def test_an_automatic_compaction_is_reported_as_the_forced_one():
    log = Log()
    log.req(10, 1000, 0)
    log.req(20, 1200, 1100)
    log.req(30, 900, 0, system={"role": "system", "content": "Summarize."}, tools=None)  # omp's summarizer
    log.req(40, 600, 100, brk={"kind": "break", "cause": "history_compacted"})  # post-compaction
    events = prompts(("p1", 5, 25), ("p2", 28, 50)) + [
        {"t": 29, "event": "compaction_auto_start"},
        {"t": 35, "event": "compaction_auto_end"},
    ]
    result = cr.analyze(log.lines, sorted(events, key=lambda e: e["t"]), [], [])
    assert [r["cls"] for r in result["requests"]] == ["main", "main", "side", "post-compaction"]
    assert by_n(result, 3)["prompt"] == "compact"
    assert [c["n"] for c in result["compaction"]] == [3, 4]


def test_omp_rpc_records_compaction_frames_whatever_it_waits_for(tmp_path):
    """omp's automatic compaction frames may come while the driver waits for a response (get_state after
    agent_end): the reader thread records them. A Python stand-in prints the frames; no harness runs."""
    frames = [{"type": "auto_compaction_start"}, {"type": "response", "id": "x"}, {"type": "auto_compaction_end"}]
    script = "import json\n" + "".join(f"print(json.dumps({f!r}), flush=True)\n" for f in frames)
    events = cache_e2e.Events(tmp_path / "events.jsonl", lambda _: None)
    omp = cache_e2e.OmpRpc([sys.executable, "-c", script], tmp_path, tmp_path, "stand-in", events)
    resp = omp.wait_for(time.monotonic() + 10, lambda f: f.get("type") == "response")
    assert resp["id"] == "x"
    with pytest.raises(serverrun.RunError):
        omp.wait_for(time.monotonic() + 10, lambda f: False)  # to the stand-in's exit
    omp.close()
    assert [e["event"] for e in events.items] == ["compaction_auto_start", "compaction_auto_end"]
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2
    assert len((tmp_path / "omp-rpc.jsonl").read_text().splitlines()) == 3


def test_omp_keeps_its_default_pruning_unless_asked(tmp_path):
    """The device runs had omp's default pruning, which docs/PROMPT-CACHE.md describes; `--no-pruning` is opt-in."""
    _, files, settings = cache_e2e.harness_setup("omp-chat", "http://127.0.0.1:1/v1", tmp_path, no_pruning=False)
    assert "supersedeReads" not in files[".omp/agent/config.yml"]
    assert any("pruning on" in s for s in settings)
    _, files, _ = cache_e2e.harness_setup("omp-chat", "http://127.0.0.1:1/v1", tmp_path, no_pruning=True)
    assert "supersedeReads: false" in files[".omp/agent/config.yml"]


def top_level_block(yaml_text: str, key: str) -> list[list[str]]:
    """The indented lines under each top-level `key:` of a YAML text, one list per occurrence."""
    blocks: list[list[str]] = []
    lines = yaml_text.splitlines()
    for i, line in enumerate(lines):
        if line == f"{key}:":
            block = []
            for nxt in lines[i + 1 :]:
                if not nxt.startswith("  "):
                    break
                block.append(nxt.strip())
            blocks.append(block)
    return blocks


@pytest.mark.parametrize("no_pruning", [False, True])
def test_omp_compacts_without_speculative_summaries(tmp_path, no_pruning):
    """One `compaction:` mapping (a second would be refused or override the first) holds asyncEnabled: false, and
    --no-pruning's keys go under it too."""
    _, files, settings = cache_e2e.harness_setup("omp-chat", "http://127.0.0.1:1/v1", tmp_path, no_pruning=no_pruning)
    blocks = top_level_block(files[".omp/agent/config.yml"], "compaction")
    assert len(blocks) == 1
    assert "asyncEnabled: false" in blocks[0]
    assert ("supersedeReads: false" in blocks[0] and "dropUseless: false" in blocks[0]) == no_pruning
    assert any("compaction.asyncEnabled: false" in s for s in settings)


def test_opencode_compacts_without_background_summaries(tmp_path):
    _, files, settings = cache_e2e.harness_setup("opencode", "http://127.0.0.1:1/v1", tmp_path, no_pruning=False)
    assert json.loads(files[".config/opencode/opencode.json"])["compaction"] == {"background": False}
    assert any("compaction.background: false" in s for s in settings)


@pytest.mark.parametrize("failed", [None, {"http_status": 503}])
def test_a_failed_get_is_no_evidence(failed):
    """A Watcher GET that failed (None, or an HTTP error) lists no points because it saw none, not because the Entry
    has none: neither odd_cut nor the point checks decide on it, and the Request falls to unknown."""
    unknown = {"rank": 4, "cause": "unknown", "usual_side": "ttiom"}
    log = Log()
    a = log.req(10, 1000, 0, completion=10)  # F = 1009
    log.req(20, 1200, 998, matched=999)  # an odd one-token loss below F
    gets = [{"id": a, "entry": "sid:a", "entries": {"sid:a": failed}}]
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), gets, [])
    assert result["recomputed"]["requests"][0]["cause"] == unknown
    # matched at F after a failed GET: not point_missing
    log = Log()
    a = log.req(10, 1000, 0, completion=10)
    log.req(20, 1200, 1000, matched=1009)
    gets = [{"id": a, "entry": "sid:a", "entries": {"sid:a": failed}}]
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), gets, [])
    assert result["recomputed"]["requests"][0]["cause"] == unknown
    # the Request's own GET failed: not point_evicted
    log = Log()
    a = log.req(10, 1000, 0, completion=10)
    b = log.req(20, 1200, 1000, matched=1100)
    gets = [points_get(a, 1009, 1050), {"id": b, "entry": "sid:a", "entries": {"sid:a": failed}}]
    result = cr.analyze(log.lines, prompts(("p1", 0, 30)), gets, [])
    assert result["recomputed"]["requests"][0]["cause"] == unknown


def test_usual_side_of_the_servers_break_causes():
    for cause in ("tools_edited", "reasoning_changed", "history_compacted", "side_request"):
        assert cr.usual_side(cause) == "harness"
    assert cr.usual_side("token_merge") == "inherent"
    assert cr.usual_side("unknown") == "ttiom"
