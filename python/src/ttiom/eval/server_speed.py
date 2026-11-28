# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval server-speed: the server's overhead over the engine driven directly (003-SERVER/ACCEPTANCE spec § Server
overhead). One fixed chat Request, in phases S1 D1 D2 S2: S through build/ttiom-server, D through ttiom.client.Engine
with the generate line the server renders for it."""

import argparse
import contextlib
import http.client
import json
import queue
import secrets
import signal
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from ttiom.client import Token, build_command
from ttiom.eval import hygiene
from ttiom.eval.report import write_report, write_text
from ttiom.eval.runs import Record, RunError, Session

ROOT = Path(__file__).resolve().parents[4]
REQUEST = Path(__file__).resolve().parent / "data" / "server-speed-request.json"
MAX_TOKENS = 257  # a run counts only when both sides finish length with this many completion tokens
PHASES = ("S1", "D1", "D2", "S2")
DECODE_RATIO_MIN = 0.98  # (f): server decode tok/s >= 0.98 x direct
TTFT_SLACK_MS = 100.0  # (f): server TTFT - direct TTFT <= count ms + 100
# The direct runs send what the server sent, generate.cache (its identities and segment map) included.
GENERATE_FIELDS = ("temperature", "top_p", "top_k", "seed", "max_tokens", "stop", "ignore_eos", "cache")
STOP_TIMEOUT_S = 360  # docs/SERVER.md § On this machine: device-run's kill grace plus its reset
SERVER_EXIT_WAIT_S = 2 * STOP_TIMEOUT_S + 60  # the server's own worst shutdown, plus its grace


def _runs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", metavar="N", type=_runs, default=5, help="measured Requests per phase (default 5)")
    parser.add_argument("--server", metavar="FILE", type=Path, help="default: build/ttiom-server")


# --- the figures (pure: timestamps in, numbers out)


def sse_events(timed_lines: Iterable[tuple[float, bytes]]) -> Iterator[tuple[float, dict | str]]:
    """(t, event) of each SSE data line: its JSON, or "[DONE]"; comments and blank lines are skipped."""
    for t, raw in timed_lines:
        line = raw.decode().rstrip("\r\n")
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        yield t, data if data == "[DONE]" else json.loads(data)


def _figures(t_send, t_first, t_end, finish, prompt_tokens, completion_tokens) -> dict:
    """TTFT and decode tok/s = (completion_tokens - 1) / (t_end - t_first), t_first the TTFT instant."""
    ttft = None if t_first is None else 1000 * (t_first - t_send)
    decode = None
    if t_first is not None and t_end is not None and t_end > t_first and completion_tokens:
        decode = (completion_tokens - 1) / (t_end - t_first)
    return {
        "ttft_ms": ttft,
        "decode_tok_s": decode,
        "total_ms": None if t_end is None else 1000 * (t_end - t_send),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish,
        "counted": finish == "length" and completion_tokens == MAX_TOKENS and decode is not None,
    }


def s_figures(t_send: float, timed_events: list[tuple[float, dict | str]]) -> dict:
    """A streamed chat completion's figures: TTFT at the first non-empty content delta, t_end at the chunk with the
    finish_reason, the tokens from the last usage chunk (the keep-alive ones before the output say 0)."""
    t_first = t_end = finish = usage = None
    for t, event in timed_events:
        if not isinstance(event, dict):
            continue
        for choice in event.get("choices") or []:
            if t_first is None and choice.get("delta", {}).get("content"):
                t_first = t
            if choice.get("finish_reason") is not None and t_end is None:
                t_end, finish = t, choice["finish_reason"]
        if event.get("usage"):
            usage = event["usage"]
    usage = usage or {}
    return _figures(t_send, t_first, t_end, finish, usage.get("prompt_tokens"), usage.get("completion_tokens"))


def d_figures(t_send: float, timed_tokens: list[tuple[float, Token]], t_final: float, final: dict) -> dict:
    """A direct generate's figures: TTFT at the first token with non-empty, non-special text, t_end at the final."""
    t_first = next((t for t, tok in timed_tokens if tok.text and not tok.special), None)
    figures = _figures(
        t_send, t_first, t_final, final.get("finish_reason"), final.get("prompt_tokens"), final.get("completion_tokens")
    )
    return {**figures, "timings": final.get("timings")}


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def criterion(s_runs: list[dict], d_runs: list[dict], count_ms: list[float]) -> dict:
    """(f) over the pooled measured runs of each side: medians over the counted runs; PASS needs every run counted."""
    s_ok, d_ok = [r for r in s_runs if r["counted"]], [r for r in d_runs if r["counted"]]
    all_counted = len(s_ok) == len(s_runs) > 0 and len(d_ok) == len(d_runs) > 0
    counted = f"{len(s_ok)}/{len(s_runs)} and {len(d_ok)}/{len(d_runs)} counted"

    def med(runs, key):
        return _median([r[key] for r in runs])

    def verdict(ok) -> str:
        return f"{'PASS' if ok else 'FAIL'} ({counted})"

    def num(x, fmt) -> str:
        return "n/a" if x is None else format(x, fmt)

    ds, dd = med(s_ok, "decode_tok_s"), med(d_ok, "decode_tok_s")
    ratio = None if ds is None or not dd else ds / dd
    decode_ok = all_counted and ds is not None and dd is not None and ds >= DECODE_RATIO_MIN * dd
    ts, td, cm = med(s_ok, "ttft_ms"), med(d_ok, "ttft_ms"), _median(count_ms)
    overhead = None if ts is None or td is None else ts - td
    limit = None if cm is None else cm + TTFT_SLACK_MS
    ttft_ok = all_counted and overhead is not None and limit is not None and overhead <= limit
    lines = [
        f"- (f) decode: server median {num(ds, '.3f')} tok/s, direct {num(dd, '.3f')} tok/s, ratio "
        f"{num(ratio, '.4f')} (needs >= {DECODE_RATIO_MIN}): {verdict(decode_ok)}",
        f"- (f) TTFT: server median {num(ts, '.1f')} ms - direct {num(td, '.1f')} ms = {num(overhead, '.1f')} ms "
        f"(needs <= median count {num(cm, '.1f')} ms + {TTFT_SLACK_MS:.0f} = {num(limit, '.1f')} ms): "
        f"{verdict(ttft_ok)}",
    ]
    return {
        "decode": {"server": ds, "direct": dd, "ratio": ratio, "pass": decode_ok},
        "ttft": {"server": ts, "direct": td, "overhead": overhead, "count": cm, "limit": limit, "pass": ttft_ok},
        "counted": {"server": [len(s_ok), len(s_runs)], "direct": [len(d_ok), len(d_runs)]},
        "lines": lines,
    }


def _cell(x, fmt: str) -> str:
    return "n/a" if x is None else format(x, fmt)


def run_table(phases: dict[str, dict]) -> list[str]:
    """summary.md's per-run rows: the client's figures and the engine's own timings (D: final.timings; S: the
    access line's)."""
    rows = [
        "| phase | run | TTFT ms | decode tok/s | prompt | completion | finish | counted | engine queue ms | "
        "prefill ms | decode ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, phase in phases.items():
        for n, r in enumerate(phase["runs"], 1):
            e = r.get("engine") or {}
            rows.append(
                f"| {name} | {n} | {_cell(r['ttft_ms'], '.1f')} | {_cell(r['decode_tok_s'], '.3f')} | "
                f"{r['prompt_tokens']} | {r['completion_tokens']} | {r['finish_reason']} | "
                f"{'yes' if r['counted'] else 'no'} | {_cell(e.get('queue_ms'), '.1f')} | "
                f"{_cell(e.get('prefill_ms'), '.1f')} | {_cell(e.get('decode_ms'), '.1f')} |"
            )
    return rows


def count_table(phases: dict[str, dict]) -> list[str]:
    rows = ["| phase | count ms (client) | tokenize ms (engine) |", "|---|---|---|"]
    for name, phase in phases.items():
        for c in phase.get("counts", []):
            rows.append(f"| {name} | {c['ms']:.2f} | {c['tokenize_ms']:.2f} |")
    return rows


def prompt_tokens_line(phases: dict[str, dict]) -> tuple[str, bool]:
    """The distinct prompt_tokens per side (the counts' with D's) and whether they all agree."""
    sides = {"server": set(), "direct": set()}
    for name, phase in phases.items():
        side = sides["server" if name.startswith("S") else "direct"]
        side.update(r["prompt_tokens"] for r in [phase["warmup"], *phase["runs"]])
        side.update(c["prompt_tokens"] for c in phase.get("counts", []))
    agree = len(sides["server"] | sides["direct"]) == 1
    text = ", ".join(f"{k} {sorted(v, key=str)}" for k, v in sides.items())
    return f"- prompt_tokens: {text}: {'agree' if agree else 'DIFFER'}", agree


# --- the server


class _Server:
    """build/ttiom-server with a config file, from the repository root; its stdout log copied to server.jsonl and
    parsed: the listening port, the engine's events, the access lines and failures."""

    def __init__(self, server: Path, config: dict, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        self.config_path = out / "ttiom-server.json"
        write_text(self.config_path, json.dumps(config, indent=1) + "\n")
        self._cond = threading.Condition()
        self.port: int | None = None
        self.engine_events: dict[str, dict] = {}  # by type: the first of each
        self.failure: dict | None = None  # an error or engine_exit line
        self.access: queue.Queue = queue.Queue()
        self.lines: list[dict] = []
        self._stderr = open(out / "server.stderr", "w")  # noqa: SIM115
        self._log = open(out / "server.jsonl", "w")  # noqa: SIM115
        self.proc = subprocess.Popen(
            [str(server), "--config", str(self.config_path)],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            encoding="utf-8",
            errors="replace",
        )
        self._reader = threading.Thread(target=self._read, name="ttiom-server-log", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self._log.write(line)
            self._log.flush()
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            with self._cond:
                self.lines.append(event)
                if kind == "listening" and self.port is None:
                    self.port = int(event["address"].rsplit(":", 1)[1])
                elif kind == "engine" and isinstance(event.get("event"), dict):
                    self.engine_events.setdefault(event["event"].get("type"), event["event"])
                elif kind == "access":
                    self.access.put(event)
                elif kind in ("error", "engine_exit") and self.failure is None:
                    self.failure = event
                self._cond.notify_all()
        self._log.close()
        with self._cond:
            self._cond.notify_all()

    def wait(self, what: str, ready, deadline: float):
        """Waits until ready() (under the lock) is not None and returns it; RunError on a failure, an exit or the
        deadline."""
        with self._cond:
            while (value := ready()) is None:
                if self.failure is not None:
                    raise RunError(f"server: {json.dumps(self.failure)} while waiting for {what}")
                if self.proc.poll() is not None:
                    raise RunError(f"server exited with {self.proc.returncode} while waiting for {what}")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RunError(f"server: no {what} in time")
                self._cond.wait(min(left, 1.0))
            return value

    def wait_engine(self, deadline: float) -> dict:
        """The engine's config event, once it is ready, its Expert Cache loaded and (when its config lists
        moe.host_fill) its Host Cache filled: Session.engine()'s start, from the server's log.engine all lines."""
        events = self.engine_events
        for kind in ("config", "ready", "cache_loaded"):
            self.wait(f"engine {kind}", lambda k=kind: events.get(k), deadline)
        if "moe.host_fill" in events["config"].get("config", {}):
            self.wait("engine host_cache_loaded", lambda: events.get("host_cache_loaded"), deadline)
        return events["config"]

    def stop(self) -> tuple[int, float]:
        """SIGTERM; the exit code and the seconds the shutdown took."""
        t0 = time.monotonic()
        self.proc.send_signal(signal.SIGTERM)
        try:
            code = self.proc.wait(SERVER_EXIT_WAIT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise RunError(f"server did not exit within {SERVER_EXIT_WAIT_S} s of SIGTERM: killed") from None
        stop_s = time.monotonic() - t0
        self._reader.join(10)
        self._stderr.close()
        return code, stop_s

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(SERVER_EXIT_WAIT_S)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._stderr.close()


def server_config(engine_command: list[str], key: str, traffic: str) -> dict:
    """docs/SERVER.md § On this machine with the run's changes (plan Decision 5)."""
    return {
        "listen": {"http": "127.0.0.1:0"},
        "auth": {"keys": [key]},
        "log": {"engine": "all", "traffic": traffic},
        "engine": {"command": engine_command, "reset_command": [], "stop_timeout_s": STOP_TIMEOUT_S},
    }


@contextlib.contextmanager
def _server(path: Path, config: dict, out: Path) -> Iterator[_Server]:
    srv = _Server(path, config, out)
    try:
        yield srv
    except BaseException:
        srv.kill()
        raise


def post_stream(port: int, key: str, request: dict, timeout: float) -> tuple[float, list[tuple[float, bytes]]]:
    """The Request on a fresh connection; t_send and each SSE line with its arrival time (time.monotonic())."""
    body = json.dumps(request).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=max(timeout, 1.0))
    try:
        t_send = time.monotonic()
        conn.request("POST", "/v1/chat/completions", body, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RunError(f"server answered {response.status}: {response.read()[:500]!r}")
        lines = []
        while line := response.readline():
            lines.append((time.monotonic(), line))
        return t_send, lines
    finally:
        conn.close()


def capture_line(server: Path, engine: Path | None, request: dict, out: Path) -> dict:
    """The engine generate line the server renders for the Request (without its id), from a fake host server with
    log.traffic all (plan Decision 2)."""
    key = secrets.token_hex(16)
    engine_command = build_command(fake=True, engine=engine)
    deadline = time.monotonic() + 60
    with _server(server, server_config(engine_command, key, "all"), out) as srv:
        port = srv.wait("listening", lambda: srv.port, deadline)
        srv.wait_engine(deadline)
        post_stream(port, key, request, deadline - time.monotonic())
        code, _ = srv.stop()
    if code != 0:
        raise RunError(f"capture server exited with {code}")
    for event in srv.lines:
        if event.get("type") == "engine_traffic" and event.get("dir") == "in":
            line = json.loads(event["line"])
            if line.get("type") == "generate":
                line.pop("id", None)
                write_text(out / "generate-line.json", json.dumps(line, ensure_ascii=False) + "\n")
                return line
    raise RunError("capture: no generate line in the server's engine_traffic")


# --- the phases


def _write_runs(path: Path, runs: list[dict]) -> None:
    with open(path, "a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in runs)


def s_phase(session: Session, name: str, keys, server: Path, request: dict, n: int) -> dict:
    out = session.out / name
    start = hygiene.machine_state()
    key = secrets.token_hex(16)
    argv = session.command(keys)
    deadline = time.monotonic() + session.budget_s()
    raw, runs = [], []
    with _server(server, server_config(argv, key, "off"), out) as srv:
        port = srv.wait("listening", lambda: srv.port, deadline)
        config = srv.wait_engine(deadline)
        for i in range(n + 1):
            t_send, lines = post_stream(port, key, request, deadline - time.monotonic())
            events = list(sse_events(lines))
            figures = s_figures(t_send, events)
            try:
                access = srv.access.get(timeout=max(1.0, deadline - time.monotonic()))
            except queue.Empty:
                raise RunError(f"{name}: no access line for request {i}") from None
            figures["engine"] = {k: access.get(k) for k in ("queue_ms", "prefill_ms", "decode_ms", "ms", "status")}
            runs.append(figures)
            raw.append({"run": i, "events": [[t - t_send, e] for t, e in events], "access": access})
        code, stop_s = srv.stop()
    _write_runs(out / "runs.jsonl", raw)
    session.records.append(Record(name, argv, config, [], {"start": start, "end": hygiene.machine_state()}))
    return {"warmup": runs[0], "runs": runs[1:], "server_exit": code, "stop_s": stop_s, "engine_cmd": argv}


def d_phase(session: Session, name: str, keys, line: dict, n: int) -> dict:
    unknown = set(line) - {"type", "parts", *GENERATE_FIELDS}
    if unknown:
        raise RunError(f"the captured generate line has fields the client does not send: {sorted(unknown)}")
    fields = {k: line[k] for k in GENERATE_FIELDS if k in line}
    raw, runs, counts = [], [], []
    with session.engine(name, keys) as r:
        for i in range(n + 1):
            t_send = time.monotonic()
            gen = r.engine.generate(parts=line["parts"], **fields, timeout=r.left())
            timed = [(time.monotonic(), tok) for tok in gen]
            t_final = time.monotonic()
            runs.append(d_figures(t_send, timed, t_final, gen.final))
            tokens = [[t - t_send, tok.token, tok.text, tok.special] for t, tok in timed]
            raw.append({"run": i, "tokens": tokens, "final": gen.final})
        for _ in range(n):
            t0 = time.monotonic()
            final = r.engine.count(parts=line["parts"], timeout=r.left())
            ms = 1000 * (time.monotonic() - t0)
            counts.append(
                {"ms": ms, "tokenize_ms": final["timings"]["tokenize_ms"], "prompt_tokens": final["prompt_tokens"]}
            )
    _write_runs(session.out / name / "runs.jsonl", raw)
    for figures in runs:
        t = figures["timings"] or {}
        figures["engine"] = {k: t.get(k) for k in ("queue_ms", "prefill_ms", "decode_ms", "tokenize_ms")}
    return {"warmup": runs[0], "runs": runs[1:], "counts": counts}


def run(args: argparse.Namespace) -> int:
    session = Session("server-speed", args)
    session.out.mkdir(parents=True, exist_ok=True)
    server = (args.server or ROOT / "build" / "ttiom-server").resolve()
    request = json.loads(REQUEST.read_text())
    keys = [("fake.eos_after", -1)] if args.fake else []  # 257 tokens on both sides (plan Decision 6)
    start = hygiene.machine_state()
    line = capture_line(server, args.engine, request, session.out / "capture")
    phases = {}
    for name in PHASES:
        if name.startswith("S"):
            phases[name] = s_phase(session, name, keys, server, request, args.runs)
        else:
            phases[name] = d_phase(session, name, keys, line, args.runs)
        print(f"{name}: done", flush=True)
    end = hygiene.machine_state()
    s_runs = [r for k, p in phases.items() if k.startswith("S") for r in p["runs"]]
    d_runs = [r for k, p in phases.items() if k.startswith("D") for r in p["runs"]]
    count_ms = [c["ms"] for p in phases.values() for c in p.get("counts", [])]
    crit = criterion(s_runs, d_runs, count_ms)
    tokens_line, agree = prompt_tokens_line(phases)

    def state(s: dict) -> str:
        return f"load1 {_cell(s.get('load1'), '.2f')}, io full avg60 {_cell(s.get('io_full_avg60'), '.2f')}"

    servers = [
        f"- {k}: server exit {p['server_exit']}, stop {p['stop_s']:.1f} s" for k, p in phases.items() if "stop_s" in p
    ]
    lines = [
        f"- machine: start {state(start)}; end {state(end)}",
        f"- runs: {args.runs} measured (+1 warm-up) per phase, phases {' '.join(PHASES)}",
        *crit["lines"],
        tokens_line,
        *servers,
        "",
        *run_table(phases),
        "",
        "count requests (D phases, the same prompt):",
        "",
        *count_table(phases),
    ]
    configs = [
        {"name": name, "config": next(r.config for r in session.records if r.name == name).get("config"), "results": p}
        for name, p in phases.items()
    ]
    headline = {
        "decode_ratio": crit["decode"]["ratio"],
        "ttft_overhead_ms": crit["ttft"]["overhead"],
        "count_ms_median": crit["ttft"]["count"],
        "decode_pass": crit["decode"]["pass"],
        "ttft_pass": crit["ttft"]["pass"],
    }
    extra = {
        "criterion": {k: crit[k] for k in ("decode", "ttft", "counted")},
        "prompt_tokens_agree": agree,
        "machine_run": {"start": start, "end": end},
        "server": str(server),
    }
    write_report(session, configs, headline, lines, extra)
    for text in crit["lines"]:
        print(text)
    print(tokens_line)
    print(f"wrote {session.out}")
    return 0
