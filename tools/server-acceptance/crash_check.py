# SPDX-License-Identifier: Apache-2.0
"""Crash recovery of ttiom-server (003-SERVER/ACCEPTANCE spec § Crash recovery).

    crash_check.py [--fake]

Request A streams (chat mode, max_tokens 2048); B (non-streaming) and C (streaming) queue behind it at 1 Session.
After A's first delta the engine process itself, found under the server's engine child (device-run on the device),
gets SIGKILL. Pass: A ends with 503 engine_restarting, an in-stream error or an abort; B and C complete with 200;
/health, polled every 1 s, goes ready -> restarting (or starting) -> ready; the server never exits; its log has
engine_exit, restart, engine_ready and device-run's reset lines. The clients are httpx2 without retries, so a 503
is seen, not retried. With --fake the reset-line check is SKIP (fake).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from typing import Any

import httpx2

import serverrun
from serverrun import Report, Run

TIMEOUT = httpx2.Timeout(1200, connect=5)  # B and C wait through the restart and device-run's reset


def chat_body(model: str, stream: bool, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper."}],
        "thinking": {"type": "disabled"},
        "max_tokens": max_tokens,
        "stream": stream,
    }


class Client(threading.Thread):
    """One Request in its own thread; for a stream, the SSE data lines and how it ended."""

    def __init__(self, run: Run, body: dict[str, Any]):
        super().__init__(daemon=True)
        self.run_, self.body = run, body
        self.status: int | None = None
        self.data: list[str] = []
        self.result: Any = None
        self.end = "pending"
        self.first_delta = threading.Event()

    def run(self) -> None:
        headers = {"Authorization": f"Bearer {self.run_.api_key}"}
        url = self.run_.base_url + "/chat/completions"
        try:
            with httpx2.Client(timeout=TIMEOUT) as http:
                if not self.body["stream"]:
                    r = http.post(url, json=self.body, headers=headers)
                    self.status = r.status_code
                    self.result = json.loads(r.text)
                    self.end = "complete"
                    return
                with http.stream("POST", url, json=self.body, headers=headers) as r:
                    self.status = r.status_code
                    if r.status_code != 200:
                        self.result = json.loads(r.read())
                        self.end = "status"
                        return
                    for line in r.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        self.data.append(line[6:])
                        if line[6:] == "[DONE]":
                            self.end = "done"
                            return
                        chunk = json.loads(line[6:])
                        if "error" in chunk:
                            self.result = chunk
                            self.end = "error"
                        elif any(c.get("delta", {}).get("content") for c in chunk.get("choices", [])):
                            self.first_delta.set()
                    if self.end == "pending":
                        self.end = "eof"
        except httpx2.HTTPError as e:
            self.end = f"abort ({type(e).__name__})"
        finally:
            self.first_delta.set()


class HealthPoller(threading.Thread):
    def __init__(self, run: Run):
        super().__init__(daemon=True)
        self.run_ = run
        self.statuses: list[str] = []  # transitions
        self.server_exited = False
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            if not self.run_.alive():
                self.server_exited = True
            h = self.run_.health(timeout=2)
            status = (h or {}).get("status", "none")
            if not self.statuses or self.statuses[-1] != status:
                self.statuses.append(status)
            self.stop.wait(1)


def went_down_and_up(statuses: list[str]) -> bool:
    """ready -> restarting (or starting) -> ready, as a subsequence."""
    want, i = ["ready", "down", "ready"], 0
    for s in statuses:
        kind = "down" if s in ("restarting", "starting") else s
        if i < 3 and kind == want[i]:
            i += 1
    return i == 3


def body(run: Run, report: Report) -> None:
    model = json.loads(httpx2.get(run.base_url + "/models", headers={"Authorization": f"Bearer {run.api_key}"}).text)
    model = model["data"][0]["id"]
    poller = HealthPoller(run)
    poller.start()
    a = Client(run, chat_body(model, True, 2048))
    a.start()
    if not a.first_delta.wait(900):
        raise serverrun.RunError("A sent no delta in 900 s")
    run.say(f"crash_check: A's first delta; data lines {len(a.data)}")
    b = Client(run, chat_body(model, False, 32))
    c = Client(run, chat_body(model, True, 32))
    b.start()
    time.sleep(0.5)  # B before C in the FIFO
    c.start()
    queued = False
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        h = run.health() or {}
        if h.get("queued") == 2 and h.get("running") == 1:
            queued = True
            break
        time.sleep(0.2)
    report.check("setup", queued and a.end == "pending", f"/health {run.health()}, A {a.end}")

    child = run.engine_child_pid()
    targets = run.engine_pids()
    run.say(f"crash_check: engine child {child}, engine {targets}, tree {serverrun.descendants(child or 0)}")
    if len(targets) != 1:
        raise serverrun.RunError(f"expected one build/ttiom under {child}, found {targets}")
    os.kill(targets[0], signal.SIGKILL)
    kill_t = time.time()
    run.say(f"crash_check: SIGKILL to {targets[0]}")

    for client in (a, b, c):
        client.join(1500)
    t_done = time.monotonic()
    while time.monotonic() - t_done < 30 and (not poller.statuses or poller.statuses[-1] != "ready"):
        time.sleep(1)
    time.sleep(2)
    poller.stop.set()
    poller.join()

    a_ok = (a.status == 503 and (a.result or {}).get("error", {}).get("code") == "engine_restarting") or (
        a.status == 200 and a.end in ("error", "eof") or a.end.startswith("abort")
    )
    report.check("A", a_ok, f"status {a.status}, end {a.end}, last {a.data[-1:]!r}, {a.result}"[:400])
    b_ok = b.status == 200 and b.end == "complete" and bool((b.result or {}).get("choices"))
    report.check(
        "B",
        b_ok,
        f"status {b.status}, {b.end}, finish {[x.get('finish_reason') for x in (b.result or {}).get('choices', [])]}",
    )
    c_fin = [
        ch.get("finish_reason")
        for d in c.data
        if d != "[DONE]"
        for ch in json.loads(d).get("choices", [])
        if ch.get("finish_reason")
    ]
    report.check(
        "C", c.status == 200 and c.end == "done" and bool(c_fin), f"status {c.status}, {c.end}, finish {c_fin}"
    )
    report.check("health", went_down_and_up(poller.statuses), " -> ".join(poller.statuses))
    report.check("server-alive", not poller.server_exited and run.alive(), f"server pid {run.server_pid}")

    after = [x for x in run.log_lines() if x.get("t", 0) >= kill_t - 1]
    kinds = [x.get("type") for x in after]
    exits = [x for x in after if x.get("type") == "engine_exit"]
    report.check(
        "log",
        all(k in kinds for k in ("engine_exit", "restart", "engine_ready")),
        f"engine_exit {json.dumps(exits[:1])}, restart {'restart' in kinds}, engine_ready {'engine_ready' in kinds}",
    )
    texts = [x.get("text", "") for x in after if x.get("type") == "engine"]
    reset = [t for t in texts if "job ended with status" in t or "resetting the device" in t or "reset done" in t]
    if run.fake:
        report.skip_fake("reset-lines", "no device-run under --fake")
    else:
        report.check("reset-lines", any("reset done" in t for t in reset), json.dumps(reset))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    run = Run(
        "crash-fake" if args.fake else "crash",
        extra={"log.traffic": "http"},
        budget_s=1800,
        fake=args.fake,
        fake_keys={"step_ms": 50, "eos_after": -1},
    )
    return serverrun.run_script(run, body)


if __name__ == "__main__":
    sys.exit(main())
