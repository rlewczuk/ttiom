# SPDX-License-Identifier: Apache-2.0
"""The Open Responses compliance suite against ttiom-server (003-SERVER/ACCEPTANCE spec § Open Responses suite).

    or_suite.py [--fake] [--tests-file FILE]

Runs `$TTIOM_BUN run test:compliance … --filter <id> --json` in `$TTIOM_OPENRESPONSES_DIR`, one test at a time (the
suite starts all its tests at once, each HTTP request limited to 30 s, and 1 Session serves one Request at a time),
on a server with `responses.dialect` openresponses and `defaults.thinking` false; on the device, after untimed
warm-up Requests until one decodes at >= 9 tok/s and prefills at >= 50 tok/s (at most 6, or 10 min). Every test id
but `image-input` and the `websocket-*` ones runs; an id in the suite (`--tests-file`, default the checkout's
src/lib/compliance-tests.ts) that this script does not know fails before the server starts. With --fake a failed
test whose errors are schema or content assertions on a 2xx response is SKIP (fake); an unexpected HTTP status, a
timeout or transport error, or a runner crash is FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx2

import serverrun
from serverrun import Report, Run

# The 17 top-level tests of compliance-tests.ts at dce9ddb (ACCEPTANCE research/tooling-facts.md § OR suite).
RUN = [
    "basic-response",
    "assistant-phase",
    "response-output-phase-schema",
    "streaming-response",
    "system-prompt",
    "tool-calling",
    "multi-turn",
    "compact-response",
    "compact-missing-model",
]
NOT_RUN = [
    "image-input",
    "websocket-response",
    "websocket-sequential-responses",
    "websocket-continuation",
    "websocket-reconnect-store-false-recovery",
    "websocket-previous-response-not-found",
    "websocket-failed-continuation-evicts-cache",
    "websocket-compact-new-chain",
]
TRANSPORT = re.compile(r"^HTTP \d{3}|timed out|fetch failed|ECONNREFUSED|Unable to connect|socket|aborted", re.I)


def suite_ids(tests_file: Path) -> list[str]:
    return re.findall(r'^    id: "([^"]+)",', tests_file.read_text(), re.M)


WARM_TEXT = (
    "A lighthouse keeper on a small northern island keeps a logbook of every ship that passes, the weather of each"
    " hour, the state of the lamp and the oil he burns. "
) * 9
WARM_PROMPT = WARM_TEXT + "Retell the logbook above as a short story of about two hundred words."


def warm_up(run: Run, model: str, max_requests: int = 6, max_s: float = 600) -> None:
    """Untimed Requests until one decodes at >= 9 tok/s and prefills at >= 50 tok/s (plan Decision 11): the
    suite's 30 s limit makes it a timed run, which starts after the engine's Host Cache fill."""
    body = {"model": model, "input": WARM_PROMPT, "reasoning": {"effort": "none"}, "max_output_tokens": 256}
    headers = {"Authorization": f"Bearer {run.api_key}"}
    t0 = time.monotonic()
    for n in range(1, max_requests + 1):
        before = len(run.access_lines())
        r = httpx2.post(run.base_url + "/responses", json=body, headers=headers, timeout=900)
        time.sleep(0.3)
        new = run.access_lines()[before:]
        a = new[-1] if new else {}
        prefill = (a.get("prompt_tokens") or 0) / max(a.get("prefill_ms") or 1, 1) * 1000
        decode = (a.get("completion_tokens") or 0) / max(a.get("decode_ms") or 1, 1) * 1000
        run.say(
            f"or_suite: warm-up {n}: {r.status_code}, prompt {a.get('prompt_tokens')} tokens at {prefill:.1f} tok/s,"
            f" completion {a.get('completion_tokens')} at {decode:.2f} tok/s, {time.monotonic() - t0:.0f} s in all"
        )
        if r.status_code == 200 and prefill >= 50 and decode >= 9:
            run.say(f"or_suite: warm after {n} warm-up Requests")
            return
        if time.monotonic() - t0 >= max_s:
            break
    run.say(f"or_suite: warm-up cap reached ({n} Requests, {time.monotonic() - t0:.0f} s); the suite runs anyway")


def run_one(run: Run, report: Report, bun: str, or_dir: Path, model: str, test_id: str) -> None:
    cmd = [
        bun,
        "run",
        "test:compliance",
        "--base-url",
        run.base_url,
        "--api-key",
        run.api_key,
        "--model",
        model,
        "--filter",
        test_id,
        "--json",
    ]
    try:
        # the package script runs `bun` by name
        env = dict(os.environ, PATH=f"{Path(bun).parent}:{os.environ.get('PATH', '')}")
        p = subprocess.run(cmd, cwd=or_dir, env=env, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        report.check(test_id, False, "the runner did not end in 600 s")
        return
    (run.dir / f"or-{test_id}.json").write_text(p.stdout)
    (run.dir / f"or-{test_id}.stderr").write_text(p.stderr)
    start = p.stdout.find("{")
    try:
        out = json.loads(p.stdout[start:]) if start >= 0 else None
    except ValueError:
        out = None
    results = [r for r in (out or {}).get("results", []) if r.get("id") == test_id]
    if p.returncode not in (0, 1) or not results:
        report.check(test_id, False, f"runner exit {p.returncode}, no result: {p.stderr[-300:]!r}")
        return
    r = results[0]
    errors = r.get("errors") or []
    detail = f"{r.get('status')} in {r.get('duration')} ms" + (f": {errors}"[:500] if errors else "")
    if r.get("status") == "passed":
        report.check(test_id, True, detail)
    elif run.fake and r.get("status") == "failed" and errors and not any(TRANSPORT.search(e) for e in errors):
        report.skip_fake(test_id, detail)
    else:
        report.check(test_id, False, detail)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--tests-file", type=Path)
    args = parser.parse_args()
    env = serverrun.machine_env()
    bun = env.get("TTIOM_BUN", "")
    or_dir = Path(env.get("TTIOM_OPENRESPONSES_DIR", ""))
    if not os.access(bun, os.X_OK) or not (or_dir / "bin" / "compliance-test.ts").is_file():
        print(f"FAIL setup: TTIOM_BUN ({bun!r}) or TTIOM_OPENRESPONSES_DIR ({str(or_dir)!r}) unusable")
        return 1
    tests_file = args.tests_file or or_dir / "src" / "lib" / "compliance-tests.ts"
    ids = suite_ids(tests_file)
    unknown = [i for i in ids if i not in RUN + NOT_RUN]
    missing = [i for i in RUN if i not in ids]
    if unknown or missing:
        print(f"FAIL suite-ids: {tests_file}: unknown {unknown}, missing {missing}")
        return 1
    print(f"or_suite: {len(ids)} ids in {tests_file}: running {len(RUN)}, not {', '.join(NOT_RUN)}")
    if not (or_dir / "node_modules").is_dir():
        print(f"or_suite: bun install --frozen-lockfile --ignore-scripts in {or_dir}")
        subprocess.run([bun, "install", "--frozen-lockfile", "--ignore-scripts"], cwd=or_dir, check=True)

    run = Run(
        "or-fake" if args.fake else "or",
        extra={"responses.dialect": "openresponses", "defaults.thinking": False},
        budget_s=1800,
        fake=args.fake,
    )

    def body(run: Run, report: Report) -> None:
        commit = subprocess.run(
            ["git", "-C", str(or_dir), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        model = serverrun.get_key(run.config, "model.id", "deepseek-v4.1-flash")
        run.say(f"or_suite: openresponses {commit}, bun {bun}, model {model}")
        if not run.fake:
            warm_up(run, model)
        for test_id in RUN:
            run_one(run, report, bun, or_dir, model, test_id)

    return serverrun.run_script(run, body)


if __name__ == "__main__":
    sys.exit(main())
