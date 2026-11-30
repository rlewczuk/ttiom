# SPDX-License-Identifier: Apache-2.0
"""The agent-harness task of 003-SERVER/ACCEPTANCE (spec § Agent harnesses (b)): opencode and omp as clients.

    agent_task.py setup <repo>        writes <repo>/acceptance-task/ (numbers, result, check.py, long.txt)
    agent_task.py prompt [--long-write | --long-prefill]   prints the fixed task text
    agent_task.py check <repo> <server log> [--harness-exit N]
    agent_task.py check-long-write <repo> <server log> [--harness-exit N]
    agent_task.py check-long-prefill <server log> [--harness-exit N] [--answer FILE]
    agent_task.py run <opencode|omp> [--case local|responses|dns] [--fake] [--parts task,long-write,long-prefill]

The checkers read a server log with `log.traffic` `http` (one harness session's lines; `run` writes one slice per
part, `<run dir>/<part>.server.log`) and print one PASS / FAIL line per item; exit 0 only when none failed.

`run` is one server run (serverrun.Run): a `git clone --local` of HEAD as the harness's working directory and a
scratch HOME holding only the client config of docs/SERVER.md § Clients, both under
`$TTIOM_TMP_DIR/<checkout dir name>/server-acceptance/` (scripts/clean-tmp removes them); then each part as a fresh
harness session under `env -i` (PATH, TERM, TTIOM_API_KEY, HOME only), recorded in `<run dir>/<part>.harness.json`,
and the part's checker. `--case responses|dns`: omp at the machine's host name (the doc's two non-local cases).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import serverrun
from serverrun import REPO, Report, Run

TASK_DIR = "acceptance-task"
NUMBERS = [417, 2983, 56, 1204, 789, 3341, 92, 6605, 158, 4470]

CHECK_PY = """\
# Written by tools/server-acceptance/agent_task.py setup: prints OK <sum> or FAIL, and writes check.ran.
import pathlib
import sys

here = pathlib.Path(__file__).resolve().parent
(here / "check.ran").write_text("ran\\n")
numbers = [int(x) for x in (here / "numbers.txt").read_text().split()]
try:
    result = int((here / "result.txt").read_text().strip())
except ValueError:
    result = None
if result == sum(numbers):
    print(f"OK {result}")
else:
    print("FAIL")
    sys.exit(1)
"""

# long.txt: numbered lines of words drawn by a fixed LCG; 4,551 tokens (27,774 bytes) of the model's tokenizer.
WORDS = (
    "river stone garden window copper silver morning evening market harbor engine signal paper candle forest "
    "valley bridge castle meadow thunder winter summer basket ladder mirror pocket rocket saddle tunnel violin "
    "anchor beacon cactus dragon falcon glacier hammer island jacket kettle lantern marble needle orchard parrot "
    "quartz rabbit spider tiger umbrella velvet walnut yellow zebra planet number letter circle square"
).split()
LONG_LINES = 340
LONG_WORDS_PER_LINE = 11

TASK_PROMPT = (
    "This is an acceptance test of your tools. Do these steps in order, each with the tool named, and nothing else:\n"
    "1. Read the file acceptance-task/numbers.txt with your file-read tool.\n"
    "2. Add up the ten integers in it.\n"
    "3. With your file-edit tool, replace the text TODO in acceptance-task/result.txt by the sum (digits only).\n"
    "4. Run `python3 acceptance-task/check.py` with your shell tool.\n"
    "5. Reply with the line that check.py printed."
)
LONG_WRITE_PROMPT = (
    "This is an acceptance test of your file-write tool. Do these steps in order:\n"
    "1. Read the whole file acceptance-task/long.txt with your file-read tool.\n"
    "2. Create the file acceptance-task/copy.txt holding exactly the text of long.txt, in ONE call of your "
    "file-write tool, with the whole text as its content argument. Do not use a shell command for it, do not "
    "split it into several calls, and leave out any line-number prefixes the read tool shows.\n"
    "3. Reply with the word done."
)
LONG_PREFILL_QUESTION = (
    "The whole text of docs/architecture.md is in this message. Answer from that text only, without using any "
    "tools: what is the title of its section 5? Reply in one short line."
)

READ_TOOLS = {"read"}
EDIT_TOOLS = {"edit", "write", "multiedit", "patch", "apply_patch", "ast_edit"}
SHELL_TOOLS = {"bash", "shell"}
WRITE_TOOLS = {"write"}


def long_text() -> str:
    x = 20261122
    lines = []
    for i in range(1, LONG_LINES + 1):
        words = []
        for _ in range(LONG_WORDS_PER_LINE):
            x = (x * 1103515245 + 12345) % 2**31
            words.append(WORDS[(x >> 16) % len(WORDS)])
        lines.append(f"{i:03d} " + " ".join(words))
    return "\n".join(lines) + "\n"


def setup(repo: Path) -> Path:
    d = repo / TASK_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "numbers.txt").write_text("\n".join(str(n) for n in NUMBERS) + "\n")
    (d / "result.txt").write_text("TODO\n")
    (d / "check.py").write_text(CHECK_PY)
    (d / "long.txt").write_text(long_text())
    for stale in ("check.ran", "copy.txt"):
        (d / stale).unlink(missing_ok=True)
    return d


def prompt(kind: str = "task") -> str:
    return {"task": TASK_PROMPT, "long-write": LONG_WRITE_PROMPT, "long-prefill": LONG_PREFILL_QUESTION}[kind]


# -- the server log --------------------------------------------------------------------------------------------


def read_log(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open() as f:
        for raw in f:
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
    return out


@dataclass
class Exchange:
    """One HTTP Request with its response as `traffic` lines show it, and its `access` line."""

    conn: int
    t: float
    method: str
    path: str
    body: str
    status: int | None = None
    out_body: str | None = None
    data: list[tuple[float, str]] = field(default_factory=list)
    end: str | None = None
    access: dict[str, Any] | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.body.encode()).hexdigest()

    def json_body(self) -> dict[str, Any] | None:
        try:
            body = json.loads(self.body)
        except ValueError:
            return None
        return body if isinstance(body, dict) else None

    def events(self) -> list[tuple[float, Any]]:
        """The SSE `data:` payloads in order, JSON-decoded (`[DONE]` as the string), with the time each was sent."""
        out = []
        for t, piece in self.data:
            for block in piece.split("\n\n"):
                for line in block.splitlines():
                    if line.startswith("data: "):
                        payload = line[len("data: ") :]
                        try:
                            out.append((t, json.loads(payload)))
                        except ValueError:
                            out.append((t, payload))
        return out


def exchanges(lines: list[dict[str, Any]]) -> list[Exchange]:
    """Requests in arrival order. A connection carries its Requests one after another, so its `access` lines (one
    per Request, written at its end) pair with its `traffic` `in` lines in order."""
    out: list[Exchange] = []
    current: dict[int, Exchange] = {}
    by_conn: dict[int, list[Exchange]] = {}
    for line in lines:
        if line.get("type") != "traffic":
            continue
        conn = line.get("conn")
        if line.get("dir") == "in":
            body = line.get("body", "")
            body = body if isinstance(body, str) else json.dumps(body, sort_keys=True)
            ex = Exchange(conn, line["t"], line.get("method", ""), line.get("path", ""), body)
            out.append(ex)
            current[conn] = ex
            by_conn.setdefault(conn, []).append(ex)
            continue
        ex = current.get(conn)
        if ex is None or line.get("dir") != "out":
            continue
        if "status" in line:
            ex.status = line["status"]
            ex.out_body = line.get("body")
        if "data" in line:
            ex.data.append((line["t"], line["data"]))
        if "end" in line:
            ex.end = line["end"]
    seen: dict[int, int] = {}
    for line in lines:
        if line.get("type") != "access" or not line.get("method"):
            continue
        conn = line.get("conn")
        i = seen.get(conn, 0)
        if i < len(by_conn.get(conn, [])):
            by_conn[conn][i].access = line
        seen[conn] = i + 1
    return out


def api_requests(exs: list[Exchange]) -> list[Exchange]:
    return [e for e in exs if e.method == "POST" and e.path.startswith("/v1/")]


def access_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The harness's `access` lines (every one but `/health`)."""
    return [a for a in lines if a.get("type") == "access" and a.get("method") and a.get("path") != "/health"]


def retried(exs: list[Exchange]) -> list[str]:
    counts: dict[str, int] = {}
    for e in api_requests(exs):
        counts[e.sha256] = counts.get(e.sha256, 0) + 1
    return [h for h, n in counts.items() if n > 1]


def tool_history(exs: list[Exchange]) -> tuple[dict[str, str], set[str]]:
    """Over every Request body: the assistant tool calls (call id → tool name) and the ids that have a tool result.
    Chat Completions `messages` (assistant `tool_calls`, `tool` messages) and Responses `input` items
    (`function_call`, `function_call_output`)."""
    calls: dict[str, str] = {}
    results: set[str] = set()
    for e in api_requests(exs):
        body = e.json_body() or {}
        for m in body.get("messages") or []:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    calls[tc.get("id", "")] = (tc.get("function") or {}).get("name", "")
            elif m.get("role") == "tool":
                results.add(m.get("tool_call_id", ""))
        items = body.get("input")
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function_call":
                calls[item.get("call_id", "")] = item.get("name", "")
            elif item.get("type") == "function_call_output":
                results.add(item.get("call_id", ""))
    return calls, results


def harness_exit_check(report: Report, harness_exit: int | None) -> None:
    if harness_exit is None:
        report.check("harness-exit", False, "not given (--harness-exit)")
    else:
        report.check("harness-exit", harness_exit == 0, f"exit {harness_exit}")


def statuses_check(report: Report, lines: list[dict[str, Any]]) -> None:
    acc = access_lines(lines)
    bad = [a for a in acc if a.get("status") != 200 or a.get("error_code")]
    report.check(
        "access-200",
        bool(acc) and not bad,
        f"{len(acc)} access lines" + (f", not 200 or with error_code: {json.dumps(bad)}" if bad else ""),
    )


def check_task(repo: Path, log: Path, harness_exit: int | None, report: Report) -> None:
    d = repo / TASK_DIR
    result = (d / "result.txt").read_text().strip() if (d / "result.txt").exists() else None
    report.check("result-sum", result == str(sum(NUMBERS)), f"result.txt {result!r}, sum {sum(NUMBERS)}")
    report.check("check-ran", (d / "check.ran").exists(), str(d / "check.ran"))
    lines = read_log(log)
    exs = exchanges(lines)
    calls, results = tool_history(exs)
    for kind, names in (("read", READ_TOOLS), ("edit", EDIT_TOOLS), ("shell", SHELL_TOOLS)):
        done = sorted({n for i, n in calls.items() if n in names and i in results})
        report.check(f"tool-{kind}", bool(done), f"answered calls: {done}; all calls: {sorted(set(calls.values()))}")
    statuses_check(report, lines)
    again = retried(exs)
    report.check(
        "no-retry", not again, f"{len(api_requests(exs))} Requests" + (f", repeated: {again}" if again else "")
    )
    harness_exit_check(report, harness_exit)


@dataclass
class ToolCallStream:
    """One tool call as streamed in a Response: its name, argument deltas and the joined arguments."""

    name: str = ""
    deltas: int = 0
    arguments: str = ""


def streamed_tool_calls(ex: Exchange) -> list[ToolCallStream]:
    calls: dict[Any, ToolCallStream] = {}
    for _, ev in ex.events():
        if not isinstance(ev, dict):
            continue
        for choice in ev.get("choices") or []:
            for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                call = calls.setdefault(("chat", tc.get("index", 0)), ToolCallStream())
                fn = tc.get("function") or {}
                call.name = call.name or fn.get("name") or ""
                if fn.get("arguments"):
                    call.deltas += 1
                    call.arguments += fn["arguments"]
        kind = ev.get("type", "")
        if kind == "response.output_item.added" and (ev.get("item") or {}).get("type") == "function_call":
            calls.setdefault(("resp", ev.get("output_index")), ToolCallStream()).name = ev["item"].get("name", "")
        elif kind == "response.function_call_arguments.delta" and ev.get("delta"):
            call = calls.setdefault(("resp", ev.get("output_index")), ToolCallStream())
            call.deltas += 1
            call.arguments += ev["delta"]
    return list(calls.values())


def is_keepalive(ev: Any, piece: str) -> bool:
    """A keep-alive before the first output: an SSE comment, or the usage chunk with `choices: []` and no
    completion tokens."""
    if piece.startswith(":"):
        return True
    if isinstance(ev, dict) and ev.get("choices") == [] and (ev.get("usage") or {}).get("completion_tokens") == 0:
        return True
    return False


def max_gap_after_first_output(ex: Exchange) -> float | None:
    first = None
    for i, (_, piece) in enumerate(ex.data):
        ev = None
        if piece.startswith("data: "):
            try:
                ev = json.loads(piece[len("data: ") :].strip())
            except ValueError:
                ev = piece
        if not is_keepalive(ev, piece):
            first = i
            break
    if first is None:
        return None
    ts = [t for t, _ in ex.data[first:]]
    return max((b - a for a, b in zip(ts, ts[1:], strict=False)), default=0.0)


def check_long_write(repo: Path, log: Path, harness_exit: int | None, report: Report) -> None:
    lines = read_log(log)
    exs = exchanges(lines)
    best: tuple[ToolCallStream, Exchange] | None = None
    for ex in api_requests(exs):
        for call in streamed_tool_calls(ex):
            if call.name in WRITE_TOOLS and (best is None or call.deltas > best[0].deltas):
                best = (call, ex)
    if best is None:
        report.check("write-call", False, "no write tool call in any Response")
    else:
        call, ex = best
        try:
            content = json.loads(call.arguments).get("content", "")
        except (ValueError, AttributeError):
            content = ""
        report.check(
            "write-call",
            call.deltas >= 3000,
            f"{call.deltas} argument deltas (≥ that many tokens), content {len(content)} chars, conn {ex.conn}",
        )
        acc = ex.access or {}
        report.check(
            "write-response",
            acc.get("status") == 200
            and (acc.get("completion_tokens") or 0) >= 3000
            and (acc.get("decode_ms") or 0) > 300000,
            json.dumps({k: acc.get(k) for k in ("status", "completion_tokens", "decode_ms", "finish_reason", "id")}),
        )
        gap = max_gap_after_first_output(ex)
        report.check("sse-gap", gap is not None and gap <= 30, f"max gap after the first output {gap} s")
        n = sum(1 for e in api_requests(exs) if e.sha256 == ex.sha256)
        report.check("no-retry", n == 1, f"its body sent {n} time(s)")
    d = repo / TASK_DIR
    want = len((d / "long.txt").read_text()) if (d / "long.txt").exists() else 0
    have = len((d / "copy.txt").read_text()) if (d / "copy.txt").exists() else None
    report.check(
        "copy-length", have is not None and want > 0 and have >= 0.9 * want, f"copy.txt {have} of {want} chars"
    )
    statuses_check(report, lines)
    harness_exit_check(report, harness_exit)


def check_long_prefill(log: Path, harness_exit: int | None, answer: Path | None, report: Report) -> None:
    lines = read_log(log)
    exs = exchanges(lines)
    reqs = [e for e in api_requests(exs) if e.access]
    if not reqs:
        report.check("prefill-request", False, "no Request with an access line")
    else:
        ex = max(reqs, key=lambda e: e.access.get("prompt_tokens") or 0)
        acc = ex.access
        report.check(
            "prefill-request",
            (acc.get("prompt_tokens") or 0) > 45000
            and (acc.get("prefill_ms") or 0) > 300000
            and acc.get("status") == 200
            and bool(acc.get("finish_reason")),
            json.dumps(
                {k: acc.get(k) for k in ("status", "prompt_tokens", "prefill_ms", "queue_ms", "finish_reason", "id")}
            ),
        )
        n = sum(1 for e in api_requests(exs) if e.sha256 == ex.sha256)
        report.check("no-retry", n == 1, f"its body sent {n} time(s)")
    harness_exit_check(report, harness_exit)
    if answer is not None:
        text = answer.read_text().strip() if answer.exists() else ""
        report.check("answer", bool(text), repr(text[:200]))


# -- the harness runs ------------------------------------------------------------------------------------------

OPENCODE = Path.home() / ".opencode" / "bin" / "opencode"
OMP = Path.home() / ".local" / "bin" / "omp"
MODEL = "deepseek-v4.1-flash"
# The harness is run by its absolute path; its own directory stays off PATH (~/.local/bin also holds other agent
# CLIs, which the harness's shell tool must not find).
HARNESS_PATH = "/usr/local/bin:/usr/bin:/bin"
PARTS = ("task", "long-write", "long-prefill")
STOP_MARGIN_S = 120

OPENCODE_PERMISSION = {"*": "deny", "read": "allow", "edit": "allow", "bash": "allow"}
OMP_CONFIG = f"""\
# Written by tools/server-acceptance/agent_task.py run: updates, telemetry, judge and spotlight off.
update:
  auto: false
startup:
  checkUpdate: false
marketplace:
  autoUpdate: "off"
telemetry:
  otlpExportEnabled: false
models:
  offline: true
  noJudge: true
  noSpotlight: true
tools:
  approvalMode: yolo
modelRoles:
  default: ttiom/{MODEL}
# omp's built-in local providers: llama.cpp's discovery probes 127.0.0.1:8080 (GET /models, /props, no key).
disabledProviders: [llama.cpp, lm-studio, ollama]
# One synchronous summary at the compaction threshold, no speculative ones before it (docs/SERVER.md § omp).
compaction:
  asyncEnabled: false
"""
OMP_FLAGS = [
    "--print",
    "--no-session",
    "--no-title",
    "--no-spotlight",
    "--no-judge",
    "--approval-mode",
    "yolo",
    "--provider",
    "ttiom",
    "--model",
    MODEL,
    # no web_search, eval, task or other networked tools
    "--tools",
    "read,bash,edit,write,glob,grep",
]
ENV_ONLY_NOT_SET = {
    "opencode": [
        "OPENCODE_DISABLE_AUTOUPDATE",
        "OPENCODE_DISABLE_MODELS_FETCH",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS",
        "OPENCODE_DISABLE_LSP_DOWNLOAD",
        "OPENCODE_DISABLE_CLAUDE_CODE",
    ],
    "omp": [
        "PI_STREAM_FIRST_EVENT_TIMEOUT_MS",
        "PI_STREAM_IDLE_TIMEOUT_MS",
        "PI_OPENAI_STREAM_IDLE_TIMEOUT_MS",
        "PI_CODING_AGENT_DIR",
        "PI_CONFIG_FILES",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    ],
}


def omp_counts_local(host: str) -> bool:
    """omp's local-host rule, on the URL's host string (research/harness-input-facts.md)."""
    h = host.lower().rstrip(".")
    return (
        h in {"localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]"}
        or h.startswith(("10.", "192.168."))
        or re.match(r"172\.(1[6-9]|2\d|3[01])\.", h) is not None
        or h.endswith(".local")
    )


def non_local_address() -> tuple[str, str]:
    """The machine's own host name and the address it resolves to; refused when omp would count it as local or it
    resolves to a loopback address."""
    import ipaddress

    name = socket.gethostname()
    out = subprocess.run(["getent", "hosts", name], capture_output=True, text=True).stdout.split()
    if not out:
        raise serverrun.RunError(f"getent hosts {name}: no address")
    addr = out[0]
    if ipaddress.ip_address(addr).is_loopback:
        raise serverrun.RunError(f"{name} resolves to the loopback address {addr}: not a non-local case")
    if omp_counts_local(name):
        raise serverrun.RunError(f"omp counts the host name {name} as local: not a non-local case")
    return name, addr


def opencode_config(base_url: str) -> dict[str, Any]:
    _, body = next(b for b in serverrun.code_blocks(serverrun.doc_section("### opencode")) if b[0] == "json")
    config = json.loads(body)
    config["provider"]["ttiom"]["options"]["baseURL"] = base_url
    config.update(
        {
            "model": f"ttiom/{MODEL}",
            "small_model": f"ttiom/{MODEL}",
            "autoupdate": False,
            "share": "disabled",
            "permission": OPENCODE_PERMISSION,
            # a summary only at the compaction itself, no background ones before it (docs/SERVER.md § opencode)
            "compaction": {"background": False},
        }
    )
    return config


def omp_models_yml(base_url: str, case: str) -> str:
    section = serverrun.doc_section("### omp")
    _, body = next(b for b in serverrun.code_blocks(section) if b[0] == "yaml")
    text = body.replace("http://127.0.0.1:8080/v1", base_url, 1)
    if case == "responses":
        text = text.replace("api: openai-completions", "api: openai-responses", 1)
    if case != "local":
        compat = re.search(r"compat: \{[^}]*\}", section).group(0)
        m = re.search(r"^( *)maxTokens: .*$", text, re.M)
        text = text[: m.end()] + f"\n{m.group(1)}{compat}" + text[m.end() :]
    return text


@dataclass
class Harness:
    name: str
    exe: Path
    home_files: dict[str, str]
    settings: list[str]

    def argv(self, part: str, prefill_file: str) -> tuple[list[str], str | None]:
        """The harness's argv for a part and the file given as its stdin (None: /dev/null)."""
        text = prompt(part)
        if self.name == "opencode":
            argv = [str(self.exe), "run", "--title", f"acceptance {part}", "--model", f"ttiom/{MODEL}", text]
            return argv, prefill_file if part == "long-prefill" else None
        files = [f"@{prefill_file}"] if part == "long-prefill" else []
        return [str(self.exe), *OMP_FLAGS, *files, text], None


def make_harness(name: str, case: str, base_url: str) -> Harness:
    if name == "opencode":
        files = {".config/opencode/opencode.json": json.dumps(opencode_config(base_url), indent=2) + "\n"}
        settings = [
            "opencode.json autoupdate: false (no update check or notice)",
            'opencode.json share: "disabled"',
            f"opencode.json permission: {json.dumps(OPENCODE_PERMISSION)} (tools run without prompts)",
            f"opencode.json model and small_model: ttiom/{MODEL}",
            "--title on every run (no title Request)",
            "opencode.json compaction.background: false (no background summaries before automatic compaction)",
            "telemetry: no config setting found in opencode 1.19.6 (absent)",
        ]
        return Harness(name, OPENCODE, files, settings)
    files = {".omp/agent/models.yml": omp_models_yml(base_url, case), ".omp/agent/config.yml": OMP_CONFIG}
    settings = [
        "config.yml update.auto: false, startup.checkUpdate: false, marketplace.autoUpdate: off",
        "config.yml telemetry.otlpExportEnabled: false",
        "config.yml models.offline, models.noJudge, models.noSpotlight: true",
        "config.yml tools.approvalMode: yolo and --approval-mode yolo (tools run without prompts)",
        f"config.yml modelRoles.default: ttiom/{MODEL}; flags --provider ttiom --model {MODEL}",
        "flags --no-session --no-title --no-spotlight --no-judge --tools read,bash,edit,write,glob,grep",
        "config.yml disabledProviders: llama.cpp, lm-studio, ollama (no discovery probes of the local ports)",
        "config.yml compaction.asyncEnabled: false (no speculative summaries before the compaction threshold)",
    ]
    if case != "local":
        settings.append("models.yml compat: the doc's streamFirstEventTimeoutMs/streamIdleTimeoutMs (non-local case)")
    return Harness(name, OMP, files, settings)


def scratch_root() -> Path:
    env = serverrun.machine_env()
    return Path(env.get("TTIOM_TMP_DIR", "/tmp")) / REPO.name / "server-acceptance"


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def make_clone(dest: Path, commit: str) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # --no-hardlinks: $TTIOM_TMP_DIR is on another file system than the checkout.
    subprocess.run(
        ["git", "clone", "--quiet", "--local", "--no-hardlinks", "--no-checkout", str(REPO), str(dest)], check=True
    )
    git("checkout", "--quiet", "--detach", commit, cwd=dest)


def make_home(dest: Path, files: dict[str, str]) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    for rel, text in files.items():
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text(text)


def env_part(api_key: str, home: Path) -> list[str]:
    return [f"PATH={HARNESS_PATH}", "TERM=dumb", f"TTIOM_API_KEY={api_key}", f"HOME={home}"]


def shown(argv: list[str], api_key: str, stdin: str | None) -> str:
    line = shlex.join(argv).replace(api_key, "[redacted]")
    return line + (f" < {shlex.quote(stdin)}" if stdin else " < /dev/null")


def session_processes(sid: int) -> list[dict[str, Any]]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit() and serverrun._session(int(d.name)) == sid:
            out.append({"pid": int(d.name), "cmdline": serverrun._cmdline(int(d.name))})
    return out


def run_harness(
    argv: list[str], cwd: Path, stdin: Path | None, out: Path, err: Path, timeout: float
) -> tuple[int | None, float, bool, list[dict[str, Any]]]:
    """argv in its own session; → (exit status, seconds, timed out, processes of its session left after it)."""
    t0 = time.monotonic()
    timed_out = False
    with out.open("wb") as o, err.open("wb") as e, stdin.open("rb") if stdin else open(os.devnull, "rb") as i:
        proc = subprocess.Popen(argv, cwd=cwd, stdin=i, stdout=o, stderr=e, start_new_session=True)
        try:
            proc.wait(timeout=max(timeout, 1))
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_group(proc)
    seconds = round(time.monotonic() - t0, 1)
    return proc.returncode, seconds, timed_out, sweep_session(proc.pid)


def stop_group(proc: subprocess.Popen) -> None:
    """SIGTERM to the process group of `proc` (started with start_new_session), SIGKILL after 15 s."""
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def sweep_session(sid: int) -> list[dict[str, Any]]:
    """SIGTERM to every process left in session `sid`; → those processes."""
    left = session_processes(sid)
    for p in left:
        try:
            os.kill(p["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    return left


def log_slice(src: Path, dest: Path, t0: float, t1: float) -> None:
    with src.open() as f, dest.open("w") as o:
        for raw in f:
            try:
                t = json.loads(raw).get("t", 0)
            except ValueError:
                continue
            if t0 <= t <= t1:
                o.write(raw)


class PartReport(Report):
    """A part's checker lines, named `<part>/<check>` in the run's report."""

    def __init__(self, main: Report, part: str):
        super().__init__(main.say)
        self.main = main
        self.part = part

    def add(self, verdict: str, name: str, detail: str = "") -> None:
        self.results.append({"check": name, "result": verdict, "detail": detail})
        self.main.add(verdict, f"{self.part}/{name}", detail)


def home_listing(home: Path, depth: int = 4) -> dict[str, list[int]]:
    """What the harness left in its scratch HOME: [files, bytes] per path of up to `depth` components."""
    out: dict[str, list[int]] = {}
    for p in home.rglob("*"):
        if p.is_file():
            entry = out.setdefault(str(Path(*p.relative_to(home).parts[:depth])), [0, 0])
            entry[0] += 1
            entry[1] += p.stat().st_size
    return dict(sorted(out.items()))


def _cwd(pid: int) -> str:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return ""


def harness_pids(exe: str) -> set[int]:
    """The user's processes whose command line starts with the harness executable."""
    return {p for p in serverrun._ppids() if serverrun._cmdline(p).startswith(exe)}


def harness_left_check(report: Report, exe: str, before: set[int], clone: Path | None = None) -> bool:
    """no-harness-left: no harness process but those in `before` (running before the run, named in the detail).
    With `clone`, only processes working in it count (other Workers run the same harnesses in their own dirs)."""
    now = harness_pids(exe)
    if clone is not None:
        now = {p for p in now if _cwd(p).startswith(str(clone))}
    left, pre = sorted(now - before), sorted(now & before)
    detail = json.dumps([serverrun._cmdline(p) for p in left]) if left else "none"
    if pre:
        shown_pre = [{"pid": p, "cmdline": serverrun._cmdline(p)} for p in pre]
        detail += f"; pre-existing, not counted: {json.dumps(shown_pre)}"
    return report.check("no-harness-left", not left, detail)


def run_main(args: argparse.Namespace) -> int:
    harness_name, case = args.harness, args.case
    if case != "local" and harness_name != "omp":
        raise SystemExit("--case responses|dns: omp only (docs/SERVER.md's two non-local cases)")
    parts = [p for p in args.parts.split(",") if p]
    if any(p not in PARTS for p in parts):
        raise SystemExit(f"--parts: each of {', '.join(PARTS)}")
    state = serverrun.git_state()
    if state["dirty"] and not args.fake:
        raise SystemExit("the tracked tree is dirty: a device run tests a commit (commit first)")
    prefill_file = args.prefill_file or ("docs/ENGINE-JSONL.md" if args.fake else "docs/architecture.md")
    extra: dict[str, Any] = {"log.traffic": "http"}
    host_name = host_addr = None
    if case != "local":
        host_name, host_addr = non_local_address()
        extra["listen.http"] = f"{host_addr}:8080"
    name = harness_name + ("" if case == "local" else f"-{case}") + ("-fake" if args.fake else "")
    budget = 7200 if case == "local" else 1800
    run = Run(name, extra=extra, budget_s=budget, fake=args.fake)
    base_url = run.base_url if case == "local" else f"http://{host_name}:8080/v1"
    harness = make_harness(harness_name, case, base_url)
    root = scratch_root()
    clone, home = root / harness_name, root / f"{harness_name}-home"
    make_clone(clone, state["commit"])
    make_home(home, harness.home_files)
    setup(clone)
    env = env_part(run.api_key, home)
    record: dict[str, Any] = {
        "harness": harness_name,
        "case": case,
        "base_url": base_url,
        "listen.http": serverrun.get_key(run.build_config(), "listen.http"),
        "host": {"name": host_name, "address": host_addr} if host_name else None,
        "commit": state["commit"],
        "clone": str(clone),
        "home": str(home),
        "home_files": harness.home_files,
        "settings": harness.settings,
        "env_only_not_set": ENV_ONLY_NOT_SET[harness_name],
        "env": [e.replace(run.api_key, "[redacted]") for e in env],
        "prefill_file": prefill_file,
        "parts": {},
    }

    def body(run: Run, report: Report) -> None:
        before = harness_pids(str(harness.exe))  # a harness the user already runs is not the run's leftover
        deadline = time.monotonic() + run.budget_s - STOP_MARGIN_S
        argv = ["env", "-i", *env, str(harness.exe), "--version"]
        status, seconds, _, _ = run_harness(
            argv, clone, None, run.dir / "version.stdout", run.dir / "version.stderr", 60
        )
        record["version"] = {
            "command": shown(argv, run.api_key, None),
            "exit": status,
            "stdout": (run.dir / "version.stdout").read_text().strip(),
        }
        run.say(f"agent_task: {harness_name} --version: {record['version']['stdout']!r} (exit {status})")
        for part in parts:
            hargv, stdin = harness.argv(part, prefill_file)
            argv = ["env", "-i", *env, *hargv]
            command = shown(argv, run.api_key, stdin)
            run.say(f"agent_task: {part}: {command}")
            t0 = time.time()
            out, err = run.dir / f"{part}.stdout", run.dir / f"{part}.stderr"
            status, seconds, timed_out, left = run_harness(
                argv, clone, clone / stdin if stdin else None, out, err, deadline - time.monotonic()
            )
            time.sleep(1)  # the access line of the last Response
            t1 = time.time()
            part_log = run.dir / f"{part}.server.log"
            log_slice(run.log_path, part_log, t0 - 0.5, t1)
            rec = {
                "command": command,
                "cwd": str(clone),
                "exit": status,
                "seconds": seconds,
                "timed_out": timed_out,
                "left_processes": left,
                "stdout": str(out),
                "stderr": str(err),
                "server_log": str(part_log),
                "t": [t0, t1],
            }
            record["parts"][part] = rec
            (run.dir / f"{part}.harness.json").write_text(json.dumps(rec, indent=2) + "\n")
            run.say(f"agent_task: {part}: exit {status} after {seconds} s" + (" (timeout)" if timed_out else ""))
            if left:
                run.say(f"agent_task: {part}: processes left, sent SIGTERM: {json.dumps(left)}")
            sub = PartReport(report, part)
            if part == "task":
                check_task(clone, part_log, status, sub)
            elif part == "long-write":
                check_long_write(clone, part_log, status, sub)
            else:
                check_long_prefill(part_log, status, out, sub)
            rec["results"] = sub.results
            (run.dir / f"{part}.harness.json").write_text(json.dumps(rec, indent=2) + "\n")
        harness_left_check(report, str(harness.exe), before)

    try:
        return serverrun.run_script(run, body)
    finally:
        record["home_after"] = home_listing(home)
        (run.dir / "harness.json").write_text(json.dumps(record, indent=2) + "\n")
        run.say(f"agent_task: record {run.dir / 'harness.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup")
    p.add_argument("repo", type=Path)
    p = sub.add_parser("prompt")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--long-write", action="store_true")
    g.add_argument("--long-prefill", action="store_true")
    for cmd in ("check", "check-long-write"):
        p = sub.add_parser(cmd)
        p.add_argument("repo", type=Path)
        p.add_argument("log", type=Path)
        p.add_argument("--harness-exit", type=int)
    p = sub.add_parser("check-long-prefill")
    p.add_argument("log", type=Path)
    p.add_argument("--harness-exit", type=int)
    p.add_argument("--answer", type=Path, help="the harness's stdout")
    p = sub.add_parser("run")
    p.add_argument("harness", choices=["opencode", "omp"])
    p.add_argument("--case", choices=["local", "responses", "dns"], default="local")
    p.add_argument("--fake", action="store_true", help="build/ttiom --fake-backend (host dry run)")
    p.add_argument("--parts", default=",".join(PARTS))
    p.add_argument("--prefill-file", help="the long prefill's file, relative to the clone")
    args = parser.parse_args()

    if args.cmd == "setup":
        print(setup(args.repo))
        return 0
    if args.cmd == "prompt":
        print(prompt("long-write" if args.long_write else "long-prefill" if args.long_prefill else "task"))
        return 0
    if args.cmd == "run":
        return run_main(args)
    report = Report()
    checks: dict[str, Callable[[], None]] = {
        "check": lambda: check_task(args.repo, args.log, args.harness_exit, report),
        "check-long-write": lambda: check_long_write(args.repo, args.log, args.harness_exit, report),
        "check-long-prefill": lambda: check_long_prefill(args.log, args.harness_exit, args.answer, report),
    }
    checks[args.cmd]()
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
