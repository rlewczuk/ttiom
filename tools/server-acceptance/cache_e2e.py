# SPDX-License-Identifier: Apache-2.0
"""006-CACHE/E2E: scripted coding Conversations through omp and opencode against build/ttiom-server, measuring the
Prompt Cache (its spec § Runs, § Measures).

    cache_e2e.py run <omp-chat|omp-responses|opencode> [--fake] [--pause-s S] [--parts …] [--no-pruning]
    cache_e2e.py report <run dir>

`run` is one server run (serverrun.Run) with `log.traffic` `all` and `log.cache` `all`, the engine's
`prompt_cache.log.dir` the run dir and its SSD Tier in `$TTIOM_TMP_DIR/<checkout>/cache-e2e/ssd` (wiped first). Raw
logs: `$TTIOM_DATA_DIR/cache-e2e/<UTC stamp>-<run>/`. The harness works in a scratch clone of HEAD with a scratch
HOME (agent_task's), under `env -i` (PATH, TERM, TTIOM_API_KEY, HOME). The parts (`--parts`, a comma list):

- `omp-chat`: `p1-10,pause,p11-20,fork` (fork: omp RPC `fork` at prompt 16's user entry, then the 2 fork prompts);
- `omp-responses`: `p1-10,restart,p11-14,compact,p15-20` (restart: a clean server stop and start, omp stays up);
- `opencode`: `p1-20,fork` (fork: `run --session <id> --fork`, at the session's end).

omp runs as one `--mode rpc` process per run (every frame in `omp-rpc.jsonl`), opencode as one `--standalone run
--format json` process per prompt. A watcher thread GETs each Request's Entry and `/v1/ttiom/cache` right after its
`cache` log line (`cache-gets.jsonl`); `events.jsonl` has the prompt windows and the pause, restart, compact and fork
times. A device run first waits for a quiet machine (MemAvailable ≥ 168 GiB, no build or test process; up to
`--gate-wait`, else exit 75), and puts the engine in a 150 GiB scope. `report` (also run at the end of `run`) writes
`report.md` and the `cache` key of `summary.json` (cache_report.py).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import agent_task
import cache_report
import serverrun
from serverrun import Report, Run, RunError

MODEL = agent_task.MODEL
PROMPT_LIMIT_S = 1200
STOP_MARGIN_S = agent_task.STOP_MARGIN_S
SCOPE_GIB = 150
GATE_MEM_GIB = 168
GATE_PATTERN = "cc1plus|ninja|ctest|test_"
SSD_MAX_GIB = 32
FORK_STABLE_S = 40
FORK_STABLE_MAX_S = 180
# the dry run's engine: </think> and the other specials likely enough to end the reasoning (else every turn runs to
# max_tokens), so turns are short
FAKE_KEYS = {"special_logit": 4}

PROMPTS = [
    "Read the file scripts/check-style and explain in at most 5 sentences what it checks.",
    "Use your search tool to find the files under src/prompt_cache that contain the word evict. "
    "List them, one per line.",
    "Read lines 1-80 of include/ttiom/prompt_cache/store.hpp and name the three most important public functions or "
    "classes it declares, one sentence each.",
    "Read lines 190-212 of GLOSSARY.md and explain the difference between a Cache Block and a Restore Point in at "
    "most 3 sentences.",
    "In GLOSSARY.md, the entry **Cache Group** has a one-line definition. With your edit tool, append this sentence "
    "to the end of that definition line: The client's prompt_cache_key names it. Then run `git diff --stat` with "
    "your shell tool and show its output.",
    "Run `git log --oneline -5` with your shell tool and summarize what the last five commits changed, one line each.",
    "Read lines 1-50 of scripts/device-run and explain in at most 3 sentences what its --ram option does.",
    "Search the files in tools/server-acceptance for the definition of the function engine_command. Say which file "
    "defines it and what it returns, in at most 2 sentences.",
    "Read lines 1-40 of tools/server-acceptance/cache_report.py and list the classes a Request can have.",
    "With your write tool, create the file notes/cache.md holding a 3-line summary of what you learned about the "
    "Prompt Cache so far.",
    "Read the file scripts/check-style once more and say in one sentence whether it runs ruff on python/tests.",
    "Search docs/engine.md for the text prompt_cache.ttl and quote the table row that gives its default.",
    "Read lines 1-40 of CMakePresets.json and list the names of the test presets it defines.",
    "With your edit tool, add a fourth line to notes/cache.md giving the default prompt_cache.ttl in hours.",
    "Run `git status --short` with your shell tool and say which files are changed or new.",
    "Read lines 1-60 of include/ttiom/prompt_cache/ssd.hpp and explain in at most 4 sentences what the SSD Tier "
    "stores.",
    "Search the docs directory for the words Reproducible Mode and say in one sentence what it does to the Prompt "
    "Cache.",
    "Undo your change to GLOSSARY.md by running `git checkout -- GLOSSARY.md` with your shell tool, then run "
    "`git diff --stat` and show its output.",
    "Read lines 1-30 of README.md and describe the project in one sentence.",
    "Summarize everything you did in this session in at most 6 bullet points.",
]
FORK_PROMPTS = [
    "Instead, read lines 1-20 of AGENTS.md and list the headings you see there.",
    "Summarize in two sentences what you just read.",
]
PREAMBLE = (
    "This is a scripted test of a coding session. Use only your read, search, edit, write and shell tools on this "
    "repository; never build, run tests or use the network, and keep the answer short. Task: "
)
DEFAULT_PARTS = {
    "omp-chat": "p1-10,pause,p11-20,fork",
    "omp-responses": "p1-10,restart,p11-14,compact,p15-20",
    "opencode": "p1-20,fork",
}
BUDGETS = {"omp-chat": 18000, "omp-responses": 12600, "opencode": 12600}
OMP_FLAGS = [
    "--mode",
    "rpc",
    "--approval-mode",
    "yolo",
    "--no-title",
    "--no-judge",
    "--no-spotlight",
    "--offline",
    "--provider",
    "ttiom",
    "--model",
    MODEL,
    "--tools",
    "read,bash,edit,write,glob,grep",
]
OMP_EVENTS = [
    "agent_start",
    "agent_end",
    "turn_start",
    "turn_end",
    "message_end",
    "auto_compaction_start",
    "auto_compaction_end",
    "manual_compaction_start",
    "manual_compaction_end",
    "auto_retry_start",
    "auto_retry_end",
    "notice",
    "extension_error",
    "session_info_update",
]
OMP_CACHE_COMPAT = "compat: { supportsPromptCacheKey: true, promptCacheSessionHeader: x-session-id }"
OMP_CONFIG_CACHE = """\
# cache_e2e: no cache warming (idle replays would hide the pause)
providers:
  cacheWarming: "off"
"""
# omp 19.0.1 refreshes the model catalog of every built-in provider at startup (their hosted /models endpoints),
# whatever models.offline and --offline say; a disabled provider is not refreshed (the dry run's connect trace).
OMP_BUILTIN_PROVIDERS = (
    "llama.cpp, lm-studio, ollama, factory-droid, commandcode, charm-hyper, github-copilot, google, google-vertex, "
    "groq, huggingface, qwen-portal, mistral, moonshot, deepseek, nanogpt, nvidia, ollama-cloud, openai, together, "
    "xai, xiaomi, xiaomi-token-plan-ams, xiaomi-token-plan-cn, xiaomi-token-plan-sgp, cerebras, zai, amazon-bedrock, "
    "minimax-code, minimax-code-cn, azure, minimax, minimax-cn, modular, cloudflare-ai-gateway, anthropic, venice, "
    "kilo, zenmux, alibaba-coding-plan"
)
# ... and fetches registry.npmjs.org/@openai/codex/latest unless this file is under 6 h old
OMP_CODEX_VERSION_FILE = ".omp/agent/codex-client-version.json"
# opencode 2.3.2 --standalone fetches models.opencode.ai's catalog; only this variable switches it off
OPENCODE_NO_FETCH = "OPENCODE_DISABLE_MODELS_FETCH=1"
# --no-pruning (untested: the device runs kept omp's default pruning, docs/PROMPT-CACHE.md § Harness settings): lines
# merged into OMP_CONFIG's one `compaction:` mapping (a second mapping would be refused or override the first)
OMP_COMPACTION_NO_PRUNING = """\
  # cache_e2e: no per-turn tool-result pruning (it edits the history the cache holds)
  supersedeReads: false
  dropUseless: false
"""


def prompt_text(label: str) -> str:
    """`p<n>` (1–20) or `f<n>` (the fork prompts), with the shared preamble."""
    m = re.fullmatch(r"([pf])(\d+)", label)
    if not m:
        raise ValueError(label)
    texts = PROMPTS if m.group(1) == "p" else FORK_PROMPTS
    return PREAMBLE + texts[int(m.group(2)) - 1]


def parse_parts(run_name: str, parts: str) -> list[tuple[str, list[str]]]:
    """[(part, prompt labels)]: `pN-M` gives pN … pM, `fork` the fork prompts, the others none."""
    allowed = set(DEFAULT_PARTS[run_name].split(","))
    out = []
    for part in [p for p in parts.split(",") if p]:
        m = re.fullmatch(r"p(\d+)-(\d+)", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if not 1 <= lo <= hi <= len(PROMPTS):
                raise ValueError(f"--parts: {part}")
            out.append((part, [f"p{i}" for i in range(lo, hi + 1)]))
        elif part in allowed:
            out.append((part, [f"f{i}" for i in range(1, len(FORK_PROMPTS) + 1)] if part == "fork" else []))
        else:
            raise ValueError(f"--parts: {part} (for {run_name}: {DEFAULT_PARTS[run_name]} or pN-M)")
    return out


# -- pure helpers on the harnesses' output ----------------------------------------------------------------------


def user_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content or [] if isinstance(c, dict))


def user_entry_id(entries: list[dict[str, Any]], text: str) -> str | None:
    """The id of the last session entry that is the user message `text` (omp `get_entries`)."""
    found = None
    for e in entries:
        m = e.get("message") or {}
        if e.get("type") == "message" and m.get("role") == "user" and user_text(m).strip() == text.strip():
            found = e.get("id")
    return found


def opencode_session_ids(stdout: str) -> list[str]:
    """The distinct `sessionID` values in opencode's `run --format json` output, in order of first appearance."""
    out: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, dict):
            sid = v.get("sessionID")
            if isinstance(sid, str) and sid not in out:
                out.append(sid)
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    for line in stdout.splitlines():
        try:
            walk(json.loads(line))
        except ValueError:
            continue
    return out


class ChunkJoiner:
    """omp RPC protocol 2: a frame over the transport limit comes as `rpc_chunk` frames (base64 `data`, `index` of
    `count`); → the whole frame once complete, else None."""

    def __init__(self) -> None:
        self.parts: dict[str, list[bytes]] = {}

    def push(self, frame: dict[str, Any]) -> dict[str, Any] | None:
        if frame.get("type") != "rpc_chunk":
            return frame
        parts = self.parts.setdefault(frame["chunkId"], [])
        parts.append(base64.b64decode(frame["data"]))
        if len(parts) < frame["count"]:
            return None
        del self.parts[frame["chunkId"]]
        return json.loads(b"".join(parts).decode())


# -- the machine gate --------------------------------------------------------------------------------------------


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def busy_processes() -> list[str]:
    return subprocess.run(["pgrep", "-a", GATE_PATTERN], capture_output=True, text=True).stdout.splitlines()


def quiet_gate(wait_s: float, say) -> dict[str, Any]:
    """Until MemAvailable ≥ 168 GiB and no build or test process runs; RunError after `wait_s`."""
    t0 = time.monotonic()
    last = 0.0
    while True:
        mem, busy = mem_available_gib(), busy_processes()
        if mem >= GATE_MEM_GIB and not busy:
            return {"mem_available_gib": round(mem, 1), "waited_s": round(time.monotonic() - t0)}
        if time.monotonic() - t0 > wait_s:
            raise GateTimeout(f"machine not quiet after {wait_s:.0f} s: MemAvailable {mem:.1f} GiB, busy {busy}")
        if time.monotonic() - last >= 300:
            last = time.monotonic()
            say(f"cache_e2e: gate: waiting (MemAvailable {mem:.1f} GiB, busy {busy[:5]})")
        time.sleep(10)


class GateTimeout(Exception):
    pass


# -- records -----------------------------------------------------------------------------------------------------


class Events:
    """`events.jsonl`; added to from the driver and from omp's reader thread."""

    def __init__(self, path: Path, say):
        self.path = path
        self.items: list[dict[str, Any]] = []
        self.say = say
        self.lock = threading.Lock()

    def add(self, event: str, **fields: Any) -> dict[str, Any]:
        with self.lock:
            e = {"t": time.time(), "event": event, **fields}
            self.items.append(e)
            with self.path.open("a") as f:
                f.write(json.dumps(e) + "\n")
        brief = {k: v for k, v in fields.items() if k not in ("stats", "result")}
        self.say(f"cache_e2e: {event} {json.dumps(brief) if brief else ''}".rstrip())
        return e


def api_get(base: str, key: str, path: str, timeout: float = 30) -> dict[str, Any] | None:
    req = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return {"http_status": e.code, "body": json.loads(e.read())}
        except ValueError:
            return {"http_status": e.code}
    except (OSError, ValueError):
        return None


def entry_path(entry: str) -> str:
    return "/v1/ttiom/cache/" + urllib.parse.quote(entry, safe="")


class Watcher(threading.Thread):
    """Tails server.log; after each `cache` line GETs its Entry, the `extra` Entries and `/v1/ttiom/cache` into
    cache-gets.jsonl."""

    def __init__(self, server: Run, out: Path):
        super().__init__(name="cache-watcher", daemon=True)
        self.server, self.out = server, out
        self.extra: list[str] = []
        self.stop_ = threading.Event()

    def run(self) -> None:
        pos, buf = 0, b""
        while not self.stop_.is_set():
            try:
                with self.server.log_path.open("rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos += len(chunk)
            except OSError:
                chunk = b""
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for raw in lines:
                try:
                    line = json.loads(raw)
                except ValueError:
                    continue
                if line.get("type") == "cache" and line.get("id"):
                    self.snapshot(line)
            if not chunk:
                self.stop_.wait(0.5)

    def snapshot(self, line: dict[str, Any]) -> None:
        r = self.server
        entries = {}
        for name in [line.get("entry"), *self.extra]:
            if name and name not in entries:
                entries[name] = api_get(r.http_base, r.api_key, entry_path(name))
        rec = {
            "t": time.time(),
            "id": line["id"],
            "entry": line.get("entry"),
            "stats": api_get(r.http_base, r.api_key, "/v1/ttiom/cache"),
            "entries": entries,
        }
        with self.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")


# -- the harness drivers -----------------------------------------------------------------------------------------


class PromptTimeout(RunError):
    pass


class OmpRpc:
    """One `omp --mode rpc` process; every frame in and out mirrored to `omp-rpc.jsonl`. The reader thread records
    omp's automatic compaction frames in `events`, whichever frame the driver waits for then."""

    def __init__(self, argv: list[str], cwd: Path, run_dir: Path, shown_argv: str, events: Events):
        self.events = events
        self.log_lock = threading.Lock()
        self.log = (run_dir / "omp-rpc.jsonl").open("a")
        self.stderr = (run_dir / "omp.stderr").open("ab")
        self.proc = subprocess.Popen(
            argv, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, start_new_session=True
        )
        self.frames: queue.Queue[dict[str, Any]] = queue.Queue()
        self.n = 0
        self.joiner = ChunkJoiner()
        self.command = shown_argv
        threading.Thread(target=self._read, name="omp-reader", daemon=True).start()

    def _mirror(self, direction: str, frame: dict[str, Any]) -> None:
        with self.log_lock:  # the reader thread and the driver's send
            self.log.write(json.dumps({"t": time.time(), "dir": direction, "frame": frame}) + "\n")
            self.log.flush()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            try:
                frame = json.loads(raw)
            except ValueError:
                self._mirror("out-text", {"text": raw.decode(errors="replace")[:4096]})
                continue
            whole = self.joiner.push(frame) if isinstance(frame, dict) else frame
            if whole is not None:
                self._mirror("out", whole)
                kind = whole.get("type") if isinstance(whole, dict) else None
                if kind in ("auto_compaction_start", "auto_compaction_end"):
                    self.events.add("compaction_auto_" + kind.rsplit("_", 1)[1], omp=kind)
                self.frames.put(whole)
        self.frames.put({"type": "_eof"})

    def send(self, frame: dict[str, Any]) -> str:
        self.n += 1
        frame = {"id": f"c{self.n}", **frame}
        self._mirror("in", frame)
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(frame) + "\n").encode())
        self.proc.stdin.flush()
        return frame["id"]

    def next_frame(self, deadline: float) -> dict[str, Any]:
        left = deadline - time.monotonic()
        if left <= 0:
            raise PromptTimeout("omp: no frame before the deadline")
        try:
            frame = self.frames.get(timeout=left)
        except queue.Empty as e:
            raise PromptTimeout("omp: no frame before the deadline") from e
        if frame.get("type") == "_eof":
            raise RunError(f"omp exited ({self.proc.poll()})")
        return frame

    def wait_for(self, deadline: float, pred) -> dict[str, Any]:
        while True:
            frame = self.next_frame(deadline)
            if pred(frame):
                return frame

    def call(self, frame: dict[str, Any], timeout: float = 120) -> dict[str, Any]:
        cid = self.send(frame)
        resp = self.wait_for(time.monotonic() + timeout, lambda f: f.get("type") == "response" and f.get("id") == cid)
        if not resp.get("success"):
            raise RunError(f"omp {frame.get('type')}: {resp.get('error')}")
        return resp.get("data") or {}

    def wait_ready(self) -> dict[str, Any]:
        return self.wait_for(time.monotonic() + 120, lambda f: f.get("type") == "ready")

    def prompt(self, text: str, limit_s: float) -> dict[str, Any]:
        """One user prompt to its settled end: `agent_end` without `willContinue`, then idle in `get_state`."""
        deadline = time.monotonic() + limit_s
        cid = self.send({"type": "prompt", "message": text})
        ended = False
        while not ended:
            f = self.next_frame(deadline)
            kind = f.get("type")
            if kind == "response" and f.get("id") == cid and not f.get("success"):
                raise RunError(f"omp prompt: {f.get('error')}")
            if kind == "agent_end" and f.get("willContinue") is not True:
                ended = True
        while True:
            state = self.call({"type": "get_state"}, timeout=max(1.0, deadline - time.monotonic()))
            if not state.get("isStreaming") and not state.get("isCompacting"):
                return state
            if time.monotonic() > deadline:
                raise PromptTimeout("omp: not idle within the prompt limit")
            time.sleep(1)

    def abort(self) -> None:
        with contextlib.suppress(Exception):
            self.send({"type": "abort"})

    def close(self) -> int | None:
        if self.proc.poll() is None:
            with contextlib.suppress(Exception):
                assert self.proc.stdin is not None
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                agent_task.stop_group(self.proc)
        agent_task.sweep_session(self.proc.pid)
        self.log.close()
        self.stderr.close()
        return self.proc.returncode


# -- harness setup -----------------------------------------------------------------------------------------------


def omp_models_yml(base_url: str, responses: bool) -> str:
    text = agent_task.omp_models_yml(base_url, "local")
    if responses:
        text = text.replace("api: openai-completions", "api: openai-responses", 1)
    m = re.search(r"^( *)maxTokens: .*$", text, re.M)
    return text[: m.end()] + f"\n{m.group(1)}{OMP_CACHE_COMPAT}" + text[m.end() :]


def harness_setup(name: str, base_url: str, home: Path, no_pruning: bool) -> tuple[Path, dict, list[str]]:
    """(executable, scratch HOME files, settings) of the run's harness."""
    if name == "opencode":
        config = agent_task.opencode_config(base_url)
        config["provider"]["ttiom"]["options"]["setCacheKey"] = True
        files = {".config/opencode/opencode.json": json.dumps(config, indent=2) + "\n"}
        settings = [
            "opencode.json provider options setCacheKey: true (prompt_cache_key; docs/SERVER.md § opencode)",
            "opencode.json autoupdate: false (no update check or notice)",
            'opencode.json share: "disabled"',
            f"opencode.json permission: {json.dumps(agent_task.OPENCODE_PERMISSION)} (tools run without prompts)",
            f"opencode.json model and small_model: ttiom/{MODEL}",
            "--standalone on every command (a private server, not the user's background service)",
            "--title cache-e2e on the first prompt (no title Request)",
            "telemetry: no config setting in opencode 2.3.2 (absent)",
            f"env -i also {OPENCODE_NO_FETCH} (no catalog fetch from models.opencode.ai)",
            "opencode.json compaction.background: false (automatic compaction on, no background summaries before it)",
        ]
        return agent_task.OPENCODE, files, settings
    config = agent_task.OMP_CONFIG + OMP_CONFIG_CACHE
    if no_pruning:
        config = config.replace("\ncompaction:\n", "\ncompaction:\n" + OMP_COMPACTION_NO_PRUNING, 1)
    config = re.sub(r"^disabledProviders: .*$", f"disabledProviders: [{OMP_BUILTIN_PROVIDERS}]", config, flags=re.M)
    files = {
        ".omp/agent/models.yml": omp_models_yml(base_url, name == "omp-responses"),
        ".omp/agent/config.yml": config,
        OMP_CODEX_VERSION_FILE: json.dumps({"version": "0.172.0", "checkedAt": int(time.time() * 1000)}) + "\n",
    }
    settings = [
        f"models.yml model {OMP_CACHE_COMPAT} (docs/SERVER.md § omp)",
        "models.yml api: " + ("openai-responses" if name == "omp-responses" else "openai-completions"),
        "config.yml update.auto: false, startup.checkUpdate: false, marketplace.autoUpdate: off",
        "config.yml telemetry.otlpExportEnabled: false",
        "config.yml models.offline, models.noJudge, models.noSpotlight: true; flags --offline --no-judge "
        "--no-spotlight --no-title",
        "config.yml tools.approvalMode: yolo and --approval-mode yolo (tools run without prompts)",
        "config.yml disabledProviders: every built-in provider (no probes of the local ports, no catalog refresh "
        "from hosted providers)",
        f"{OMP_CODEX_VERSION_FILE}: checkedAt the run's start (no registry.npmjs.org version check)",
        'config.yml providers.cacheWarming: "off" and RPC set_cache_warming {mode: off} (no idle replays)',
        "compaction.supersedeReads, compaction.dropUseless: "
        + ("false (pruning off)" if no_pruning else "defaults (true: per-turn tool-result pruning on)"),
        "automatic compaction: default (on), with config.yml compaction.asyncEnabled: false (one synchronous summary "
        "at the threshold, no speculative ones); reported when it happens",
        f"--session-dir {home}/sessions (session persistence, for fork)",
    ]
    return agent_task.OMP, files, settings


def traced(argv: list[str], trace: Path) -> list[str]:
    """argv under `strace -f -e trace=connect` (outside `env -i`): the record of every address the harness dials."""
    return ["strace", "-f", "-qq", "-e", "trace=connect", "-o", str(trace), *argv]


def external_connects(trace: str) -> list[str]:
    """The addresses a connect trace dialled other than loopback and Unix sockets (127.0.0.53, the local resolver,
    is loopback)."""
    out = []
    for m in re.finditer(r'inet_addr\("([0-9.]+)"\)|inet_pton\(AF_INET6, "([^"]+)"', trace):
        addr = m.group(1) or m.group(2)
        if not (addr.startswith("127.") or addr in ("::1", "::ffff:127.0.0.1")) and addr not in out:
            out.append(addr)
    return out


def connect_check(report: Report, run_dir: Path) -> None:
    traces = sorted(run_dir.glob("*.connect.strace"))
    seen: dict[str, list[str]] = {}
    for t in traces:
        for a in external_connects(t.read_text(errors="replace")):
            seen.setdefault(a, []).append(t.name)
    report.check(
        "no-external-connect",
        bool(traces) and not seen,
        f"{len(traces)} traces" + (f"; dialled: {json.dumps(seen)}" if seen else ", only loopback"),
    )


def free_port() -> int:
    """A free local port: other Workers' servers may hold the sample's 8080."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tt_metal_version() -> str:
    out = subprocess.run(["dpkg-query", "-W", "-f", "${Version}", "tt-metalium"], capture_output=True, text=True)
    return out.stdout.strip()


def ssd_block_names(ssd: Path) -> list[str]:
    return sorted(p.name for p in ssd.glob("*/blocks/*.blk"))


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


# -- run -----------------------------------------------------------------------------------------------------------


def wait_ssd_stable(run: Run, say) -> dict[str, Any] | None:
    """`GET /v1/ttiom/cache` once SSD `used_bytes` was unchanged for 40 s (the write-behind flush), at most 180 s."""
    t0 = time.monotonic()
    last_used, since = None, time.monotonic()
    stats = None
    while time.monotonic() - t0 < FORK_STABLE_MAX_S:
        stats = api_get(run.http_base, run.api_key, "/v1/ttiom/cache")
        used = ((stats or {}).get("tiers") or {}).get("ssd", {}).get("used_bytes")
        if used != last_used:
            last_used, since = used, time.monotonic()
        elif time.monotonic() - since >= FORK_STABLE_S:
            return stats
        time.sleep(5)
    say(f"cache_e2e: SSD used_bytes still changing after {FORK_STABLE_MAX_S} s; taking the last stats")
    return stats


def run_main(args: argparse.Namespace) -> int:
    name = args.run
    parts = parse_parts(name, args.parts or DEFAULT_PARTS[name])
    state = serverrun.git_state()
    if state["dirty"] and not args.fake:
        raise SystemExit("the tracked tree is dirty: a device run tests a commit (commit first)")
    root = agent_task.scratch_root().parent / "cache-e2e"
    ssd = root / "ssd"
    tag = "omp" if name.startswith("omp") else "opencode"
    clone, home = root / tag, root / f"{tag}-home"
    gate = None
    if not args.fake:
        try:
            gate = quiet_gate(args.gate_wait, print)
        except GateTimeout as e:
            print(f"cache_e2e: {e}")
            return 75
    if ssd.exists():
        shutil.rmtree(ssd)
    ssd.mkdir(parents=True)
    run_name = name + ("-no-pruning" if args.no_pruning else "") + ("-fake" if args.fake else "")
    run = Run(
        run_name,
        extra={"log.traffic": "all", "log.cache": "all", "listen.http": f"127.0.0.1:{free_port()}"},
        budget_s=BUDGETS[name],
        fake=args.fake,
        fake_keys=FAKE_KEYS,
        root="cache-e2e",
        scope_gib=None if args.fake else SCOPE_GIB,
    )
    run.engine_set = [
        f"prompt_cache.log.dir={run.dir}",
        "prompt_cache.ssd.dirs=" + json.dumps([{"path": str(ssd), "max_gib": SSD_MAX_GIB}]),
    ]
    exe, home_files, settings = harness_setup(name, run.base_url, home, args.no_pruning)
    agent_task.make_clone(clone, state["commit"])
    agent_task.make_home(home, home_files)
    (home / "sessions").mkdir(parents=True, exist_ok=True)
    env = agent_task.env_part(run.api_key, home)
    if tag == "opencode":
        # the one variable beyond the four (spec § Harness exception): no models.opencode.ai catalog fetch
        env.append(OPENCODE_NO_FETCH)
    events = Events(run.dir / "events.jsonl", run.say)
    record: dict[str, Any] = {
        "run": name,
        "harness": tag,
        "fake": args.fake,
        "pause_s": args.pause_s,
        "no_pruning": args.no_pruning,
        "base_url": run.base_url,
        "commit": state["commit"],
        "tt_metal": tt_metal_version(),
        "gate": gate,
        "clone": str(clone),
        "home": str(home),
        "ssd_dir": str(ssd),
        "home_files": home_files,
        "settings": settings,
        "env_only_not_set": [
            v
            for v in agent_task.ENV_ONLY_NOT_SET["omp" if tag == "omp" else "opencode"]
            if not any(e.startswith(v + "=") for e in env)
        ],
        "env": [e.replace(run.api_key, "[redacted]") for e in env],
        "parts_run": [p for p, _ in parts],
        "commands": [],
        "prompts": {},
    }

    def body(run: Run, report: Report) -> None:
        before = agent_task.harness_pids(str(exe))
        deadline = time.monotonic() + run.budget_s - STOP_MARGIN_S
        watcher = Watcher(run, run.dir / "cache-gets.jsonl")
        watcher.start()
        argv = ["env", "-i", *env, str(exe), "--version"]
        status, _, _, _ = agent_task.run_harness(
            traced(argv, run.dir / "version.connect.strace"),
            clone,
            None,
            run.dir / "version.stdout",
            run.dir / "version.stderr",
            60,
        )
        record["version"] = {
            "command": agent_task.shown(argv, run.api_key, None),
            "exit": status,
            "stdout": (run.dir / "version.stdout").read_text().strip(),
        }
        run.say(f"cache_e2e: {tag} --version: {record['version']['stdout']!r} (exit {status})")
        try:
            ctx = {
                "run": run,
                "report": report,
                "record": record,
                "events": events,
                "watcher": watcher,
                "exe": exe,
                "env": env,
                "clone": clone,
                "parts": parts,
                "args": args,
                "deadline": deadline,
            }
            if tag == "omp":
                drive_omp(**ctx, home=home)
            else:
                drive_opencode(**ctx)
        finally:
            time.sleep(2)  # the watcher's GETs of the last Request
            watcher.stop_.set()
            watcher.join(timeout=60)
            agent_task.harness_left_check(report, str(exe), before, clone)
            connect_check(report, run.dir)

    try:
        code = serverrun.run_script(run, body)
    finally:
        record["home_after"] = agent_task.home_listing(home)
        (run.dir / "harness.json").write_text(json.dumps(record, indent=2) + "\n")
        (run.dir / "ssd-blocks.txt").write_text("\n".join(ssd_block_names(ssd)) + "\n")
        run.say(f"cache_e2e: record {run.dir / 'harness.json'}")
    result = cache_report.report(run.dir)
    say_result(run.say, result, run)
    run.say(f"cache_e2e: report {run.dir / 'report.md'}")
    return code


def say_result(say, result: dict[str, Any], run: Run | None = None) -> None:
    h = result["hit_ratio"]
    say(f"cache_e2e: hit ratio {h['ratio']} ({h['cached']}/{h['prompt']}, {h['requests']} counted)")
    say(f"cache_e2e: recomputed Σ {result['recomputed']['sum']} over {len(result['recomputed']['requests'])} Requests")
    for k in ("pause", "restart", "fork"):
        if k in result:
            say(f"cache_e2e: {k} {json.dumps(result[k])}")
    if run is not None:
        say(f"cache_e2e: engine write_bytes {run.engine_write_bytes()}, run dir {dir_bytes(run.dir)} B")


def time_left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise RunError("the run's budget is used up")
    return left


def drive_omp(*, run, report, record, events, watcher, exe, env, clone, home, parts, args, deadline) -> None:
    argv = ["env", "-i", *env, str(exe), *OMP_FLAGS[:2], "--session-dir", str(home / "sessions"), *OMP_FLAGS[2:]]
    shown = agent_task.shown(argv, run.api_key, None).removesuffix(" < /dev/null") + " (stdin, stdout: RPC pipes)"
    record["commands"].append({"command": shown, "t": time.time()})
    run.say(f"cache_e2e: omp: {shown}")
    omp = OmpRpc(traced(argv, run.dir / "omp.connect.strace"), clone, run.dir, shown, events)
    try:
        record["rpc_ready"] = omp.wait_ready()
        omp.call({"type": "negotiate_protocol", "protocolVersion": 2})
        omp.call({"type": "set_event_filter", "events": OMP_EVENTS})
        record["cache_warming"] = omp.call({"type": "set_cache_warming", "mode": "off"})
        st = omp.call({"type": "get_state"})
        record["session"] = {k: st.get(k) for k in ("sessionId", "sessionFile", "autoCompactionEnabled", "model")}
        parent_entry = f"sid:{st.get('sessionId')}"
        for part, labels in parts:
            if part == "pause":
                events.add("pause_start", seconds=args.pause_s)
                time.sleep(min(args.pause_s, time_left(deadline)))
                events.add("pause_end")
                continue
            if part == "restart":
                events.add("restart_start")
                stop = run.restart()
                events.add("restart_end", stop={"status": stop.status, "seconds": stop.seconds})
                continue
            if part == "compact":
                events.add("compact_start")
                cid = omp.send({"type": "compact"})
                resp = omp.wait_for(
                    time.monotonic() + min(PROMPT_LIMIT_S, time_left(deadline)),
                    lambda f, cid=cid: f.get("type") == "response" and f.get("id") == cid,
                )
                events.add("compact_end", success=resp.get("success"), error=resp.get("error"), result=resp.get("data"))
                continue
            if part == "fork":
                entries = omp.call({"type": "get_entries"})
                eid = user_entry_id(entries.get("entries") or [], prompt_text("p16"))
                if eid is None:
                    raise RunError("fork: no user entry of prompt 16 in get_entries")
                watcher.extra = [parent_entry]
                stats = wait_ssd_stable(run, run.say)
                data = omp.call({"type": "fork", "entryId": eid})
                st = omp.call({"type": "get_state"})
                # omp's fork keeps the entry it forks at: the fork holds prompt 16's user message, so its parent
                # Request is prompt 15's last.
                events.add(
                    "fork",
                    parent_prompt="p15",
                    entry_id=eid,
                    result=data,
                    session=st.get("sessionId"),
                    parent_entry=parent_entry,
                )
                events.add("fork_before", stats=stats)
            for label in labels:
                text = prompt_text(label)
                events.add("prompt_start", prompt=label)
                t0 = time.monotonic()
                try:
                    st = omp.prompt(text, min(PROMPT_LIMIT_S, time_left(deadline)))
                except PromptTimeout:
                    omp.abort()
                    events.add("prompt_end", prompt=label, ok=False, seconds=round(time.monotonic() - t0, 1))
                    report.check(f"prompt-{label}", False, f"not done within {PROMPT_LIMIT_S} s")
                    raise
                secs = round(time.monotonic() - t0, 1)
                events.add("prompt_end", prompt=label, ok=True, seconds=secs, messages=st.get("messageCount"))
                record["prompts"][label] = {"seconds": secs, "messages": st.get("messageCount")}
        record["final_state"] = {k: st.get(k) for k in ("sessionId", "messageCount", "contextUsage")}
    finally:
        record["omp_exit"] = omp.close()


def drive_opencode(*, run, report, record, events, watcher, exe, env, clone, parts, args, deadline) -> None:
    session: str | None = None
    for part, labels in parts:
        fork = part == "fork"
        if fork:
            if session is None:
                raise RunError("fork: no session")
            watcher.extra = [f"sid:{session}"]
            stats = wait_ssd_stable(run, run.say)
            events.add(
                "fork", parent_prompt=max(record["prompts"], key=lambda p: int(p[1:])), parent_entry=f"sid:{session}"
            )
            events.add("fork_before", stats=stats)
        for i, label in enumerate(labels):
            hargv = [str(exe), "--standalone", "run", "--format", "json", "--model", f"ttiom/{MODEL}"]
            if session is None:
                hargv += ["--title", "cache-e2e"]
            else:
                hargv += ["--session", session]
                if fork and i == 0:
                    hargv.append("--fork")
            argv = ["env", "-i", *env, *hargv, prompt_text(label)]
            shown = agent_task.shown(argv, run.api_key, None)
            record["commands"].append({"prompt": label, "command": shown, "t": time.time()})
            run.say(f"cache_e2e: {label}: {shown[:300]}")
            out, err = run.dir / f"{label}.stdout", run.dir / f"{label}.stderr"
            events.add("prompt_start", prompt=label)
            limit = min(PROMPT_LIMIT_S, time_left(deadline))
            status, seconds, timed_out, left = agent_task.run_harness(
                traced(argv, run.dir / f"{label}.connect.strace"), clone, None, out, err, limit
            )
            ids = opencode_session_ids(out.read_text(errors="replace"))
            events.add(
                "prompt_end", prompt=label, ok=status == 0 and not timed_out, seconds=seconds, exit=status, sessions=ids
            )
            record["prompts"][label] = {
                "exit": status,
                "seconds": seconds,
                "timed_out": timed_out,
                "left": left,
                "sessions": ids,
            }
            if timed_out:
                report.check(f"prompt-{label}", False, f"not done within {PROMPT_LIMIT_S} s")
                raise PromptTimeout(f"{label}: timeout")
            if status != 0:
                report.check(f"prompt-{label}", False, f"exit {status}")
            new = [s for s in ids if s != session]
            if session is None or (fork and i == 0):
                if not new:
                    raise RunError(f"{label}: no new session id in opencode's output")
                session = new[0]
                record.setdefault("sessions", []).append(session)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("run", choices=sorted(DEFAULT_PARTS))
    p.add_argument("--fake", action="store_true", help="build/ttiom --fake-backend (host dry run, no lock)")
    p.add_argument("--pause-s", type=float, default=7200, help="the omp-chat pause (default 7200)")
    p.add_argument("--parts", help="a comma list of parts (default: the run's all)")
    p.add_argument(
        "--no-pruning",
        action="store_true",
        help="omp: turn off its per-turn tool-result pruning (default: omp's, as the device runs had it)",
    )
    p.add_argument("--gate-wait", type=float, default=3600, help="the quiet gate's wait before exit 75")
    p = sub.add_parser("report")
    p.add_argument("dir", type=Path)
    args = parser.parse_args()
    if args.cmd == "report":
        result = cache_report.report(args.dir)
        say_result(print, result)
        print(f"cache_e2e: report {args.dir / 'report.md'}")
        return 0
    try:
        return run_main(args)
    except ValueError as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    sys.exit(main())
