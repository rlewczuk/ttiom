# SPDX-License-Identifier: Apache-2.0
"""One acceptance run of build/ttiom-server (003-SERVER/ACCEPTANCE spec § Every device run).

The server is started from the checkout's root with the sample config of docs/SERVER.md § On this machine, changed
only by the run: device-run's `--timeout` lowered to the run's budget, one random key in `auth.keys`, the run's extra
keys. With `fake`, `engine.command` is `build/ttiom --fake-backend` plus the run's `fake.*` keys (a host dry run, no
lock). Everything a run writes is in its raw-log directory `$TTIOM_DATA_DIR/server-acceptance/<UTC stamp>-<name>/`:
`ttiom-server.json`, `server.log` (the server's stdout, JSON lines), `server.stderr`, `output.txt` (what the script
printed) and `summary.json`.

API (for the scripts here and HARNESSES):

- `Run(name, extra={...}, budget_s=1800, fake=False, fake_keys={...}, root="server-acceptance", scope_gib=None)`:
  makes the directory (`run.dir`, under `$TTIOM_DATA_DIR/<root>/`); files the config names (a TLS pair) may be put
  there and `run.extra` changed before `run.start()`. `scope_gib` N (device runs): the engine runs in a systemd user
  scope of `MemoryMax=N G` inside device-run's job, with `memory.cap_mib` N × 1024 (`engine_command`). `engine_set`:
  more `engine.set` entries, after the fake keys.
- `run.start()`, `run.wait_ready()` (polls `/health`; waits out a busy device lock; prints progress lines at least
  every 60 s), `run.health()`.
- Accessors: `run.http_base` (`http://127.0.0.1:8080`), `run.base_url` (`…/v1`), `run.api_key` (give it to clients
  as `TTIOM_API_KEY`), `run.log_path`, `run.server_pid`, `run.engine_child_pid()` (the latest `engine_start` pid:
  device-run on the device), `run.engine_pids()` (processes under it whose exe is this checkout's `build/ttiom`).
- `run.stop()` → `Stop(status, seconds, killed)`: SIGTERM, SIGKILL only after the shutdown bound. `run.restart()`:
  stop, then start once more with the same config file, appending to the same `server.log`, and wait until ready;
  each stop is in `run.state["stops"]`.
- `run.io_samples`: the engine pids' `/proc/<pid>/io` `write_bytes`, every 30 s and right before each SIGTERM;
  `run.engine_write_bytes()` sums each pid's largest sample. What the engine writes after SIGTERM (the SSD Tier's
  flush on clean exit, its `prompt_cache_flush` diag) is not in it.
- `after_run_checks(session)` → dict: no `build/ttiom` of this checkout left (raw `pgrep -af build/ttiom` beside it),
  the device lock free (`ok` also when every process with the lock file open is clearly another checkout's job).
- `machine_state()`: the 1-minute load and `/proc/pressure/io` `full avg60`; `run.state["start"|"end"]`.
- Log readers: `run.log_lines(type=None)`, `run.access_lines()`, `run.traffic_lines()`, `run.request_body_hashes()`
  (one per Request with `log.traffic`), `run.retried_requests()` (hashes seen more than once).
- `Report(run)`: `PASS`/`FAIL`/`SKIP (fake)` lines; `run_script(...)`: start, wait, the body, stop, after-run checks
  and the summary, exit code 0 only when nothing failed.

`python tools/server-acceptance/serverrun.py --fake`: a smoke run (start, ready, accessors, stop, after-run checks).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
SERVER = REPO / "build" / "ttiom-server"
ENGINE = REPO / "build" / "ttiom"
DOC = REPO / "docs" / "SERVER.md"


class RunError(Exception):
    pass


def machine_env() -> dict[str, str]:
    """The checkout's .cswd/machine.env, the environment winning (as the scripts read it)."""
    values: dict[str, str] = {}
    path = REPO / ".cswd" / "machine.env"
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    values.update(os.environ)
    return values


def doc_section(heading: str) -> str:
    """The text of a docs/SERVER.md section, from its heading line to the next heading of the same or higher level."""
    lines = DOC.read_text().splitlines()
    level = heading.split(" ", 1)[0]
    start = lines.index(heading)
    end = len(lines)
    for i in range(start + 1, len(lines)):
        m = re.match(r"^(#+) ", lines[i])
        if m and len(m.group(1)) <= len(level):
            end = i
            break
    return "\n".join(lines[start + 1 : end])


def code_blocks(text: str) -> list[tuple[str, str]]:
    """(language, body) of each fenced block, in order."""
    return [(m.group(1), m.group(2)) for m in re.finditer(r"^ *```(\w*)\n(.*?)^ *```$", text, re.M | re.S)]


def sample_config() -> dict[str, Any]:
    lang, body = next(b for b in code_blocks(doc_section("## On this machine")) if b[0] == "json")
    return json.loads(body)


def set_key(config: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    node = config
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def get_key(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = config
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def engine_command(command: list[str], budget_s: int, scope_gib: int | None) -> list[str]:
    """The sample `engine.command` with device-run's `--timeout` set to the budget and, with `scope_gib`, the engine
    put in a systemd user scope of that MemoryMax right after device-run's `--` (systemd-run execs in place, so
    device-run's signals reach the engine; docs/PERF.md § the scope)."""
    out = list(command)
    out[out.index("--timeout") + 1] = str(budget_s)
    if scope_gib is not None:
        i = out.index("--") + 1
        out[i:i] = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={scope_gib}G", "--"]
    return out


def proc_write_bytes(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("write_bytes:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def machine_state() -> dict[str, Any]:
    io = None
    with contextlib.suppress(OSError):
        for line in Path("/proc/pressure/io").read_text().splitlines():
            if line.startswith("full"):
                io = float(re.search(r"avg60=([\d.]+)", line).group(1))
    return {"t": time.time(), "load1": os.getloadavg()[0], "io_full_avg60": io}


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def _ppids() -> dict[int, int]:
    out = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            with contextlib.suppress(OSError):
                stat = (d / "stat").read_text()
                out[int(d.name)] = int(stat.rsplit(")", 1)[1].split()[1])
    return out


def _exe(pid: int) -> str:
    try:
        return os.readlink(f"/proc/{pid}/exe").removesuffix(" (deleted)")
    except OSError:
        return ""


def descendants(pid: int) -> list[int]:
    """pid and every process under it."""
    children: dict[int, list[int]] = {}
    for child, parent in _ppids().items():
        children.setdefault(parent, []).append(child)
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(children.get(p, []))
    return out


def engine_processes() -> list[int]:
    """Processes running this checkout's build/ttiom."""
    exe = str(ENGINE.resolve())
    return sorted(p for p in _ppids() if _exe(p) == exe)


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


def _checkout(path: str) -> str:
    """The checkout holding path: its nearest directory with a `.git` (a Worktree's is a file); "" when none."""
    if not path:
        return ""
    for d in (Path(path), *Path(path).parents):
        if (d / ".git").exists():
            return str(d)
    return ""


def _session(pid: int) -> int | None:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[3])
    except (OSError, ValueError, IndexError):
        return None


def lock_openers(path: Path) -> list[int]:
    """Processes with path open. A flock lives on the open file description, so its holder is among them; the
    pid /proc/locks shows is the `flock(1)` that took it for device-run, long gone."""
    target = str(path.resolve())
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        with contextlib.suppress(OSError):
            if any(os.readlink(fd) == target for fd in (d / "fd").iterdir()):
                out.append(int(d.name))
    return sorted(out)


def classify_opener(pid: int, session: int | None = None) -> dict[str, Any]:
    """`this-run` (in the server's session), `this-checkout` (its cwd's checkout is this one), `other-checkout`,
    or `unidentified` (no cwd, or a cwd in no checkout)."""
    try:
        cwd = os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        cwd = ""
    checkout = _checkout(cwd)
    if session is not None and _session(pid) == session:
        kind = "this-run"
    elif checkout == str(REPO):
        kind = "this-checkout"
    elif checkout:
        kind = "other-checkout"
    else:
        kind = "unidentified"
    return {"pid": pid, "class": kind, "cwd": cwd, "checkout": checkout, "cmdline": _cmdline(pid)}


def _flock_free(path: Path) -> bool:
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


def device_lock_state(session: int | None = None, recheck_s: float = 5) -> dict[str, Any]:
    """Non-blocking flock on $TTIOM_LOCK_DIR/device.lock. When held, the processes with the file open, classified
    (`classify_opener`; `session` is the server's, so this run's leftovers count as this run's). `ok` only when the
    lock is free or every opener is clearly another checkout's job; otherwise rechecked every second up to
    `recheck_s` (a holder just ending), then reported as found."""
    path = Path(machine_env().get("TTIOM_LOCK_DIR", REPO / ".cswd" / "locks")) / "device.lock"
    if not path.exists():
        return {"path": str(path), "free": True, "ok": True, "note": "no lock file"}
    deadline = time.monotonic() + recheck_s
    while True:
        if _flock_free(path):
            return {"path": str(path), "free": True, "ok": True}
        holders = [classify_opener(p, session) for p in lock_openers(path)]
        ok = bool(holders) and all(h["class"] == "other-checkout" for h in holders)
        if ok or time.monotonic() >= deadline:
            return {"path": str(path), "free": False, "ok": ok, "holders": holders}
        time.sleep(1)


def after_run_checks(session: int | None = None) -> dict[str, Any]:
    """`session`: the server's session id (its pid: it starts in a new session), for `device_lock_state`."""
    pgrep = subprocess.run(["pgrep", "-af", "build/ttiom"], capture_output=True, text=True).stdout.splitlines()
    left = engine_processes()
    return {
        "ttiom_left": [{"pid": p, "cmdline": _cmdline(p)} for p in left],
        "pgrep_build_ttiom": pgrep,
        "device_lock": device_lock_state(session),
    }


def health(http_base: str, timeout: float = 5) -> dict[str, Any] | None:
    """GET {http_base}/health: its JSON body (also of a 503), or None when unreachable."""
    try:
        with urllib.request.urlopen(http_base + "/health", timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        with contextlib.suppress(ValueError):
            return json.loads(e.read())
    except (OSError, ValueError):
        pass
    return None


@dataclass
class Stop:
    status: int | None
    seconds: float
    killed: bool


class Run:
    def __init__(
        self,
        name: str,
        extra: dict[str, Any] | None = None,
        budget_s: int = 1800,
        fake: bool = False,
        fake_keys: dict[str, Any] | None = None,
        root: str = "server-acceptance",
        scope_gib: int | None = None,
        engine_set: list[str] | None = None,
    ):
        self.name = name
        self.extra = dict(extra or {})
        self.budget_s = budget_s
        self.fake = fake
        self.fake_keys = dict(fake_keys or {})
        self.scope_gib = scope_gib
        self.engine_set = list(engine_set or [])
        self.env = machine_env()
        data = Path(self.env.get("TTIOM_DATA_DIR", REPO / "build"))
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        self.dir = data / root / f"{stamp}-{name}"
        self.dir.mkdir(parents=True)
        self.api_key = "ttiom-acc-" + secrets.token_hex(16)
        self.config_path = self.dir / "ttiom-server.json"
        self.log_path = self.dir / "server.log"
        self.stderr_path = self.dir / "server.stderr"
        self.output_path = self.dir / "output.txt"
        self.proc: subprocess.Popen[bytes] | None = None
        self.state: dict[str, Any] = {}
        self.stop_result: Stop | None = None
        self.exit_t: float | None = None
        self.config: dict[str, Any] = {}
        self.io_samples: list[dict[str, Any]] = []
        self._io_stop: threading.Event | None = None
        self._ready_from = 0  # the log lines before this start (a restart appends)

    # -- output ------------------------------------------------------------------------------------------------
    def say(self, line: str) -> None:
        print(line, flush=True)
        with self.output_path.open("a") as f:
            f.write(line + "\n")

    # -- config and start --------------------------------------------------------------------------------------
    def build_config(self) -> dict[str, Any]:
        config = sample_config()
        command = list(config["engine"]["command"])
        if self.fake:
            config["engine"]["command"] = [str(ENGINE), "--fake-backend"]
            config["engine"]["set"] = [f"fake.{k}={v}" for k, v in self.fake_keys.items()]
        else:
            config["engine"]["command"] = engine_command(command, self.budget_s, self.scope_gib)
        config["engine"]["set"] = config["engine"].get("set", []) + self.engine_set
        if not self.fake and self.scope_gib is not None:
            config["engine"]["set"].append(f"memory.cap_mib={self.scope_gib * 1024}")
        set_key(config, "auth.keys", [self.api_key])
        for key, value in self.extra.items():
            set_key(config, key, value)
        return config

    @property
    def http_base(self) -> str:
        return "http://" + get_key(self.config or self.build_config(), "listen.http")

    @property
    def base_url(self) -> str:
        return self.http_base + "/v1"

    @property
    def server_pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def command(self) -> list[str]:
        return [str(SERVER.relative_to(REPO)), "--config", str(self.config_path)]

    def start(self, append: bool = False) -> None:
        """Start the server; `append` (a restart) keeps the config file and appends to the logs."""
        if not self.fake and os.environ.get("TTIOM_LOCKS_HELD"):
            raise RunError("TTIOM_LOCKS_HELD is set: a device run must not run inside another device-run")
        for exe in (SERVER, ENGINE):
            if not os.access(exe, os.X_OK):
                raise RunError(f"{exe} missing: cmake --build build --target ttiom ttiom-server")
        if not append:
            self.config = self.build_config()
            self.config_path.write_text(json.dumps(self.config, indent=2) + "\n")
            self.state["start"] = machine_state()
            self.state["git"] = git_state()
            self.say(f"serverrun: {self.name}: {'fake' if self.fake else 'device'} run in {self.dir}")
            start = self.state["start"]
            self.say(f"serverrun: load {start['load1']:.2f}, io full avg60 {start['io_full_avg60']} at start")
        self._ready_from = len(self.log_lines())
        self.stop_result = None
        env = dict(os.environ)
        env.pop("TTIOM_LOCKS_HELD", None)
        mode = "ab" if append else "wb"
        with self.log_path.open(mode) as out, self.stderr_path.open(mode) as err:
            self.proc = subprocess.Popen(
                self.command(),
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                env=env,
                start_new_session=True,
            )
        self._start_io_sampler()

    # -- health ------------------------------------------------------------------------------------------------
    def health(self, timeout: float = 5) -> dict[str, Any] | None:
        return health(self.http_base, timeout)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def wait_ready(self, progress_s: float = 60) -> None:
        """Until /health is `ready`. A busy device lock (device-run exit 75, or a startup timeout during the lock
        wait) is waited out; an attempt that got the lock must be ready within TTIOM_DEVICE_WAIT (600 s)."""
        device_wait = float(self.env.get("TTIOM_DEVICE_WAIT", 600))
        t0 = last_progress = time.monotonic()
        attempt_t: float | None = None  # monotonic time the current attempt got the lock (fake: started)
        seen = self._ready_from
        listening = False  # a ready /health counts only once this server listens (another may hold the port)
        attempt = 0
        status = None
        while True:
            if not self.alive():
                raise RunError(f"the server exited ({self.proc.returncode}) before ready; see {self.log_path}")
            lines = self.log_lines()
            for line in lines[seen:]:
                kind = line.get("type")
                if kind == "engine_start":
                    attempt = line.get("attempt", attempt + 1)
                    attempt_t = time.monotonic() if self.fake else None
                elif kind == "engine" and "acquired device.lock" in line.get("text", ""):
                    attempt_t = time.monotonic()
                elif kind == "engine_exit":
                    attempt_t = None
                    self.say(f"serverrun: engine attempt {attempt} ended: {json.dumps(line)}")
                elif kind == "listening":
                    listening = True
                elif kind == "error":
                    self.say(f"serverrun: server error: {json.dumps(line)}")
            seen = len(lines)
            h = self.health()
            status = h and h.get("status")
            if status == "ready" and listening:
                self.say(f"serverrun: ready after {time.monotonic() - t0:.0f} s (attempt {attempt}): {h}")
                return
            if status == "failed":
                raise RunError(f"/health failed: {h}; see {self.log_path}")
            if attempt_t is not None and time.monotonic() - attempt_t > device_wait:
                raise RunError(f"attempt {attempt} not ready {device_wait:.0f} s after it started on the device")
            if time.monotonic() - last_progress >= progress_s:
                last_progress = time.monotonic()
                where = "device lock held, starting" if attempt_t is not None else "waiting for the device lock"
                self.say(f"serverrun: {time.monotonic() - t0:.0f} s: /health {status}, attempt {attempt}, {where}")
            time.sleep(1)

    # -- processes ---------------------------------------------------------------------------------------------
    def engine_child_pid(self) -> int | None:
        starts = self.log_lines("engine_start")
        return starts[-1]["pid"] if starts else None

    def engine_pids(self) -> list[int]:
        """The engine itself: processes under the server's engine child whose exe is build/ttiom."""
        child = self.engine_child_pid()
        if child is None:
            return []
        exe = str(ENGINE.resolve())
        return [p for p in descendants(child) if _exe(p) == exe]

    # -- engine writes -----------------------------------------------------------------------------------------
    def sample_io(self) -> None:
        for pid in self.engine_pids():
            n = proc_write_bytes(pid)
            if n is not None:
                self.io_samples.append({"t": time.time(), "pid": pid, "write_bytes": n})

    def _start_io_sampler(self, every_s: float = 30) -> None:
        stop = self._io_stop = threading.Event()

        def loop() -> None:
            while not stop.wait(every_s):
                self.sample_io()

        threading.Thread(target=loop, name="io-sampler", daemon=True).start()

    def engine_write_bytes(self) -> int:
        """Σ over the engine pids of each one's largest sampled `write_bytes` (an engine restart is a new pid)."""
        top: dict[int, int] = {}
        for s in self.io_samples:
            top[s["pid"]] = max(top.get(s["pid"], 0), s["write_bytes"])
        return sum(top.values())

    # -- stop --------------------------------------------------------------------------------------------------
    def stop(self) -> Stop:
        if self.stop_result is not None:
            return self.stop_result
        assert self.proc is not None
        if self._io_stop is not None:
            self._io_stop.set()
        self.sample_io()
        grace = float(get_key(self.config, "server.shutdown_grace_s", 30))
        engine_stop = float(get_key(self.config, "engine.stop_timeout_s", 60))
        bound = grace + 2 * engine_stop + 360
        t0 = time.monotonic()
        killed = False
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=bound)
            except subprocess.TimeoutExpired:
                killed = True
                self.proc.kill()
                self.proc.wait()
        self.exit_t = time.time()
        self.stop_result = Stop(self.proc.returncode, round(time.monotonic() - t0, 1), killed)
        self.state["end"] = machine_state()
        self.state.setdefault("stops", []).append({"t": self.exit_t, **asdict(self.stop_result)})
        return self.stop_result

    def restart(self) -> Stop:
        """A clean stop, then the same config once more (the log appended), until ready; → the stop."""
        stop = self.stop()
        self.say(f"serverrun: restart: stopped, exit {stop.status} after {stop.seconds} s")
        self.start(append=True)
        self.wait_ready()
        return stop

    def budget_used_s(self) -> float | None:
        """From device-run's first `acquired device.lock` to the server's exit."""
        for line in self.log_lines("engine"):
            if "acquired device.lock" in line.get("text", ""):
                return round((self.exit_t or time.time()) - line["t"], 1)
        return None

    # -- log readers -------------------------------------------------------------------------------------------
    def log_lines(self, type: str | None = None) -> list[dict[str, Any]]:
        out = []
        if self.log_path.exists():
            with self.log_path.open() as f:
                for raw in f:
                    with contextlib.suppress(ValueError):
                        line = json.loads(raw)
                        if type is None or line.get("type") == type:
                            out.append(line)
        return out

    def access_lines(self) -> list[dict[str, Any]]:
        return self.log_lines("access")

    def traffic_lines(self) -> list[dict[str, Any]]:
        return self.log_lines("traffic")

    def request_body_hashes(self) -> list[dict[str, Any]]:
        """One per Request body the server read (`traffic` `in` lines, with log.traffic http or all)."""
        out = []
        for line in self.traffic_lines():
            if line.get("dir") == "in" and line.get("method") == "POST":
                body = line.get("body", "")
                body = body if isinstance(body, str) else json.dumps(body, sort_keys=True)
                out.append(
                    {
                        "conn": line.get("conn"),
                        "path": line.get("path"),
                        "sha256": hashlib.sha256(body.encode()).hexdigest(),
                    }
                )
        return out

    def retried_requests(self) -> list[str]:
        counts: dict[str, int] = {}
        for h in self.request_body_hashes():
            counts[h["sha256"]] = counts.get(h["sha256"], 0) + 1
        return [h for h, n in counts.items() if n > 1]

    # -- summary -----------------------------------------------------------------------------------------------
    def write_summary(self, results: list[dict[str, Any]], after: dict[str, Any]) -> None:
        config = json.loads(json.dumps(self.config))
        set_key(config, "auth.keys", ["[redacted]"])
        summary = {
            "name": self.name,
            "fake": self.fake,
            "dir": str(self.dir),
            "command": self.command(),
            "argv": sys.argv,
            "config": config,
            "state": self.state,
            "stop": asdict(self.stop_result) if self.stop_result else None,
            "budget_s": self.budget_s,
            "budget_used_s": self.budget_used_s(),
            "engine_write_bytes": self.engine_write_bytes(),
            "io_samples": self.io_samples,
            "after_run": after,
            "results": results,
        }
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


class Report:
    """PASS / FAIL / SKIP (fake) lines, one per check."""

    def __init__(self, say: Callable[[str], None] = print):
        self.say = say
        self.results: list[dict[str, Any]] = []

    def add(self, verdict: str, name: str, detail: str = "") -> None:
        self.results.append({"check": name, "result": verdict, "detail": detail})
        self.say(f"{verdict} {name}" + (f": {detail}" if detail else ""))

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.add("PASS" if ok else "FAIL", name, detail)
        return ok

    def skip_fake(self, name: str, detail: str = "") -> None:
        self.add("SKIP (fake)", name, detail)

    @property
    def failed(self) -> bool:
        return any(r["result"] == "FAIL" for r in self.results)


def run_script(run: Run, body: Callable[[Run, Report], None]) -> int:
    """Start, wait for ready, the body, stop and the after-run checks; 0 only when no check failed."""
    report = Report(run.say)
    try:
        run.start()
        run.wait_ready()
        body(run, report)
    except Exception as e:  # noqa: BLE001 - every failure becomes a FAIL line and a stopped server
        report.check("run", False, f"{type(e).__name__}: {e}")
    finally:
        if run.proc is not None:
            alive = run.alive()
            stop = run.stop()
            report.check(
                "sigterm",
                alive and stop.status == 0 and not stop.killed,
                f"exit {stop.status} after {stop.seconds} s{' (SIGKILL)' if stop.killed else ''}",
            )
            after = after_run_checks(run.server_pid)
            left = after["ttiom_left"]
            report.check("no-ttiom-left", not left, json.dumps(left) if left else "none of this checkout")
            lock = after["device_lock"]
            if lock["free"]:
                detail = lock["path"]
            elif lock["ok"]:
                detail = "held by another checkout's job: " + json.dumps(lock["holders"])
            elif not lock["holders"]:
                detail = "held, holder unidentified (no process has the lock file open)"
            else:
                detail = "held, not clearly by another checkout: " + json.dumps(lock["holders"])
            report.check("device-lock-free", lock["ok"], detail)
            used = run.budget_used_s()
            if not run.fake:
                report.check("budget", used is not None and used <= run.budget_s, f"{used} s of {run.budget_s} s")
            end = run.state.get("end", {})
            run.say(f"serverrun: load {end.get('load1', 0):.2f}, io full avg60 {end.get('io_full_avg60')} at end")
            run.write_summary(report.results, after)
            run.say(f"serverrun: summary {run.dir / 'summary.json'}")
    return 1 if report.failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="serverrun smoke: start, ready, accessors, stop, after-run checks")
    parser.add_argument("--fake", action="store_true", help="build/ttiom --fake-backend instead of the device")
    args = parser.parse_args()

    def body(run: Run, report: Report) -> None:
        run.say(f"base_url {run.base_url}  log {run.log_path}")
        run.say(f"server pid {run.server_pid}  engine child {run.engine_child_pid()}  engine {run.engine_pids()}")
        report.check("health", (run.health() or {}).get("status") == "ready")
        report.check("engine-found", bool(run.engine_pids()), str(run.engine_pids()))

    return run_script(Run("smoke-fake" if args.fake else "smoke", fake=args.fake, budget_s=600), body)


if __name__ == "__main__":
    sys.exit(main())
