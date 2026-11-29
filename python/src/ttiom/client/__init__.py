# SPDX-License-Identifier: Apache-2.0
"""Client of the engine process build/ttiom (docs/ENGINE-JSONL.md): starts it, sends generate, score, count and
cancel requests, and routes its events back to them."""

import json
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from ttiom import paths

__all__ = [
    "PROTOCOL",
    "Completion",
    "Engine",
    "EngineError",
    "Generation",
    "ProtocolError",
    "RequestError",
    "Score",
    "Token",
    "build_command",
    "scope_argv",
]

PROTOCOL = 4  # the engine protocol this client speaks: config.protocol must match it (or lie in wait_ready's range)
# A final with one of these error codes means the engine is going down (docs/ENGINE-JSONL.md § Exit codes).
FATAL_CODES = frozenset({"backend_error", "step_timeout", "startup_failed"})
_EXIT = object()  # put in every outstanding request's queue when the process has ended
_EVENTS_KEPT = 20  # EngineError.events


class Token(NamedTuple):
    token: int
    text: str
    ms: float
    special: bool = False  # a special token (EOS included): the event's special flag


class Completion(NamedTuple):
    tokens: list[int]
    text: str
    final: dict


class Score(NamedTuple):
    events: list[dict]
    final: dict


class RequestError(Exception):
    """A final with finish_reason error that is the request's own fault; the engine stays usable."""

    def __init__(self, final: dict):
        error = final.get("error", {})
        super().__init__(f"request {final.get('id')}: {error.get('code')}: {error.get('message')}")
        self.final = final


class EngineError(Exception):
    """The engine ended, or is going down, with the request outstanding. events: its last stderr events."""

    def __init__(self, exit_code: int | None, events: list[dict]):
        last = next((e for e in reversed(events) if e.get("type") == "fatal"), None)
        what = f": {last.get('code')}: {last.get('message')}" if last else ""
        super().__init__(f"engine exited with {exit_code}{what}")
        self.exit_code = exit_code
        self.events = events


class ProtocolError(EngineError):
    """The engine's config event names a protocol outside oldest..PROTOCOL (or none)."""

    def __init__(self, protocol, events: list[dict], oldest: int = PROTOCOL):
        expected = PROTOCOL if oldest == PROTOCOL else f"{oldest}–{PROTOCOL}"
        Exception.__init__(self, f"engine speaks protocol {protocol}, expected {expected}")
        self.exit_code = None
        self.events = events
        self.protocol = protocol


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _set_args(sets: Iterable) -> list[str]:
    args = []
    for item in sets:
        if isinstance(item, str):
            if "=" not in item:
                raise ValueError(f"set {item!r} is not K=V")
            pair = item
        else:
            try:
                key, value = item
            except (TypeError, ValueError):
                raise ValueError(f"set {item!r} is neither K=V nor a (key, value) pair") from None
            pair = f"{key}={value if isinstance(value, str) else json.dumps(value)}"
        args += ["--set", pair]
    return args


def scope_argv(unit: str, memory_max: int) -> list[str]:
    """`systemd-run --user --scope --quiet --unit=<unit> -p MemoryMax=<memory_max> --`, memory_max in bytes."""
    if type(memory_max) is not int or memory_max < 1:
        raise ValueError(f"memory_max {memory_max!r}: a scope takes a positive integer of bytes")
    return ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", "-p", f"MemoryMax={memory_max}", "--"]


def build_command(
    model_dir=None,
    *,
    engine=None,
    config=None,
    sets=(),
    fake=False,
    device_run=True,
    timeout_s=None,
    log_dir=None,
    scope_unit=None,
    memory_max=None,
    cpus=None,
) -> list[str]:
    """The argv Engine runs: [device-run --device --ram [--timeout S] --] [SCOPE] [taskset -c CPUS] ENGINE
    [--model-dir D] [--config F] [--set K=V]... [--fake-backend]. With fake, neither device-run nor a Model Directory.
    With scope_unit, SCOPE is scope_argv(scope_unit, memory_max): the engine alone in a memory-capped user scope
    (systemd-run and taskset exec in place, so the engine keeps the PID device-run started). memory_max "default"
    (ttiom-eval --cap-gib default) makes SCOPE `<python> -P -m ttiom.eval.default_cap --unit=<scope_unit> --`, which
    reads the cap inside device-run's job, after its locks are held, and execs scope_argv with it. log_dir is
    Engine's and does not change the argv."""
    root = _repo_root()
    argv = []
    if not fake and device_run:
        argv = [str(root / "scripts" / "device-run"), "--device", "--ram"]
        if timeout_s is not None:
            if type(timeout_s) is not int or timeout_s < 1:
                raise ValueError(f"timeout_s {timeout_s!r}: device-run takes a positive integer of seconds")
            argv += ["--timeout", str(timeout_s)]
        argv.append("--")
    if scope_unit is not None and memory_max == "default":
        argv += [sys.executable, "-P", "-m", "ttiom.eval.default_cap", f"--unit={scope_unit}", "--"]
    elif scope_unit is not None:
        argv += scope_argv(scope_unit, memory_max)
    if cpus is not None:
        argv += ["taskset", "-c", str(cpus)]
    argv.append(str(engine if engine is not None else root / "build" / "ttiom"))
    if not fake:
        argv += ["--model-dir", str(model_dir if model_dir is not None else paths.model_dir())]
    if config is not None:
        argv += ["--config", str(config)]
    argv += _set_args(sets)
    if fake:
        argv.append("--fake-backend")
    return argv


def _prompt(text, tokens, parts) -> dict:
    """The request's one prompt form (docs/ENGINE-JSONL.md § Prompts)."""
    given = {k: v for k, v in (("text", text), ("tokens", tokens), ("parts", parts)) if v is not None}
    if len(given) != 1:
        raise ValueError("a prompt takes exactly one of text, tokens or parts")
    [(key, value)] = given.items()
    return {key: value if key == "text" else list(value)}


def _deadline(timeout: float | None) -> float | None:
    return None if timeout is None else time.monotonic() + timeout


def _left(deadline: float | None) -> float | None:
    return None if deadline is None else max(0.0, deadline - time.monotonic())


class _Request:
    def __init__(self, id_: str):
        self.id = id_
        self.queue = queue.Queue()
        self.abandoned = False  # its caller gave up; the engine still holds it until its final


class Engine:
    """build/ttiom as a child process (docs/engine.md), the arguments as build_command's. Several requests may be
    outstanding; the engine runs them in arrival order."""

    def __init__(
        self,
        model_dir=None,
        *,
        engine=None,
        config=None,
        sets=(),
        fake=False,
        device_run=True,
        timeout_s=None,
        log_dir=None,
        scope_unit=None,
        memory_max=None,
        cpus=None,
    ):
        self.cmd = build_command(
            model_dir,
            engine=engine,
            config=config,
            sets=sets,
            fake=fake,
            device_run=device_run,
            timeout_s=timeout_s,
            scope_unit=scope_unit,
            memory_max=memory_max,
            cpus=cpus,
        )
        # stderr events, unparsable lines, and stdout events of no outstanding request or of an abandoned one
        self.events: list[dict] = []
        self.config: dict | None = None
        self.ready_event: dict | None = None
        self.cache_loaded_event: dict | None = None
        self.host_cache_loaded_event: dict | None = None  # the Host Cache fill's end
        self._stderr: list[dict] = []
        self._cond = threading.Condition()  # guards everything above and below; notified on each state change
        self._requests: dict[str, _Request] = {}
        self._counter = 0
        self._exited = False
        self._returncode: int | None = None
        self._closed_code: int | None = None
        self._write_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._log = None
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self._log = open(Path(log_dir) / "engine.stderr.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        try:
            # Its own process group: a terminal's Ctrl-C goes only to the client, which cancels or closes; the engine
            # would take SIGINT as shutdown (docs/ENGINE-JSONL.md § Lifecycle).
            self._proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                process_group=0,
            )
        except BaseException:
            if self._log is not None:
                self._log.close()
            raise
        self._err_reader = threading.Thread(target=self._read_stderr, name="ttiom-stderr", daemon=True)
        self._out_reader = threading.Thread(target=self._read_stdout, name="ttiom-stdout", daemon=True)
        self._err_reader.start()
        self._out_reader.start()

    # --- readers

    @staticmethod
    def _parse(line: str) -> dict:
        line = line.rstrip("\n")
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        return event if isinstance(event, dict) else {"type": "client_unparsed", "text": line}

    def _read_stderr(self) -> None:
        for line in self._proc.stderr:
            if self._log is not None:
                self._log.write(line if line.endswith("\n") else line + "\n")
                self._log.flush()
            event = self._parse(line)
            with self._cond:
                self.events.append(event)
                self._stderr.append(event)
                kind = event.get("type")
                if kind == "config" and self.config is None:
                    self.config = event
                elif kind == "ready":
                    self.ready_event = event
                elif kind == "cache_loaded":
                    self.cache_loaded_event = event
                elif kind == "host_cache_loaded":
                    self.host_cache_loaded_event = event
                self._cond.notify_all()
        if self._log is not None:
            self._log.close()

    def _read_stdout(self) -> None:
        for line in self._proc.stdout:
            at = time.monotonic()  # one thread, so the stamps follow stdout's line order
            event = self._parse(line)
            with self._cond:
                request = self._requests.get(event.get("id")) if isinstance(event.get("id"), str) else None
                if request is not None and event.get("type") == "final":
                    del self._requests[request.id]
                if request is None or request.abandoned:
                    self.events.append(event)
                    continue
            request.queue.put((at, event))
        # stdout's EOF: the process (and whatever holds its stdout) has ended. The stderr reader ends first, so
        # that EngineError.events end with the fatal line.
        self._err_reader.join()
        code = self._proc.wait()
        with self._cond:
            self._returncode = code
            self._exited = True
            for request in self._requests.values():
                request.queue.put((None, _EXIT))
            self._requests.clear()
            self._cond.notify_all()

    @property
    def pid(self) -> int:
        """The child process's pid (device-run's, when the engine runs under it)."""
        return self._proc.pid

    # --- startup

    def _wait_for(self, attr: str, timeout: float | None) -> dict:
        with self._cond:
            if not self._cond.wait_for(lambda: getattr(self, attr) is not None or self._exited, timeout):
                raise TimeoutError(f"no {attr.removesuffix('_event')} event in {timeout} s")
            event = getattr(self, attr)
            if event is None:
                raise EngineError(self._returncode, self._stderr[-_EVENTS_KEPT:])
            return event

    def wait_ready(self, timeout: float | None = None, *, oldest: int = PROTOCOL) -> dict:
        """The ready event; ProtocolError when config.protocol is not in oldest..PROTOCOL."""
        ready = self._wait_for("ready_event", timeout)
        protocol = (self.config or {}).get("protocol")
        if type(protocol) is not int or not oldest <= protocol <= PROTOCOL:
            raise ProtocolError(protocol, self._stderr[-_EVENTS_KEPT:], oldest)
        return ready

    def wait_cache_loaded(self, timeout: float | None = None) -> dict:
        return self._wait_for("cache_loaded_event", timeout)

    def wait_host_cache_loaded(self, timeout: float | None = None) -> dict:
        return self._wait_for("host_cache_loaded_event", timeout)

    # --- requests

    def _engine_error(self, deadline: float | None) -> EngineError:
        """Once the process has ended (within the deadline): the error to raise."""
        with self._cond:
            self._cond.wait_for(lambda: self._exited, _left(deadline))
            return EngineError(self._returncode, self._stderr[-_EVENTS_KEPT:])

    def _register(self, id_: str | None) -> _Request:
        with self._cond:
            if id_ is None:
                while True:
                    self._counter += 1
                    id_ = f"r{self._counter}"
                    if id_ not in self._requests:
                        break
            elif not isinstance(id_, str) or not 1 <= len(id_) <= 128:
                raise ValueError(f"request id {id_!r}: a string of 1-128 characters")
            elif id_ in self._requests:
                raise ValueError(f"request id {id_!r} is outstanding")
            if self._exited:
                raise EngineError(self._returncode, self._stderr[-_EVENTS_KEPT:])
            request = self._requests[id_] = _Request(id_)
            return request

    def _drop(self, request: _Request) -> None:
        with self._cond:
            if self._requests.get(request.id) is request:
                del self._requests[request.id]

    def _write(self, message: dict) -> None:
        with self._write_lock:
            self._proc.stdin.write(json.dumps(message) + "\n")
            self._proc.stdin.flush()

    def _send(self, request: _Request, message: dict) -> None:
        try:
            self._write(message)
        except (OSError, ValueError):  # a dead engine's pipe, or stdin closed by close()
            self._drop(request)
            with self._cond:
                exited = self._exited
            if not exited and self._proc.stdin.closed:
                raise RuntimeError("the engine is closed") from None
            raise self._engine_error(None) from None

    def _cancel(self, id_: str) -> None:
        try:
            self._write({"type": "cancel", "id": id_})
        except (OSError, ValueError):
            pass

    def _next_event(self, request: _Request, deadline: float | None):
        """The request's next stdout event; raises TimeoutError, or EngineError once the process has ended."""
        return self._next_stamped(request, deadline)[1]

    def _next_stamped(self, request: _Request, deadline: float | None) -> tuple[float, dict]:
        """_next_event with the time.monotonic() at which the stdout reader read its line."""
        try:
            at, event = request.queue.get(timeout=_left(deadline))
        except queue.Empty:
            raise TimeoutError(f"request {request.id}: no event in time") from None
        if event is _EXIT:
            request.queue.put((None, _EXIT))  # for a later call on the same request
            raise self._engine_error(deadline)
        return at, event

    def _check_final(self, final: dict, deadline: float | None) -> None:
        if final.get("finish_reason") != "error":
            return
        if final.get("error", {}).get("code") in FATAL_CODES:
            raise self._engine_error(deadline)
        raise RequestError(final)

    def generate(
        self,
        text: str | None = None,
        tokens: Iterable[int] | None = None,
        *,
        parts: Iterable[str | dict] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
        stop: Iterable[str] | None = None,
        ignore_eos: bool | None = None,
        grammar: str | None = None,
        cache: dict | None = None,
        id: str | None = None,  # noqa: A002 -- the protocol's name
        timeout: float | None = None,
    ) -> "Generation":
        """Sends a generate request (only the fields given; the engine's defaults apply otherwise). timeout bounds
        each wait of the iteration for the next event."""
        message = {"type": "generate", **_prompt(text, tokens, parts)}
        fields = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "max_tokens": max_tokens,
            "stop": None if stop is None else list(stop),
            "ignore_eos": ignore_eos,
            "grammar": grammar,
            "cache": cache,  # the Prompt Cache fields (docs/ENGINE-JSONL.md § Prompt Cache), as given
        }
        message.update({k: v for k, v in fields.items() if v is not None})
        request = self._register(id)
        message["id"] = request.id
        self._send(request, message)
        return Generation(self, request, timeout)

    def complete(self, text: str | None = None, tokens: Iterable[int] | None = None, *, timeout=None, **kwargs):
        """generate's arguments; drains it. text is the join of the token texts: the engine trims it at a stop
        string."""
        deadline = _deadline(timeout)
        generation = self.generate(text, tokens, **kwargs)
        try:
            while generation._next(deadline) is not None:
                pass
        except TimeoutError:
            self._abandon(generation._request)
            raise
        text = "".join(t.text for t in generation.tokens)
        return Completion([t.token for t in generation.tokens], text, generation.final)

    def score(self, tokens: Iterable[int], id: str | None = None, timeout: float | None = None) -> Score:  # noqa: A002
        deadline = _deadline(timeout)
        request = self._register(id)
        self._send(request, {"type": "score", "id": request.id, "tokens": list(tokens)})
        events = []
        try:
            while (event := self._next_event(request, deadline)).get("type") != "final":
                if event.get("type") == "score":
                    events.append(event)
        except TimeoutError:
            self._abandon(request)
            raise
        self._check_final(event, deadline)
        events.sort(key=lambda e: e["pos"])
        return Score(events, event)

    def count(
        self,
        text: str | None = None,
        tokens: Iterable[int] | None = None,
        *,
        parts: Iterable[str | dict] | None = None,
        id: str | None = None,  # noqa: A002
        timeout: float | None = None,
    ) -> dict:
        """The count request's final (prompt_tokens, timings.tokenize_ms); context_length_exceeded is a RequestError,
        as a generate's is."""
        message = {"type": "count", **_prompt(text, tokens, parts)}
        deadline = _deadline(timeout)
        request = self._register(id)
        self._send(request, {**message, "id": request.id})
        try:
            while (event := self._next_event(request, deadline)).get("type") != "final":
                pass
        except TimeoutError:
            self._abandon(request)
            raise
        self._check_final(event, deadline)
        return event

    def _abandon(self, request: _Request) -> None:
        """A request whose caller gave up: cancelled, and its later events go to events. It stays registered until
        its final, so its id is not reused while the engine holds it."""
        with self._cond:
            request.abandoned = True
            while True:  # events already routed to it
                try:
                    _, event = request.queue.get_nowait()
                except queue.Empty:
                    break
                if event is not _EXIT:
                    self.events.append(event)
        self._cancel(request.id)

    # --- shutdown

    def _signal(self, sig: int) -> None:
        try:
            self._proc.send_signal(sig)
        except ProcessLookupError:
            pass

    def close(self, timeout: float | None = None, kill_grace_s: float = 5) -> int | None:
        """Closes stdin, waits for the exit and joins the readers; returns the exit code (idempotent). When timeout
        runs out: SIGTERM, SIGKILL kill_grace_s later."""
        with self._close_lock:
            if self._closed_code is not None:
                return self._closed_code
            with self._write_lock:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            with self._cond:
                exited = self._cond.wait_for(lambda: self._exited, timeout)
                if not exited:
                    self._signal(signal.SIGTERM)
                    exited = self._cond.wait_for(lambda: self._exited, kill_grace_s)
            if not exited:
                self._signal(signal.SIGKILL)
                self._proc.wait()
                # A grandchild that survived (device-run's job) may keep the pipes open: don't wait on it forever.
                with self._cond:
                    self._cond.wait_for(lambda: self._exited, kill_grace_s)
            else:
                self._out_reader.join()
            self._closed_code = self._proc.returncode
            return self._closed_code

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:  # don't drain a long queue
            self.close(timeout=0, kill_grace_s=5)


class Generation:
    """Iterating yields Token as they arrive and stops after the final; .final is the final event, .tokens the
    tokens seen so far. Raises RequestError or EngineError as Engine.complete does. .arrivals (one per token) and
    .final_at are the time.monotonic() at which the client's stdout reader read each line, whenever it is iterated;
    .progress holds the request's progress events as (that stamp, the event)."""

    def __init__(self, engine: Engine, request: _Request, timeout: float | None):
        self._engine = engine
        self._request = request
        self._timeout = timeout
        self.id = request.id
        self.tokens: list[Token] = []
        self.final: dict | None = None
        self.arrivals: list[float] = []
        self.final_at: float | None = None
        self.progress: list[tuple[float, dict]] = []

    def _next(self, deadline: float | None) -> Token | None:
        if self.final is not None:
            return None
        while True:
            at, event = self._engine._next_stamped(self._request, deadline)
            kind = event.get("type")
            if kind == "token":
                token = Token(event["token"], event["text"], event["ms"], event.get("special") is True)
                self.tokens.append(token)
                self.arrivals.append(at)
                return token
            if kind == "progress":
                self.progress.append((at, event))
            elif kind == "final":
                self.final = event
                self.final_at = at
                self._engine._check_final(event, deadline)
                return None

    def __iter__(self) -> "Generation":
        return self

    def __next__(self) -> Token:
        token = self._next(_deadline(self._timeout))
        if token is None:
            raise StopIteration
        return token

    def cancel(self) -> None:
        """Sends cancel and returns at once; the final with cancel still comes through iteration."""
        if self.final is None:
            self._engine._cancel(self.id)
