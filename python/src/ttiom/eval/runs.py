# SPDX-License-Identifier: Apache-2.0
"""The engine runs of one ttiom-eval invocation (Epic spec § ttiom-eval): their command line, waits and records."""

import argparse
import collections
import contextlib
import dataclasses
import datetime
import itertools
import os
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

from ttiom import paths
from ttiom.client import PROTOCOL, Engine, EngineError, build_command
from ttiom.eval import hygiene, scope
from ttiom.eval.errors import RunError  # also re-exported: its importers take it from runs

FAKE_VOCAB = 256  # the fake backend's byte ids, after its 3 special tokens
# Last on every command line, so that neither --set nor --config turns it off (later --set wins).
FIXED = ("placement.profile.shipped_only", True)
# The kinds that send only protocol 1's requests and read its finals, so they also serve builds of protocol 1 and 2
# (the pre-Epic 98dea9f speaks 1; docs/PERF.md § A-B-B-A runner). Every other kind requires PROTOCOL.
PROTOCOL_1_KINDS = frozenset({"speed", "quality", "batch-speed"})
# The start state's hygiene keys of a run without --cold.
NOT_COLD = {"cold": False, "gate_wait_s": None, "fadvised_files": None, "fadvised_bytes": None}


def lock_wait_s() -> int:
    """device-run's lock waits: up to its --wait (TTIOM_DEVICE_WAIT, else 600 s) for each of its two locks before its
    --timeout starts. A value device-run would reject is a ValueError."""
    text = os.environ.get("TTIOM_DEVICE_WAIT", "600")
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise ValueError(f"TTIOM_DEVICE_WAIT={text!r}: device-run takes a positive integer of seconds")
    return 2 * int(text)


def fake_ids(ids: Iterable[int]) -> list[int]:
    """Prompt ids mapped into the fake backend's vocabulary (--fake)."""
    return [3 + i % FAKE_VOCAB for i in ids]


def memlock_ok(config: dict) -> bool:
    """Whether a run's config event has memory.lock_host_variants on: a failed lock of the Host Cache region is
    startup_failed, so a run that served with it on ran locked."""
    return config.get("config", {}).get("memory.lock_host_variants") is True


def claim_dir(base: Path, name: str) -> Path:
    """A new directory base/name, or base/name-2, -3, ... when that name is taken. mkdir without exist_ok is atomic,
    so two processes never claim the same name."""
    base.mkdir(parents=True, exist_ok=True)
    for n in itertools.count(1):
        path = base / (name if n == 1 else f"{name}-{n}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise AssertionError("unreachable")


@dataclasses.dataclass
class Run:
    """One configuration's engine. Requests take their timeout from left(): the run's one deadline."""

    name: str
    engine: Engine
    deadline: float

    def left(self) -> float:
        return max(0.0, self.deadline - time.monotonic())


@dataclasses.dataclass(frozen=True)
class Record:
    """A finished engine run."""

    name: str
    argv: list[str]
    config: dict  # its config event
    events: list[dict]
    machine: dict | None = None  # {start, end}: hygiene.prepare's or machine_state's, and machine_state after the exit
    memory: dict | None = None  # scope.verdict's, under --cap-gib


class Session:
    """One ttiom-eval invocation of `kind`, from the common options (cli.add_common)."""

    def __init__(self, kind: str, args: argparse.Namespace):
        self.kind = kind
        self.args = args
        self.started = datetime.datetime.now().astimezone().replace(microsecond=0)
        self.fake = args.fake
        self.model_dir = None if args.fake else Path(args.model_dir or paths.model_dir()).resolve()
        # An explicit --out is used as is (an existing DIR is reused); the default is claimed, unique per invocation.
        self.out = args.out or claim_dir(paths.data_dir() / "eval", f"{self.started:%Y%m%d-%H%M%S}-{kind}")
        self.overrides = list(args.set)
        self.timeout_s = args.timeout
        self.cold = args.cold
        self.cap_gib = args.cap_gib  # int, "default" or None (no scope)
        # Computed once, so that a short L3 fails before any engine or lock wait.
        self.cpus = scope.cores8_cpus() if args.cores == 8 else None
        self._runs = 0  # engine runs started: the scope unit's number
        self._runs_of: collections.Counter = collections.Counter()  # by name: memory.tsv's run
        self.records: list[Record] = []

    def _options(self, keys: Iterable, unit: str | None = None, cap_bytes: int | str | None = None) -> dict:
        # The cap key after the configuration's, so it wins over a --set of the same key.
        cap_key = [("memory.cap_mib", self.cap_gib * 1024)] if isinstance(self.cap_gib, int) else []
        return {
            "model_dir": self.model_dir,
            "engine": self.args.engine,
            "config": self.args.config,
            "sets": [*self.overrides, *keys, *cap_key, FIXED],
            "fake": self.fake,
            "timeout_s": self.timeout_s,
            "scope_unit": unit,
            "memory_max": cap_bytes,
            "cpus": self.cpus,
        }

    def _unit(self, n: int) -> str | None:
        return None if self.cap_gib is None else f"ttiom-eval-{os.getpid()}-{n}"

    def _cap_bytes(self) -> int | str | None:
        """The scope's MemoryMax: --cap-gib N GiB, or "default", which ttiom.eval.default_cap reads inside
        device-run's job, after its locks are held (build_command)."""
        if self.cap_gib is None or self.cap_gib == "default":
            return self.cap_gib
        return self.cap_gib * scope.GIB

    def hygiene_dirs(self) -> list[Path]:
        """The directories whose pages --cold drops before each engine: none under --fake."""
        return [] if self.fake else [self.model_dir]

    def budget_s(self) -> int:
        """The client-side deadline of one engine run: --timeout, plus device-run's lock waits outside --fake."""
        return self.timeout_s + (0 if self.fake else lock_wait_s())

    def command(self, keys: Iterable = ()) -> list[str]:
        """The argv of a configuration with these (key, value) pairs, as the next engine run would get it."""
        return build_command(**self._options(keys, self._unit(self._runs + 1), self._cap_bytes()))

    @contextlib.contextmanager
    def engine(self, name: str, keys: Iterable = ()) -> Iterator[Run]:
        """A fresh engine for configuration `name`, logging to out/name, ready, with its Expert Cache loaded and its
        Host Cache filled (when its config event lists moe.host_fill; an older build has no fill); closed at the end,
        where a non-zero exit is an EngineError. One deadline of budget_s() covers the run; under --cold the quiet gate
        and the page drop come before it (hygiene.prepare)."""
        start = hygiene.prepare(self.hygiene_dirs()) if self.cold else hygiene.machine_state() | NOT_COLD
        self._runs += 1
        self._runs_of[name] += 1
        unit = self._unit(self._runs)
        cap_bytes = self._cap_bytes()
        deadline = time.monotonic() + self.budget_s()
        started = time.time()  # the journal fallback reads from here on
        engine = Engine(**self._options(keys, unit, cap_bytes), log_dir=self.out / name)
        sampler = None
        if unit is not None:
            sampler = scope.Sampler(unit, self.out / name / "memory.tsv", self._runs_of[name])
            sampler.start()
        run = Run(name, engine, deadline)
        error = None  # what failed the run, if anything
        memory = None
        try:
            try:
                engine.wait_ready(run.left(), oldest=1 if self.kind in PROTOCOL_1_KINDS else PROTOCOL)
                engine.wait_cache_loaded(run.left())
                # A build before the Host Cache fill (no moe.host_fill key) never writes host_cache_loaded.
                if "moe.host_fill" in engine.config.get("config", {}):
                    engine.wait_host_cache_loaded(run.left())
                if sampler is not None:
                    sampler.mark_fill()
                yield run
            except BaseException:
                engine.close(timeout=0)
                raise
            code = engine.close(timeout=run.left())
        except BaseException as e:
            error = e
            raise
        finally:  # every path, a Ctrl-C in either close included (plan Decision 6)
            if sampler is not None:
                # under default, the cap the helper started the scope with (its stderr line), or None
                cap = scope.started_cap(engine.events) if cap_bytes == "default" else cap_bytes
                memory = self._scope_end(unit, sampler, cap, engine, started)
                if memory["oom_killed"]:  # the cause of whatever failed
                    raise scope.OomKilled(name, unit, memory, engine.close(timeout=0), engine.events[-20:]) from error
                refused = scope.refused_cap(engine.events) if cap is None and error is not None else None
                if refused is not None:  # the helper's reason, not only its exit code
                    raise RunError(refused) from error
        if code != 0:
            raise EngineError(code, engine.events[-20:])
        end = hygiene.machine_state()
        self.records.append(
            Record(name, engine.cmd, engine.config, engine.events, {"start": start, "end": end}, memory)
        )

    @staticmethod
    def _scope_end(unit: str, sampler: scope.Sampler, cap_bytes: int | None, engine: Engine, started: float) -> dict:
        """After the engine's exit: the sampler stopped, the OOM check (and reset-failed), the run's memory object."""
        sampler.stop()
        oom = scope.check_oom(unit, since=started)
        ledger = next((e for e in engine.events if e.get("type") == "memory_ledger"), None)
        return scope.verdict(sampler.samples, cap_bytes, ledger, oom, sampler.memory_max)

    def memlock_ok(self) -> bool:
        return all(memlock_ok(r.config) for r in self.records)
