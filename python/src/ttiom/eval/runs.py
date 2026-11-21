# SPDX-License-Identifier: Apache-2.0
"""The engine runs of one ttiom-eval invocation (Epic spec § ttiom-eval): their command line, waits and records."""

import argparse
import contextlib
import dataclasses
import datetime
import itertools
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

from ttiom import paths
from ttiom.client import Engine, EngineError, build_command
from ttiom.eval import hygiene

FAKE_VOCAB = 256  # the fake backend's byte ids, after its 3 special tokens
# Last on every command line, so that neither --set nor --config turns it off (later --set wins).
FIXED = ("placement.profile.shipped_only", True)
# device-run waits up to its --wait (600 s) for each of its two locks before its --timeout starts.
LOCK_WAIT_S = 2 * 600
# The start state's hygiene keys of a run without --cold.
NOT_COLD = {"cold": False, "gate_wait_s": None, "fadvised_files": None, "fadvised_bytes": None}


class RunError(Exception):
    """A run the tool cannot report: a wrong number of rows, a bad position."""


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
        self.records: list[Record] = []

    def _options(self, keys: Iterable) -> dict:
        return {
            "model_dir": self.model_dir,
            "engine": self.args.engine,
            "config": self.args.config,
            "sets": [*self.overrides, *keys, FIXED],
            "fake": self.fake,
            "timeout_s": self.timeout_s,
        }

    def hygiene_dirs(self) -> list[Path]:
        """The directories whose pages --cold drops before each engine: none under --fake."""
        return [] if self.fake else [self.model_dir]

    def budget_s(self) -> int:
        """The client-side deadline of one engine run: --timeout, plus device-run's lock waits outside --fake."""
        return self.timeout_s + (0 if self.fake else LOCK_WAIT_S)

    def command(self, keys: Iterable = ()) -> list[str]:
        """The argv of a configuration with these (key, value) pairs."""
        return build_command(**self._options(keys))

    @contextlib.contextmanager
    def engine(self, name: str, keys: Iterable = ()) -> Iterator[Run]:
        """A fresh engine for configuration `name`, logging to out/name, ready, with its Expert Cache loaded and its
        Host Cache filled; closed at the end, where a non-zero exit is an EngineError. One deadline of budget_s()
        covers the run; under --cold the quiet gate and the page drop come before it (hygiene.prepare)."""
        start = hygiene.prepare(self.hygiene_dirs()) if self.cold else hygiene.machine_state() | NOT_COLD
        deadline = time.monotonic() + self.budget_s()
        engine = Engine(**self._options(keys), log_dir=self.out / name)
        run = Run(name, engine, deadline)
        try:
            engine.wait_ready(run.left())
            engine.wait_cache_loaded(run.left())
            engine.wait_host_cache_loaded(run.left())
            yield run
        except BaseException:
            engine.close(timeout=0)
            raise
        code = engine.close(timeout=run.left())
        if code != 0:
            raise EngineError(code, engine.events[-20:])
        end = hygiene.machine_state()
        self.records.append(Record(name, engine.cmd, engine.config, engine.events, {"start": start, "end": end}))

    def memlock_ok(self) -> bool:
        return all(memlock_ok(r.config) for r in self.records)
