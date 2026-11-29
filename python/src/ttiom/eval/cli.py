# SPDX-License-Identifier: Apache-2.0
"""Evaluation runs of the engine: quality against the Teacher, reproducibility and speed."""

import argparse
import dataclasses
import datetime
import json
import sys
from collections.abc import Callable
from pathlib import Path

from ttiom import paths
from ttiom.client import EngineError, RequestError
from ttiom.eval import (
    abba,
    batch,
    cache_restore,
    constrained_speed,
    hygiene,
    matrix,
    quality,
    repro,
    scope,
    server_speed,
    speed,
)
from ttiom.eval.runs import RunError


@dataclasses.dataclass(frozen=True)
class Command:
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]  # the exit code
    timeout_s: int | None  # --timeout's default; None: not passed on (abba, matrix: each kind's own)
    cell: bool = True  # whether it takes --cap-gib and --cores (matrix has its own lists)


def _seconds(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def _cap_gib(text: str) -> int | str:
    if text == "default":
        return text
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is neither an integer nor default") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def _key_value(text: str) -> str:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"{text!r} is not K=V")
    return text


def add_common(parser: argparse.ArgumentParser, kind: str, timeout_s: int | None, cell: bool = True) -> None:
    """The options of every subcommand (Epic spec § ttiom-eval); without `cell`, no --cap-gib and --cores."""
    parser.add_argument("--model-dir", metavar="DIR", type=Path, help="default: $TTIOM_MODEL_DIR")
    parser.add_argument("--engine", metavar="FILE", type=Path, help="default: build/ttiom")
    parser.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        help=f"default: $TTIOM_DATA_DIR/eval/<started>-{kind}, with -2, -3, ... appended when "
        "that name is taken; an existing DIR is reused",
    )
    parser.add_argument("--config", metavar="FILE", type=Path, help="the engine's --config")
    parser.add_argument(
        "--set",
        metavar="K=V",
        type=_key_value,
        action="append",
        default=[],
        help="an engine key for every run, before the configuration's own (repeatable)",
    )
    parser.add_argument(
        "--timeout",
        metavar="S",
        type=_seconds,
        default=timeout_s,
        help="per engine job (device-run's limit; lock waits come on top; default "
        + ("each kind's own)" if timeout_s is None else f"{timeout_s})"),
    )
    parser.add_argument("--fake", action="store_true", help="the fake backend, without device-run (tests)")
    parser.add_argument(
        "--cold", action="store_true", help="before each engine: wait for a quiet machine, drop the model's pages"
    )
    if not cell:
        return
    parser.add_argument(
        "--cap-gib",
        metavar="N|default",
        type=_cap_gib,
        help="each engine alone in a systemd user scope with MemoryMax N GiB and --set memory.cap_mib=N*1024; "
        "default: min(RLIMIT_MEMLOCK, MemAvailable - 8 GiB), read after device-run's locks, and no cap key",
    )
    parser.add_argument(
        "--cores", type=int, choices=(8, 16), default=16, help="8: taskset to CPU 0's L3's first 8 cores (default 16)"
    )


COMMANDS: dict[str, Command] = {
    "quality": Command(
        "score the Teacher's segments in two configurations and compare them with the Teacher",
        quality.add_arguments,
        quality.run,
        14400,
    ),
    "repro": Command(
        "serve the speed prompt's first 1,024 ids greedily three times in two engines and compare the tokens",
        repro.add_arguments,
        repro.run,
        3600,
    ),
    "speed": Command(
        "prefill and decode speed on the 8,192- or 32,768-id speed prompt (--make-ids: write its ids file)",
        speed.add_arguments,
        speed.run,
        3600,
    ),
    "batch-speed": Command(
        "decode speed and time to first token of 1, 8 and 32 concurrent requests, one fresh engine each",
        batch.add_speed_arguments,
        batch.run_speed,
        3600,
    ),
    "abba": Command(
        "one kind as A, B, B, A per round, each a fresh cold engine; the paired gain of B over A and the noise",
        abba.add_arguments,
        abba.run,
        None,
    ),
    "matrix": Command(
        "speed, batch-speed and quality over cells of cores x cap x Host Form, one row per cell",
        matrix.add_arguments,
        matrix.run,
        None,
        cell=False,
    ),
    "server-speed": Command(
        "the server's overhead: one chat Request through build/ttiom-server and its generate line sent directly, "
        "phases S D D S",
        server_speed.add_arguments,
        server_speed.run,
        600,
    ),
    "constrained-speed": Command(
        "the cost of constrained decode: two captured generate lines with and without their grammar, U C C U at 1 "
        "Session, and the mask's ms per row at 1, 8 and 32",
        constrained_speed.add_arguments,
        constrained_speed.run,
        2400,
    ),
    "cache-restore": Command(
        "the Prompt Cache's restore cost of a 100K-token prefix from the host Tier and, in fresh engines, the SSD Tier",
        cache_restore.add_arguments,
        cache_restore.run,
        5400,
    ),
    "batch-quality": Command(
        "the Teacher's segments scored at sessions=1, and at sessions=32 idle and while 31 requests generate",
        batch.add_quality_arguments,
        batch.run_quality,
        7200,
    ),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ttiom-eval", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, command in COMMANDS.items():
        s = sub.add_parser(name, help=command.help, description=command.help)
        command.add_arguments(s)
        add_common(s, name, command.timeout_s, command.cell)
    return p


# The failures main reports as exit 1 (OSError: TimeoutError too).
ERRORS = (EngineError, RequestError, RunError, ValueError, OSError, paths.PathNotSet, hygiene.GateTimeout)


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 the tool completed (whatever the numbers), 1 a tool or engine failure, 2 a usage error."""
    try:
        args = parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        return COMMANDS[args.command].run(args)
    except ERRORS as e:
        print(f"ttiom-eval: error: {e}", file=sys.stderr)
        return 1


@dataclasses.dataclass(frozen=True)
class Outcome:
    """A kind run by run_kind. status: ok, oom_killed, gate_timeout or error; reason: the failure's one-line message,
    None on ok; started, finished: ISO local times in seconds."""

    status: str
    reason: str | None
    started: str
    finished: str


def _now() -> str:
    return datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()


def run_kind(argv: list[str], out: Path) -> Outcome:
    """One kind's run in process, from its argv (whose --out is `out`), classified (MATRIX spec § Running a cell ×
    kind): ok when it returned 0 and wrote out/summary.json. A failure is printed as main prints it and written to
    out/failed.json {reason (the status), message, started, finished}."""
    started = _now()
    status, reason = "error", None
    try:
        args = parser().parse_args(argv)
        code = COMMANDS[args.command].run(args)
        if code != 0:
            reason = f"exit {code}"
        elif not (out / "summary.json").is_file():
            reason = f"the kind returned 0 but wrote no summary.json in {out}"
        else:
            status = "ok"
    except SystemExit as e:
        reason = f"usage error (exit {e.code})"
    except scope.OomKilled as e:  # before ERRORS: an EngineError
        status, reason = "oom_killed", str(e)
    except hygiene.GateTimeout as e:
        status, reason = "gate_timeout", str(e)
    except ERRORS as e:
        reason = str(e)
    finished = _now()
    if status == "ok":
        return Outcome(status, None, started, finished)
    reason = " ".join(reason.split())  # one line
    print(f"ttiom-eval: error: {reason}", file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)
    failed = {"reason": status, "message": reason, "started": started, "finished": finished}
    (out / "failed.json").write_text(json.dumps(failed, indent=1) + "\n")
    return Outcome(status, reason, started, finished)
