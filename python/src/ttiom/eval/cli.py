# SPDX-License-Identifier: Apache-2.0
"""Evaluation runs of the engine: quality against the Teacher, reproducibility and speed."""

import argparse
import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path

from ttiom import paths
from ttiom.client import EngineError, RequestError
from ttiom.eval import batch, hygiene, quality, repro, speed
from ttiom.eval.runs import RunError


@dataclasses.dataclass(frozen=True)
class Command:
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]  # the exit code
    timeout_s: int  # --timeout's default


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


def add_common(parser: argparse.ArgumentParser, kind: str, timeout_s: int) -> None:
    """The options of every subcommand (Epic spec § ttiom-eval)."""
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
        help=f"per engine job (device-run's limit; lock waits come on top; default {timeout_s})",
    )
    parser.add_argument("--fake", action="store_true", help="the fake backend, without device-run (tests)")
    parser.add_argument(
        "--cold", action="store_true", help="before each engine: wait for a quiet machine, drop the model's pages"
    )
    parser.add_argument(
        "--cap-gib",
        metavar="N|default",
        type=_cap_gib,
        help="each engine alone in a systemd user scope with MemoryMax N GiB and --set memory.cap_mib=N*1024; "
        "default: min(RLIMIT_MEMLOCK, MemAvailable - 8 GiB) and no cap key",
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
        "prefill and decode speed on the 8,192-id speed prompt (--make-ids: write its ids file)",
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
        add_common(s, name, command.timeout_s)
    return p


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 the tool completed (whatever the numbers), 1 a tool or engine failure, 2 a usage error."""
    try:
        args = parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        return COMMANDS[args.command].run(args)
    # OSError: TimeoutError too
    except (EngineError, RequestError, RunError, ValueError, OSError, paths.PathNotSet, hygiene.GateTimeout) as e:
        print(f"ttiom-eval: error: {e}", file=sys.stderr)
        return 1
