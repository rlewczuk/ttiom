# SPDX-License-Identifier: Apache-2.0
"""The commands that run REF's Model.

Later Issues add their subcommands to COMMANDS."""

import argparse
import dataclasses
import importlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

import torch

from ttiom import paths
from ttiom.ref import dump, fixtures, prompts, resources
from ttiom.ref.model import Model, Rounding
from ttiom.ref.weights import CheckpointSource

EOS = 1


@dataclasses.dataclass(frozen=True)
class Command:
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]  # the exit code


def make_model(args: argparse.Namespace) -> Model:
    """The one place where the CLI builds a Model; n_layers None runs every layer of the config."""
    return Model(
        CheckpointSource(paths.checkpoint_dir()), n_layers=getattr(args, "layers", None), rounding=Rounding.official()
    )


def _count(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, not {value}")
        return value

    return parse


# run


def add_prompt_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", metavar="S", help="BOS, then the tokens of S")
    group.add_argument("--chat", metavar="S", help="S as one user turn of the chat template")
    group.add_argument("--ids", metavar="FILE", type=Path, help='a JSON list of ids, or an object with "prompt"')


def prompt_ids(args: argparse.Namespace) -> list[int]:
    if args.text is not None:
        return [0, *prompts.tokenize(args.text)]
    if args.chat is not None:
        return prompts.chat(args.chat)
    data = json.loads(args.ids.read_text())
    if isinstance(data, dict):
        data = data.get("prompt")
    if not (isinstance(data, list) and data and all(isinstance(i, int) and not isinstance(i, bool) for i in data)):
        raise ValueError(f'{args.ids}: expected a non-empty JSON list of ids, or an object with "prompt"')
    return data


def _run_arguments(parser: argparse.ArgumentParser) -> None:
    add_prompt_arguments(parser)
    parser.add_argument("--decode", metavar="N", type=_count(0), default=4, help="greedy decode steps (default 4)")
    parser.add_argument("--layers", metavar="N", type=_count(1), help="run blocks 0..N-1 only (default: all)")
    parser.add_argument("--dump", metavar="DIR", type=Path, help="write the dump files of every layer and top here")
    parser.add_argument("--points", choices=sorted(dump.POINT_SETS), help="the point set of --dump (default all)")


def _run(args: argparse.Namespace) -> int:
    if args.points is not None and args.dump is None:
        print("ttiom-ref run: error: --points needs --dump", file=sys.stderr)
        return 2
    ids = prompt_ids(args)
    if args.dump is not None:
        decode = dump.dump_prompt(make_model(args), ids, args.dump, n_decode=args.decode, points=args.points or "all")
    else:
        decode = make_model(args).greedy(torch.tensor([ids]), args.decode + 1)
    print(json.dumps({"prompt": ids, "decode": decode, "text": prompts.decode(decode)}))
    return 0


# generate


def _generate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--chat", metavar="S", required=True, help="S as one user turn of the chat template")
    parser.add_argument("--max-new", metavar="N", type=_count(1), default=32, help="new ids at most (default 32)")


def _generate(args: argparse.Namespace) -> int:
    ids = prompts.chat(args.chat)
    model = make_model(args)
    logits = model.prefill(torch.tensor([ids]), logits=1)
    new: list[int] = []
    while True:
        new.append(int(logits[0, -1].argmax()))
        if new[-1] == EOS or len(new) == args.max_new:
            break
        logits = model.decode(torch.tensor([[new[-1]]]))
    print(prompts.decode(new[:-1] if new[-1] == EOS else new))
    return 0


# ppl


def _ppl_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("files", metavar="FILE", nargs="+", type=Path)
    parser.add_argument("--tokens", metavar="N", type=_count(2), default=1000, help="tokens per file (default 1000)")


def _ppl(args: argparse.Namespace) -> int:
    n = args.tokens
    rows = []
    for f in args.files:
        ids = prompts.tokenize(f.read_text(encoding="utf-8"))
        if len(ids) < n:
            print(f"ttiom-ref: {f}: {len(ids)} tokens, fewer than --tokens {n}", file=sys.stderr)
            return 1
        rows.append(ids[:n])
    batch = torch.tensor(rows)
    logits = make_model(args).prefill(batch, logits="all")
    # the NLL of ids[i + 1] at position i; one file at a time, so that float64 never holds the whole batch
    nll = [
        -logits[f, :-1].double().log_softmax(-1).gather(-1, batch[f, 1:, None]).squeeze(-1) for f in range(len(rows))
    ]
    for f, file_nll in zip(args.files, nll, strict=True):
        print(f"{f}\t{n - 1}\t{math.exp(file_nll.mean()):.4f}")
    every = torch.cat(nll)
    print(f"all\t{every.numel()}\t{math.exp(every.mean()):.4f}")
    return 0


# fixtures


def _fixtures_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--only", metavar="A,B", type=lambda s: [n for n in s.split(",") if n], help="these fixtures only"
    )
    parser.add_argument("--force", action="store_true", help="build the selected fixtures even when up to date")
    parser.add_argument("--list", action="store_true", help="print name, up-to-date|stale|missing and out")


def _fixtures(args: argparse.Namespace) -> int:
    for name in ("TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR"):
        if paths.get(name) is None:
            print(f"ttiom-ref: error: {name} is not set", file=sys.stderr)
            return 2
    for module in fixtures.MODULES:
        importlib.import_module(module)
    return fixtures.REGISTRY.run(only=args.only, force=args.force, list_=args.list)


COMMANDS: dict[str, Command] = {
    "run": Command("a prefill, then greedy decode steps; prints JSON", _run_arguments, _run),
    "generate": Command("greedy chat reply until EOS or --max-new; prints its text", _generate_arguments, _generate),
    "ppl": Command("perplexity of each file and of all, from one batch prefill; prints TSV", _ppl_arguments, _ppl),
    "fixtures": Command(
        "build the registered fixtures whose inputs changed, into $TTIOM_DATA_DIR", _fixtures_arguments, _fixtures
    ),
}


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure, 2 usage error. Prints the resource summary to stderr, even after a failure."""
    parser = argparse.ArgumentParser(prog="ttiom-ref", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, command in COMMANDS.items():
        command.add_arguments(sub.add_parser(name, help=command.help, description=command.help))
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    usage = None
    try:
        with resources.sample() as usage:
            try:
                return COMMANDS[args.command].run(args)
            except (ValueError, OSError, paths.PathNotSet) as e:
                print(f"ttiom-ref: error: {e}", file=sys.stderr)
                return 1
    finally:
        if usage is not None:
            print(f"ttiom-ref: {usage.summary()}", file=sys.stderr)
