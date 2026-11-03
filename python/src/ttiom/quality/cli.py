# SPDX-License-Identifier: Apache-2.0
"""Quality against the Teacher: the ids of its texts, its rows and Strata's compare."""

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable
from pathlib import Path

from ttiom import paths
from ttiom.quality import ids, teacher
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows


@dataclasses.dataclass(frozen=True)
class Command:
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]  # the exit code


def _count(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, not {value}")
        return value

    return parse


# ids


def _ids_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tokenizer", metavar="FILE", type=Path, help="tokenizer.json (default: $TTIOM_CHECKPOINT_DIR/tokenizer.json)"
    )
    parser.add_argument(
        "--set", metavar="DIR", type=Path, default=ids.TEXTS_DIR, help="the texts (default data/teacher)"
    )
    parser.add_argument("--seg-tokens", metavar="N", type=_count(2), default=ids.SEG_TOKENS, help="ids per segment")
    parser.add_argument("--out", metavar="FILE", type=Path, help="default: <set>/set.ids.json")


def _ids(args: argparse.Namespace) -> int:
    tokenizer = args.tokenizer or paths.checkpoint_dir() / "tokenizer.json"
    data = ids.make_ids(tokenizer, args.set, args.seg_tokens)
    out = args.out or args.set / "set.ids.json"
    ids.write_ids(out, data)
    print(f"wrote {out}: {len(data['segments'])} segments of {args.seg_tokens} ids")
    return 0


# teacher


def _teacher_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=("golden", "ref"), default="golden", help="where the logits come from")
    parser.add_argument("--ids", metavar="FILE", type=Path, default=ids.TEXTS_DIR / "set.ids.json", help="the ids file")
    parser.add_argument("--out", metavar="DIR", type=Path, help="default: $TTIOM_DATA_DIR/teacher")
    parser.add_argument("--checkpoint", metavar="DIR", type=Path, help="for ref (default: $TTIOM_CHECKPOINT_DIR)")


def _teacher(args: argparse.Namespace) -> int:
    segments = ids.read_ids(args.ids)
    out = args.out or paths.data_dir() / "teacher"
    if args.source == "golden":
        rows, extra = teacher.from_golden(segments)
    else:
        rows, extra = teacher.from_ref(segments, args.checkpoint or paths.checkpoint_dir())
    teacher.write(out, args.source, args.ids, rows, extra)
    for s in json.loads((out / "teacher.tsv.seg.json").read_text())["segments"]:
        print(f"{s['name']:13s} {s['n']:5d}  ppl {s['ppl']:.3f}  top-1 {s['top1']:.3f}")
    print(f"wrote {out}")
    return 0


# compare


def _compare_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("teacher", metavar="TEACHER", type=Path, help="the Teacher's rows (teacher.tsv)")
    parser.add_argument("runs", metavar="RUN", type=Path, nargs="+", help="rows to compare with it")
    parser.add_argument("--segments", action="store_true", help="a line per segment, not only `all`")
    parser.add_argument("--json", metavar="OUT", type=Path, help="write {RUN: result} here")


def _compare(args: argparse.Namespace) -> int:
    """Strata's cmd_compare (tools/quant_quality.py L323-335): its table and its JSON."""
    teacher = read_rows(args.teacher)
    print(f"reference: {args.teacher}")
    print(f"{'run':40s} {'segment':13s} {'pos':>5s} {'top1':>7s} {'KL':>8s} {'KL p99':>8s} {'PPL':>7s} {'PPL ref':>7s}")
    results = {}
    for path in args.runs:
        r = results[str(path)] = compare(teacher, read_rows(path))
        for seg, v in r.items():
            if seg != "all" and not args.segments:
                continue
            print(
                f"{path.name[:40]:40s} {seg:13s} {v['positions']:5d} {100 * v['top1']:6.2f}% "
                f"{v['kl']:8.5f} {v.get('kl_p99', float('nan')):8.4f} {v['ppl']:7.3f} {v['ppl_ref']:7.3f}"
            )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1) + "\n")
    return 0


COMMANDS: dict[str, Command] = {
    "ids": Command("tokenize the Teacher's texts into set.ids.json", _ids_arguments, _ids),
    "teacher": Command("write the Teacher rows from the golden logits or from REF", _teacher_arguments, _teacher),
    "compare": Command(
        "top-1, KL over the Teacher's top 64 and perplexity of each RUN against TEACHER", _compare_arguments, _compare
    ),
}


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure, 2 usage error."""
    parser = argparse.ArgumentParser(prog="ttiom-quality", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, command in COMMANDS.items():
        command.add_arguments(sub.add_parser(name, help=command.help, description=command.help))
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        return COMMANDS[args.command].run(args)
    except (ValueError, OSError, paths.PathNotSet) as e:  # TargetMismatch is a ValueError
        print(f"ttiom-quality: error: {e}", file=sys.stderr)
        return 1
