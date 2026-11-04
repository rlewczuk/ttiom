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
from ttiom.quality.ids import TEXTS_DIR
from ttiom.ref import calibration, dump, fixtures, golden, ista, prompts, resources
from ttiom.ref.calibration import sources
from ttiom.ref.model import Model, Rounding
from ttiom.ref.profile import build as profile_build
from ttiom.ref.profile import compare as profile_compare
from ttiom.ref.profile import golden as profile_golden
from ttiom.ref.profile import plan as profile_plan
from ttiom.ref.profile import tracing
from ttiom.ref.weights import CheckpointSource

EOS = 1


@dataclasses.dataclass(frozen=True)
class Command:
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]  # the exit code


def make_model(args: argparse.Namespace) -> Model:
    """The one place where the CLI builds a Model; n_layers None runs every layer of the config. --source and
    --rounding default to the original checkpoint and the official rounding."""
    if getattr(args, "source", "original") == "ista":
        source = ista.IstaSource()
    else:
        source = CheckpointSource(paths.checkpoint_dir())
    rounding = dump.ROUNDINGS[getattr(args, "rounding", "official")]
    return Model(source, n_layers=getattr(args, "layers", None), rounding=rounding)


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source",
        choices=("original", "ista"),
        default="original",
        help="the weights: the original checkpoint, or ISTA's IQ2_XS GGUF in $TTIOM_ISTA_DIR (default original)",
    )
    parser.add_argument(
        "--rounding",
        choices=tuple(dump.ROUNDINGS),
        default="official",
        help="model.py's activation rounding, or none (default official)",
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
    add_model_arguments(parser)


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
    add_model_arguments(parser)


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
    add_model_arguments(parser)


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


# golden-compare


def _golden_compare_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", metavar="P", required=True, help="a golden prompt: s2, ... or small/<cfg>/<p>")
    parser.add_argument("--mode", choices=golden.MODES, default="forced", help="teacher forcing (default forced)")
    parser.add_argument("--decode", metavar="N", type=_count(0), help="decode steps (default: all of the set's)")
    parser.add_argument("--json", metavar="OUT", type=Path, help="write the JSON report here")


def _where(phase: str, layer: str) -> str:
    return f"{phase} {'top' if layer == 'top' else f'L{int(layer):02d}'}"


def _golden_compare(args: argparse.Namespace) -> int:
    info = golden.golden_prompt(args.prompt)
    if info["checkpoint"] is not None:  # a small set brings its own checkpoint
        model = Model(CheckpointSource(info["checkpoint"]), rounding=Rounding.official())
    else:
        model = make_model(args)
    report = golden.compare(model, info, args.mode, n_decode=args.decode)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report) + "\n")
    s = report["summary"]
    logits = (
        f"mean KL {s['mean_kl']:.3e}, max KL {s['max_kl']:.3e}, top-1 {s['top1']:.2%}"
        if s["positions"]
        else "no logits"
    )
    print(f"{info['name']} {args.mode}: {s['positions']} positions, {logits}")
    worst: dict[str, tuple[float, str]] = {}
    for phase, layers in report["points"].items():
        for layer, pts in layers.items():
            for name, m in pts.items():
                if "rel_l2" in m and m["rel_l2"] > worst.get(name, (-1.0, ""))[0]:
                    worst[name] = (m["rel_l2"], _where(phase, layer))
    print(
        "max rel. L2: " + ", ".join(f"{n} {v:.1e} ({w})" for n, (v, w) in sorted(worst.items(), key=lambda x: -x[1][0]))
    )
    for name, layers in report["sets"].items():
        rows, unequal, untied = (sum(v[k] for v in layers.values()) for k in ("rows", "unequal", "untied"))
        print(f"{name}: {unequal} of {rows} rows differ as sets, {untied} not by ties")
    failures = report["failures"]
    if report["missing"]:
        print(f"golden points REF never fired: {len(report['missing'])}")
    if failures:
        f = failures[0]
        where = "" if "point" not in f else f"{f['phase']} step {f['step']} layer {f['layer']} {f['point']} "
        print(f"FAIL: {len(failures)} over the bounds; first: {where}{f['metric']} {f['value']} (bound {f['bound']})")
        return 1
    print("within the bounds" if golden.bound(report["run"]) else "reported only: no bounds for this run")
    return 0


# profile


def _profile_fetch_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sources", metavar="FILE", type=Path, default=sources.COMMITTED, help="the sources file")
    parser.add_argument("--dir", metavar="DIR", type=Path, help="the set (default $TTIOM_DATA_DIR/calibration)")


def _profile_fetch(args: argparse.Namespace) -> int:
    fetched = calibration.fetch(args.sources, args.dir)
    cal = fetched.calibration
    documents = sum(ds["documents"] for ds in cal["datasets"].values())
    print(f"downloaded {fetched.downloaded} bytes; {documents} documents, {cal['tokens']} tokens")
    for name, c in cal["categories"].items():
        print(f"{name}\t{c['tokens']}\t{c['share']:.4f}\t(target {c['target_share']:.4f})")
    return 0


def _profile_check_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dir", metavar="DIR", type=Path, help="the set (default $TTIOM_DATA_DIR/calibration)")
    parser.add_argument("--teacher-texts", metavar="DIR", type=Path, default=TEXTS_DIR, help="default data/teacher")


def _profile_check(args: argparse.Namespace) -> int:
    found = calibration.check(args.dir, args.teacher_texts)
    print(f"{found.shared} token 13-grams shared with the Teacher texts; {found.dropped} dropped by fetch")
    for problem in found.problems:
        print(f"FAIL: {problem}")
    print(f"FAIL: {len(found.problems)} violations" if found.problems else "the set passes")
    return 1 if found.problems else 0


def _trace_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=("golden", "ref"), default="golden", help="the RTX 5090 or CPU REF")
    parser.add_argument("--layers", metavar="N", type=_count(1), help="trace layers 0..N-1 (default 40)")
    parser.add_argument("--limit-tokens", metavar="N", type=_count(1), help="the first N tokens of the set only")
    parser.add_argument(
        "--batch-tokens",
        metavar="N",
        type=_count(1),
        help=f"tokens per batch at most (default {profile_plan.DEFAULT_BATCH_TOKENS})",
    )
    parser.add_argument("--traces", metavar="DIR", type=Path, help="the traces of a run other than a full golden one")
    parser.add_argument("--threads", metavar="N", type=_count(1), help="--source ref: torch threads")


def _calibration_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--calibration", metavar="DIR", type=Path, help="default $TTIOM_DATA_DIR/calibration")


def _profile_trace_arguments(parser: argparse.ArgumentParser) -> None:
    _trace_arguments(parser)
    _calibration_argument(parser)


def _run_trace(args: argparse.Namespace) -> Path:
    return tracing.trace(
        source=args.source,
        layers=args.layers,
        limit_tokens=args.limit_tokens,
        batch_tokens=args.batch_tokens,
        traces=args.traces,
        calibration_dir=args.calibration,
        threads=args.threads,
    )


def _stopped(run: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    """Exit 128 + N after signal N stopped a trace run (its batch's processes are gone by then)."""

    def wrapped(args: argparse.Namespace) -> int:
        try:
            return run(args)
        except profile_golden.Signalled as e:
            print(f"ttiom-ref profile: {e}", file=sys.stderr)
            return 128 + e.signum

    return wrapped


def _profile_trace(args: argparse.Namespace) -> int:
    print(f"traces in {_run_trace(args)}")
    return 0


def _out_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", metavar="DIR", type=Path, help="the profile's directory (default data/usage-profile)")


def _profile_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--traces", metavar="DIR", type=Path, help="default $TTIOM_DATA_DIR/refdata/traces/calibration")
    _out_argument(parser)
    _calibration_argument(parser)


def _run_build(traces: Path | None, args: argparse.Namespace) -> int:
    traces = traces if traces is not None else paths.data_dir() / tracing.FINAL
    p = profile_build.build(traces, args.out, args.calibration)
    print(f"profile: {p['layers']} layers, {p['tokens']} tokens, sha256 {p['sha256']}")
    return 0


def _profile_build(args: argparse.Namespace) -> int:
    return _run_build(args.traces, args)


def _strata_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--strata-profile", metavar="PATH", type=Path, default=Path(profile_compare.STRATA_PROFILE))


def _profile_compare_arguments(parser: argparse.ArgumentParser) -> None:
    _strata_argument(parser)
    _out_argument(parser)
    _calibration_argument(parser)


def _profile_compare(args: argparse.Namespace) -> int:
    out = args.out if args.out is not None else profile_build.DEFAULT_OUT
    s = profile_compare.compare(out, args.strata_profile, args.calibration)
    sp, ov = s["spearman"], s["top32_overlap"]
    constant = f"; constant layers {s['constant_layers']}" if s["constant_layers"] else ""
    print(f"Spearman median {sp['median']}, minimum {sp['minimum']}; top-32 overlap median {ov['median']}, ", end="")
    print(f"minimum {ov['minimum']}{constant}")
    return 0


def _profile_all_arguments(parser: argparse.ArgumentParser) -> None:
    _trace_arguments(parser)
    _calibration_argument(parser)
    _out_argument(parser)
    _strata_argument(parser)
    parser.add_argument("--sources", metavar="FILE", type=Path, default=sources.COMMITTED, help="fetch's sources file")
    parser.add_argument("--teacher-texts", metavar="DIR", type=Path, default=TEXTS_DIR, help="default data/teacher")


def _profile_all(args: argparse.Namespace) -> int:
    """fetch (unless the set's calibration.json exists: fetch writes it last), check, trace, build, compare."""
    cal_dir = args.calibration if args.calibration is not None else calibration.reader.default_dir()
    args.dir = cal_dir
    if not (cal_dir / "calibration.json").is_file():
        _profile_fetch(args)
    if _profile_check(args) != 0:
        return 1
    traces = _run_trace(args)
    _run_build(traces, args)
    return _profile_compare(args)


PROFILE_COMMANDS: dict[str, Command] = {
    "fetch": Command(
        "download the pinned sources and write the Calibration Set", _profile_fetch_arguments, _profile_fetch
    ),
    "check": Command(
        "check the Calibration Set: ids, documents, span rules, shares, Teacher overlap",
        _profile_check_arguments,
        _profile_check,
    ),
    "trace": Command(
        "routing traces of the set, batch by batch, on the RTX 5090 or CPU REF; resumable",
        _profile_trace_arguments,
        _stopped(_profile_trace),
    ),
    "build": Command(
        "check the traces and count them into the Usage Profile", _profile_build_arguments, _profile_build
    ),
    "compare": Command(
        "compare the Usage Profile with Strata's, per layer", _profile_compare_arguments, _profile_compare
    ),
    "all": Command("fetch, check, trace, build and compare; resumable", _profile_all_arguments, _stopped(_profile_all)),
}


def _profile_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="profile_command", required=True, metavar="COMMAND")
    for name, command in PROFILE_COMMANDS.items():
        command.add_arguments(sub.add_parser(name, help=command.help, description=command.help))


def _profile(args: argparse.Namespace) -> int:
    return PROFILE_COMMANDS[args.profile_command].run(args)


# ista-crosscheck


def _crosscheck_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llama-perplexity", metavar="PATH", type=Path, required=True, help="a CPU llama-perplexity")
    parser.add_argument(
        "--model", metavar="PATH", type=Path, required=True, help="shard 1 of ISTA's llama.cpp-layout GGUF (-m)"
    )
    parser.add_argument("--threads", metavar="N", type=_count(1), help="llama-perplexity's -t")
    parser.add_argument(
        "--rounding", choices=tuple(dump.ROUNDINGS), default="none", help="REF-ISTA's rows to compare (default none)"
    )


def _crosscheck(args: argparse.Namespace) -> int:
    from ttiom.ref import ista_fixtures

    return ista_fixtures.crosscheck(args.llama_perplexity, args.model, args.threads, args.rounding)


COMMANDS: dict[str, Command] = {
    "run": Command("a prefill, then greedy decode steps; prints JSON", _run_arguments, _run),
    "generate": Command("greedy chat reply until EOS or --max-new; prints its text", _generate_arguments, _generate),
    "ppl": Command("perplexity of each file and of all, from one batch prefill; prints TSV", _ppl_arguments, _ppl),
    "fixtures": Command(
        "build the registered fixtures whose inputs changed, into $TTIOM_DATA_DIR", _fixtures_arguments, _fixtures
    ),
    "golden-compare": Command(
        "run REF on a golden prompt against its model golden set; prints the metrics",
        _golden_compare_arguments,
        _golden_compare,
    ),
    "profile": Command("the Calibration Set and the Usage Profile", _profile_arguments, _profile),
    "ista-crosscheck": Command(
        "llama-perplexity on ISTA's IQ2_XS against ista-rows' KL base file; writes crosscheck.json",
        _crosscheck_arguments,
        _crosscheck,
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
