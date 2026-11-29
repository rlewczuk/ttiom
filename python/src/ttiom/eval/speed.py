# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval speed: prefill and decode speed on the 8,192- or 32,768-id speed prompt, one fresh engine per run."""

import argparse
import json
from pathlib import Path

import numpy as np

from ttiom import paths
from ttiom.eval import prompt, telemetry
from ttiom.eval.report import write_report, write_text
from ttiom.eval.runs import RunError, Session, fake_ids

MAX_TOKENS = 257  # the first token ends prefill; tokens 2-257 are the decode steps
DECODE_STEPS = 256
KEYS = (
    "prompt_tokens",
    "prefill_tok_s",
    "decode_tok_s_median",
    "decode_ms_p10",
    "decode_ms_p50",
    "decode_ms_p90",
    "decode_ms_mean",
    "decode_steps",
    "hot_share",
)
PHASES = ("prefill", "decode")
COUNTS = ("writes", "readbacks", "replays", "demand_reads", "demand_bytes")
# The miss path's times: stall_ms lies within cold_ms, the demand ones are sums over reads; none is a share of the wall.
MISS_MS = ("stall_ms", "demand_queue_ms", "demand_read_ms")


def _runs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", metavar="N", type=_runs, default=1, help="engines, one run each (default 1)")
    parser.add_argument("--make-ids", action="store_true", help="write the --ids file from --text; no engine runs")
    parser.add_argument("--tokenizer", metavar="FILE", type=Path, help="default: $TTIOM_CHECKPOINT_DIR/tokenizer.json")
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        choices=sorted(prompt.PAIRS),
        default=prompt.TOKENS,
        help=f"the committed speed prompt pair to use (default {prompt.TOKENS})",
    )
    parser.add_argument(
        "--text", metavar="FILE", type=Path, help="the prompt text (--make-ids; default: the --prompt-tokens pair's)"
    )
    parser.add_argument(
        "--ids", metavar="FILE", type=Path, help="the prompt's ids file (default: the --prompt-tokens pair's)"
    )
    parser.add_argument(
        "--cache-mark",
        metavar="P",
        type=int,
        help="send the prompt with one Prompt Cache mark at token position P, 1 <= P < its length",
    )


def prompt_files(args: argparse.Namespace) -> tuple[Path, Path]:
    """(text, ids file): --text and --ids when given, else the --prompt-tokens pair's."""
    text, ids = prompt.PAIRS[args.prompt_tokens]
    return args.text or text, args.ids or ids


def decode_stats(ms: list[float]) -> dict:
    """The decode steps' statistics: ms[1:257], which must be exactly 256 values (ms[0] is prefill's)."""
    steps = np.asarray(ms[1:MAX_TOKENS], np.float64)
    if len(steps) != DECODE_STEPS:
        raise RunError(f"{len(ms)} tokens, expected {MAX_TOKENS}")
    p10, p50, p90 = (float(x) for x in np.percentile(steps, [10, 50, 90]))
    return {
        "decode_tok_s_median": 1000 / p50,
        "decode_ms_p10": p10,
        "decode_ms_p50": p50,
        "decode_ms_p90": p90,
        "decode_ms_mean": float(steps.mean()),
        "decode_steps": DECODE_STEPS,
    }


def _hot_share(stats: dict) -> float | None:
    return stats["hot_picks"] / stats["routed_picks"] if stats["routed_picks"] else None


def _median(values: list) -> float | None:
    return None if any(v is None for v in values) else float(np.median(values))


def _table(r: dict) -> list[str]:
    hot = "n/a" if r["hot_share"] is None else f"{100 * r['hot_share']:.1f}%"
    return [
        "| prefill tok/s | decode tok/s (median) | decode ms p10 | p50 | p90 | Hot share |",
        "|---|---|---|---|---|---|",
        f"| {r['prefill_tok_s']:.1f} | {r['decode_tok_s_median']:.2f} | {r['decode_ms_p10']:.2f} | "
        f"{r['decode_ms_p50']:.2f} | {r['decode_ms_p90']:.2f} | {hot} |",
    ]


_NOT_SUMMED = ("steps", "demand_ms_p50", "demand_ms_p50_uploading")


def run_breakdown(final: dict) -> dict:
    """final.timings.breakdown as a run reports it: prefill over the whole prompt, decode per step (÷ its steps); the
    numbers only (not the per-drive `drives`, nor `demand_ms_p50` and `demand_ms_p50_uploading`: latencies, not
    sums, and null without demand reads)."""
    bd = final["timings"]["breakdown"]
    steps = bd["decode"]["steps"]

    def numbers(phase: str) -> dict:
        return {k: v for k, v in bd[phase].items() if k not in _NOT_SUMMED and isinstance(v, int | float)}

    pre = numbers("prefill")
    dec = {k: (v / steps if steps else 0.0) for k, v in numbers("decode").items()}
    return {"prefill": pre, "decode": dec}


def _breakdown_median(runs: list[dict]) -> dict:
    return {phase: {k: float(np.median([r[phase][k] for r in runs])) for k in runs[0][phase]} for phase in PHASES}


def _breakdown_table(b: dict) -> list[str]:
    pre, dec = b["prefill"], b["decode"]

    def pct(part: dict, k: str) -> str:
        return f"{100 * part[k] / part['total_ms']:.1f}" if part["total_ms"] else "n/a"

    components = [k for k in pre if k.endswith("_ms") and k != "total_ms" and k not in MISS_MS]
    rows = [
        "| component | prefill ms | % | decode ms/step | % |",
        "|---|---|---|---|---|",
        *(f"| {k} | {pre[k]:.1f} | {pct(pre, k)} | {dec[k]:.3f} | {pct(dec, k)} |" for k in components),
        f"| total_ms | {pre['total_ms']:.1f} | 100 | {dec['total_ms']:.3f} | 100 |",
        *(f"| {k} | {pre[k]:.1f} | | {dec[k]:.3f} | |" for k in MISS_MS if k in pre),
        *(f"| {k} | {pre[k]:.0f} | | {dec[k]:.2f} | |" for k in COUNTS if k in pre),
    ]
    return [
        "",
        "Breakdown (median over runs; decode per step; counts are numbers, not ms; stall_ms is within cold_ms):",
        "",
        *rows,
    ]


def _make_ids(args: argparse.Namespace) -> int:
    tokenizer = args.tokenizer or paths.checkpoint_dir() / "tokenizer.json"
    text, ids = prompt_files(args)
    data = prompt.make_ids(tokenizer, text, paths.data_dir(), tokens=args.prompt_tokens)
    write_text(ids, json.dumps(data) + "\n")
    print(f"wrote {ids}")
    return 0


def run(args: argparse.Namespace) -> int:
    if args.make_ids:
        return _make_ids(args)
    session = Session("speed", args)
    tokens = prompt.read_prompt(prompt_files(args)[1])
    if args.fake:
        tokens = fake_ids(tokens)
    mark = args.cache_mark
    if mark is not None and not 1 <= mark < len(tokens):
        raise ValueError(f"--cache-mark {mark}: not in 1..{len(tokens) - 1}")
    cache = None if mark is None else {"marks": [mark]}  # a tokens prompt: boundary b is position b
    out = session.out / "default"
    per_run, config = [], None
    for n in range(1, args.runs + 1):
        with session.engine("default") as r:
            gen = r.engine.generate(
                tokens=tokens,
                temperature=0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                cache=cache,
                timeout=r.left(),
            )
            for _ in gen:
                if r.left() <= 0:
                    raise TimeoutError(f"run {n}: the deadline passed while decoding")
            config = config or r.engine.config["config"]
        final = gen.final
        lines = [
            {"type": "token", "id": gen.id, "token": t.token, "text": t.text, "ms": t.ms, "run": n} for t in gen.tokens
        ]
        with open(out / "events.jsonl", "a") as f:
            f.writelines(json.dumps(e) + "\n" for e in [*lines, {**final, "run": n}])
        per_run.append(
            {
                "prompt_tokens": final["prompt_tokens"],
                "prefill_tok_s": final["timings"]["prefill_tok_s"],
                **decode_stats([t.ms for t in gen.tokens]),
                "hot_share": _hot_share(final["stats"]),
                "breakdown": run_breakdown(final),
                "telemetry": telemetry.telemetry(final),
            }
        )
    results = {k: _median([p[k] for p in per_run]) for k in KEYS}
    results["prompt_tokens"] = int(results["prompt_tokens"])
    results["decode_steps"] = DECODE_STEPS
    results["breakdown"] = _breakdown_median([p["breakdown"] for p in per_run])
    results["telemetry"] = telemetry.median([p["telemetry"] for p in per_run])
    results["per_run"] = per_run
    results["cache_mark"] = mark
    configs = [{"name": "default", "config": config, "results": results}]
    headline = {k: results[k] for k in ("prefill_tok_s", "decode_tok_s_median")}
    columns = [(f"run {n}", p["telemetry"]) for n, p in enumerate(per_run, 1)] + [("median", results["telemetry"])]
    lines = [*_table(results), *_breakdown_table(results["breakdown"])]
    lines += ["", "Telemetry (per run and median):", "", *telemetry.table(columns)]
    write_report(session, configs, headline, lines)
    print(
        f"prefill {results['prefill_tok_s']:.1f} tok/s  decode {results['decode_tok_s_median']:.2f} tok/s "
        f"(median of {args.runs})"
    )
    print(f"wrote {session.out}")
    return 0
