# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval repro: Reproducible Mode's tokens, twice from one engine and once from a fresh one."""

import argparse
import json

from ttiom.eval import prompt
from ttiom.eval.report import write_report, write_text
from ttiom.eval.runs import Session, fake_ids

PROMPT_TOKENS = 1024
MAX_TOKENS = 256
NAME = "reproducible"
KEYS = (("reproducible", True),)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    pass


def first_difference(runs: list[list[int]]) -> list[int] | None:
    """[run, index] of the first run (from 1) that differs from run 1, at its first differing index (from 0; a
    shorter list differs at its length); None when all are equal."""
    first = runs[0]
    for n, other in enumerate(runs[1:], start=2):
        if other == first:
            continue
        index = next(
            (i for i, (a, b) in enumerate(zip(first, other, strict=False)) if a != b), min(len(first), len(other))
        )
        return [n, index]
    return None


def run(args: argparse.Namespace) -> int:
    session = Session("repro", args)
    tokens = prompt.read_prompt()[:PROMPT_TOKENS]
    if args.fake:
        tokens = fake_ids(tokens)

    def generate(r) -> list[int]:
        return r.engine.complete(
            tokens=tokens, temperature=0, max_tokens=MAX_TOKENS, ignore_eos=True, timeout=r.left()
        ).tokens

    with session.engine(NAME, KEYS) as a:  # engine A: two requests
        runs = [generate(a), generate(a)]
        config = a.engine.config["config"]
    with session.engine(NAME, KEYS) as b:  # engine B, fresh: one request
        runs.append(generate(b))
    write_text(session.out / NAME / "tokens.json", json.dumps({"runs": runs}) + "\n")
    diff = first_difference(runs)
    results = {"runs": len(runs), "tokens": MAX_TOKENS, "identical": diff is None, "first_difference": diff}
    table = [
        "| runs | tokens | identical | first difference (run, index) |",
        "|---|---|---|---|",
        f"| {len(runs)} | {MAX_TOKENS} | {'yes' if diff is None else 'NO'} | {diff or '-'} |",
    ]
    write_report(session, [{"name": NAME, "config": config, "results": results}], {"identical": diff is None}, table)
    print("identical" if diff is None else f"NOT identical: run {diff[0]} differs at index {diff[1]}")
    print(f"wrote {session.out}")
    return 0
