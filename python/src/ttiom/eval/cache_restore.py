# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval cache-restore: what restoring a long prefix from the Prompt Cache costs, from the host Tier (one engine)
and from the SSD Tier (fresh engines), against its cold prefill (006-CACHE/PERF spec)."""

import argparse
import json
import os
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from ttiom.eval import hygiene, prompt
from ttiom.eval.report import write_report
from ttiom.eval.runs import RunError, Session, fake_ids

PROMPT_TOKENS = 100_000
REPEATS = 3
SIDE_TOKENS = 1024  # Q: displaces P0's chain from the one Session
SUFFIX_TOKENS = 64
SSD_MAX_GIB = 16
HOST_MAX_MS = 500.0  # the Epic's bounds (006-CACHE acceptance § Restore cost)
SSD_MAX_MS = 1500.0


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--prompt-tokens",
        metavar="N",
        type=_positive,
        default=PROMPT_TOKENS,
        help=f"P0's length (default {PROMPT_TOKENS})",
    )
    parser.add_argument(
        "--repeats", metavar="K", type=_positive, default=REPEATS, help=f"restores per Tier (default {REPEATS})"
    )
    parser.add_argument(
        "--cache-dir", metavar="D", type=Path, help="the SSD Tier's dir (default $TTIOM_TMP_DIR/ttiom-eval-cache/<run>)"
    )
    parser.add_argument("--keep-cache", action="store_true", help="keep the cache dir after the run")


def prompts(n: int, repeats: int) -> tuple[list[int], list[int], list[list[int]], list[list[int]]]:
    """(P0, Q, host suffixes, SSD suffixes). P0: BOS + the 32K pair's ids after their BOS, repeated, cut to n. Q: the
    8K pair's first SIDE_TOKENS ids. The suffixes: consecutive SUFFIX_TOKENS-id slices of the 8K pair after Q's, the
    host ones first, so all are distinct and none overlaps Q."""
    long = prompt.read_prompt(prompt.PAIRS[32768][1])
    body = long[1:]
    p0 = ([long[0]] + body * (n // len(body) + 1))[:n]
    short = prompt.read_prompt(prompt.PAIRS[prompt.TOKENS][1])
    slices = [short[i : i + SUFFIX_TOKENS] for i in range(SIDE_TOKENS, len(short) - SUFFIX_TOKENS + 1, SUFFIX_TOKENS)]
    if len(slices) < 2 * repeats:
        raise ValueError(f"--repeats {repeats}: the 8K pair has suffixes for at most {len(slices) // 2}")
    return p0, short[:SIDE_TOKENS], slices[:repeats], slices[repeats : 2 * repeats]


def restore_row(gen, written: float) -> dict:
    """A restore's figures from its generation (drained) and the time.monotonic() right before its write. Restore
    cost: restore_ms on the host Tier; on the SSD Tier the wall time to the admission progress − tokenize_ms (the
    arrival lookup and prefetch start before queue_ms, so restore_ms alone misses them)."""
    if not gen.progress or "cache" not in gen.progress[0][1]:
        raise RunError(f"request {gen.id}: no admission progress with cache (is the Prompt Cache on?)")
    at, first = gen.progress[0]
    cache, timings = first["cache"], gen.final["timings"]
    wall_ms = (at - written) * 1000
    tier = cache.get("tier")
    row = {
        "tier": tier,
        "matched_tokens": cache["matched_tokens"],
        "cached_tokens": cache["cached_tokens"],
        "restore_ms": cache["restore_ms"],
        "queue_ms": timings["queue_ms"],
        "tokenize_ms": timings["tokenize_ms"],
        "prefill_ms": timings["prefill_ms"],
        "ssd_cache_bytes": gen.final["stats"]["ssd_cache_bytes"],
        "wall_ms": wall_ms,
    }
    row["cost_ms"] = cache["restore_ms"] if tier != "ssd" else wall_ms - timings["tokenize_ms"]
    return row


def summarize(cold: dict, host: list[dict], ssd: list[dict]) -> dict:
    """results: the rows, the two medians of the restore cost and their checks against the Epic's bounds."""
    host_ms = statistics.median(r["cost_ms"] for r in host)
    ssd_ms = statistics.median(r["cost_ms"] for r in ssd)
    return {
        "cold": cold,
        "host": host,
        "ssd": ssd,
        "host_cost_ms_median": host_ms,
        "ssd_cost_ms_median": ssd_ms,
        "host_ok": host_ms <= HOST_MAX_MS,
        "ssd_ok": ssd_ms <= SSD_MAX_MS,
    }


def drive_of(path: Path, sys: Path = Path("/sys")) -> dict:
    """{path, drive, mount}: the block device holding path (a partition's parent disk) and its mount point."""
    st = os.stat(path)
    dev = sys / "dev" / "block" / f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    drive = None
    if dev.exists():
        real = dev.resolve()
        drive = (real.parent if (real / "partition").exists() else real).name
    mount = Path(path).resolve()
    while not os.path.ismount(mount):
        mount = mount.parent
    return {"path": str(path), "drive": drive, "mount": str(mount)}


def drop_pages(d: Path) -> tuple[int, int]:
    """The cache dir's pages out of the page cache, so the next engine reads from the drive: each file written back
    (fsync: POSIX_FADV_DONTNEED leaves dirty pages), then dropped."""
    for top, _, names in os.walk(d):
        for name in names:
            try:
                fd = os.open(os.path.join(top, name), os.O_RDONLY | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    return hygiene.fadvise_dirs([d])


def _cache_dir(args: argparse.Namespace, session: Session) -> Path:
    if args.cache_dir is not None:
        return args.cache_dir
    return Path(os.environ.get("TTIOM_TMP_DIR") or tempfile.gettempdir()) / "ttiom-eval-cache" / session.out.name


def _table(results: dict) -> list[str]:
    lines = [
        "| restore | tier | matched | cached | restore ms | wall ms | cost ms | queue ms | suffix ms | SSD bytes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ("host", "ssd"):
        for k, r in enumerate(results[name], 1):
            lines.append(
                f"| {name} {k} | {r['tier']} | {r['matched_tokens']} | {r['cached_tokens']} | {r['restore_ms']:.1f} | "
                f"{r['wall_ms']:.1f} | {r['cost_ms']:.1f} | {r['queue_ms']:.1f} | {r['prefill_ms']:.1f} | "
                f"{r['ssd_cache_bytes']} |"
            )
    cold = results["cold"]
    return [
        f"Cold prefill of {cold['prompt_tokens']} tokens: {cold['prefill_ms'] / 1000:.1f} s, "
        f"{cold['prefill_tok_s']:.1f} tok/s",
        "",
        *lines,
        "",
        f"- host median cost {results['host_cost_ms_median']:.1f} ms (≤ {HOST_MAX_MS:.0f}: "
        f"{'yes' if results['host_ok'] else 'NO'})",
        f"- SSD median cost {results['ssd_cost_ms_median']:.1f} ms (≤ {SSD_MAX_MS:.0f}: "
        f"{'yes' if results['ssd_ok'] else 'NO'})",
    ]


def _write_events(path: Path, gens: list) -> None:
    with open(path, "a") as f:
        for gen in gens:
            f.writelines(json.dumps(e) + "\n" for _, e in gen.progress)
            f.write(json.dumps(gen.final) + "\n")


def run(args: argparse.Namespace) -> int:
    session = Session("cache-restore", args)
    p0, q, host_suffixes, ssd_suffixes = prompts(args.prompt_tokens, args.repeats)
    if args.fake:
        p0, q = fake_ids(p0), fake_ids(q)
        host_suffixes = [fake_ids(s) for s in host_suffixes]
        ssd_suffixes = [fake_ids(s) for s in ssd_suffixes]
    d = _cache_dir(args, session)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    keys = (("prompt_cache.ssd.dirs", [{"path": str(d), "max_gib": SSD_MAX_GIB}]), ("prompt_cache.ssd.persist", True))
    try:
        cache_dir = drive_of(d)

        def generate(r, tokens):
            written = time.monotonic()
            gen = r.engine.generate(tokens=tokens, temperature=0, max_tokens=1, timeout=r.left())
            for _ in gen:
                pass
            return gen, written

        host, ssd, configs = [], [], {}
        with session.engine("host", keys) as r:  # engine 1: the cold prefill, then K host restores; its exit flushes
            cold, _ = generate(r, p0)
            gens = [cold]
            for s in host_suffixes:
                gens.append(generate(r, q)[0])
                gen, written = generate(r, p0 + s)
                host.append(restore_row(gen, written))
                gens.append(gen)
            configs["host"] = r.engine.config["config"]
        _write_events(session.out / "host" / "events.jsonl", gens)
        for s in ssd_suffixes:  # engines 2 .. K + 1: one SSD restore each, from the drive
            drop_pages(d)
            with session.engine("ssd", keys) as r:
                gen, written = generate(r, p0 + s)
                ssd.append(restore_row(gen, written))
                configs["ssd"] = r.engine.config["config"]
            _write_events(session.out / "ssd" / "events.jsonl", [gen])
        cache_dir["bytes"] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    finally:
        if not args.keep_cache:
            shutil.rmtree(d, ignore_errors=True)
    t = cold.final["timings"]
    cold_row = {
        "prompt_tokens": cold.final["prompt_tokens"],
        "prefill_ms": t["prefill_ms"],
        "prefill_tok_s": t["prefill_tok_s"],
    }
    results = summarize(cold_row, host, ssd)
    rows = [{"name": name, "config": configs[name], "results": None} for name in ("host", "ssd")]
    headline = {k: results[k] for k in ("host_cost_ms_median", "ssd_cost_ms_median")}
    write_report(session, rows, headline, _table(results), {"results": results, "cache_dir": cache_dir})
    print(
        f"host restore {results['host_cost_ms_median']:.1f} ms  SSD restore {results['ssd_cost_ms_median']:.1f} ms "
        f"(median of {args.repeats})"
    )
    print(f"wrote {session.out}")
    return 0
