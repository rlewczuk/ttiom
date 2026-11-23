# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval constrained-speed: the cost of constrained decode (003-SERVER/CONSTRAINED-DECODING/DEVICE-RUNS spec
§ Measurement). Two committed chat Requests, each captured once as the generate line the server renders for it; U is
that line without its grammar, C the line itself, so both sides have the same prompt. One engine at 1 Session runs U C
C U per Request (the 5 % criterion); engines at 1, 8 and 32 Sessions give the mask's ms per row."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ttiom.eval import batch, hygiene, server_speed
from ttiom.eval.report import write_report, write_text
from ttiom.eval.runs import RunError, Session

ROOT = Path(__file__).resolve().parents[4]
DATA = Path(__file__).resolve().parent / "data"
REQUESTS = ("tool", "json")
PHASES = ("U", "C", "C", "U")
RATIO_MIN = 0.95  # C decode tok/s >= 0.95 x U
MIN_TOKENS = 64  # a run counts with at least this many completion tokens
MIN_COUNTED = 2  # counted runs per side for a verdict
WARMUP_TOKENS = 32  # the uncounted U before each Request's phases: a fresh engine has no Engram rows cached
MASK_REQUEST = "json"
FIELDS = (*server_speed.GENERATE_FIELDS, "grammar")
# GRAMMAR's host figure (its findings.md): one mask on the 129,280-id vocabulary, one thread.
GRAMMAR_FIGURE = (
    "GRAMMAR's host mask on 129,280 ids: 10.3 ms inside a JSON string (trie walk), ~0.0001 ms on the fast path"
)


def _runs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", metavar="N", type=_runs, default=3, help="Requests per phase (default 3)")
    parser.add_argument("--server", metavar="FILE", type=Path, help="for the captures; default: build/ttiom-server")


# --- the figures (pure)


def run_figures(final: dict, tokens: list) -> dict:
    """One run's figures from its final and its Tokens; think_end / calls: a special `</think>` / DSML token seen."""
    t = final.get("timings") or {}
    decode = (t.get("breakdown") or {}).get("decode") or {}
    completion = final.get("completion_tokens") or 0
    return {
        "decode_tok_s": t.get("decode_tok_s"),
        "mask_ms": t.get("mask_ms"),
        "grammar_ms": t.get("grammar_ms"),
        "sampling_ms": decode.get("sampling_ms"),
        "sync_ms": decode.get("sync_ms"),
        "device_h_ms": decode.get("device_h_ms"),
        "completion_tokens": completion,
        "finish_reason": final.get("finish_reason"),
        "counted": completion >= MIN_TOKENS,
        "think_end": any(tok.special and tok.text == "</think>" for tok in tokens),
        "calls": any(tok.special and "｜DSML｜" in tok.text for tok in tokens),
    }


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def criterion(u: list[dict], c: list[dict]) -> dict:
    """Medians of decode tok/s over each side's counted runs; PASS iff both have >= 2 and C >= 0.95 x U."""
    u_ok, c_ok = [r for r in u if r["counted"]], [r for r in c if r["counted"]]
    mu, mc = _median([r["decode_tok_s"] for r in u_ok]), _median([r["decode_tok_s"] for r in c_ok])
    ratio = None if mu is None or mc is None or not mu else mc / mu
    ok = len(u_ok) >= MIN_COUNTED and len(c_ok) >= MIN_COUNTED and ratio is not None and mc >= RATIO_MIN * mu
    return {
        "u": mu,
        "c": mc,
        "ratio": ratio,
        "pass": ok,
        "counted": {"u": [len(u_ok), len(u)], "c": [len(c_ok), len(c)]},
    }


def mask_table(rows: list[tuple[int, list[dict]]]) -> list[dict]:
    """Per K: each Request's mask_ms / completion tokens (Requests without a token left out), their median and p90,
    and K x median, the mask's ms per step."""
    out = []
    for k, finals in rows:
        per = [f["timings"]["mask_ms"] / f["completion_tokens"] for f in finals if f.get("completion_tokens")]
        median = _median(per)
        out.append(
            {
                "k": k,
                "requests": len(per),
                "per_row": per,
                "median": median,
                "p90": float(np.percentile(per, 90)) if per else None,
                "per_step": None if median is None else k * median,
            }
        )
    return out


def aggregate_tok_s(timelines: list) -> float | None:
    """A batch's decode tokens (each Request's after its first) over the span from the first first token to the last
    final."""
    started = [t.arrivals[0] for t in timelines if t.arrivals]
    if not started:
        return None
    span = max(t.final_at for t in timelines) - min(started)
    tokens = sum(max(0, len(t.arrivals) - 1) for t in timelines)
    return tokens / span if span > 0 else None


def _cell(x, fmt: str) -> str:
    return "n/a" if x is None else format(x, fmt)


def criterion_line(name: str, c: dict) -> str:
    n = c["counted"]
    return (
        f"- {name}: median U {_cell(c['u'], '.3f')} tok/s, C {_cell(c['c'], '.3f')} tok/s, ratio "
        f"{_cell(c['ratio'], '.4f')} (needs >= {RATIO_MIN}): {'PASS' if c['pass'] else 'FAIL'} "
        f"({n['u'][0]}/{n['u'][1]} U and {n['c'][0]}/{n['c'][1]} C counted)"
    )


def run_table(requests: dict[str, dict]) -> list[str]:
    rows = [
        "| Request | side | run | decode tok/s | completion | finish | counted | mask ms | grammar ms | sampling ms | "
        "sync ms | device_h ms | </think> | calls |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in requests.items():
        n = {"U": 0, "C": 0}
        for p in r["phases"]:
            for f in p["runs"]:
                n[p["phase"]] += 1
                rows.append(
                    f"| {name} | {p['phase']} | {n[p['phase']]} | {_cell(f['decode_tok_s'], '.3f')} | "
                    f"{f['completion_tokens']} | {f['finish_reason']} | {'yes' if f['counted'] else 'no'} | "
                    f"{_cell(f['mask_ms'], '.1f')} | {_cell(f['grammar_ms'], '.3f')} | "
                    f"{_cell(f['sampling_ms'], '.1f')} | "
                    f"{_cell(f['sync_ms'], '.1f')} | {_cell(f['device_h_ms'], '.1f')} | "
                    f"{'yes' if f['think_end'] else 'no'} | {'yes' if f['calls'] else 'no'} |"
                )
    return rows


def mask_lines(mask: list[dict], aggregate: dict[int, dict]) -> list[str]:
    rows = [
        "| K | Requests | mask ms/row median | p90 | per step (K x median) | aggregate U tok/s | aggregate C tok/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in mask:
        a = aggregate.get(m["k"], {})
        rows.append(
            f"| {m['k']} | {m['requests']} | {_cell(m['median'], '.3f')} | {_cell(m['p90'], '.3f')} | "
            f"{_cell(m['per_step'], '.2f')} | {_cell(a.get('u'), '.2f')} | {_cell(a.get('c'), '.2f')} |"
        )
    return [*rows, "", f"{GRAMMAR_FIGURE}."]


# --- the runs


def generate_fields(line: dict) -> dict:
    unknown = set(line) - {"type", "parts", *FIELDS}
    if unknown:
        raise RunError(f"the captured generate line has fields the client does not send: {sorted(unknown)}")
    return {k: line[k] for k in ("parts", *FIELDS) if k in line}


def capture(server: Path, engine: Path | None, out: Path) -> dict[str, dict]:
    """Each Request's generate line (DIR/capture/<name>-line.json); one without a grammar is a RunError."""
    lines = {}
    for name in REQUESTS:
        request = json.loads((DATA / f"constrained-speed-{name}.json").read_text())
        line = server_speed.capture_line(server, engine, request, out / name)
        if "grammar" not in line:
            raise RunError(f"capture {name}: the server sent no grammar")
        write_text(out / f"{name}-line.json", json.dumps(line, ensure_ascii=False) + "\n")
        lines[name] = line
    return lines


def _append(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def one_session(session: Session, keys, lines: dict[str, dict], n: int) -> dict:
    """sessions-1: per Request a short U warm-up, then U C C U with n Requests each; then the K=1 mask row."""
    name = "sessions-1"
    raw: list[dict] = []
    requests: dict[str, dict] = {}
    with session.engine(name, keys) as r:

        def go(request: str, phase: str, fields: dict, tag) -> dict:
            gen = r.engine.generate(**fields, timeout=r.left())
            tokens = list(gen)
            raw.append(
                {
                    "request": request,
                    "phase": phase,
                    "run": tag,
                    "line": {k: v for k, v in fields.items() if k != "parts"},
                    "tokens": [[t.token, t.text, t.special] for t in tokens],
                    "final": gen.final,
                }
            )
            return run_figures(gen.final, tokens)

        for request in REQUESTS:
            c_fields = generate_fields(lines[request])
            u_fields = {k: v for k, v in c_fields.items() if k != "grammar"}
            warmup = go(request, "warmup", {**u_fields, "max_tokens": WARMUP_TOKENS}, 0)
            phases = []
            for i, phase in enumerate(PHASES):
                fields = c_fields if phase == "C" else u_fields
                phases.append({"phase": phase, "runs": [go(request, phase, fields, f"{i}.{j}") for j in range(n)]})
            u = [f for p in phases if p["phase"] == "U" for f in p["runs"]]
            c = [f for p in phases if p["phase"] == "C" for f in p["runs"]]
            requests[request] = {
                "max_tokens": c_fields.get("max_tokens"),
                "warmup": warmup,
                "phases": phases,
                "criterion": criterion(u, c),
            }
            print(f"{name}: {request} done", flush=True)
        batch_rows = mask_batches(r, lines[MASK_REQUEST], 1)
    _append(session.out / name / "runs.jsonl", raw)
    return {"requests": requests, **batch_rows}


def mask_batches(r, line: dict, k: int) -> dict:
    """K concurrent copies of the line at temperature 1, seeds 1..K: first without its grammar (U), then with (C)."""
    c_fields = generate_fields(line)
    out: dict = {}
    for side in ("u", "c"):
        base = c_fields if side == "c" else {f: v for f, v in c_fields.items() if f != "grammar"}
        requests = [{**base, "temperature": 1.0, "seed": s, "id": f"{side}{s}"} for s in range(1, k + 1)]
        timelines = batch.timed_generations(r, requests)
        out[side] = [{"seed": s, **run_figures(t.final, [])} for s, t in zip(range(1, k + 1), timelines, strict=True)]
        out[f"{side}_finals"] = [t.final for t in timelines]
        out[f"aggregate_{side}"] = aggregate_tok_s(timelines)
    return out


def run(args: argparse.Namespace) -> int:
    session = Session("constrained-speed", args)
    session.out.mkdir(parents=True, exist_ok=True)
    server = (args.server or ROOT / "build" / "ttiom-server").resolve()
    fake = [("fake.eos_after", -1)] if args.fake else []  # plan Decision 10
    start = hygiene.machine_state()
    t0 = time.monotonic()
    lines = capture(server, args.engine, session.out / "capture")
    configs = []
    for k, context in batch.SPEED_CONFIGS:
        keys = [*fake, ("sessions", k), ("context_length", context)]
        if k == 1:
            results = one_session(session, keys, lines, args.runs)
        else:
            name = f"sessions-{k}"
            with session.engine(name, keys) as r:
                results = mask_batches(r, lines[MASK_REQUEST], k)
            print(f"{name}: done", flush=True)
        configs.append({"name": f"sessions-{k}", "k": k, "results": results})
    end = hygiene.machine_state()
    rows = []
    for c in configs:
        record = next(r for r in session.records if r.name == c["name"])
        c["config"] = record.config.get("config")
        res = c["results"]
        u_finals, c_finals = res.pop("u_finals"), res.pop("c_finals")
        _append(session.out / c["name"] / "batch-finals.jsonl", [*u_finals, *c_finals])
        rows.append((c["k"], c_finals))
    mask = mask_table(rows)
    aggregate = {c["k"]: {"u": c["results"]["aggregate_u"], "c": c["results"]["aggregate_c"]} for c in configs}
    requests = configs[0]["results"]["requests"]
    crit = {name: r["criterion"] for name, r in requests.items()}
    tool_c = [f for p in requests["tool"]["phases"] if p["phase"] == "C" for f in p["runs"]]
    reached = sum(1 for f in tool_c if f["think_end"] and f["calls"])

    def state(s: dict) -> str:
        return f"load1 {_cell(s.get('load1'), '.2f')}, io full avg60 {_cell(s.get('io_full_avg60'), '.2f')}"

    table = [
        f"- machine: start {state(start)}; end {state(end)}; {time.monotonic() - t0:.0f} s",
        f"- runs: {args.runs} per phase (+1 warm-up of {WARMUP_TOKENS} tokens per Request), phases {' '.join(PHASES)}, "
        f"max_tokens tool {requests['tool']['max_tokens']}, json {requests['json']['max_tokens']}; "
        f"counted: >= {MIN_TOKENS} completion tokens",
        *(criterion_line(name, c) for name, c in crit.items()),
        f"- tool C runs reaching </think> and the calls block: {reached}/{len(tool_c)}",
        "",
        *run_table(requests),
        "",
        f"Mask ms per row: K concurrent C copies of `{MASK_REQUEST}` at temperature 1, seeds 1..K, one engine per K; "
        "the aggregate decode tok/s of the U and C batches is context only.",
        "",
        *mask_lines(mask, aggregate),
    ]
    headline = {name: {"ratio": c["ratio"], "pass": c["pass"]} for name, c in crit.items()}
    extra = {
        "criterion": crit,
        "tool_c_reached_calls": [reached, len(tool_c)],
        "mask": mask,
        "aggregate_tok_s": aggregate,
        "machine_run": {"start": start, "end": end},
        "server": str(server),
    }
    write_report(session, configs, headline, table, extra)
    for name, c in crit.items():
        print(criterion_line(name, c))
    print(f"wrote {session.out}")
    return 0
