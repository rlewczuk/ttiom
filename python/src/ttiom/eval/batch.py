# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval batch-speed and batch-quality (002-ENGINE/BATCH/TESTS): many requests at once on one engine, from the
committed prompt set data/batch-prompts.json."""

import argparse
import dataclasses
import hashlib
import json
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ttiom import paths
from ttiom.eval import prompt, telemetry
from ttiom.eval.quality import _compare_text, _results
from ttiom.eval.report import write_report
from ttiom.eval.runs import RunError, Session, fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.quality import ids
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows, write_rows

PROMPTS = prompt.DATA / "batch-prompts.json"
VERSION = "v1"
COUNT = 32
CUT = 512  # the prompts' first ids in both reports
SPEED_TOKENS = 1024  # --tokens' default
MIN_WINDOW_TOKENS = 128  # at SPEED_TOKENS; min_window_tokens scales it
# (sessions, per-session context_length): docs/architecture.md § 8.2's TESTS row, 591, 591 and 584 slots.
SPEED_CONFIGS = ((1, 131072), (8, 16384), (32, 4096))
QUALITY_CONFIGS = {
    "one-session": (),
    "idle": (("sessions", 32), ("context_length", 4096)),
    "loaded": (("sessions", 32), ("context_length", 4096)),
}
GENERATORS = 31
GENERATOR_TOKENS = 256


# --- the prompt set


def entries() -> list[dict]:
    """spec § Prompts: 32 distinct lengths of 100-2,000 ids, offsets into the speed prompt, a 1 s stagger."""
    out = []
    for i in range(COUNT):
        tokens = 100 + 1900 * ((13 * i) % 32) // 31
        out.append({"tokens": tokens, "offset": (1021 * i) % (prompt.TOKENS + 1 - tokens), "start_s": i})
    return out


def prompts_json(ids_path: Path = prompt.IDS) -> str:
    """The text of batch-prompts.json for the ids file at ids_path: one entry per line."""
    sha = hashlib.sha256(Path(ids_path).read_bytes()).hexdigest()
    lines = ",\n".join(f"  {json.dumps(e)}" for e in entries())
    return f'{{\n "version": "{VERSION}",\n "sha256": "{sha}",\n "prompts": [\n{lines}\n ]\n}}\n'


def read_prompts(path: Path = PROMPTS, ids_path: Path = prompt.IDS) -> list[list[int]]:
    """The 32 prompts: BOS, then the speed prompt's ids[1 + offset .. offset + tokens - 1]. A file whose version,
    entries or sha256 of the ids file differ from the formula's is a RunError."""
    data = json.loads(Path(path).read_text())
    raw = Path(ids_path).read_bytes()
    if data.get("version") != VERSION:
        raise RunError(f"{path}: version {data.get('version')!r}, expected {VERSION!r}")
    if data.get("prompts") != entries():
        raise RunError(f"{path}: its entries differ from spec § Prompts' formula")
    if (sha := hashlib.sha256(raw).hexdigest()) != data.get("sha256"):
        raise RunError(f"{path}: sha256 {data.get('sha256')}, but {ids_path} has {sha}")
    all_ids = json.loads(raw)["ids"]
    return [[prompt.BOS, *all_ids[1 + e["offset"] : e["offset"] + e["tokens"]]] for e in data["prompts"]]


# --- the speed arithmetic


@dataclasses.dataclass
class Timeline:
    """One request as the client saw it, in time.monotonic() seconds: its write, each token's arrival and `ms`, and
    its final's arrival."""

    written: float
    arrivals: list[float]
    ms: list[float]
    final_at: float
    final: dict


def window(timelines: list[Timeline]) -> tuple[float, float]:
    """W: from the last session's first token to the first final."""
    return max(t.arrivals[0] for t in timelines), min(t.final_at for t in timelines)


def in_window(t: Timeline, w: tuple[float, float]) -> list[float]:
    """The `ms` of t's tokens arriving in (t0, t1]: a session's first token (its prefill) is never in W."""
    return [m for a, m in zip(t.arrivals, t.ms, strict=True) if w[0] < a <= w[1]]


def min_window_tokens(tokens: int) -> int:
    """The least tokens a session must have in W at --tokens tokens: MIN_WINDOW_TOKENS at SPEED_TOKENS, in scale."""
    return max(1, MIN_WINDOW_TOKENS * tokens // SPEED_TOKENS)


def chunk_stall_ms(timelines: list[Timeline], w: tuple[float, float]) -> list[float]:
    """The `ms` of every session's tokens after its first that arrive at or before W's start: while later sessions
    still prefill, each such interval holds another session's prefill call (docs/architecture.md § 8.2.5 rule 1)."""
    return [m for t in timelines for a, m in zip(t.arrivals[1:], t.ms[1:], strict=True) if a <= w[0]]


def speed_figures(timelines: list[Timeline], min_tokens: int = MIN_WINDOW_TOKENS) -> dict:
    """batch-speed's figures of one N; a session with fewer than min_tokens tokens in W is a RunError."""
    if any(not t.arrivals for t in timelines):
        raise RunError("a session has no token")
    w = window(timelines)
    per = [in_window(t, w) for t in timelines]
    for k, ms in enumerate(per):
        if len(ms) < min_tokens:
            raise RunError(f"session {k}: {len(ms)} tokens in the window, fewer than {min_tokens}")
    all_ms = np.concatenate([np.asarray(ms, np.float64) for ms in per])
    p10, p50, p90, p99 = (float(x) for x in np.percentile(all_ms, [10, 50, 90, 99]))
    stall = chunk_stall_ms(timelines, w)
    session_tok_s = [1000 / float(np.median(ms)) for ms in per]
    ttft_ms = [1000 * (t.arrivals[0] - t.written) for t in timelines]
    return {
        "aggregate_tok_s": len(all_ms) / (w[1] - w[0]),
        "session_tok_s_median": float(np.median(session_tok_s)),
        "decode_ms_p10": p10,
        "decode_ms_p50": p50,
        "decode_ms_p90": p90,
        "decode_ms_p99": p99,
        "chunk_stall_ms_p99": float(np.percentile(stall, 99)) if stall else None,
        "ttft_ms_p50": float(np.median(ttft_ms)),
        "ttft_ms_max": max(ttft_ms),
        "window_s": w[1] - w[0],
        "per_session": {
            "tok_s": session_tok_s,
            "ttft_ms": ttft_ms,
            "window_tokens": [len(ms) for ms in per],
        },
    }


def hot_share(finals: list[dict]) -> float | None:
    """Σ hot_picks / Σ routed_picks over the finals' stats; None without a routed pick."""
    routed = sum(f["stats"]["routed_picks"] for f in finals)
    return sum(f["stats"]["hot_picks"] for f in finals) / routed if routed else None


SSD_CLASSES = ("demand", "promotion", "prefetch", "fill", "cache")  # cache: read as 0 where a final lacks it


def reader_rate(events: list[dict]) -> float | None:
    """The summed calibrated rate_bps of the last `reader` diag's drives; None without one or with a drive uncalibrated
    (the fake backend has no reader)."""
    diags = [e["reader"] for e in events if isinstance(e.get("reader"), dict)]
    rates = [d.get("rate_bps") for d in diags[-1].get("drives", [])] if diags else []
    return float(sum(rates)) if rates and None not in rates else None


def stream_figures(finals: list[dict], rate_bps: float | None) -> dict:
    """The SSD figures of one N that per-final deltas cannot give (docs/PERF.md § 32 Sessions):
    - ssd_bytes_per_token: the reader's bytes of every class over the longest-lived request's lifetime (all are
      admitted at once, so it spans the run) ÷ every request's prompt and generated tokens;
    - decode_demand_bytes_per_step: Σ (decode demand_bytes − stream_bytes) ÷ Σ decode steps, the 32-row steps' demand
      reads (a shared step counts whole in each of its Sessions, and once per row in the steps);
    - demand_ratio: Σ (decode demand_bytes − stream_bytes) ÷ Σ decode demand_offline_bytes (1.00: each distinct
      Offline Expert read once a step); None without Offline bytes;
    - step_time_ratio: the mean over the finals of (decode total_ms − other_ms) ÷ steps, against the mean of their
      (demand_bytes − stream_bytes) ÷ steps ÷ rate_bps. other_ms is left out: it holds the other Sessions' prefill
      calls run between this Session's steps. None without a rate or demand bytes.
    All four are None for a build without the SSD counters (protocol 1's finals): it read, but did not report it."""
    dec = [f["timings"]["breakdown"]["decode"] for f in finals]
    if any("ssd_demand_bytes" not in f["stats"] for f in finals) or any("demand_bytes" not in x for x in dec):
        return dict.fromkeys(("ssd_bytes_per_token", "decode_demand_bytes_per_step", "demand_ratio", "step_time_ratio"))
    dec = [x for x in dec if x["steps"]]
    tokens = sum(f["prompt_tokens"] + f["completion_tokens"] for f in finals)
    engine_bytes = max(sum(f["stats"].get(f"ssd_{c}_bytes", 0) for c in SSD_CLASSES) for f in finals)
    demand = [x["demand_bytes"] - x["stream_bytes"] for x in dec]
    offline = sum(x["demand_offline_bytes"] for x in dec)
    steps = sum(x["steps"] for x in dec)
    bytes_per_step = float(np.mean([b / x["steps"] for b, x in zip(demand, dec, strict=True)])) if dec else 0.0
    step_ms = float(np.mean([(x["total_ms"] - x["other_ms"]) / x["steps"] for x in dec])) if dec else 0.0
    return {
        "ssd_bytes_per_token": engine_bytes / tokens if tokens else None,
        "decode_demand_bytes_per_step": sum(demand) / steps if steps else None,
        "demand_ratio": sum(demand) / offline if offline else None,
        "step_time_ratio": step_ms / (1000 * bytes_per_step / rate_bps) if rate_bps and bytes_per_step else None,
    }


# --- concurrent requests


def _threads(target, count: int) -> None:
    """target(k) for k in 0..count-1, one thread each, all joined; the first exception is raised."""
    errors = []

    def body(k: int) -> None:
        try:
            target(k)
        except BaseException as e:  # noqa: BLE001 -- re-raised below, in the caller's thread
            errors.append(e)

    threads = [threading.Thread(target=body, args=(k,), name=f"batch-{k}") for k in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def timed_generations(run, requests: list[dict]) -> list[Timeline]:
    """Every request written at once, one thread each, which stamps each token as the client yields it."""
    out: list[Timeline | None] = [None] * len(requests)

    def one(k: int) -> None:
        written = time.monotonic()
        gen = run.engine.generate(**requests[k], timeout=run.left())
        arrivals = [time.monotonic() for _ in gen]
        out[k] = Timeline(written, arrivals, [t.ms for t in gen.tokens], time.monotonic(), gen.final)

    _threads(one, len(requests))
    return out


def _cut_prompts(fake: bool) -> list[list[int]]:
    ps = [p[:CUT] for p in read_prompts()]
    return [fake_ids(p) for p in ps] if fake else ps


# --- batch-speed

SPEED_KEYS = (
    "sessions",
    "context_length",
    "kv_mib",
    "cache_slots",
    "aggregate_tok_s",
    "session_tok_s_median",
    "decode_ms_p10",
    "decode_ms_p50",
    "decode_ms_p90",
    "decode_ms_p99",
    "chunk_stall_ms_p99",
    "ttft_ms_p50",
    "ttft_ms_max",
    "hot_share",
    "ssd_bytes_per_token",
    "decode_demand_bytes_per_step",
    "demand_ratio",
    "step_time_ratio",
    "window_s",
)


def _speed_table(configs: list[dict]) -> list[str]:
    lines = [
        "| sessions | context | aggregate tok/s | per-session tok/s (median) | decode ms p10 | p50 | p90 | p99 | "
        "chunk stall ms p99 | TTFT p50 s | TTFT max s | kv_mib | cache_slots | Hot share | SSD MB/token | "
        "decode demand GB/step | demand ratio | step time ratio |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def num(v, scale: float = 1.0, digits: int = 1) -> str:
        return "n/a" if v is None else f"{v / scale:.{digits}f}"

    for c in configs:
        r = c["results"]
        hot = "n/a" if r["hot_share"] is None else f"{100 * r['hot_share']:.1f}%"
        lines.append(
            f"| {r['sessions']} | {r['context_length']} | {r['aggregate_tok_s']:.2f} | "
            f"{r['session_tok_s_median']:.2f} | {r['decode_ms_p10']:.1f} | {r['decode_ms_p50']:.1f} | "
            f"{r['decode_ms_p90']:.1f} | {r['decode_ms_p99']:.1f} | {num(r['chunk_stall_ms_p99'])} | "
            f"{r['ttft_ms_p50'] / 1000:.1f} | {r['ttft_ms_max'] / 1000:.1f} | "
            f"{r['kv_mib']:.2f} | {r['cache_slots']} | {hot} | {num(r['ssd_bytes_per_token'], 1e6)} | "
            f"{num(r['decode_demand_bytes_per_step'], 1e9, 2)} | {num(r['demand_ratio'], digits=3)} | "
            f"{num(r['step_time_ratio'], digits=3)} |"
        )
    return lines


def run_speed(args: argparse.Namespace) -> int:
    session = Session("batch-speed", args)
    prompts = _cut_prompts(args.fake)
    configs = []
    for n, context in (c for c in SPEED_CONFIGS if c[0] in args.sessions):
        name = f"sessions-{n}"
        with session.engine(name, (("sessions", n), ("context_length", context))) as r:
            requests = [
                {"tokens": p, "max_tokens": args.tokens, "temperature": 0, "ignore_eos": True, "id": f"s{k}"}
                for k, p in enumerate(prompts[:n])
            ]
            timelines = timed_generations(r, requests)
            ready, config = r.engine.ready_event, r.engine.config["config"]
            rate = reader_rate(r.engine.events)
        for k, t in enumerate(timelines):
            if t.final["finish_reason"] != "length" or len(t.arrivals) != args.tokens:
                raise RunError(f"{name}: s{k} ended {t.final['finish_reason']} after {len(t.arrivals)} tokens")
        figures = speed_figures(timelines, min_window_tokens(args.tokens))
        results = {
            "sessions": n,
            "context_length": context,
            "kv_mib": ready["kv_mib"],
            "cache_slots": ready["cache_slots"],
            **{k: v for k, v in figures.items() if k != "per_session"},
            "hot_share": hot_share([t.final for t in timelines]),
            **stream_figures([t.final for t in timelines], rate),
        }
        results = {k: results[k] for k in SPEED_KEYS}
        results["per_session"] = figures["per_session"]
        results["telemetry"] = telemetry.pooled([t.final for t in timelines])
        configs.append({"name": name, "config": config, "results": results})
    headline = {c["name"]: {k: c["results"][k] for k in ("aggregate_tok_s", "session_tok_s_median")} for c in configs}
    columns = [(c["name"], c["results"]["telemetry"]) for c in configs]
    lines = [*_speed_table(configs), "", "Telemetry (each configuration's requests pooled):", ""]
    write_report(session, configs, headline, [*lines, *telemetry.table(columns)])
    for c in configs:
        r = c["results"]
        print(
            f"{c['name']:12s} aggregate {r['aggregate_tok_s']:.2f} tok/s  per session {r['session_tok_s_median']:.2f}"
            f" tok/s  TTFT p50 {r['ttft_ms_p50'] / 1000:.1f} s"
        )
    print(f"wrote {session.out}")
    return 0


# --- batch-quality


class Generators:
    """GENERATORS threads on one engine, each serving prompt k mod 32 (k shared, counting up) and replacing it on its
    final, until stop(); started is set once every thread's first generation has its first token."""

    def __init__(self, run, prompts: list[list[int]], count: int = GENERATORS):
        self.run, self.prompts, self.count = run, prompts, count
        self.started = threading.Event()
        self.finals: list[dict] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._next = 0
        self._first = 0
        self._live: dict[int, object] = {}
        self._errors: list[BaseException] = []
        self._threads = [threading.Thread(target=self._body, name=f"gen-{j}") for j in range(count)]
        for t in self._threads:
            t.start()

    def _body(self) -> None:
        try:
            first = True
            while not self._stop.is_set():
                with self._lock:
                    k, self._next = self._next, self._next + 1
                gen = self.run.engine.generate(
                    tokens=self.prompts[k % COUNT],
                    max_tokens=GENERATOR_TOKENS,
                    temperature=0,
                    ignore_eos=True,
                    id=f"g{k}",
                    timeout=self.run.left(),
                )
                with self._lock:
                    self._live[k] = gen
                if self._stop.is_set():
                    gen.cancel()
                for _ in gen:
                    if first:
                        first = False
                        with self._lock:
                            self._first += 1
                            if self._first == self.count:
                                self.started.set()
                with self._lock:
                    del self._live[k]
                    self.finals.append(gen.final)
        except BaseException as e:  # noqa: BLE001 -- raised by wait_started or stop
            with self._lock:
                self._errors.append(e)
            self.started.set()

    def wait_started(self) -> None:
        if not self.started.wait(self.run.left()):
            raise TimeoutError(f"{self._first} of {self.count} generators had a token before the deadline")
        self._raise()

    def stop(self) -> None:
        """Cancels the live generations and joins the threads, draining each final. A generation whose final the
        engine has written but its thread has not read yet is cancelled too: the engine's warning `unknown_cancel`
        for it in engine.stderr.jsonl is expected."""
        self._stop.set()
        with self._lock:
            for gen in self._live.values():
                gen.cancel()
        for t in self._threads:
            t.join()
        self._raise()

    def _raise(self) -> None:
        with self._lock:
            if self._errors:
                raise self._errors[0]

    @property
    def generations(self) -> int:
        return self._next


QUALITY_KEYS = ("positions", "kl", "kl_p99", "top1", "ppl", "ppl_teacher", "hot_share")


def _quality_table(configs: list[dict]) -> list[str]:
    def pct(v):
        return "n/a" if v is None else f"{100 * v:.1f}%"

    lines = [
        "| config | positions | KL | KL p99 | top-1 | PPL | PPL Teacher | Hot share | KL − one-session | "
        "Hot share − one-session |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in configs:
        r = c["results"]
        d = r.get("vs_one_session")
        dkl = "" if d is None else f"{d['kl']:+.5f}"
        dhot = "" if d is None or d["hot_share"] is None else f"{100 * d['hot_share']:+.1f} pt"
        lines.append(
            f"| {c['name']} | {r['positions']} | {r['kl']:.5f} | {r['kl_p99']:.4f} | {100 * r['top1']:.2f}% | "
            f"{r['ppl']:.3f} | {r['ppl_teacher']:.3f} | {pct(r['hot_share'])} | {dkl} | {dhot} |"
        )
    if loaded := next((c["results"] for c in configs if c["name"] == "loaded"), None):
        lines += [
            "",
            f"loaded: {loaded['generators']} generations, their Hot share {pct(loaded['generator_hot_share'])}",
        ]
    return lines


def run_quality(args: argparse.Namespace) -> int:
    session = Session("batch-quality", args)
    segments = ids.read_ids(args.ids)
    if args.fake:
        segments = {name: fake_ids(s) for name, s in segments.items()}
    expected = sum(len(s) - 1 for s in segments.values())  # 4,995 for TEACHER's set
    teacher_path = args.teacher or paths.data_dir() / "teacher" / "teacher.tsv"
    teacher = read_rows(teacher_path)  # before any engine starts
    prompts = _cut_prompts(args.fake)
    configs = []
    for name, keys in QUALITY_CONFIGS.items():
        finals: list[dict] = []
        extra = {}
        with session.engine(name, keys) as r:
            if name == "loaded":
                gens = Generators(r, prompts)
                try:
                    gens.wait_started()
                    rows = score_segments(r.engine, segments, timeout=r.left(), finals=finals)
                finally:
                    gens.stop()
                extra = {
                    "generators": gens.generations,
                    "generator_finishes": dict(Counter(f["finish_reason"] for f in gens.finals)),
                    "generator_hot_share": hot_share(gens.finals),
                }
            else:
                rows = score_segments(r.engine, segments, timeout=r.left(), finals=finals)
            config = r.engine.config["config"]
        if (n := sum(len(x) for x in rows.values())) != expected:
            raise RunError(f"{name}: {n} rows, expected {expected}")
        path = session.out / name / "run.tsv"
        write_rows(path, rows)
        results = _results(compare(teacher, read_rows(path)))
        results["hot_share"] = hot_share(finals)
        results.update(extra)
        (session.out / name / "compare.txt").write_text(_compare_text(teacher_path, path))
        configs.append({"name": name, "config": config, "results": results})
    one = configs[0]["results"]
    for c in configs[1:]:
        r = c["results"]
        hot = None if r["hot_share"] is None or one["hot_share"] is None else r["hot_share"] - one["hot_share"]
        r["vs_one_session"] = {"kl": r["kl"] - one["kl"], "hot_share": hot}
    headline = {c["name"]: {"kl": c["results"]["kl"], "hot_share": c["results"]["hot_share"]} for c in configs}
    write_report(session, configs, headline, _quality_table(configs))
    for c in configs:
        r = c["results"]
        print(f"{c['name']:12s} KL {r['kl']:.5f}  top-1 {100 * r['top1']:.2f}%  Hot share {r['hot_share']}")
    print(f"wrote {session.out}")
    return 0


def sessions_arg(text: str) -> tuple[int, ...]:
    """--sessions N,...: Session counts of SPEED_CONFIGS, none unknown or repeated; returned in SPEED_CONFIGS order."""
    known = [n for n, _ in SPEED_CONFIGS]
    try:
        values = [int(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a comma list of integers") from None
    for v in values:
        if v not in known:
            raise argparse.ArgumentTypeError(f"{v} is not one of {', '.join(map(str, known))}")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"a repeated value in {text!r}")
    return tuple(n for n in known if n in values)


def tokens_arg(text: str) -> int:
    """--tokens T: an integer ≥ 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not at least 1")
    return value


def add_speed_arguments(parser: argparse.ArgumentParser) -> None:
    known = [n for n, _ in SPEED_CONFIGS]
    parser.add_argument(
        "--sessions",
        metavar="N,...",
        type=sessions_arg,
        default=tuple(known),
        help=f"the configurations to run, in this order: {','.join(map(str, known))} (default all)",
    )
    parser.add_argument(
        "--tokens",
        metavar="T",
        type=tokens_arg,
        default=SPEED_TOKENS,
        help=f"each request's max_tokens (default {SPEED_TOKENS}); W must hold max(1, {MIN_WINDOW_TOKENS}·T÷"
        f"{SPEED_TOKENS}) tokens of each session",
    )


def add_quality_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ids", metavar="FILE", type=Path, default=ids.TEXTS_DIR / "set.ids.json", help="the ids file")
    parser.add_argument("--teacher", metavar="FILE", type=Path, help="default: $TTIOM_DATA_DIR/teacher/teacher.tsv")
