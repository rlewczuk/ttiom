# SPDX-License-Identifier: Apache-2.0
"""The model sets (docs/REFDATA.md § Model sets): what each prompt captures (`PLAN`), one prompt's capture through
Capture and CallRecorder, and the manifests. GPU-free except where `provenance` and the drivers need CUDA.
"""

import contextlib
import dataclasses
import gc
import hashlib
import math
import time
from collections.abc import Callable

import torch
from ttiom.ref import points as _points
from ttiom.ref.dump import POINT_SETS
from ttiom.ref.points import TOP
from ttiom.ref.testing import NO_SITE

from ttiom_golden import managed, prompts, store
from ttiom_golden.capture import DERIVATIONS, PHASES, CallRecorder, Capture

CALL_LAYERS = (0, 2, 14, 20, 39)  # Epic § Golden data: kernel-call records
CALL_STEPS = ("prefill", 0)
SMALL_PROMPTS = ("r0", "r1")
SMALL_TOKENS, SMALL_DECODE = 300, 8


@dataclasses.dataclass(frozen=True)
class Rule:
    """Points captured at `layers` (None: all; top points take no layers) with the last `last_n` rows in the prefill
    (None: every position), in `phases`."""

    points: frozenset[str]
    layers: tuple[int, ...] | None = None
    last_n: int | None = None
    phases: tuple[str, ...] = PHASES

    def __post_init__(self):
        if self.layers is not None and self.points & TOP:
            raise ValueError(f"top points take no layers: {sorted(self.points & TOP)}")
        if not set(self.phases) <= set(PHASES):
            raise ValueError(f"a phase is one of {PHASES}, not {self.phases}")
        if self.last_n is not None and self.last_n < 1:
            raise ValueError(f"last_n must be positive, not {self.last_n}")


@dataclasses.dataclass(frozen=True)
class Plan:
    """A set's capture: the requested points (those without a site are recorded as absent unless derived), the
    decode steps and the call-record layers (None: no records). The points per (phase, layer) and their rows come
    from `rules`, or for a uniform plan from `points` at `layers` (None: all) with `last_n`. `prompt` names the
    prompts.json entry (None: the set's name); `head_rows` runs the head in chunks of that many rows (stream).
    `budget`: the most bytes the set may take by `estimate_bytes` (None: no limit); the model command refuses a set
    over it before it builds the model."""

    points: frozenset[str]
    n_decode: int
    layers: tuple[int, ...] | None = None
    last_n: int | None = None
    calls: tuple[int, ...] | None = None
    logits_only: bool = False
    rules: tuple[Rule, ...] = ()
    prompt: str | None = None
    derive: frozenset[str] = frozenset()
    head_rows: int | None = None
    budget: int | None = None

    @classmethod
    def from_rules(cls, n_decode: int, rules, **kwargs) -> "Plan":
        rules = tuple(rules)
        points = frozenset().union(*(r.points for r in rules))
        return cls(points, n_decode, rules=rules, derive=frozenset(kwargs.pop("derive", ())), **kwargs)

    def __post_init__(self):
        if self.rules and (self.layers is not None or self.last_n is not None):
            raise ValueError("a plan with rules takes no layers or last_n")
        if not self.derive <= DERIVATIONS.keys() or not self.derive <= self.points:
            raise ValueError(f"cannot derive {sorted(self.derive)}: derivable {sorted(DERIVATIONS)}, requested points")

    @property
    def captured(self) -> frozenset[str]:
        return self.points - (NO_SITE.keys() - self.derive)

    @property
    def absent(self) -> dict[str, str]:
        return {name: NO_SITE[name] for name in sorted(self.points & NO_SITE.keys() - self.derive)}

    @property
    def derived(self) -> dict[str, str]:
        return {name: DERIVATIONS[name] for name in sorted(self.derive)}

    def _rules(self) -> tuple[Rule, ...]:
        if self.rules:
            return self.rules
        return (Rule(self.points - TOP, self.layers, self.last_n), Rule(self.points & TOP, None, self.last_n))

    def select(self, phase: str, layer: int | str) -> dict[str, int | None]:
        """{point: its prefill rows (last_n), None for every position} captured in `phase` at `layer` (or "top").
        Where rules overlap, the most rows win."""
        out: dict[str, int | None] = {}
        captured = self.captured
        for rule in self._rules():
            if phase not in rule.phases:
                continue
            if layer == "top":
                names = rule.points & TOP
            elif rule.layers is None or layer in rule.layers:
                names = rule.points - TOP
            else:
                continue
            for name in names & captured:
                if name not in out:
                    out[name] = rule.last_n
                elif out[name] is not None:
                    out[name] = None if rule.last_n is None else max(out[name], rule.last_n)
        return out


ALL, CORE = POINT_SETS["all"], POINT_SETS["core"]

# Epic § Golden data's table
PLAN: dict[str, Plan] = {
    "s1": Plan(ALL, 4),
    "s2": Plan(ALL, 4, calls=CALL_LAYERS),
    "m1": Plan(CORE, 4),
    "l1": Plan(CORE | {"indexer.candidates"}, 4, last_n=64),
    "c1": Plan(ALL, 32),
    "c2": Plan(CORE, 32),
    "cs1": Plan(ALL, 32, calls=CALL_LAYERS),
    "cs2": Plan(CORE, 32, last_n=256),
    # GOLDEN-EXTRA spec § The set l1-inject
    "l1-inject": Plan.from_rules(
        32,
        [
            Rule(frozenset({"routed.out", "router.picks", "router.weights", "attn.topk"}), phases=("prefill",)),
            Rule(
                frozenset({"in", "engram.in", "engram.hash", "engram.rows", "engram.kv", "engram.gate"}),
                layers=(1, 14),
                phases=("prefill",),
            ),
            Rule(
                ALL - TOP - {"attn.q", "attn.o", "attn.o_a", "routed.h", "routed.each"},
                layers=(2, 3, 8, 14, 20, 21, 24, 39),
                phases=("prefill",),
            ),
            Rule(CORE, last_n=1024, phases=("prefill",)),
            Rule(frozenset({"ids", "embed"}), phases=("prefill",)),
            Rule(ALL, phases=("decode",)),
        ],
        prompt="l1",
        derive={"routed.out"},
        head_rows=64,  # one 1,024-row head call differs from l1's 64-row call in the last bits; its last chunk is it
        budget=60 * 10**9,  # the spec's "at most 60 GB"
    ),
}
# TEACHER's segments (prompts.logits_only()): the prefill logits of every position, nothing else
LOGITS_ONLY = Plan(frozenset({"logits"}), 0, layers=(), logits_only=True)
# Decision 12: the small sets
SMALL_PLAN = Plan(ALL, SMALL_DECODE)


class PlanError(ValueError):
    pass


def plans(entries: dict[str, list[int]], logits_only: list[str]) -> dict[str, Plan]:
    """The plan of every set, in prompts.json's order (a prompt's PLAN sets in PLAN's order): PLAN's sets and
    LOGITS_ONLY for the flagged prompts. PlanError when a prompt has no plan, a set's prompt is not in prompts.json,
    or a prompt is both planned and flagged."""
    prompt_of = {name: plan.prompt or name for name, plan in PLAN.items()}
    both = (PLAN.keys() | set(prompt_of.values())) & set(logits_only)
    if both:
        raise PlanError(f"in PLAN and flagged logits_only in prompts.json: {', '.join(sorted(both))}")
    unplanned = entries.keys() - set(prompt_of.values()) - set(logits_only)
    if unplanned:
        raise PlanError(f"prompts.json and PLAN differ: no plan for {sorted(unplanned)}")
    orphans = [name for name, prompt in prompt_of.items() if prompt not in entries]
    if orphans:
        raise PlanError(f"prompts.json and PLAN differ: no prompt for {sorted(orphans)}")
    out = {}
    for prompt in entries:
        if prompt in logits_only:
            out[prompt] = LOGITS_ONLY
        out |= {name: PLAN[name] for name, p in prompt_of.items() if p == prompt}
    return out


def _sizes(args, layer: int | None, start: int, t: int, rows: int | None) -> dict[str, int]:
    """The call sizes (ttiom.ref.points) of a point kept with `rows` in a call of t positions from start: a decode
    step sees the whole window ring (model.py L417-420)."""
    ratio = args.compress_ratios[layer] if layer is not None else 0
    end = start + t
    kept = t if rows is None or start > 0 else min(rows, t)
    sizes = {"T": kept, "Tp": kept, "C": 0, "Ctot": 0, "WK": args.window_size if start else min(t, args.window_size)}
    if ratio:
        sizes |= {"C": end // ratio - start // ratio, "Ctot": end // ratio}
        sizes["WK"] += min(args.index_topk, end // ratio)
    return sizes


def estimate_bytes(plan: Plan, args, n_tokens: int) -> int:
    """The tensor bytes plan writes for a prompt of n_tokens, from ttiom.ref.points (args: REF's ModelArgs). Counts
    each point at every layer points.layers gives (indexer.score: every index source, where the capture has the
    candidate source only), and the caches in the prefill only."""
    total = 0
    calls = [("prefill", 0, n_tokens)] + [("decode", n_tokens + k, 1) for k in range(plan.n_decode)]
    for phase, start, t in calls:
        for layer in [*range(args.n_layers), "top"]:
            for name, rows in plan.select(phase, layer).items():
                lay = None if layer == "top" else layer
                if lay is not None and lay not in _points.layers(name, args):
                    continue
                if name.startswith("cache.") and phase == "decode":
                    continue
                shape = _points.shape(name, args, lay, **_sizes(args, lay, start, t, rows))
                total += math.prod(shape) * _points.POINTS[name].dtype.itemsize
    return total


def small_ids(i: int, vocab_size: int) -> list[int]:
    """Decision 12: r{i}, 300 uniformly random ids."""
    return torch.randint(0, vocab_size, (SMALL_TOKENS,), generator=torch.Generator().manual_seed(i)).tolist()


def prompts_sha256() -> str:
    return hashlib.sha256(store.read_file(prompts.REL)).hexdigest()


@dataclasses.dataclass
class Result:
    decode: list[int]
    logits_rows: int | None
    select: dict = dataclasses.field(default_factory=dict)  # Capture.selected


def capture_prompt(
    mp,
    model,
    run: Callable,
    args,
    ids: list[int],
    plan: Plan,
    add: Callable,
    add_json: Callable,
    fixed: dict[str, str],
    *,
    call_steps=CALL_STEPS,
    allow_shim: bool = False,
) -> Result:
    """Prefills ids (B = 1), runs plan.n_decode greedy decode steps, and hands every file to add(relpath, tensors,
    metadata), and ids.json (DUMP § Writer: n_decode + 1 ids) to add_json. `model` carries the hooks (a Streamed, or
    a Whole's Transformer) and run(ids, start_pos, logits_rows) gives a call's logits; logits_rows is the prefill
    rows the plan keeps of `logits` (None: every position)."""
    t = len(ids)
    cap = Capture(model, args, select=plan.select, sink=add, fixed=fixed, allow_shim=allow_shim)
    calls = None
    if plan.calls is not None:
        calls = CallRecorder(cap, model, layers=plan.calls, steps=call_steps, sink=add)
    rows = plan.select("prefill", "top").get("logits")
    logits_rows = None if rows is None else min(rows, t)
    with contextlib.ExitStack() as stack:
        if calls is not None:
            stack.enter_context(calls.wrapped(mp))
        stack.enter_context(cap.wrapped(mp))
        logits = run(torch.tensor([ids]), 0, logits_rows)
        decoded = [int(logits[0, -1].argmax())]
        for k in range(plan.n_decode):
            logits = run(torch.tensor([[decoded[-1]]]), t + k)
            decoded.append(int(logits[0, -1].argmax()))
    add_json("ids.json", {"prompt": list(ids), "decode": decoded})
    return Result(decoded, logits_rows, cap.selected)


def peak_reset():
    """Starts a new GPU peak: the managed allocator's high-water mark, or torch's (when CUDA is in use)."""
    gc.collect()
    if managed.installed():
        managed.reset_peak()
    elif torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak() -> int:
    """The most GPU bytes allocated since peak_reset() (0 without CUDA)."""
    if managed.installed():
        return managed.peak_bytes()
    return torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0


# driver(n_tokens, plan) -> (the module carrying the hooks, run(ids, start_pos, logits_rows), model.py's ModelArgs)
Driver = Callable[[int, Plan], tuple]


@dataclasses.dataclass
class Captured:
    result: Result
    args: object  # model.py's ModelArgs
    wall_seconds: float
    peak_gpu_bytes: int


def capture_into(
    writer: store.SetWriter,
    mp,
    driver: Driver,
    ids: list[int],
    plan: Plan,
    *,
    fixture: str,
    prompt: str,
    commit: str,
    prefix: str = "",
    call_steps=CALL_STEPS,
    allow_shim: bool = False,
) -> Captured:
    """One prompt's capture into writer (under prefix/ when given), timed from the driver's build to the last file,
    with the GPU peak of that span. The model command, the small command and the GPU self-checks all run this."""
    peak_reset()
    start = time.monotonic()
    model, run, args = driver(len(ids), plan)
    under = f"{prefix}/" if prefix else ""
    result = capture_prompt(
        mp,
        model,
        run,
        args,
        ids,
        plan,
        lambda path, tensors, metadata: writer.add(under + path, tensors, metadata),
        lambda path, obj: writer.add_json(under + path, obj),
        {"fixture": fixture, "prompt": prompt, "rounding": "official", "commit": commit},
        call_steps=call_steps,
        allow_shim=allow_shim,
    )
    del model, run
    return Captured(result, args, time.monotonic() - start, peak())


def manifest(
    *,
    rel: str,
    name: str,
    ids: list[int],
    plan: Plan,
    args,
    result: Result,
    adaptations: list[str],
    allocator: str,
    wall_seconds: float,
    peak_gpu_bytes: int,
    provenance: dict,
    cut: dict | None = None,
    prompts_digest: str | None = None,
    call_steps=CALL_STEPS,
) -> dict:
    """GOLDEN-MODEL spec § Capture's manifest of one set, with GOLDEN-EXTRA's `select` (each file's points and their
    first rows, from the capture) and `derived`; name is the set's prompt."""
    layers = list(range(args.n_layers)) if plan.layers is None else list(plan.layers)
    return {
        "set": rel,
        "prompt": {
            "name": name,
            "n_tokens": len(ids),
            "n_decode": plan.n_decode,
            "logits_only": plan.logits_only,
            "cut": cut,
        },
        "points": sorted(plan.captured),
        "layers": layers,
        "last_n": plan.last_n,
        "logits_rows": result.logits_rows,
        "absent": plan.absent,
        "derived": plan.derived,
        "select": result.select,
        "calls": None if plan.calls is None else {"layers": list(plan.calls), "steps": list(call_steps or ["all"])},
        "max_seq_len": args.max_seq_len,
        "adaptations": adaptations,
        "deviations": [],
        "allocator": allocator,
        "prompts_sha256": prompts_digest,
        "wall_seconds": round(wall_seconds, 1),
        "peak_gpu_bytes": peak_gpu_bytes,
        "provenance": provenance,
    }


ADAPT_GROUPED = (
    "sparse_attn is called in groups of 16 heads (ttiom_golden.sparse_attn_grouped): h = 64 needs 141 KB of shared "
    "memory, sm_120 allows 99 KB; bitwise invariant"
)
ADAPT_FULL_LOGITS = (
    "the head runs with full_logits=True (on the last logits_rows positions when logits_rows is set): one fp32 "
    "F.linear over those rows, whose last bits can differ from generate.py's one-row head"
)
ADAPT_HEAD_ROWS = (
    "the head runs in chunks of {rows} rows aligned to the end (ttiom_golden.stream.full_logits): cuBLAS picks its "
    "kernel by M, so each chunk's logits are those of a head call on just its {rows} rows"
)
ADAPT_STREAMED = [
    "layer-streamed (ttiom_golden.stream.Streamed): Transformer.forward's loop one Block at a time, every call "
    "through all layers in order; each layer's weights are loaded through convert.py's mapping (MP = 1, wo_a "
    "dequantized as convert.py does, experts viewed as fp4) just before it runs and freed after",
    "Routed Experts are loaded only when the Gate picks them (MoE.forward skips the others)",
    "Engram rows are gathered on the host by byte range and dequantized by ParallelEngramEmbedding.forward itself",
    "NgramHashState gets ttiom.ref.tokenizer's adapter of HF tokenizers (backend_tokenizer, len) for "
    "transformers' AutoTokenizer",
]
ADAPT_MANAGED = (
    "CUDA managed memory: torch allocates through cudaMallocManaged (ttiom_golden.managed), so the GPU spills to "
    "host RAM; the same kernels run on the same data"
)


def with_cut(ids: list[int], attempt: Callable, *, cut: bool):
    """(attempt(ids), None), or with cut, after an out-of-memory error, (attempt(the first 1024·k ids), {from, to})
    for the largest k that fits (Epic § Golden data's cut rule, the fallback of managed memory)."""
    try:
        return attempt(ids), None
    except torch.OutOfMemoryError:
        if not cut:
            raise
    for k in range((len(ids) - 1) // 1024, 0, -1):
        try:
            return attempt(ids[: 1024 * k]), {"from": len(ids), "to": 1024 * k}
        except torch.OutOfMemoryError:
            continue
    raise torch.OutOfMemoryError(f"no cut of the {len(ids)} ids to a multiple of 1,024 fits")
