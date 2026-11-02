# SPDX-License-Identifier: Apache-2.0
"""The model sets (docs/REFDATA.md § Model sets): what each prompt captures (`PLAN`), one prompt's capture through
Capture and CallRecorder, and the manifests. GPU-free except where `provenance` and the drivers need CUDA.
"""

import contextlib
import dataclasses
import gc
import hashlib
import time
from collections.abc import Callable

import torch
from ttiom.ref.dump import POINT_SETS
from ttiom.ref.testing import NO_SITE

from ttiom_golden import managed, prompts, store
from ttiom_golden.capture import CallRecorder, Capture

CALL_LAYERS = (0, 2, 14, 20, 39)  # Epic § Golden data: kernel-call records
CALL_STEPS = ("prefill", 0)
SMALL_PROMPTS = ("r0", "r1")
SMALL_TOKENS, SMALL_DECODE = 300, 8


@dataclasses.dataclass(frozen=True)
class Plan:
    """A prompt's capture: the requested points (with those without a site, recorded as absent), the layers (None:
    all), last_n, the decode steps, and the call-record layers (None: no records)."""

    points: frozenset[str]
    n_decode: int
    layers: tuple[int, ...] | None = None
    last_n: int | None = None
    calls: tuple[int, ...] | None = None
    logits_only: bool = False

    @property
    def captured(self) -> frozenset[str]:
        return self.points - NO_SITE.keys()

    @property
    def absent(self) -> dict[str, str]:
        return {name: NO_SITE[name] for name in sorted(self.points & NO_SITE.keys())}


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
}
# TEACHER's segments (prompts.logits_only()): the prefill logits of every position, nothing else
LOGITS_ONLY = Plan(frozenset({"logits"}), 0, layers=(), logits_only=True)
# Decision 12: the small sets
SMALL_PLAN = Plan(ALL, SMALL_DECODE)


class PlanError(ValueError):
    pass


def plans(entries: dict[str, list[int]], logits_only: list[str]) -> dict[str, Plan]:
    """The plan of every prompt of prompts.json, in its order: PLAN for the Epic's, LOGITS_ONLY for the flagged ones.
    PlanError when a prompt has no plan, a plan has no prompt, or a prompt is in PLAN and flagged."""
    both = PLAN.keys() & set(logits_only)
    if both:
        raise PlanError(f"in PLAN and flagged logits_only in prompts.json: {', '.join(sorted(both))}")
    planned = PLAN.keys() | set(logits_only)
    if planned != entries.keys():
        missing, extra = entries.keys() - planned, planned - entries.keys()
        raise PlanError(f"prompts.json and PLAN differ: no plan for {sorted(missing)}, no prompt for {sorted(extra)}")
    return {name: LOGITS_ONLY if name in logits_only else PLAN[name] for name in entries}


def small_ids(i: int, vocab_size: int) -> list[int]:
    """Decision 12: r{i}, 300 uniformly random ids."""
    return torch.randint(0, vocab_size, (SMALL_TOKENS,), generator=torch.Generator().manual_seed(i)).tolist()


def prompts_sha256() -> str:
    return hashlib.sha256(store.read_file(prompts.REL)).hexdigest()


@dataclasses.dataclass
class Result:
    decode: list[int]
    logits_rows: int | None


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
    a Whole's Transformer) and run(ids, start_pos, logits_rows) gives a call's logits; logits_rows is last_n with
    last_n, otherwise None (every position)."""
    t = len(ids)
    cap = Capture(
        model,
        args,
        points=plan.captured,
        sink=add,
        fixed=fixed,
        layers=plan.layers,
        last_n=plan.last_n,
        allow_shim=allow_shim,
    )
    calls = None
    if plan.calls is not None:
        calls = CallRecorder(cap, model, layers=plan.calls, steps=call_steps, sink=add)
    logits_rows = None if plan.last_n is None else min(plan.last_n, t)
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
    return Result(decoded, logits_rows)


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
    """GOLDEN-MODEL spec § Capture's manifest of one prompt's set."""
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
