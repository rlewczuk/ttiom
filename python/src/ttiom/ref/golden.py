# SPDX-License-Identifier: Apache-2.0
"""The CPU side of the golden data in $TTIOM_DATA_DIR/refdata (docs/REFDATA.md): readers, comparison metrics,
teacher forcing and the comparison of a Model against a model golden set.

Metrics take (a, b) with b the golden tensor. Nothing here needs a GPU, so it keeps working after v1.
"""

import dataclasses
import json
from collections.abc import Iterable
from pathlib import Path

import torch
from safetensors import safe_open

from ttiom import paths
from ttiom.ref import dump, resources
from ttiom.ref.model import HookContext, Model

_SAME_SIZE_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def refdata_dir() -> Path:
    return paths.data_dir() / "refdata"


def read(path: Path | str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """A golden safetensors file -> (tensors, metadata). Tensors stored as raw U8 bytes with the metadata key
    dtype.<name> come back in that torch dtype (FP8, FP4 packed in pairs, E8M0)."""
    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata() or {}
        tensors = {name: f.get_tensor(name) for name in f.keys()}
    for name, t in tensors.items():
        dtype = metadata.get(f"dtype.{name}")
        if dtype is not None:
            tensors[name] = t.view(getattr(torch, dtype))
    return tensors, metadata


def manifest(rel_dir: str) -> dict:
    """The manifest.json of a set, e.g. manifest("kernels/gemm")."""
    return json.loads((refdata_dir() / rel_dir / "manifest.json").read_text())


# --- the model sets


def golden_prompt(name: str, set: str | None = None) -> dict:
    """A model set's prompt: `s2` (set "real"), or a small one as `small/<cfg>/<p>` or `<p>` with set="small/<cfg>".

    Returns `name` (as the first form), `set`, `path` (its directory), `ids` (the prompt), `decode` (the n_decode + 1
    greedy ids), `n_tokens`, `n_decode`, `cut`, `last_n`, `logits_rows`, `points`, `layers`, `calls` and `checkpoint`
    (the small set's checkpoint/; None for the real model's)."""
    if name.startswith("small/"):
        set, name = name.rsplit("/", 1)
    set = set or "real"
    if set == "real":
        rel, entry, checkpoint, full = f"model/real/{name}", manifest(f"model/real/{name}"), None, name
    elif set.startswith("small/"):
        rel, full = f"model/{set}/{name}", f"{set}/{name}"
        entry, checkpoint = manifest(f"model/{set}")["prompts"][name], refdata_dir() / "model" / set / "checkpoint"
    else:
        raise ValueError(f'set must be "real" or "small/<cfg>", not {set!r}')
    path = refdata_dir() / rel
    ids = json.loads((path / "ids.json").read_text())
    prompt = entry["prompt"]
    return {
        "name": full,
        "set": set,
        "path": path,
        "ids": ids["prompt"],
        "decode": ids["decode"],
        "n_tokens": prompt["n_tokens"],
        "n_decode": prompt["n_decode"],
        "cut": prompt["cut"],
        "last_n": entry["last_n"],
        "logits_rows": entry["logits_rows"],
        "points": entry["points"],
        "layers": entry["layers"],
        "calls": entry["calls"],
        "checkpoint": checkpoint,
    }


def _file(root: Path, phase: str, layer: int | str | None, step: int | None) -> Path:
    if phase not in ("prefill", "decode"):
        raise ValueError(f'phase must be "prefill" or "decode", not {phase!r}')
    if (step is None) != (phase == "prefill"):
        raise ValueError(f"a {phase} file needs {'a' if phase == 'decode' else 'no'} step")
    d = root / "prefill" if phase == "prefill" else root / "decode" / f"{step:02d}"
    return d / ("top.safetensors" if layer in (None, "top") else f"L{layer:02d}.safetensors")


def load(prompt: str, phase: str, layer: int | str, step: int | None = None, set: str = "real") -> dict:
    """The tensors of one golden dump file, as DUMP's load: layer is an int or "top", and step is given exactly in
    decode. prompt and set as golden_prompt takes them."""
    path = _file(golden_prompt(prompt, set)["path"], phase, layer, step)
    if not path.is_file():
        raise FileNotFoundError(f"no golden file {path}")
    return read(path)[0]


def _prompt(prompt: str | dict, set: str | None) -> dict:
    return prompt if isinstance(prompt, dict) else golden_prompt(prompt, set)


class _Reader:
    """The golden value of a hook call: the file of its (phase, step, layer), kept open while the calls stay in it,
    each tensor read on first use."""

    def __init__(self, info: dict):
        self.info = info
        self._path: Path | None = None
        self._handle = None
        self._keys: frozenset[str] = frozenset()
        self._tensors: dict[str, torch.Tensor] = {}
        self.opened: dict[tuple[str, str], frozenset[str]] = {}  # (phase key, layer key) -> the file's points

    def step(self, ctx: HookContext) -> int | None:
        return None if ctx.phase == "prefill" else ctx.start_pos - self.info["n_tokens"]

    def get(self, ctx: HookContext, name: str) -> torch.Tensor | None:
        """The golden value without the batch dim, or None when the file or the point is absent."""
        path = _file(self.info["path"], ctx.phase, ctx.layer, self.step(ctx))
        if path != self._path:
            self._path, self._tensors = path, {}
            self._handle = safe_open(str(path), framework="pt") if path.is_file() else None
            self._keys = frozenset(self._handle.keys()) if self._handle is not None else frozenset()
            self._meta = (self._handle.metadata() or {}) if self._handle is not None else {}
            self.opened[phase_key(ctx.phase, self.step(ctx)), _layer_key(ctx.layer)] = self._keys
        if name not in self._keys:
            return None
        if name not in self._tensors:
            t = self._handle.get_tensor(name)
            dtype = self._meta.get(f"dtype.{name}")
            self._tensors[name] = t.view(getattr(torch, dtype)) if dtype else t
        return self._tensors[name]

    def rows(self, ctx: HookContext, name: str, value: torch.Tensor) -> torch.Tensor:
        """REF's value without the batch dim, cut to the golden rows: the last last_n rows of a positional point in
        the prefill."""
        if value.size(0) != 1:
            raise ValueError(f"golden comparisons need B = 1, but {name} has B = {value.size(0)}")
        v, last_n = value[0], self.info["last_n"]
        if ctx.phase == "prefill" and last_n is not None and dump.positional(name):
            v = v[-last_n:]
        return v


def phase_key(phase: str, step: int | None) -> str:
    """A report's key of a model call: `prefill` or `decode/<kk>`."""
    return "prefill" if phase == "prefill" else f"decode/{step:02d}"


def _layer_key(layer: int | None) -> str:
    return "top" if layer is None else str(layer)


FORCED = ("attn.topk", "router.picks")
# a layer's inputs: `in` (engram.in where the Engram step runs), attn.pre_mix, and the compressed KV and index keys a KV
# source hands down, fired after that layer, so it still runs on its own compressor (user's decision, round 2 Q2)
INPUTS = ("in", "engram.in", "attn.pre_mix", "cache.compress_kv", "cache.index_k")
# attn.topk ties where the index source's indexer.score is REF's own, not the forced golden one (round 2 Q1): a
# differing index ties when its score is within TIE_TOL times the row's largest |score| of the k-th score
TIE_TOL = 1e-2


class TeacherForcing:
    """Hooks that replace REF's values at `points` with the golden ones of the same phase, step and layer.

    inputs=True also replaces each layer's input, `in` (at Engram layers `engram.in`, the input of the Engram step that
    produces `in`), `attn.pre_mix`, and at KV sources `cache.compress_kv` and `cache.index_k`, so each layer runs on
    the golden input; a KV source itself still runs on its own compressor. Under last_n only the golden prefill
    rows of a positional point are replaced. Register a comparison hook before it to see REF's own values."""

    def __init__(
        self,
        model: Model,
        prompt: str | dict,
        points: Iterable[str] = FORCED,
        inputs: bool = False,
        set: str | None = None,
        *,
        reader: _Reader | None = None,
    ):
        self.info = _prompt(prompt, set)
        self.points = frozenset(points)
        names = self.points | (frozenset(INPUTS) if inputs else frozenset())
        missing = sorted(names - frozenset(self.info["points"]))
        if missing:
            raise ValueError(f"{self.info['name']} holds no golden {', '.join(missing)}")
        # where the Engram step runs, the layer's input is engram.in: in stays REF's own unless named
        self._own_in = frozenset(model.args.engram_layer_ids) if inputs and "in" not in self.points else frozenset()
        self._reader = reader or _Reader(self.info)
        self._handle = model.add_hook(self._hook, names)

    def _hook(self, ctx: HookContext, name: str, value: torch.Tensor) -> torch.Tensor | None:
        if name == "in" and ctx.layer in self._own_in:
            return None
        gold = self._reader.get(ctx, name)
        if gold is None or gold.numel() == 0:
            return None
        if value.size(0) != 1:
            raise ValueError(f"teacher forcing needs B = 1, but {name} has B = {value.size(0)}")
        last_n = self.info["last_n"]
        if ctx.phase == "prefill" and last_n is not None and dump.positional(name):
            out = value.clone()
            out[0, -gold.size(0) :] = gold
            return out
        return gold.unsqueeze(0)

    def close(self) -> None:
        self._handle.remove()


def _check(a: torch.Tensor, b: torch.Tensor):
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {tuple(a.shape)} and {tuple(b.shape)}")


def identical_fraction(a: torch.Tensor, b: torch.Tensor) -> float:
    """The fraction of elements with identical bits, +0 and -0 counted as equal."""
    _check(a, b)
    if a.dtype != b.dtype:
        raise TypeError(f"dtypes differ: {a.dtype} and {b.dtype}")
    if a.numel() == 0:
        return 1.0
    as_int = _SAME_SIZE_INT[a.element_size()]
    same = a.contiguous().view(as_int) == b.contiguous().view(as_int)
    if a.is_floating_point():
        same |= (a == 0) & (b == 0)
    return same.double().mean().item()


def _bf16_ordinal(x: torch.Tensor) -> torch.Tensor:
    """bf16 bit patterns as int64 ordered like their values, so adjacent values differ by 1 and +-0 are both 0."""
    bits = x.contiguous().view(torch.int16).long() & 0xFFFF
    return torch.where(bits & 0x8000 != 0, -(bits & 0x7FFF), bits)


def ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise int64 distance in bf16 steps."""
    _check(a, b)
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise TypeError(f"ulp_distance takes bfloat16, got {a.dtype} and {b.dtype}")
    return (_bf16_ordinal(a) - _bf16_ordinal(b)).abs()


def _finite_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """(a - b, b) in float64 over the entries finite in both, and whether a and b have their non-finite entries (inf,
    -inf, NaN) at the same places with the same values: the rules of rel_l2, max_abs and nonfinite_equal."""
    _check(a, b)
    a, b = a.double(), b.double()
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    if fa.all() and fb.all():
        return a - b, b, True
    x, y = a[~fa], b[~fb]
    same = torch.equal(fa, fb) and bool(((x == y) | (x.isnan() & y.isnan())).all())
    both = fa & fb
    return a[both] - b[both], b[both], same


def _rel_l2(d: torch.Tensor, b: torch.Tensor) -> float:
    diff, norm = d.norm().item(), b.norm().item()
    if norm == 0:
        return 0.0 if diff == 0 else float("inf")
    return diff / norm


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b|| / ||b|| in float64, over the entries finite in both (see nonfinite_equal); 0 for two zero tensors,
    inf when only the golden one is zero."""
    d, b, _ = _finite_diff(a, b)
    return _rel_l2(d, b)


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| in float64, over the entries finite in both; 0 when there are none."""
    d = _finite_diff(a, b)[0]
    return d.abs().max().item() if d.numel() else 0.0


def nonfinite_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether a and b have their non-finite entries (inf, -inf, NaN) at the same places with the same values."""
    return _finite_diff(a, b)[2]


def kl(golden_logits: torch.Tensor, other_logits: torch.Tensor, *, chunk: int = 256) -> torch.Tensor:
    """KL(golden || other) per position (every dim but the last), in float64 from the logits, `chunk` rows at a
    time so that [3800, 129280] logits need no 8 GB float64 copy."""
    _check(golden_logits, other_logits)
    v = golden_logits.size(-1)
    g, o = golden_logits.reshape(-1, v), other_logits.reshape(-1, v)
    out = torch.empty(g.size(0), dtype=torch.float64)
    for i in range(0, g.size(0), chunk):
        lp, lq = g[i : i + chunk].double().log_softmax(-1), o[i : i + chunk].double().log_softmax(-1)
        out[i : i + chunk] = (lp.exp() * (lp - lq)).sum(-1)
    return out.view(golden_logits.shape[:-1])


def top1_agreement(a: torch.Tensor, b: torch.Tensor) -> float:
    """The fraction of positions (every dim but the last) where the argmax of a and b is equal."""
    _check(a, b)
    return (a.argmax(-1) == b.argmax(-1)).double().mean().item()


def _membership(idx: torch.Tensor, n: int) -> torch.Tensor:
    """[R, n] bool: which of 0..n-1 each row of idx [R, K] holds (-1 ignored)."""
    out = torch.zeros(idx.size(0), n + 1, dtype=torch.bool)
    out.scatter_(1, torch.where(idx < 0, n, idx).long(), True)
    return out[:, :n]


def _ties(
    a: torch.Tensor, b: torch.Tensor, scores: torch.Tensor, tol: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For [R, N] membership masks a (golden) and b: per row whether the sets are equal modulo ties of scores [R, N]
    (the rule of topk_sets_equal_modulo_ties), the largest |score - k-th score| over the symmetric difference (0 where
    the sets are equal), and the row's largest finite |score|."""
    k = a.sum(-1)
    kth = scores.sort(dim=-1, descending=True).values.gather(1, (k - 1).clamp(min=0).unsqueeze(1))
    diff = a ^ b
    dist = (scores.double() - kth.double()).abs()
    scale = torch.where(scores.isfinite(), scores.double().abs(), 0.0).amax(-1, keepdim=True)
    tied = (scores == kth) | (dist <= tol * scale)
    gap = torch.where(diff, dist, 0.0).nan_to_num(nan=0.0, posinf=0.0)
    return (k == b.sum(-1)) & (diff <= tied).all(-1), gap.amax(-1), scale.squeeze(-1)


def topk_sets_equal_modulo_ties(
    golden_idx: torch.Tensor, other_idx: torch.Tensor, other_scores: torch.Tensor, *, tol: float = 0.0
) -> torch.Tensor:
    """Per row of [R, K] indices (-1 = no index): the two sets of valid indices are equal, or have the same size k and
    every index in their symmetric difference scores exactly the k-th largest of other_scores [R, N] in that row, or,
    with tol > 0, within tol times the row's largest finite |score| of it."""
    if golden_idx.size(0) != other_idx.size(0) or other_scores.size(0) != golden_idx.size(0):
        raise ValueError(f"row counts differ: {golden_idx.size(0)}, {other_idx.size(0)}, {other_scores.size(0)}")
    n = other_scores.size(1)
    return _ties(_membership(golden_idx, n), _membership(other_idx, n), other_scores, tol)[0]


# --- comparing a Model against a model set

MODES = ("free", "forced", "per-layer", "chain")
SET_POINTS = ("attn.topk", "router.picks", "indexer.candidates")  # top-k choices, compared as sets modulo ties


@dataclasses.dataclass(frozen=True)
class Bound:
    """A run's bounds: rel_l2 for every float point (rel_l2_at overrides it per point), equal integer points,
    attn.topk and router.picks equal modulo ties in every row, and the logits' mean KL and top-1 over positions."""

    rel_l2: float | None = None
    rel_l2_at: tuple[tuple[str, float], ...] = ()
    equal: bool = False
    sets: bool = False
    mean_kl: float | None = None
    top1: float | None = None

    @property
    def points(self) -> bool:
        return self.rel_l2 is not None or self.equal or self.sets


# (set kind, mode) -> bound; the other runs, and REPORTED_ONLY, are reported only. The user's decisions of 2026-11-02
# (spec § Comparisons; per-layer `out` and the coding sessions: round 3).
BOUNDS: dict[tuple[str, str], Bound] = {
    ("small", "chain"): Bound(rel_l2=5e-3, equal=True, sets=True),
    ("real", "chain"): Bound(rel_l2=5e-3, equal=True, sets=True),
    ("real", "per-layer"): Bound(rel_l2=5e-2, rel_l2_at=(("out", 1e-2),)),
    ("real", "forced"): Bound(mean_kl=0.05, top1=0.85),
}
REPORTED_ONLY = frozenset({("forced", "cs1"), ("forced", "cs2")})  # (mode, prompt)


def bound(run: dict) -> Bound | None:
    """The bound of a report's `run` (prompt, set and mode), or None for a run that is reported only."""
    if (run["mode"], run["prompt"]) in REPORTED_ONLY:
        return None
    return BOUNDS.get(("small" if run["set"].startswith("small/") else "real", run["mode"]))


def _float_metrics(v: torch.Tensor, g: torch.Tensor) -> dict:
    """rel_l2, max_abs, identical and nonfinite_equal of a float point, from one _finite_diff."""
    identical = identical_fraction(v, g)
    if identical == 1.0:
        return {"rel_l2": 0.0, "max_abs": 0.0, "identical": 1.0, "nonfinite_equal": True}
    d, g_fin, same_nonfinite = _finite_diff(v, g)
    return {
        "rel_l2": _rel_l2(d, g_fin),
        "max_abs": d.abs().max().item() if d.numel() else 0.0,
        "identical": identical,
        "nonfinite_equal": same_nonfinite,
    }


def _set_rows(gold: torch.Tensor, own: torch.Tensor, scores: torch.Tensor | None, tol: float = 0.0) -> tuple:
    """Per row of two [R, N] membership masks: whether the sets differ, whether the difference is one the ties of
    scores [R, N] do not explain (every differing row without scores), and the largest |score - k-th score| of a
    differing index relative to the row's largest finite |score| (None without scores)."""
    unequal = (gold != own).any(-1)
    if scores is None:
        return unequal, unequal, None
    tied, gap, scale = _ties(gold, own, scores, tol)
    return unequal, ~tied, gap / scale.clamp(min=1e-30)


def _set_metrics(unequal: torch.Tensor, untied: torch.Tensor, gaps: torch.Tensor | None) -> dict:
    """rows, unequal and untied counts; with scores, gaps: the untied rows' relative gaps (descending, 3 digits),
    and gap, their maximum."""
    m = {"rows": unequal.size(0), "unequal": int(unequal.sum()), "untied": int(untied.sum())}
    if gaps is None:
        return m
    g = gaps[untied].sort(descending=True).values.tolist()
    return m | {"gap": g[0] if g else 0.0, "gaps": [float(f"{x:.3g}") for x in g]}


class _Comparer:
    """The comparison hook, registered before any forcing so that it sees REF's own values, and a tail hook,
    registered after it, that keeps the top-k inputs REF goes on with (router.scores + the gate bias, indexer.score)
    for the tie rule."""

    def __init__(self, model: Model, info: dict, reader: _Reader, names: frozenset[str], forced: frozenset[str]):
        self.model, self.args, self.info, self.reader, self.names = model, model.args, info, reader, names
        self.forced = forced
        self.points: dict[str, dict[str, dict]] = {}
        self.kl: list[float] = []
        self.top1: list[int] = []
        self._bias: dict[int, torch.Tensor] = {}
        self._scores: dict[tuple, torch.Tensor] = {}  # (phase, start_pos, point, layer) -> rows
        self._seen: set[tuple[str, str, str]] = set()  # (phase key, layer key, point), empty values too

    def _entry(self, ctx: HookContext) -> dict:
        phase = phase_key(ctx.phase, self.reader.step(ctx))
        return self.points.setdefault(phase, {}).setdefault(_layer_key(ctx.layer), {})

    def tail(self, ctx: HookContext, name: str, value: torch.Tensor) -> None:
        rows = self.reader.rows(ctx, name, value).float()
        if name == "router.scores":
            if ctx.layer not in self._bias:
                self._bias[ctx.layer] = self.model.source.tensor(f"layers.{ctx.layer}.ffn.gate.bias").float()
            rows = rows + self._bias[ctx.layer]  # what topk ranks, model.py L820
        self._scores[ctx.phase, ctx.start_pos, name, ctx.layer] = rows

    def hook(self, ctx: HookContext, name: str, value: torch.Tensor) -> None:
        gold = self.reader.get(ctx, name)
        if gold is None or name not in self.names:
            return
        own = self.reader.rows(ctx, name, value)
        self._seen.add((phase_key(ctx.phase, self.reader.step(ctx)), _layer_key(ctx.layer), name))
        if own.shape != gold.shape:
            raise ValueError(f"{name} at layer {ctx.layer}: REF's rows {tuple(own.shape)}, golden {tuple(gold.shape)}")
        if own.numel() == 0:
            return
        if name == "logits":
            self.kl += kl(gold, own).tolist()
            self.top1 += (gold.argmax(-1) == own.argmax(-1)).int().tolist()
        if name == "router.picks":
            scores = self._scores.get((ctx.phase, ctx.start_pos, "router.scores", ctx.layer))
            n = self.args.n_routed_experts
            m = _set_metrics(*_set_rows(_membership(gold, n), _membership(own, n), scores))
        elif name == "attn.topk":
            m = self._topk(ctx, value, own, gold)
        elif name == "indexer.candidates":
            m = self._candidates(ctx, own, gold)
        elif own.is_floating_point():
            m = _float_metrics(own, gold)
        else:
            differing = (own != gold).double().mean().item()
            m = {"equal": differing == 0, "differing": differing}
        self._entry(ctx)[name] = m

    def _topk(self, ctx: HookContext, value: torch.Tensor, own: torch.Tensor, gold: torch.Tensor) -> dict:
        """The window columns must be equal; the compressed ones, minus the window offset, are sets judged on the
        index source's indexer.score (Attention.forward, model.py L770ff: window_kv then compress_kv): exact ties
        where that score is the forced golden one, else ties within TIE_TOL (tie_tol)."""
        layer, args = ctx.layer, self.args
        if ctx.phase == "prefill":
            width, offset = min(value.size(1), args.window_size), value.size(1)
        else:
            width = offset = args.window_size
        window_unequal = (own[:, :width] != gold[:, :width]).any(-1)
        if not args.compress_ratios[layer] or own.size(1) == width:
            return _set_metrics(window_unequal, window_unequal, None)
        source = max(s for s in args.index_source_layers if s <= layer)
        scores = self._scores.get((ctx.phase, ctx.start_pos, "indexer.score", source))
        file = self.reader.opened.get((phase_key(ctx.phase, self.reader.step(ctx)), str(source)), frozenset())
        tol = 0.0 if "indexer.score" in self.forced and "indexer.score" in file else TIE_TOL
        own_c, gold_c = (torch.where(t[:, width:] >= 0, t[:, width:] - offset, -1) for t in (own, gold))
        n = scores.size(1) if scores is not None else int(max(own_c.max(), gold_c.max())) + 1
        unequal, untied, gaps = _set_rows(_membership(gold_c, n), _membership(own_c, n), scores, tol)
        # a differing window row is untied, and counts once whatever its compressed columns
        m = _set_metrics(window_unequal | unequal, window_unequal | untied, gaps)
        return m if scores is None else m | {"tie_tol": tol}

    def _candidates(self, ctx: HookContext, own: torch.Tensor, gold: torch.Tensor) -> dict:
        """select_candidate_blocks' choice (model.py L579-606) as sets of blocks, judged on the block scores of the
        indexer.score REF went on with: each block's max, the query's newest block pinned to inf."""
        args, block = self.args, self.args.candidate_block_size
        score = self._scores.get((ctx.phase, ctx.start_pos, "indexer.score", ctx.layer))
        width = own.size(-1)

        def blocks(t: torch.Tensor, fill) -> torch.Tensor:
            return torch.nn.functional.pad(t, (0, -width % block), value=fill).unflatten(-1, (-1, block))

        own_b, gold_b = blocks(own, False).any(-1), blocks(gold, False).any(-1)
        if score is None:
            return _set_metrics(*_set_rows(gold_b, own_b, None))
        scores = blocks(score, -torch.inf).amax(-1)
        ratio, rows = args.compress_ratios[ctx.layer], own.size(0)
        if ctx.phase == "prefill":
            pos = torch.arange(self.info["n_tokens"] - rows, self.info["n_tokens"])
        else:
            pos = torch.tensor([ctx.start_pos])
        last = ((pos + 1) // ratio - 1).div(block, rounding_mode="floor")
        scores = scores.masked_fill(torch.arange(scores.size(-1)) == last.unsqueeze(-1), torch.inf)
        return _set_metrics(*_set_rows(gold_b, own_b, scores))

    def missing(self) -> list[dict]:
        """The golden points of the files read that REF never fired."""
        return [
            {"phase": phase, "layer": layer, "point": n}
            for (phase, layer), keys in self.reader.opened.items()
            for n in sorted(keys & self.names)
            if (phase, layer, n) not in self._seen
        ]


def _replay_available(info: dict, phase: str, step: int | None, layer: int) -> bool:
    d = info["path"] / "calls" / ("prefill" if phase == "prefill" else f"decode/{step:02d}") / f"L{layer:02d}"
    return d.is_dir()


def compare(
    model: Model,
    prompt: str | dict,
    mode: str,
    *,
    set: str | None = None,
    n_decode: int | None = None,
) -> dict:
    """Runs `model` on a golden prompt (the prefill, then n_decode decode steps fed with the golden ids; default all
    of the set's) in `mode` (MODES) and returns the JSON report. Every golden point is compared with REF's own value
    before any forcing. evaluate() sets `bound` and `failures`; the first failure also carries the numbers of its
    layer and, when the set has call records there, replay_calls."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    info = _prompt(prompt, set)
    names = frozenset(info["points"])
    steps = info["n_decode"] if n_decode is None else n_decode
    if not 0 <= steps <= info["n_decode"]:
        raise ValueError(f"n_decode must be in 0..{info['n_decode']}, not {n_decode}")
    reader = _Reader(info)
    forced = {"free": frozenset(), "forced": frozenset(FORCED), "chain": names}.get(mode, frozenset(FORCED))
    comparer = _Comparer(model, info, reader, names, forced)
    # the scores the top-k choices rank, for the tie rule (frozenset: the parameter `set` hides the builtin)
    tie_inputs = frozenset(("router.scores",) if "router.picks" in names else ()) | frozenset(
        ("indexer.score",) if names & {"attn.topk", "indexer.candidates"} else ()
    )
    handles, forcing = [model.add_hook(comparer.hook, names | {"logits"})], None
    try:
        if mode == "forced":
            forcing = TeacherForcing(model, info, FORCED, reader=reader)
        elif mode == "per-layer":
            forcing = TeacherForcing(model, info, FORCED, inputs=True, reader=reader)
        elif mode == "chain":
            forcing = TeacherForcing(model, info, names, reader=reader)
        if tie_inputs:
            handles.append(model.add_hook(comparer.tail, tie_inputs))
        with resources.sample() as usage:
            model.prefill(torch.tensor([info["ids"]]), logits=info["logits_rows"] or "all")
            for k in range(steps):
                model.decode(torch.tensor([[info["decode"][k]]]))
    finally:
        for h in handles:
            h.remove()
        if forcing is not None:
            forcing.close()
    kls = comparer.kl
    report = {
        "run": {
            "prompt": info["name"],
            "set": info["set"],
            "mode": mode,
            "n_tokens": info["n_tokens"],
            "n_decode": steps,
            "last_n": info["last_n"],
            "logits_rows": info["logits_rows"],
            "points": sorted(names),
        },
        "commit": dump.commit(),
        "torch": torch.__version__,
        "rounding": dump.rounding_name(model.rounding),
        "wall_s": usage.wall_s,
        "peak_rss_anon": usage.peak_rss_anon,
        "summary": {
            "positions": len(kls),
            "mean_kl": sum(kls) / len(kls) if kls else None,
            "max_kl": max(kls, default=None),
            "top1": sum(comparer.top1) / len(kls) if kls else None,
        },
        "positions": {"kl": kls, "top1": comparer.top1},
        "points": comparer.points,
        "sets": _sets_summary(comparer.points),
        "missing": comparer.missing(),
    }
    evaluate(report)
    if report["failures"]:
        first = report["failures"][0]
        if first.get("layer") is not None and _replay_available(info, first["phase"], first["step"], first["layer"]):
            first["calls"] = replay_calls(info, first["phase"], first["layer"], first["step"])
    return report


def _sets_summary(points: dict) -> dict:
    """sets[point][layer]: rows, unequal and untied summed over the phases and steps."""
    out: dict[str, dict[str, dict]] = {}
    for layers in points.values():
        for layer, pts in layers.items():
            for name in SET_POINTS:
                if name in pts:
                    acc = out.setdefault(name, {}).setdefault(layer, {"rows": 0, "unequal": 0, "untied": 0})
                    for k in ("rows", "unequal", "untied"):
                        acc[k] += pts[name][k]
                    if "gap" in pts[name]:
                        acc["gap"] = max(acc.get("gap", 0.0), pts[name]["gap"])
    return out


def _order(layers: dict) -> list[tuple[str, str]]:
    """(layer key, point) in model order: ids and embed, the layers in order, then the head's points."""
    top = layers.get("top", {})
    first = [("top", n) for n in top if n in ("ids", "embed")]
    middle = [(k, n) for k in sorted((k for k in layers if k != "top"), key=int) for n in layers[k]]
    return first + middle + [("top", n) for n in top if n not in ("ids", "embed")]


def evaluate(report: dict) -> dict:
    """Sets the report's `bound` (bound(run) as a dict, None for a run that is reported only) and `failures`
    (failures(report)) from this module's bounds; returns the report."""
    limits = bound(report["run"])
    report["bound"] = None if limits is None else dataclasses.asdict(limits)
    report["failures"] = failures(report)
    return report


def failures(report: dict) -> list[dict]:
    """Every (phase, step, layer, point) over the bound of the report's (set kind, mode), in model order, then the
    golden points REF never fired and the KL and top-1 bounds; [] for a run that is reported only. The first point
    failure carries `at_layer`, the numbers of every point at its layer."""
    limits = bound(report["run"])
    if limits is None:
        return []
    out = []
    at = dict(limits.rel_l2_at)
    for phase, layers in report["points"].items() if limits.points else ():
        step = None if phase == "prefill" else int(phase.split("/")[1])
        for layer, name in _order(layers):
            m = layers[layer][name]
            found = []
            if "rel_l2" in m and (limit := at.get(name, limits.rel_l2)) is not None:
                if not m["nonfinite_equal"]:
                    found.append(("nonfinite_equal", False, True))
                if not m["rel_l2"] <= limit:
                    found.append(("rel_l2", m["rel_l2"], limit))
            elif "differing" in m and limits.equal and m["differing"] > 0:
                found.append(("differing", m["differing"], 0))
            elif "untied" in m and limits.sets and m["untied"] > 0:
                found.append(("untied", m["untied"], 0))
            for metric, value, limit in found:
                f = {"phase": phase.split("/")[0], "step": step, "layer": None if layer == "top" else int(layer)}
                out.append(f | {"point": name, "metric": metric, "value": value, "bound": limit})
                if len(out) == 1:
                    out[0]["at_layer"] = layers[layer]
    if limits.points:
        for miss in report["missing"]:
            layer = None if miss["layer"] == "top" else int(miss["layer"])
            phase, _, step = miss["phase"].partition("/")
            out.append(
                {"phase": phase, "step": int(step) if step else None, "layer": layer, "point": miss["point"]}
                | {"metric": "missing", "value": True, "bound": False}
            )
    summary = report["summary"]
    if limits.mean_kl is not None and not summary["mean_kl"] <= limits.mean_kl:
        out.append({"metric": "mean_kl", "value": summary["mean_kl"], "bound": limits.mean_kl})
    if limits.top1 is not None and not summary["top1"] >= limits.top1:
        out.append({"metric": "top1", "value": summary["top1"], "bound": limits.top1})
    return out


# --- kernel-call records

_OUTPUT = ("out", "after.")


def _raw(checkpoint: Path, names: Iterable[str]) -> dict[str, torch.Tensor]:
    """Checkpoint tensors as stored, as model.py's state dict holds them (convert.py): Routed Expert I8 viewed as
    FP4 pairs."""
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for name in names:
        with safe_open(str(checkpoint / index[name]), framework="pt") as f:
            t = f.get_tensor(name)
        out[name] = t.view(torch.float4_e2m1fn_x2) if ".experts." in name and t.dtype == torch.int8 else t
    return out


def replay_calls(
    prompt: str | dict, phase: str, layer: int, step: int | None = None, set: str | None = None
) -> list[dict]:
    """Reruns each kernel-call record of one layer through ttiom.ref.kernels: the recorded inputs, plus the weights
    the record names, read raw from the set's checkpoint (the small set's checkpoint/, else $TTIOM_CHECKPOINT_DIR).
    Returns per call `call`, `kernel`, `module` and per output `elements`, `identical` and, for bf16 and fp32
    outputs, `rel_l2`; REF against the record."""
    from ttiom.ref import kernels

    info = _prompt(prompt, set)
    d = info["path"] / "calls" / ("prefill" if phase == "prefill" else f"decode/{step:02d}") / f"L{layer:02d}"
    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no kernel-call records in {d}")
    checkpoint = info["checkpoint"] or paths.checkpoint_dir()
    out = []
    for path in files:
        tensors, meta = read(path)
        kernel, args = meta["kernel"], json.loads(meta["args"])
        args.pop("group", None)  # sparse_attn's 16-head grouping, an adaptation that changes no value
        args = {
            k: getattr(torch, v.removeprefix("torch.")) if str(v).startswith("torch.") else v for k, v in args.items()
        }
        weights = json.loads(meta["weights"])
        raw = _raw(checkpoint, weights.values())
        inputs = {k.removeprefix("before."): v.clone() for k, v in tensors.items() if not k.startswith(_OUTPUT)}
        inputs |= {param: raw[name] for param, name in weights.items()}
        got = getattr(kernels, kernel)(**inputs, **args)
        if isinstance(got, torch.Tensor):
            got = (got,)
        recorded = sorted(k for k in tensors if k.startswith(_OUTPUT))
        if args.get("inplace"):
            pairs = {"after.x": got[0]}
        elif len(got) == 1:
            pairs = {"out": got[0]}
        else:
            pairs = {f"out.{i}": t for i, t in enumerate(got)}
        if sorted(pairs) != recorded:
            raise ValueError(f"{path}: outputs {recorded}, REF's {sorted(pairs)}")
        outputs = {}
        for name, ref in pairs.items():
            gold = tensors[name]
            m = {"elements": gold.numel(), "identical": identical_fraction(ref, gold)}
            if gold.dtype in (torch.bfloat16, torch.float32):
                m["rel_l2"] = rel_l2(ref, gold)
            outputs[name] = m
        out.append({"call": meta["call"], "kernel": kernel, "module": meta["module"], "outputs": outputs})
    return out
