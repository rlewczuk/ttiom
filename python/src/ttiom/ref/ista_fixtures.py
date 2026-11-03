# SPDX-License-Identifier: Apache-2.0
# write_kld_base ports llama.cpp tools/perplexity/perplexity.cpp's log_softmax (L79-107) and the KL base file header
#   (L466-524), and parse_kld reads its summary (L1897-1926), at llama.cpp commit 8642541b, MIT.
#   See THIRD_PARTY_NOTICES.md.
"""REF-ISTA's fixtures and command: `ista-experts` (the Host Variant expert FFNs on the golden MoE rows), `ista-rows`
(REF-ISTA's rows over the Teacher ids, with llama.cpp KL base files), and `ttiom-ref ista-crosscheck`.

The fixtures are registered on import; ttiom.ref.fixtures.MODULES names this module.
"""

import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ttiom import paths
from ttiom.quality import ids as quality_ids
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows, rows_from_logits, write_rows
from ttiom.ref import dump, fixtures, golden, ista, resources
from ttiom.ref.model import Model, Rounding
from ttiom.ref.weights import ModelArgs, config

# expert FFNs


Expert = Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def expert_ffn(x: torch.Tensor, picks: torch.Tensor, weights: torch.Tensor, expert: Expert, limit: float) -> dict:
    """The Routed Expert FFNs of rows x [T, D] at their picks and gate weights [T, k], in fp32, plain and with x and h
    rounded through Q8_K before each projection (`*_q8k`, as ggml): gate_pre, up_pre, h [T, k, I], out [T, k, D] and
    routed [T, D], the sum of out from +0 in ascending expert id. expert(e) gives (w1, w2, w3); each picked expert is
    asked for once, in ascending id. h = weight * silu(min(gate, limit)) * clamp(up, ±limit), as model.py L852-861."""
    t, k = picks.shape
    inputs = {"": x.float(), "_q8k": ista.q8_k(x.float())}
    res: dict[str, torch.Tensor] = {}
    for e in sorted(set(picks.flatten().tolist())):
        rows, slots = torch.where(picks == e)
        w1, w2, w3 = (w.float() for w in expert(e))
        if not res:
            for s in inputs:
                res |= {f"{n}{s}": torch.zeros(t, k, w1.shape[0]) for n in ("gate_pre", "up_pre", "h")}
                res[f"out{s}"] = torch.zeros(t, k, w2.shape[0])
                res[f"routed{s}"] = torch.zeros(t, w2.shape[0])
        for s, xin in inputs.items():
            gate, up = xin[rows] @ w1.T, xin[rows] @ w3.T
            h = F.silu(torch.clamp(gate, max=limit)) * torch.clamp(up, min=-limit, max=limit)
            h = weights[rows, slots, None].float() * h
            out = (h if s == "" else ista.q8_k(h)) @ w2.T
            res[f"gate_pre{s}"][rows, slots] = gate
            res[f"up_pre{s}"][rows, slots] = up
            res[f"h{s}"][rows, slots] = h
            res[f"out{s}"][rows, slots] = out
            res[f"routed{s}"][rows] += out  # a row picks e at most once; ids ascend, as MoE.forward L902
        del w1, w2, w3
    return res


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """‖a − b‖ / ‖b‖ in float64."""
    return float((a.double() - b.double()).norm() / b.double().norm())


# ista-experts

FAST_LAYERS = (0, 17, 23, 25)  # every expert type in each role it has in the build (spec § Host Variant dumps)
N_DECODE = 4
C1_ROWS = 512
FULL_KEYS = ("x", "picks", "weights", "routed", "routed_q8k")
_ROLES = {"w1": "gate", "w2": "down", "w3": "up"}


def row_sets(prompt_tokens: int, full: bool) -> list[dict]:
    """Spec § Host Variant dumps' rows, in order: s2's prefill and decode steps, then (not in full) c1's first 512
    prefill rows."""
    rows = [{"prompt": "s2", "phase": "prefill", "step": None, "first": 0, "n": prompt_tokens}]
    rows += [{"prompt": "s2", "phase": "decode", "step": k, "first": 0, "n": 1} for k in range(N_DECODE)]
    if not full:
        rows.append({"prompt": "c1", "phase": "prefill", "step": None, "first": 0, "n": C1_ROWS})
    return rows


def golden_rows(layer: int, sets: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The golden ffn.x (bf16), router.picks (as i32) and router.weights of `sets`, concatenated."""
    xs, ps, ws = [], [], []
    for s in sets:
        d = golden.load(s["prompt"], s["phase"], layer, s["step"])
        cut = slice(s["first"], s["first"] + s["n"])
        xs.append(d["ffn.x"][cut])
        ps.append(d["router.picks"][cut].to(torch.int32))
        ws.append(d["router.weights"][cut])
        del d
    return torch.cat(xs), torch.cat(ps), torch.cat(ws)


def golden_files(prompts: dict[str, int], n_layers: int) -> list[str]:
    """The refdata-relative paths of the golden layer files the dumps read."""
    out = []
    for prompt, n_decode in prompts.items():
        base = f"model/real/{prompt}"
        for step in [None, *range(n_decode)]:
            d = f"{base}/prefill" if step is None else f"{base}/decode/{step:02d}"
            out += [f"{d}/L{layer:02d}.safetensors" for layer in range(n_layers)]
    return out


def _sums(rels: list[str]) -> list[str]:
    """The refdata SHA256SUMS lines of these files; ValueError if one is missing."""
    lines = {}
    for line in (golden.refdata_dir() / "SHA256SUMS").read_text().splitlines():
        sha, rel = line.split(None, 1)
        lines[rel] = line
    missing = [r for r in rels if r not in lines]
    if missing:
        raise ValueError(f"refdata SHA256SUMS lacks {missing[0]} and {len(missing) - 1} more")
    return [lines[r] for r in rels]


def ista_files() -> list[dict]:
    """Each GGUF file's name, size and the sha256 of its header (up to the tensor data)."""
    root = paths.ista_dir()
    out = []
    for name in (*ista.shard_files("IQ2_XS"), ista.ENGRAM_FILE):
        path = root / name
        n = ista.data_offset(path)
        with open(path, "rb") as f:
            header = hashlib.sha256(f.read(n)).hexdigest()
        out.append({"name": name, "size": path.stat().st_size, "header_sha256": header})
    return out


def _marking_missing(inputs: Callable[[], dict]) -> Callable[[], dict]:
    """inputs(), or {"missing": why} when an input is absent: the registry evaluates every fixture's inputs, so an
    absent ISTA file, golden line or Teacher must not break `ttiom-ref fixtures --only rounding`; the build fails
    with the reason instead."""

    def evaluate() -> dict:
        try:
            return inputs()
        except (OSError, ValueError, paths.PathNotSet) as e:
            return {"missing": str(e)}

    return evaluate


def _experts_inputs() -> dict:
    return {
        "ista": ista_files(),
        "build": "IQ2_XS",
        "fast_layers": list(FAST_LAYERS),
        "rows": {"s2_decode": N_DECODE, "c1": C1_ROWS},
        "golden": _sums(golden_files({"s2": N_DECODE, "c1": 0}, config().n_layers)),
    }


def _require_inputs(ctx: fixtures.Context) -> None:
    if "missing" in ctx.inputs:
        raise ValueError(f"{ctx.name}: {ctx.inputs['missing']}")


def _matrix_info(source: ista.IstaSource, layer: int) -> dict:
    out = {}
    for w, role in _ROLES.items():
        gname, _ = ista.gguf_name(f"layers.{layer}.ffn.experts.0.{w}.weight")
        t = source.index[gname]
        out[role] = {"tensor": gname, "type": t.type.name, "file": t.file.name}
    return out


def _metadata(build: str, layer: int, sets: list[dict], matrices: dict) -> dict[str, str]:
    return {"build": build, "layer": str(layer), "rows": json.dumps(sets), "matrices": json.dumps(matrices)}


def build_experts(ctx: fixtures.Context) -> dict:
    """ista-experts: per layer, the FFNs of the golden rows with every picked ISTA expert, dequantized once; FAST_LAYERS
    in L{ll}.safetensors with every key, every layer in full/L{ll}.safetensors with FULL_KEYS on s2's rows."""
    _require_inputs(ctx)
    source = ista.IstaSource()
    args: ModelArgs = source.config()
    n_s2 = golden.golden_prompt("s2")["n_tokens"]
    layers = {}
    for layer in range(args.n_layers):
        fast = layer in FAST_LAYERS
        sets = row_sets(n_s2, full=not fast)
        x, picks, weights = golden_rows(layer, sets)
        res = expert_ffn(x, picks, weights, lambda e, layer=layer: source.expert(layer, e), args.swiglu_limit)
        res |= {"x": x, "picks": picks, "weights": weights}
        matrices = _matrix_info(source, layer)
        n_full = sum(s["n"] for s in row_sets(n_s2, full=True))
        full = {k: res[k][:n_full] for k in FULL_KEYS}  # s2's rows come first
        dump.write(
            ctx.out / "full" / f"L{layer:02d}.safetensors",
            full,
            _metadata(source.build, layer, row_sets(n_s2, full=True), matrices),
        )
        if fast:
            dump.write(ctx.out / f"L{layer:02d}.safetensors", res, _metadata(source.build, layer, sets, matrices))
        layers[str(layer)] = {
            "types": {role: m["type"] for role, m in matrices.items()},
            "rows": int(x.shape[0]),
            "rel_l2_out_q8k": rel_l2(res["out_q8k"], res["out"]),
            "rel_l2_routed_q8k": rel_l2(res["routed_q8k"], res["routed"]),
        }
        del res, full
    return {"build": source.build, "fast_layers": list(FAST_LAYERS), "layers": layers}


fixtures.register("ista-experts", build_experts, _marking_missing(_experts_inputs), out="ref/ista/experts")


# the llama.cpp KL base file


def _encode_rows(logits: torch.Tensor) -> torch.Tensor:
    """perplexity.cpp's log_softmax encoding (L79-107) of logits [n, V], in float32 as the C: per row the floats
    scale and min_log_prob, then V u16 codes (and one u16 of padding for an odd V), as int16 [n, nv]."""
    x = logits.float()
    n, vocab = x.shape
    hi = x.amax(-1, keepdim=True)
    lo = torch.maximum(x.amin(-1, keepdim=True), hi - 16)
    sum_exp = torch.exp(x - hi).double().sum(-1, keepdim=True)  # expf per value, summed in double
    log_sum_exp = torch.log(sum_exp).float()
    min_log_prob = lo - hi - log_sum_exp
    scale = (hi - lo) / torch.tensor(65535.0)
    inv = torch.where(scale == 0, 0.0, torch.tensor(1.0) / torch.where(scale == 0, 1.0, scale))
    codes = torch.where(x > lo, torch.round(inv * (x - lo)), 0.0).to(torch.int32)  # nearest_int: half to even
    nv = 2 * ((vocab + 1) // 2) + 4
    out = torch.zeros(n, nv, dtype=torch.int16)
    out[:, :4] = torch.cat([scale, min_log_prob], -1).view(torch.int16)
    out[:, 4 : 4 + vocab] = codes.to(torch.int16)  # u16 codes ≤ 65535, stored as their bits
    return out


def write_kld_base(path, segments: list[list[int]], logits: torch.Tensor) -> None:
    """A llama-perplexity --kl-divergence-base file (perplexity.cpp L466-524) for chunks = segments of one length
    n_ctx and their logits [n_chunk, n_ctx, V]: "_logits_", u32 n_ctx, i32 n_vocab, i32 n_chunk, i32 tokens, then per
    chunk the encoded rows of positions n_ctx/2 … n_ctx-2, which llama-perplexity scores. Written as .tmp, renamed."""
    n_ctx = len(segments[0])
    if any(len(s) != n_ctx for s in segments):
        raise ValueError("the KL base file needs segments of one length")
    n_chunk, _, vocab = logits.shape
    if tuple(logits.shape[:2]) != (len(segments), n_ctx):
        raise ValueError(f"logits {tuple(logits.shape)} do not fit {len(segments)} segments of {n_ctx}")
    first = n_ctx // 2
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b"_logits_")
        f.write(np.array([n_ctx], np.uint32).tobytes())
        f.write(np.array([vocab, n_chunk], np.int32).tobytes())
        f.write(np.array([t for s in segments for t in s], np.int32).tobytes())
        for c in range(n_chunk):
            f.write(_encode_rows(logits[c, first : n_ctx - 1]).numpy().tobytes())
    os.replace(tmp, path)


# ista-rows

IDS_FILE = quality_ids.TEXTS_DIR / "set.ids.json"


def _progress(label: str) -> Callable:
    start = time.monotonic()

    def hook(ctx, name, value):
        print(f"ttiom-ref: {label}: layer {ctx.layer} done, {time.monotonic() - start:.0f} s", file=sys.stderr)

    return hook


def rows_pass(source, segments: dict[str, list[int]], rounding: Rounding, kld_base) -> tuple[dict, resources.Usage]:
    """REF's rows of the segments from one batch prefill, as the Teacher is built, and the KL base file of the same
    logits; with the pass's wall time and peak RssAnon."""
    with resources.sample() as usage:
        model = Model(source, rounding=rounding)
        model.add_hook(_progress(f"rows {dump.rounding_name(rounding)}"), ["out"])
        logits = model.prefill(torch.tensor(list(segments.values())), logits="all")
        del model
        rows = {name: rows_from_logits(ids, logits[i]) for i, (name, ids) in enumerate(segments.items())}
        write_kld_base(kld_base, list(segments.values()), logits)
        del logits
    return rows, usage


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows_inputs() -> dict:
    return {
        "ista": ista_files(),
        "build": "IQ2_XS",
        "roundings": list(dump.ROUNDINGS),
        "set_ids_sha256": _sha256(IDS_FILE),
        "teacher_sha256": _sha256(paths.data_dir() / "teacher" / "teacher.tsv"),
    }


def build_rows(ctx: fixtures.Context) -> dict:
    """ista-rows: per rounding, rows-<r>.tsv (+ .seg.json) and kld-base-<r>.bin from one REF-ISTA pass over the
    Teacher ids; the manifest holds each pass's time, peak RssAnon and compare against teacher.tsv."""
    _require_inputs(ctx)
    segments = quality_ids.read_ids(IDS_FILE)
    teacher = read_rows(paths.data_dir() / "teacher" / "teacher.tsv")
    passes = {}
    for mode, rounding in dump.ROUNDINGS.items():
        rows, usage = rows_pass(ista.IstaSource(), segments, rounding, ctx.out / f"kld-base-{mode}.bin")
        out = ctx.out / f"rows-{mode}.tsv"
        write_rows(out, rows)
        del rows
        gc.collect()
        passes[mode] = {
            "wall_s": round(usage.wall_s, 1),
            "peak_rss_anon": usage.peak_rss_anon,
            "compare": compare(teacher, read_rows(out)),
        }
        a = passes[mode]["compare"]["all"]
        print(
            f"ttiom-ref: ista-rows {mode}: {usage.summary()}; KL {a['kl']:.5f}, top-1 {a['top1']:.4f}, "
            f"ppl {a['ppl']:.4f} (Teacher {a['ppl_ref']:.4f})",
            file=sys.stderr,
        )
    return {"build": "IQ2_XS", "passes": passes}


fixtures.register("ista-rows", build_rows, _marking_missing(_rows_inputs), out="ref/ista/rows")


# ista-crosscheck

LLAMA_TIMEOUT = 14400  # s; the cross-check takes about 1 h on the CPU
DEVICE_RUN = Path(__file__).resolve().parents[4] / "scripts" / "device-run"  # python/src/ttiom/ref/ in the checkout
_PATTERNS = {
    "ppl": r"^Mean PPL\(Q\)\s*:\s*(\S+)",
    "ppl_base": r"^Mean PPL\(base\)\s*:\s*(\S+)",
    "ln_ppl_ratio": r"^Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*(\S+)",
    "mean_kld": r"^Mean\s+KLD:\s*(\S+)",
    "same_top_p": r"^Same top p:\s*(\S+)\s*±",  # in %
}


def parse_kld(output: str) -> dict[str, float]:
    """The summary of llama-perplexity --kl-divergence (perplexity.cpp L1897-1982); ValueError when a line is
    missing. same_top_p as a fraction."""
    out = {}
    for key, pattern in _PATTERNS.items():
        m = re.search(pattern, output, re.M)
        if m is None:
            raise ValueError(f"llama-perplexity printed no {key} line")
        out[key] = float(m.group(1))
    out["same_top_p"] /= 100
    return out


def _base_header(path) -> tuple[int, int]:
    """(n_ctx, n_chunk) of a KL base file."""
    with open(path, "rb") as f:
        head = f.read(20)
    return int(np.frombuffer(head, np.uint32, 1, 8)[0]), int(np.frombuffer(head, np.int32, 1, 16)[0])


def crosscheck(llama: Path, model: Path, threads: int | None, rounding: str) -> int:
    """Runs llama-perplexity on `model` (shard 1 of ISTA's IQ2_XS in llama.cpp's layout, not TTIOM_ISTA_DIR's)
    against ista-rows' KL base file of `rounding`, CPU only under scripts/device-run --ram, and writes its entry of
    ista-rows' crosscheck.json. Exit 0, or 1 on any failure."""
    state = fixtures.REGISTRY.status("ista-rows")
    if state != "up-to-date":
        print(
            f"ttiom-ref: error: ista-rows is {state}; build it with ttiom-ref fixtures --only ista-rows",
            file=sys.stderr,
        )
        return 1
    rows = paths.data_dir() / fixtures.REGISTRY.fixtures["ista-rows"].out
    base = rows / f"kld-base-{rounding}.bin"
    n_ctx, n_chunk = _base_header(base)
    llama_cmd = [str(llama), "-m", str(model), "--kl-divergence-base", str(base), "--kl-divergence"]
    llama_cmd += ["-c", str(n_ctx), "-b", str(n_ctx), "-ngl", "0"] + ([] if threads is None else ["-t", str(threads)])
    command = [str(DEVICE_RUN), "--ram", "--timeout", str(LLAMA_TIMEOUT), "--", *llama_cmd]
    lines = []
    try:
        probe = subprocess.run([str(llama), "--version"], capture_output=True, text=True)
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                sys.stderr.write(line)
                lines.append(line)
    except OSError as e:
        print(f"ttiom-ref: error: cannot run llama-perplexity: {e}", file=sys.stderr)
        return 1
    version = next((ln for ln in (probe.stdout + probe.stderr).splitlines() if "commit" in ln), "unknown").strip()
    if proc.returncode != 0:
        print(f"ttiom-ref: error: llama-perplexity exited {proc.returncode}", file=sys.stderr)
        return 1
    try:
        result = parse_kld("".join(lines))
    except ValueError as e:
        print(f"ttiom-ref: error: {e}", file=sys.stderr)
        return 1
    manifest = json.loads((rows / "manifest.json").read_text())
    entry = {
        "positions": n_chunk * (n_ctx - 1 - n_ctx // 2),
        **result,
        "llama_version": version,
        "command": command,
        "ista_rows_inputs_hash": manifest["inputs_hash"],
    }
    path = rows / "crosscheck.json"
    entries = json.loads(path.read_text()) if path.exists() else {}
    entries[rounding] = entry
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, indent=2) + "\n")
    os.replace(tmp, path)
    print(
        f"{rounding}: {entry['positions']} positions, mean KLD {result['mean_kld']:.6f}, "
        f"same top {result['same_top_p']:.2%}, ln(PPL ratio) {result['ln_ppl_ratio']:.6f}"
    )
    return 0
