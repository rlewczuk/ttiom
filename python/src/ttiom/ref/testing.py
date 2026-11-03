# SPDX-License-Identifier: Apache-2.0
"""Test helpers shared by REF's tests: a small checkpoint in the original checkpoint's layout, and DeepSeek's own
model.py run on it as the port's oracle."""

import contextlib
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import json
import math
import sys
import types
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ttiom import paths
from ttiom.ref import kernels, quant, upstream
from ttiom.ref import points as _points
from ttiom.ref.weights import ModelArgs, checkpoint_layout

_TORCH = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "I8": torch.int8,
    "F8_E8M0": torch.float8_e8m0fnu,
}
_NORM_LIKE = (
    "norm.weight",
    "engram.q_weight",
    "engram.k_weight",
)  # RMSNorm-style per-channel weights (ones in model.py)
_FP8_CODE_STD = 16.0  # FP8 codes encode N(0, 16^2): well inside E4M3's +-448
_FP4_CODE_STD = math.sqrt(sum(v * v for v in (0.5, 1, 1.5, 2, 3, 4, 6)) / 8)  # uniform random E2M1 codes


def _quantiles(n: int) -> torch.Tensor:
    """n equiprobable standard normal quantiles, float64."""
    return torch.special.ndtri((torch.arange(n, dtype=torch.float64) + 0.5) / n)


_NORMAL_U16 = _quantiles(1 << 16)
_FP8_CODES = (_quantiles(256) * _FP8_CODE_STD).to(torch.float8_e4m3fn).view(torch.uint8).numpy()


class _Writer:
    def __init__(self, seed: int):
        self.rng = np.random.Generator(np.random.PCG64(seed))

    def bytes(self, n: int, dtype=np.uint8) -> np.ndarray:
        return np.frombuffer(bytearray(self.rng.bytes(n * np.dtype(dtype).itemsize)), dtype=dtype)

    def normal(self, shape, std: float, dtype: torch.dtype) -> torch.Tensor:
        """Equiprobable normal values via a 65,536-entry table: one random u16 per value, no per-value math."""
        table = (_NORMAL_U16 * std).to(dtype)
        bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
        lookup = table.view(bits).numpy()[self.bytes(math.prod(shape), np.uint16)]
        return torch.from_numpy(lookup.reshape(shape)).view(dtype)

    def uniform(self, shape, center: float, dtype: torch.dtype) -> torch.Tensor:
        return torch.from_numpy(self.rng.uniform(center - 0.1, center + 0.1, shape)).to(dtype)

    def scales(self, shape, code_std: float, fan_in: int) -> torch.Tensor:
        """E8M0 exponents e0 and e0 + 1 in a checkerboard, with e0 putting the dequantized std near fan_in^-0.5."""
        # mean square of the scales is 2.5 * 4^e0
        e0 = round(math.log2(fan_in**-0.5 / (code_std * math.sqrt(2.5))))
        rows, cols = np.indices(shape)
        return torch.from_numpy((127 + e0 + (rows + cols) % 2).astype(np.uint8)).view(torch.float8_e8m0fnu)

    def tensors(self, name: str, dtype: str, shape: tuple[int, ...], layout) -> dict[str, torch.Tensor]:
        """`name` and, for a quantized weight, its `.scale`."""
        if dtype in ("BF16", "F32"):
            t = _TORCH[dtype]
            if name.endswith(_NORM_LIKE):
                return {name: self.uniform(shape, 1.0, t)}
            if len(shape) == 1:
                return {name: self.uniform(shape, 0.0, t)}
            return {name: self.normal(shape, shape[-1] ** -0.5, t)}
        stem = name.removesuffix(".weight")
        scale_shape = layout[f"{stem}.scale"][1]
        if dtype == "I8":
            fan_in = shape[-1] * 2
            weight = torch.from_numpy(self.bytes(math.prod(shape)).reshape(shape)).view(torch.int8)
            return {name: weight, f"{stem}.scale": self.scales(scale_shape, _FP4_CODE_STD, fan_in)}
        codes = _FP8_CODES[self.bytes(math.prod(shape))].reshape(shape)
        weight = torch.from_numpy(codes).view(torch.float8_e4m3fn)
        return {name: weight, f"{stem}.scale": self.scales(scale_shape, _FP8_CODE_STD, shape[-1])}


def _group(name: str) -> tuple[int, int]:
    """The shard order: embedding, layers, head and norm, Engram layers."""
    parts = name.split(".")
    if parts[0] != "layers":
        return (0, 0) if name == "embed.weight" else (2, 0)
    return (3, int(parts[1])) if parts[2] == "engram" else (1, int(parts[1]))


def write_checkpoint(dir: Path | str, args: ModelArgs, seed: int) -> Path:
    """Write a checkpoint with checkpoint_layout(args)'s tensors and random, deterministic, sane values into `dir`:
    the shards, model.safetensors.index.json and inference/config.json. Returns `dir`."""
    root = Path(dir)
    layout = checkpoint_layout(args)
    for name, (dtype, shape) in layout.items():
        if dtype == "F8_E4M3" and not name.endswith("engram.embed.weight") and any(d % 32 for d in shape):
            raise ValueError(f"{name}: shape {shape} is not whole 32x32 blocks")
    groups = sorted({_group(name) for name in layout})
    n = len(groups)
    shard_names = {g: f"model-{i:05d}-of-{n:05d}.safetensors" for i, g in enumerate(groups, start=1)}
    writer = _Writer(seed)
    root.mkdir(parents=True, exist_ok=True)
    weight_map, total = {}, 0
    for g in groups:
        shard: dict[str, torch.Tensor] = {}
        for name, (dtype, shape) in layout.items():
            if _group(name) == g and not name.endswith(".scale"):
                shard |= writer.tensors(name, dtype, shape, layout)
        save_file(shard, root / shard_names[g])
        weight_map |= {name: shard_names[g] for name in shard}
        total += sum(t.nbytes for t in shard.values())
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (root / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (root / "inference").mkdir(exist_ok=True)
    (root / "inference" / "config.json").write_text(json.dumps(dataclasses.asdict(args), indent=2))
    return root


def _gguf_array(t: torch.Tensor, qtype) -> np.ndarray:
    """t in GGUF type qtype, as the array GGUFWriter.add_tensor takes with raw_dtype=qtype: model order, outer
    first; quantized types as their bytes."""
    from gguf import GGMLQuantizationType as Q
    from gguf import quants

    if qtype == Q.BF16:
        return t.bfloat16().view(torch.int16).numpy().view(np.uint8).reshape(*t.shape[:-1], -1)
    x = t.float().numpy()
    return x if qtype == Q.F32 else quants.quantize(x, qtype)


def write_ista_gguf(dir: Path | str, source, types, build: str = "IQ2_XS") -> Path:
    """A small GGUF set in ISTA's layout from `source` (a CheckpointSource): the 4 shards of `build` and the Engram
    file, through the inverse of ista.NAME_MAP. types(name, checkpoint dtype) gives each tensor's GGUF type (F32, BF16
    or Q8_0: gguf-py cannot quantize the IQ types). Routed Experts are stacked per layer and go into shards 1-3 by
    layer, the dense tensors into shard 4. Returns `dir`."""
    from gguf import GGUFWriter

    from ttiom.ref import ista
    from ttiom.ref.weights import checkpoint_dtype

    root = Path(dir)
    root.mkdir(parents=True, exist_ok=True)
    args = source.config()
    files = [*ista.shard_files(build), ista.ENGRAM_FILE]
    tensors: list[list[tuple[str, np.ndarray, object]]] = [[] for _ in files]

    def add(slot: int, name: str, t: torch.Tensor, gguf_shape: tuple[int, ...] | None = None):
        qtype = types(name, checkpoint_dtype(name))
        if gguf_shape is not None:
            t = t.reshape(gguf_shape)
        tensors[slot].append((ista.gguf_name(name)[0], _gguf_array(t, qtype), qtype))

    for name in checkpoint_layout(dataclasses.replace(args, engram_layer_ids=(), engram_num_embeddings=())):
        if name.endswith((".scale", "bias_vl")) or ".experts." in name:
            continue
        t = source.tensor(name)
        shape = None
        if name.endswith("attn.wo_a.weight"):
            shape = (args.o_groups, t.shape[0] // args.o_groups, t.shape[1])
        add(3, name, t, shape)
    for layer in range(args.n_layers):
        experts = [source.expert(layer, e) for e in range(args.n_routed_experts)]
        for i, w in enumerate(("w1", "w2", "w3")):
            add(layer % 3, f"layers.{layer}.ffn.experts.0.{w}.weight", torch.stack([x[i] for x in experts]))
    for layer, n_rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        for k in ("wkv.weight", "q_weight", "k_weight"):
            add(3, f"layers.{layer}.engram.{k}", source.tensor(f"layers.{layer}.engram.{k}"))
        add(4, f"layers.{layer}.engram.embed.weight", source.engram_rows(layer, torch.arange(n_rows)))
    for f, entries in zip(files, tensors, strict=True):
        writer = GGUFWriter(root / f, "deepseek41")
        for gname, array, qtype in entries:
            writer.add_tensor(gname, array, raw_dtype=qtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    return root


_MIX = ("pre", "post", "comb")

_MODEL_PY: types.ModuleType | None = None


def _model_py() -> types.ModuleType:
    """$TTIOM_CHECKPOINT_DIR/inference/model.py, imported once per process with ttiom.ref.kernels as `kernel` and a
    stub PIL when Pillow is missing."""
    global _MODEL_PY
    if _MODEL_PY is None:
        sys.modules["kernel"] = kernels
        if importlib.util.find_spec("PIL") is None:
            pil = types.ModuleType("PIL")
            for sub in ("Image", "ImageOps"):
                module = types.ModuleType(f"PIL.{sub}")
                setattr(pil, sub, module)
                sys.modules[f"PIL.{sub}"] = module
            sys.modules["PIL"] = pil
        _MODEL_PY = _import_inference("model")
    return _MODEL_PY


def _import_inference(name: str) -> types.ModuleType:
    """A module of $TTIOM_CHECKPOINT_DIR/inference/, with that directory on sys.path."""
    inference = str(paths.checkpoint_dir() / "inference")
    if inference not in sys.path:
        sys.path.insert(0, inference)
    return importlib.import_module(name)


def deepseek_engram() -> types.ModuleType:
    """$TTIOM_CHECKPOINT_DIR/inference/engram.py, which needs only numpy, sympy and tokenizers."""
    upstream.verify("inference/engram.py")
    return _import_inference("engram")


# The points of ttiom.ref.points that DeepSeekReference.points records, with their model.py site (CK
# inference/model.py lines): a module boundary, a `kernel` call or a call of a module-level function. GOLDEN-MODEL's
# ttiom_golden.capture records the same sites through Recorder, so there is one table.
SITES: dict[str, str] = {
    "engram.in": "Engram.forward's x (L350)",
    "engram.hash": "engram.embed's input (L353)",
    "engram.rows": "engram.embed's output (L353)",
    "engram.kv": "engram.wkv's output (L353)",
    "engram.gate": "torch.sigmoid's output while Engram.forward runs, its one call (L362)",
    "in": "Block's input x (L1270)",
    "attn.pre_mix": "Block's input pre_mix (L1270)",
    **{f"attn.mix.{k}": f"output {i} of the Block's first hc_split_sinkhorn call (L957)" for i, k in enumerate(_MIX)},
    "attn.x": "Attention's input (L987)",
    "attn.qr": "attn.q_norm's output (L771)",
    "attn.q": "sparse_attn's q (L781)",
    "attn.kv": "act_quant's in-place 3-D tensor, after the call (L708)",
    "attn.latent": "attn.compressor's output (L748); None as [B, 0, head_dim]",
    "attn.compress_kv": "fp4_act_quant's in-place tensor of block 16 with E4M3 scales, after the call (L761); "
    "[B, 0, head_dim] when the compressor returned None and the call is skipped",
    "indexer.k": "fp4_act_quant's in-place 3-D tensor of block 32 in Indexer, after the call (L546); "
    "[B, 0, index_head_dim] when the compressor returned None and the call is skipped",
    "indexer.q": "fp4_act_quant's in-place 4-D tensor, after the call (L553)",
    "indexer.score": "select_candidate_blocks's logits as f32 (L571): at the candidate source only, since the other "
    "index sources have no call there",
    "indexer.candidates": "select_candidate_blocks's output (L571)",
    "attn.topk": "sparse_attn's topk_idxs (L781)",
    "attn.o": "act_quant's in-place 4-D tensor before the call, as [B, T, n_heads, head_dim] (L787)",
    "attn.o_a": "attn.wo_b's input, as [B, T, o_groups, o_lora_rank] (L790)",
    "attn.out": "Attention's output (L987)",
    **{f"ffn.mix.{k}": f"output {i} of the Block's second hc_split_sinkhorn call (L957)" for i, k in enumerate(_MIX)},
    "ffn.x": "MoE's input (L994)",
    "router.picks": "ffn.gate's indices, as [B, T, k] (L894)",
    "router.weights": "ffn.gate's weights, as [B, T, k] (L894)",
    "shared.out": "ffn.shared_experts's output, as [B, T, dim] (L905)",
    "routed.h": "each routed Expert's w2 input, at [row, slot] of its picks (L853)",
    "routed.each": "each routed Expert's output, at [row, slot] of its picks (L902)",
    "ffn.out": "MoE's output (L994)",
    "out": "Block's output[0] (L1270)",
    "cache.window": "attn.window_kv_cache[:B] after the Block, in the prefill (L711-715)",
    "cache.compress_kv": "attn.compress_kv_cache[:B, :T // ratio] after the Block, in the prefill (L762)",
    "cache.index_k": "attn.indexer.k_cache[:B, :T // ratio] after the Block, in the prefill (L547)",
    "cache.kv_state": "attn.compressor.kv_state[:B] after the Block, in the prefill (L471)",
    "cache.score_state": "attn.compressor.score_state[:B] after the Block, in the prefill (L472)",
    "ids": "Transformer's input_ids (L1245)",
    "embed": "embed's output (L1256)",
    "final.x": "norm's input (L1272)",
    "final.norm": "norm's output (L1272)",
    "logits": "head's output (L1272)",
    "argmax": "argmax(-1) of head's output, the first maximum (L1272)",
}

# The points without a site, with the reason.
NO_SITE: dict[str, str] = {
    "attn.stream": "hc_post's result inside Block.forward (L988): no module, kernel or module-level function boundary",
    "router.scores": "the scores inside Gate.forward (L813-818): no boundary",
    "routed.out": "y inside MoE.forward before the shared expert is added (L902-905): no boundary",
    "indexer.weights": "weights_proj's output lacks the scale L556 applies inline",
}


@contextlib.contextmanager
def _bf16_default():
    """generate.py L118's default dtype, restored afterwards."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def _state_dict(checkpoint_dir: Path, wanted: set[str]) -> dict[str, torch.Tensor]:
    """write_checkpoint's tensors mapped to model.py's state dict as convert.py does: wo_a dequantized to bf16
    (L157-173), Routed Expert I8 viewed as float4_e2m1fn_x2 (L181), keys model.py lacks dropped."""
    index = json.loads((checkpoint_dir / "model.safetensors.index.json").read_text())["weight_map"]
    stored: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index.values())):
        with safe_open(checkpoint_dir / shard, "pt") as f:
            stored |= {name: f.get_tensor(name) for name in f.keys()}
    out = {}
    for name, t in stored.items():
        if name.endswith("wo_a.weight"):
            scale = stored[name.removesuffix("weight") + "scale"]
            block = (t.size(0) // scale.size(0), t.size(1) // scale.size(1))
            t = quant.dequant_fp8(t, scale, block)
        elif ".experts." in name and t.dtype == torch.int8:
            t = t.view(torch.float4_e2m1fn_x2)
        if name in wanted:
            out[name] = t
    return out


Key = tuple[int, int | None, str]  # (start_pos, layer or None for top points, point)


class Recorder:
    """Clones the values of `names` at their model.py sites (SITES) into `out`, keyed (start_pos, layer, point). The
    module hooks are the reference's own; the function wrappers go onto the shared model module only while a call
    runs (`wrapped`).

    Shared with GOLDEN-MODEL's ttiom_golden.capture, which subclasses it on the GPU: `put` is the override point, and
    `model` is anything with model.py's Transformer attributes (`embed`, `layers`, `norm`, `head`) whose forward takes
    (input_ids, start_pos)."""

    _WRAPPED = ("act_quant", "fp4_act_quant", "sparse_attn", "hc_split_sinkhorn", "select_candidate_blocks")

    def __init__(self, model, args: ModelArgs, names: frozenset[str]):
        self.args, self.names = args, names
        self.out: dict[Key, torch.Tensor] = {}
        self.start_pos, self.layer, self.mixes = 0, None, 0
        self.bt: tuple[int, int] = (0, 0)  # the MoE's [B, T]
        self.picks: torch.Tensor | None = None
        self.rows: dict[str, torch.Tensor] = {}  # routed.h and routed.each, [B*T, k, ...]

        model.register_forward_pre_hook(self._call)
        model.embed.register_forward_hook(lambda m, a, out: self.put("embed", out, top=True))
        model.norm.register_forward_pre_hook(lambda m, a: self.put("final.x", a[0], top=True))
        model.norm.register_forward_hook(lambda m, a, out: self.put("final.norm", out, top=True))
        model.head.register_forward_hook(self._head)
        for block in model.layers:
            self._block(block)

    def put(self, name: str, value: torch.Tensor, top: bool = False) -> None:
        if name in self.names:
            self.out[self.start_pos, None if top else self.layer, name] = value.clone()

    def _call(self, module, args):
        ids, self.start_pos = args[0], args[1] if len(args) > 1 else 0
        self.put("ids", ids, top=True)

    def _head(self, module, args, logits):
        self.put("logits", logits, top=True)
        self.put("argmax", logits.argmax(dim=-1), top=True)

    def _block(self, block) -> None:
        def pre(module, args):
            self.layer, self.mixes = block.layer_id, 0
            self.put("in", args[0])
            self.put("attn.pre_mix", args[2])

        def post(module, args, out):
            self.put("out", out[0])
            if self.start_pos == 0:
                self._caches(block.attn, *out[0].shape[:2])

        block.register_forward_pre_hook(pre)
        block.register_forward_hook(post)
        if block.engram is not None:
            self._engram(block.engram)
        self._attention(block.attn)
        self._moe(block.ffn)

    def _engram(self, engram) -> None:
        """L350-365. The gate has no module site (L362 computes it inline), so torch.sigmoid is wrapped while
        Engram.forward runs, where its one call is the gate."""
        sigmoid = torch.sigmoid

        def gate(*args, **kwargs):
            out = sigmoid(*args, **kwargs)
            self.put("engram.gate", out)
            return out

        def forward(x, *args, original=engram.forward, **kwargs):
            self.layer = engram.layer_id  # Engram runs before its block's pre-hook
            self.put("engram.in", x)
            torch.sigmoid = gate
            try:
                return original(x, *args, **kwargs)
            finally:
                torch.sigmoid = sigmoid

        def rows(module, args, out):
            self.put("engram.hash", args[0])
            self.put("engram.rows", out)

        engram.forward = forward
        engram.embed.register_forward_hook(rows)
        engram.wkv.register_forward_hook(lambda m, a, out: self.put("engram.kv", out))

    def _attention(self, attn) -> None:
        args = self.args

        def latent(module, inputs, out):
            if out is not None:
                self.put("attn.latent", out)
                return
            # no group completed: model.py skips L546 and L761, where REF fires zero rows
            x = inputs[0]
            self.put("attn.latent", x.new_zeros(x.size(0), 0, args.head_dim))
            self.put("attn.compress_kv", x.new_zeros(x.size(0), 0, args.head_dim))
            if attn.indexer is not None and attn.indexer.owns_k:
                self.put("indexer.k", x.new_zeros(x.size(0), 0, args.index_head_dim))

        attn.register_forward_pre_hook(lambda m, a: self.put("attn.x", a[0]))
        attn.register_forward_hook(lambda m, a, out: self.put("attn.out", out))
        attn.q_norm.register_forward_hook(lambda m, a, out: self.put("attn.qr", out))
        attn.wo_b.register_forward_pre_hook(
            lambda m, a: self.put("attn.o_a", a[0].unflatten(-1, (args.o_groups, args.o_lora_rank)))
        )
        if attn.compressor is not None:
            attn.compressor.register_forward_hook(latent)

    def _moe(self, moe) -> None:
        def pre(module, args):
            self.bt = tuple(args[0].shape[:2])
            self.rows.clear()
            self.put("ffn.x", args[0])

        def gate(module, args, out):
            weights, self.picks = out
            self.put("router.weights", weights.view(*self.bt, -1))
            self.put("router.picks", self.picks.view(*self.bt, -1))

        def post(module, args, out):
            for name, value in self.rows.items():
                self.put(name, value.view(*self.bt, *value.shape[1:]))
            self.put("ffn.out", out)

        moe.register_forward_pre_hook(pre)
        moe.gate.register_forward_hook(gate)
        moe.register_forward_hook(post)
        moe.shared_experts.register_forward_hook(lambda m, a, out: self.put("shared.out", out.view(*self.bt, -1)))
        for e, expert in enumerate(moe.experts):
            if expert is not None:
                expert.w2.register_forward_pre_hook(lambda m, a, e=e: self._place("routed.h", e, a[0]))
                expert.register_forward_hook(lambda m, a, out, e=e: self._place("routed.each", e, out))

    def _place(self, name: str, expert: int, value: torch.Tensor) -> None:
        """An expert's rows of `name`, at [row, slot] of its picks: REF's pick order."""
        if name not in self.names:
            return
        if name not in self.rows:
            self.rows[name] = value.new_zeros(*self.picks.shape, *value.shape[1:])
        self.rows[name][torch.where(self.picks == expert)] = value

    def _caches(self, attn, bsz: int, seqlen: int) -> None:
        """The caches REF fires after the prefill's block: the slots it defines."""
        self.put("cache.window", attn.window_kv_cache[:bsz])
        if attn.is_kv_source:
            ctot = seqlen // attn.compress_ratio
            self.put("cache.compress_kv", attn.compress_kv_cache[:bsz, :ctot])
            if attn.indexer is not None and attn.indexer.owns_k:
                self.put("cache.index_k", attn.indexer.k_cache[:bsz, :ctot])
            if attn.compress_ratio > 1:
                self.put("cache.kv_state", attn.compressor.kv_state[:bsz])
                self.put("cache.score_state", attn.compressor.score_state[:bsz])

    @contextlib.contextmanager
    def wrapped(self, model_py: types.ModuleType):
        """The kernel and module-level function sites, wrapped on model_py and restored afterwards."""
        originals = {name: getattr(model_py, name) for name in self._WRAPPED}
        for name, fn in originals.items():
            setattr(model_py, name, getattr(self, f"_wrap_{name}")(fn))
        try:
            yield
        finally:
            for name, fn in originals.items():
                setattr(model_py, name, fn)

    def _wrap_act_quant(self, fn):
        """In place, 3-D is L708 (attn.kv), 4-D is L787 (attn.o); linear()'s calls are not in place."""
        signature = inspect.signature(fn)

        def act_quant(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            x, inplace = bound.arguments["x"], bound.arguments.get("inplace", False)
            if inplace and x.ndim == 4:
                self.put("attn.o", x.flatten(2).unflatten(-1, (-1, self.args.head_dim)))
            out = fn(*args, **kwargs)
            if inplace and x.ndim == 3:
                self.put("attn.kv", x)
            return out

        return act_quant

    def _wrap_fp4_act_quant(self, fn):
        """E4M3 scales is L761 (attn.compress_kv); otherwise 3-D is L546 (indexer.k), 4-D is L553 (indexer.q)."""
        signature = inspect.signature(fn)

        def fp4_act_quant(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            out = fn(*args, **kwargs)
            x = bound.arguments["x"]
            if bound.arguments["scale_dtype"] == torch.float8_e4m3fn:
                self.put("attn.compress_kv", x)
            else:
                self.put("indexer.k" if x.ndim == 3 else "indexer.q", x)
            return out

        return fp4_act_quant

    def _wrap_sparse_attn(self, fn):
        signature = inspect.signature(fn)

        def sparse_attn(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            self.put("attn.q", bound.arguments["q"])
            self.put("attn.topk", bound.arguments["topk_idxs"])
            return fn(*args, **kwargs)

        return sparse_attn

    def _wrap_hc_split_sinkhorn(self, fn):
        """The Block's first call mixes for attention, its second for the FFN."""

        def hc_split_sinkhorn(*args, **kwargs):
            out = fn(*args, **kwargs)
            part = "attn" if self.mixes == 0 else "ffn"
            self.mixes += 1
            for k, value in zip(_MIX, out, strict=True):
                self.put(f"{part}.mix.{k}", value)
            return out

        return hc_split_sinkhorn

    def _wrap_select_candidate_blocks(self, fn):
        def select_candidate_blocks(logits, *args, **kwargs):
            out = fn(logits, *args, **kwargs)
            self.put("indexer.score", logits.float())
            self.put("indexer.candidates", out)
            return out

        return select_candidate_blocks


class DeepSeekReference:
    """DeepSeek's model.py Transformer on a write_checkpoint directory, with full logits and each block's output
    stream. model.py keeps module globals, so at most one instance may live per process: drop it before building
    the next."""

    def __init__(self, checkpoint_dir: Path | str, args: ModelArgs, tokenizer=None):
        # every time, not only at the first import: _model_py() caches the module per process
        upstream.verify("inference/model.py", "inference/engram.py", "inference/kernel.py")
        model_py = _model_py()
        self.args = args
        self._recorder: Recorder | None = None
        fields = dataclasses.asdict(args) | {"temperature": 0}
        with _bf16_default():
            self.model = model_py.Transformer(model_py.ModelArgs(**fields), tokenizer)
        wanted = set(self.model.state_dict())
        # strict, and copied in: Linear.weight.scale aliases Linear.scale, so assign=True would break it. The copy
        # also upcasts the head and the ratio-2 compressor to fp32.
        self.model.load_state_dict(_state_dict(Path(checkpoint_dir), wanted), strict=True)
        head = self.model.head
        head.forward = functools.partial(type(head).forward, head, full_logits=True)
        self._outs: list[torch.Tensor] = []
        for layer in self.model.layers:
            layer.register_forward_hook(lambda module, inputs, output: self._outs.append(output[0]))

    def points(self, names: Iterable[str]) -> dict[Key, torch.Tensor]:
        """A dict that each later prefill and decode fills, in firing order, with clones of the named points (and
        groups) at their model.py sites, keyed (start_pos, layer or None, point). ValueError for a point without a
        site (NO_SITE) or an unknown name; RuntimeError on a second call."""
        wanted = _points.expand(names)
        for name in sorted(wanted & NO_SITE.keys()):
            raise ValueError(f"{name} has no model.py site: {NO_SITE[name]}")
        if self._recorder is not None:
            raise RuntimeError("points() records once per reference")
        self._recorder = Recorder(self.model, self.args, wanted)
        return self._recorder.out

    def _run(self, ids: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self._outs.clear()
        recording = contextlib.nullcontext() if self._recorder is None else self._recorder.wrapped(_model_py())
        with _bf16_default(), recording:
            _, logits, _ = self.model(ids, start_pos)
        return logits, list(self._outs)

    def prefill(self, ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """(fp32 logits [B, T, V], each block's output stream [B, T, hc_mult, dim])."""
        return self._run(ids, 0)

    def decode(self, ids: torch.Tensor, start_pos: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """(fp32 logits [B, 1, V], each block's output stream [B, 1, hc_mult, dim])."""
        return self._run(ids, start_pos)
