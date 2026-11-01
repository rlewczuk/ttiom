# SPDX-License-Identifier: Apache-2.0
# ModelArgs is copied from DeepSeek-V4.1-Flash-1017 inference/model.py L44-149, MIT,
#   sha256 e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d.
# See THIRD_PARTY_NOTICES.md.
"""REF's weights: the checkpoint's config, and sources that read tensors by their checkpoint names.

"Backbone" names here are every name of the checkpoint except `mtp.*`, `vision.*`, `aligner.*` and `image_*`;
Engram tensors included.
"""

import json
import mmap
import re
import struct
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import torch
from safetensors import safe_open

from ttiom import paths
from ttiom.ref import quant


@dataclass
class ModelArgs:
    """Field names are exactly the config JSON keys. The defaults are a small model that
    `python model.py` can run, not the released shapes -- though the scale-independent
    values (norm_eps, score_func, hc_*, engram_*) do match it."""

    # runtime limits rather than model shape: they size the KV caches
    max_batch_size: int = 4
    max_seq_len: int = 4096
    temperature: float = 1
    dtype: Literal["bf16", "fp8"] = "fp8"
    expert_dtype: Literal["fp4"] | None = "fp4"
    vocab_size: int = 129280
    dim: int = 1024
    moe_inter_dim: int = 1024
    n_layers: int = 5
    n_mtp_layers: int = 1  # extra draft layers appended after the backbone, indices n_layers..
    n_heads: int = 16
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    # attention: latent q/kv projections, plus a LoRA-factorised output projection over o_groups
    q_lora_rank: int = 256
    head_dim: int = 128
    rope_head_dim: int = 32
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 256
    # sparse attention: every layer attends over a sliding window, and may add compressed KV on top
    window_size: int = 128
    # one entry per layer, MTP layers included: 0 = sliding window only, r = KV compressed r-to-1
    compress_ratios: tuple[int, ...] = (0, 2, 2, 1, 1, 0)
    # layers sharing a ratio also share one compressed KV and one indexer, produced by the first
    kv_source_layers: tuple[int, ...] = (1, 3)
    index_source_layers: tuple[int, ...] = (1, 3)
    # rope, with YaRN extrapolation when original_seq_len > 0. Compressed KV rotates at its own
    # theta because one latent stands for compress_ratio tokens, so its positions are further apart.
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # the indexer: a small extra attention that scores compressed positions, so each query can keep
    # just `index_topk` of them. Names match DeepSeek-V3.2-Exp, where this mechanism first appeared.
    index_n_heads: int = 16
    index_head_dim: int = 64
    index_topk: int = 64
    # candidate pre-filtering: candidate_source_layer < 0 turns it off and the other two are unused
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    # hyper-connections: the residual stream is carried as hc_mult parallel copies
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # engram: n-gram hash lookups added into the residual stream at a few layers
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()  # unpadded table rows; each rank allocates ceil(rows / world_size)
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = 0  # bucket size each (n-gram size, head) starts searching primes from
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_id: int = 2  # token that fills n-gram slots with no history; matches training
    # size of the compressed tokenizer vocab; every hash multiplier is derived from it
    engram_compressed_vocab_size: int = 0
    # vision (VL); vision_n_layers == 0 disables the vision path
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 544 * 544
    vision_max_wh_ratio: int | None = None
    # raw id of <｜deepseek_image｜>; every position of an image span carries this id in input_ids
    image_token_id: int = 129264
    # dspark draft head. Only the forward pass is implemented here -- nothing calls forward_spec,
    # so these are read but the speculative-decoding loop itself is out of scope for this repo.
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0

    @property
    def vision_enabled(self) -> bool:
        return self.vision_n_layers > 0

    def get_moe_config(self, layer_id: int) -> tuple[int, int]:
        """Return the routed/activated expert counts for a given layer."""
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_n_activated_experts or self.n_activated_experts,
        )


def config(checkpoint_dir: Path | str | None = None) -> ModelArgs:
    """ModelArgs of `<checkpoint_dir>/inference/config.json` (default: $TTIOM_CHECKPOINT_DIR), as generate.py
    loads it but with the JSON lists as tuples."""
    root = Path(checkpoint_dir) if checkpoint_dir is not None else paths.checkpoint_dir()
    with open(root / "inference" / "config.json") as f:
        raw = json.load(f)
    return ModelArgs(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


def _ceil32(n: int) -> int:
    return -(-n // 32)


def checkpoint_layout(args: ModelArgs) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Every Backbone tensor of the original checkpoint for `args`: name -> (safetensors dtype, stored shape).

    Adapted from ds4's gguf-tools/deepseek41_quantize.py build_plan; module presence follows model.py
    (Attention, Compressor, Indexer.owns_k, MoE, Block, Engram)."""
    if args.dtype != "fp8" or args.expert_dtype != "fp4":
        raise ValueError(f"the original checkpoint is fp8 with fp4 experts, not {args.dtype}/{args.expert_dtype}")
    layout: dict[str, tuple[str, tuple[int, ...]]] = {}

    def bf16(name, *shape):
        layout[name] = ("BF16", shape)

    def f32(name, *shape):
        layout[name] = ("F32", shape)

    def fp8(stem, r, c):
        layout[f"{stem}.weight"] = ("F8_E4M3", (r, c))
        layout[f"{stem}.scale"] = ("F8_E8M0", (_ceil32(r), _ceil32(c)))

    def fp4(stem, r, c):
        if c % 32:
            raise ValueError(f"{stem}: FP4 needs whole 32-blocks along {c}")
        layout[f"{stem}.weight"] = ("I8", (r, c // 2))
        layout[f"{stem}.scale"] = ("F8_E8M0", (r, c // 32))

    d, inter, hc = args.dim, args.moe_inter_dim, args.hc_mult
    hd, q, o = args.head_dim, args.q_lora_rank, args.o_groups * args.o_lora_rank
    m = (2 + hc) * hc
    bf16("embed.weight", args.vocab_size, d)
    for layer, ratio in enumerate(args.compress_ratios[: args.n_layers]):
        p = f"layers.{layer}."
        bf16(p + "attn_norm.weight", d)
        bf16(p + "ffn_norm.weight", d)
        for part in ("attn", "ffn"):
            f32(p + f"hc_{part}_fn", m, hc * d)
            f32(p + f"hc_{part}_base", m)
            f32(p + f"hc_{part}_scale", 3)
        f32(p + "attn.attn_sink", args.n_heads)
        fp8(p + "attn.wq_a", q, d)
        fp8(p + "attn.wq_b", args.n_heads * hd, q)
        fp8(p + "attn.wkv", hd, d)
        fp8(p + "attn.wo_a", o, args.n_heads * hd // args.o_groups)
        fp8(p + "attn.wo_b", d, o)
        bf16(p + "attn.q_norm.weight", q)
        bf16(p + "attn.kv_norm.weight", hd)
        kv_source = layer in args.kv_source_layers
        if kv_source:
            bf16(p + "attn.compressor.wkv.weight", hd, d)
            bf16(p + "attn.compressor.norm.weight", hd)
            if ratio > 1:
                bf16(p + "attn.compressor.wgate.weight", hd, d)
        if layer in args.index_source_layers:
            fp8(p + "attn.indexer.wq_b", args.index_n_heads * args.index_head_dim, q)
            bf16(p + "attn.indexer.weights_proj.weight", args.index_n_heads, d)
            if kv_source:
                bf16(p + "attn.indexer.wk.weight", args.index_head_dim, hd)
                bf16(p + "attn.indexer.k_norm.weight", args.index_head_dim)
        e = args.n_routed_experts
        bf16(p + "ffn.gate.weight", e, d)
        f32(p + "ffn.gate.bias", e)
        f32(p + "ffn.gate.bias_vl", e)
        for w, (r, c) in (("w1", (inter, d)), ("w2", (d, inter)), ("w3", (inter, d))):
            fp8(p + f"ffn.shared_experts.{w}", r, c)
        for expert in range(e):
            for w, (r, c) in (("w1", (inter, d)), ("w2", (d, inter)), ("w3", (inter, d))):
                fp4(p + f"ffn.experts.{expert}.{w}", r, c)
    for layer, rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        p, ehd = f"layers.{layer}.engram.", args.engram_head_dim
        if ehd % 32:
            raise ValueError(f"engram_head_dim {ehd} is not a multiple of 32")
        layout[p + "embed.weight"] = ("F8_E4M3", (rows, ehd))
        layout[p + "embed.scale"] = ("F8_E8M0", (rows, ehd // 32))
        fp8(p + "wkv", d * (hc + 1), (args.engram_max_ngram_size - 1) * args.engram_n_heads * ehd)
        bf16(p + "q_weight", hc, d)
        bf16(p + "k_weight", hc, d)
    bf16("head.weight", args.vocab_size, d)
    bf16("norm.weight", d)
    return layout


def _dtypes(fp8: list[str], fp4: list[str], bf16: list[str], f32: list[str]) -> dict[str, str]:
    table = {n: "BF16" for n in bf16} | {n: "F32" for n in f32}
    for stem, dtype in [(s, "F8_E4M3") for s in fp8] + [(s, "I8") for s in fp4]:
        table[f"{stem}.weight"] = dtype
        table[f"{stem}.scale"] = "F8_E8M0"
    return table


# Name patterns with `L` for the layer and `E` for the expert number.
_DTYPES = _dtypes(
    fp8=[
        *(f"layers.L.attn.{w}" for w in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")),
        "layers.L.attn.indexer.wq_b",
        *(f"layers.L.ffn.shared_experts.{w}" for w in ("w1", "w2", "w3")),
        "layers.L.engram.embed",
        "layers.L.engram.wkv",
    ],
    fp4=[f"layers.L.ffn.experts.E.{w}" for w in ("w1", "w2", "w3")],
    bf16=[
        "embed.weight",
        "head.weight",
        "norm.weight",
        "layers.L.attn_norm.weight",
        "layers.L.ffn_norm.weight",
        "layers.L.attn.q_norm.weight",
        "layers.L.attn.kv_norm.weight",
        *(f"layers.L.attn.compressor.{w}.weight" for w in ("wkv", "norm", "wgate")),
        *(f"layers.L.attn.indexer.{w}.weight" for w in ("weights_proj", "wk", "k_norm")),
        "layers.L.ffn.gate.weight",
        "layers.L.engram.q_weight",
        "layers.L.engram.k_weight",
    ],
    f32=[
        *(f"layers.L.hc_{part}_{t}" for part in ("attn", "ffn") for t in ("fn", "base", "scale")),
        "layers.L.attn.attn_sink",
        "layers.L.ffn.gate.bias",
        "layers.L.ffn.gate.bias_vl",
    ],
)


def checkpoint_dtype(name: str) -> str:
    """The safetensors dtype of a Backbone tensor in the original checkpoint, from a static table: "F8_E4M3", "I8"
    (packed FP4), "BF16", "F32" or "F8_E8M0" (`.scale`). KeyError for other names."""
    pattern = re.sub(r"^layers\.\d+\.", "layers.L.", name)
    pattern = re.sub(r"\.experts\.\d+\.", ".experts.E.", pattern)
    if pattern not in _DTYPES:
        raise KeyError(f"{name} is not a Backbone tensor of the original checkpoint")
    return _DTYPES[pattern]


@runtime_checkable
class WeightSource(Protocol):
    """REF's weights by checkpoint name, dequantized to model.py's logical shapes: bf16 where that is exact, fp32
    otherwise."""

    def config(self) -> ModelArgs: ...

    def tensor(self, name: str) -> torch.Tensor: ...

    def expert(self, layer: int, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(w1, w2, w3) of Routed Expert e: [I, D], [D, I], [I, D]."""
        ...

    def engram_rows(self, layer: int, rows: torch.Tensor) -> torch.Tensor:
        """bf16 [*rows.shape, engram_head_dim]: the rows of the layer's Engram table."""
        ...


def _fp8_block(weight: tuple[int, ...], scale: tuple[int, ...]) -> tuple[int, int]:
    """The scale block of an FP8 weight, from the two shapes (convert.py L157-173 allows 32x32 and 128x128)."""
    for b in (32, 128):
        if scale == (-(-weight[0] // b), -(-weight[1] // b)):
            return b, b
    raise ValueError(f"no 32x32 or 128x128 block maps weight {weight} to scale {scale}")


class CheckpointSource:
    """The original checkpoint, read tensor by tensor on demand; nothing is cached.

    At most 2 shards are open at once, the least recently used closed first. Tensors stored as BF16 or F32 are
    returned as copies, since safetensors returns views that would keep their shard mapped."""

    MAX_OPEN_SHARDS = 2

    def __init__(self, dir: Path | str | None = None):
        self.dir = Path(dir) if dir is not None else paths.checkpoint_dir()
        with open(self.dir / "model.safetensors.index.json") as f:
            self._weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._shards: OrderedDict[str, object] = OrderedDict()
        self._engram: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # layer -> u8 views of (weight, scale)

    def config(self) -> ModelArgs:
        return config(self.dir)

    def _stored(self, name: str) -> torch.Tensor:
        shard = self._weight_map[name]
        if shard in self._shards:
            self._shards.move_to_end(shard)
        else:
            if len(self._shards) == self.MAX_OPEN_SHARDS:
                self._shards.popitem(last=False)
            self._shards[shard] = safe_open(self.dir / shard, "pt")
        return self._shards[shard].get_tensor(name)

    def tensor(self, name: str) -> torch.Tensor:
        if name.endswith((".scale", "engram.embed.weight")) or name not in self._weight_map:
            raise KeyError(f"{name}: not a tensor() name of this checkpoint")
        w = self._stored(name)
        if w.dtype in (torch.bfloat16, torch.float32):
            return w.clone()
        scale = self._stored(name.removesuffix(".weight") + ".scale")
        if w.dtype == torch.float8_e4m3fn:
            return quant.dequant_fp8(w, scale, _fp8_block(tuple(w.shape), tuple(scale.shape)))
        if w.dtype == torch.int8:
            return quant.dequant_fp4(w, scale)
        raise TypeError(f"{name}: unexpected stored dtype {w.dtype}")

    def expert(self, layer: int, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w1, w2, w3 = (self.tensor(f"layers.{layer}.ffn.experts.{e}.{w}.weight") for w in ("w1", "w2", "w3"))
        return w1, w2, w3

    def _engram_table(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """u8 views of the layer's Engram table and scales over a read-only map of their shard, opened on first use
        and kept for the source's life. MADV_RANDOM: each lookup faults in only the pages of its rows."""
        if layer not in self._engram:
            stem = f"layers.{layer}.engram.embed"
            path = self.dir / self._weight_map[f"{stem}.weight"]
            with open(path, "rb") as f:
                (length,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(length))
                mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            mapped.madvise(mmap.MADV_RANDOM)

            def view(name):
                begin, end = header[name]["data_offsets"]
                return np.frombuffer(mapped, np.uint8, end - begin, 8 + length + begin).reshape(header[name]["shape"])

            self._engram[layer] = view(f"{stem}.weight"), view(f"{stem}.scale")
        return self._engram[layer]

    def engram_rows(self, layer: int, rows: torch.Tensor) -> torch.Tensor:
        table, scale = self._engram_table(layer)
        flat = rows.reshape(-1).numpy()
        if flat.size and (flat.min() < 0 or flat.max() >= table.shape[0]):
            raise IndexError(f"Engram rows of layer {layer} must be in [0, {table.shape[0]})")
        unique, inverse = np.unique(flat, return_inverse=True)  # ascending: the reads walk the file forwards
        # model.py L317-320: E4M3 times the E8M0 scale per 32 values of a row
        values = quant.dequant_fp8(torch.from_numpy(table[unique]), torch.from_numpy(scale[unique]), block=(1, 32))
        return values[torch.from_numpy(inverse)].reshape(*rows.shape, table.shape[1])


class TransformedSource:
    """`source` with every weight passed through `fn(name, tensor)`, e.g. to emulate a device format. `fn` keeps
    the shape and returns bf16 or fp32; it sees Engram rows under `layers.{L}.engram.embed.weight`, row by row."""

    def __init__(self, source: WeightSource, fn: Callable[[str, torch.Tensor], torch.Tensor]):
        self.source, self.fn = source, fn

    def config(self) -> ModelArgs:
        return self.source.config()

    def tensor(self, name: str) -> torch.Tensor:
        return self.fn(name, self.source.tensor(name))

    def expert(self, layer: int, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w1, w2, w3 = (
            self.fn(f"layers.{layer}.ffn.experts.{e}.{w}.weight", t)
            for w, t in zip(("w1", "w2", "w3"), self.source.expert(layer, e), strict=True)
        )
        return w1, w2, w3

    def engram_rows(self, layer: int, rows: torch.Tensor) -> torch.Tensor:
        return self.fn(f"layers.{layer}.engram.embed.weight", self.source.engram_rows(layer, rows))
