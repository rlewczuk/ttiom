# SPDX-License-Identifier: Apache-2.0
"""The names, dtypes, symbolic shapes and layers of REF's hook points (the Epic's § Dumps table).

A shape dim is a ModelArgs field, a derived dim (`n_hash_cols`, `engram_kv`, `r` = the layer's compress ratio) or a
call size (`T` positions, `Tp` logit positions, `C` groups completed in this call, `Ctot` all compressed positions so
far, `WK` window plus compressed top-k width). Values given to hooks carry a leading batch dim that shapes leave out.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import torch

from ttiom.ref.weights import ModelArgs


@dataclass(frozen=True)
class Point:
    name: str
    dtype: torch.dtype
    shape: tuple[str, ...]


_BF16, _F32, _I64, _I32, _BOOL = torch.bfloat16, torch.float32, torch.int64, torch.int32, torch.bool
_MIX = (("pre", ("T", "hc_mult")), ("post", ("T", "hc_mult")), ("comb", ("T", "hc_mult", "hc_mult")))

POINTS: dict[str, Point] = {
    p.name: p
    for p in [
        Point("engram.in", _BF16, ("T", "hc_mult", "dim")),
        Point("engram.hash", _I64, ("T", "n_hash_cols")),
        Point("engram.rows", _BF16, ("T", "n_hash_cols", "engram_head_dim")),
        Point("engram.kv", _BF16, ("T", "engram_kv")),
        Point("engram.gate", _F32, ("T", "hc_mult")),
        Point("in", _BF16, ("T", "hc_mult", "dim")),
        Point("attn.pre_mix", _F32, ("T", "hc_mult")),
        *(Point(f"attn.mix.{k}", _F32, s) for k, s in _MIX),
        Point("attn.x", _BF16, ("T", "dim")),
        Point("attn.qr", _BF16, ("T", "q_lora_rank")),
        Point("attn.q", _BF16, ("T", "n_heads", "head_dim")),
        Point("attn.kv", _BF16, ("T", "head_dim")),
        Point("attn.latent", _BF16, ("C", "head_dim")),
        Point("attn.compress_kv", _BF16, ("C", "head_dim")),
        Point("indexer.k", _BF16, ("C", "index_head_dim")),
        Point("indexer.q", _BF16, ("T", "index_n_heads", "index_head_dim")),
        Point("indexer.weights", _BF16, ("T", "index_n_heads")),
        Point("indexer.score", _F32, ("T", "Ctot")),
        Point("indexer.candidates", _BOOL, ("T", "Ctot")),
        Point("attn.topk", _I32, ("T", "WK")),
        Point("attn.o", _BF16, ("T", "n_heads", "head_dim")),
        Point("attn.o_a", _BF16, ("T", "o_groups", "o_lora_rank")),
        Point("attn.out", _BF16, ("T", "dim")),
        Point("attn.stream", _BF16, ("T", "hc_mult", "dim")),
        *(Point(f"ffn.mix.{k}", _F32, s) for k, s in _MIX),
        Point("ffn.x", _BF16, ("T", "dim")),
        Point("router.scores", _F32, ("T", "n_routed_experts")),
        Point("router.picks", _I64, ("T", "n_activated_experts")),
        Point("router.weights", _F32, ("T", "n_activated_experts")),
        Point("shared.out", _BF16, ("T", "dim")),
        Point("routed.h", _BF16, ("T", "n_activated_experts", "moe_inter_dim")),
        Point("routed.each", _BF16, ("T", "n_activated_experts", "dim")),
        Point("routed.out", _F32, ("T", "dim")),
        Point("ffn.out", _BF16, ("T", "dim")),
        Point("out", _BF16, ("T", "hc_mult", "dim")),
        Point("cache.window", _BF16, ("window_size", "head_dim")),
        Point("cache.compress_kv", _BF16, ("Ctot", "head_dim")),
        Point("cache.index_k", _BF16, ("Ctot", "index_head_dim")),
        Point("cache.kv_state", _F32, ("r", "head_dim")),
        Point("cache.score_state", _F32, ("r", "head_dim")),
        Point("ids", _I64, ("T",)),
        Point("embed", _BF16, ("T", "dim")),
        Point("final.x", _BF16, ("T", "dim")),
        Point("final.norm", _BF16, ("T", "dim")),
        Point("logits", _F32, ("Tp", "vocab_size")),
        Point("argmax", _I64, ("Tp",)),
    ]
}

TOP = frozenset({"ids", "embed", "final.x", "final.norm", "logits", "argmax"})
GROUPS = {"routing": ("router.scores", "router.picks", "router.weights")}

_KV_SOURCE = {"attn.latent", "attn.compress_kv", "indexer.k", "cache.compress_kv", "cache.index_k"}
_STATE = {"cache.kv_state", "cache.score_state"}
_INDEX_SOURCE = {"indexer.q", "indexer.weights", "indexer.score"}
_CALL_SIZES = ("T", "Tp", "C", "Ctot", "WK")


def expand(names: Iterable[str]) -> frozenset[str]:
    """Point names, with group names replaced by their points. ValueError on an unknown name."""
    out: set[str] = set()
    for n in names:
        if n in GROUPS:
            out.update(GROUPS[n])
        elif n in POINTS:
            out.add(n)
        else:
            raise ValueError(f"unknown point or group {n!r}")
    return frozenset(out)


def shape(name: str, args: ModelArgs, layer: int | None = None, **sizes: int) -> tuple[int, ...]:
    """The point's shape without the batch dim. `layer` is needed for `r`; call sizes come from `sizes`."""
    derived = {
        "n_hash_cols": (args.engram_max_ngram_size - 1) * args.engram_n_heads,
        "engram_kv": args.dim * (args.hc_mult + 1),
    }
    out = []
    for dim in POINTS[name].shape:
        if dim in _CALL_SIZES:
            if dim not in sizes:
                raise ValueError(f"{name}: the call size {dim} is needed")
            out.append(sizes[dim])
        elif dim == "r":
            if layer is None:
                raise ValueError(f"{name}: the layer is needed for r")
            out.append(args.compress_ratios[layer])
        elif dim in derived:
            out.append(derived[dim])
        else:
            out.append(getattr(args, dim))
    return tuple(out)


def layers(name: str, args: ModelArgs, n_layers: int | None = None) -> frozenset[int]:
    """The layers where the point fires, below n_layers (default args.n_layers); empty for top points."""
    if name not in POINTS:
        raise ValueError(f"unknown point {name!r}")
    if name in TOP:
        return frozenset()
    n = args.n_layers if n_layers is None else n_layers
    if name in _KV_SOURCE:
        ls = set(args.kv_source_layers)
    elif name in _STATE:
        ls = {lay for lay in args.kv_source_layers if args.compress_ratios[lay] > 1}
    elif name in _INDEX_SOURCE:
        ls = set(args.index_source_layers)
    elif name == "indexer.candidates":
        ls = {args.candidate_source_layer} if args.candidate_source_layer >= 0 else set()
    elif name.startswith("engram."):
        ls = set(args.engram_layer_ids)
    else:
        ls = set(range(n))
    return frozenset(lay for lay in ls if 0 <= lay < n)
