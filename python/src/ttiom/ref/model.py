# SPDX-License-Identifier: Apache-2.0
# Port of DeepSeek-V4.1-Flash-1017 inference/model.py, MIT,
#   sha256 e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d.
# See THIRD_PARTY_NOTICES.md.
"""REF's model: model.py's classes and order of operations in plain torch on the CPU, over a WeightSource.

Weights stream from the source: dense tensors when their layer first runs, Routed Experts one at a time per call.
Rounding goes through the module `rounding` (rounding.fp8_e8m0(...)), so a wrapper installed there sees every call.
Line numbers (Lnnn) are model.py's. Vision, distributed code, the Drafter, bias_vl and sample are left out.
"""

import dataclasses
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from ttiom.ref import engram, kernels, rounding
from ttiom.ref import points as _points
from ttiom.ref import tokenizer as _tokenizer
from ttiom.ref.weights import ModelArgs, WeightSource, checkpoint_dtype, checkpoint_layout

_QUANTIZED = ("F8_E4M3", "I8")  # checkpoint dtypes whose linear() call site rounds its input (L181-207)


@dataclass(frozen=True)
class Rounding:
    """Which official activation roundings REF applies; see each site in the spec's § Port."""

    linear: bool = True
    window_kv: bool = True
    compressed_kv: bool = True
    indexer: bool = True
    attn_out: bool = True

    @classmethod
    def official(cls) -> "Rounding":
        return cls()

    @classmethod
    def none(cls) -> "Rounding":
        return cls(False, False, False, False, False)


_OFFICIAL = Rounding.official()  # frozen, so a safe default


@dataclass(frozen=True)
class HookContext:
    layer: int | None  # None for top points
    phase: Literal["prefill", "decode"]
    start_pos: int


Hook = Callable[[HookContext, str, torch.Tensor], torch.Tensor | None]


class _Handle:
    def __init__(self, hooks: "_Hooks", entry: list):
        self._hooks, self._entry = hooks, entry

    def remove(self) -> None:
        """Removes this registration only, once; by identity, since the same fn may be registered twice."""
        entries = self._hooks.entries
        for i, entry in enumerate(entries):
            if entry is self._entry:
                del entries[i]
                return


class _Hooks:
    """Hooks in registration order, each with its point names (None for every point)."""

    def __init__(self):
        self.entries: list[list] = []

    def add(self, fn: Hook, names: frozenset[str] | None) -> _Handle:
        entry = [fn, names]
        self.entries.append(entry)
        return _Handle(self, entry)

    def wants(self, name: str) -> bool:
        return any(names is None or name in names for _, names in self.entries)

    def fire(self, ctx: HookContext, name: str, value: torch.Tensor) -> torch.Tensor:
        """Runs the point's hooks in order, each on the previous one's result; returns the value to use."""
        for fn, names in self.entries:
            if names is not None and name not in names:
                continue
            got = fn(ctx, name, value)
            if got is None:
                continue
            if not isinstance(got, torch.Tensor) or got.shape != value.shape or got.dtype != value.dtype:
                what = (
                    f"{type(got).__name__}" if not isinstance(got, torch.Tensor) else f"{got.dtype} {tuple(got.shape)}"
                )
                raise ValueError(
                    f"hook for {name} at layer {ctx.layer} returned {what}, not {value.dtype} {tuple(value.shape)}"
                )
            value = got.contiguous()  # downstream code views values
        return value


# --- model.py's free functions


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm.forward, L226-231."""
    dtype = x.dtype
    x = x.float()
    var = x.square().mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return (weight * x).to(dtype)


def precompute_freqs_cis(dim, start, end, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    """Rows start..end-1 of L368-389's table; a row does not depend on the table's length."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:

        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    freqs = torch.outer(torch.arange(start, end), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, rd: int, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """L392-406 on the last rd dims, out of place: the untouched head and the rotated tail in x's dtype, the same
    bits as model.py's copy_ into the slice."""
    head, tail = x[..., :-rd], x[..., -rd:]
    t = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if t.ndim == 3:
        freqs_cis = freqs_cis.view(1, t.size(1), t.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, t.size(1), 1, t.size(-1))
    t = torch.view_as_real(t * freqs_cis).flatten(-2)
    return torch.cat([head, t.to(x.dtype)], dim=-1)


def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int) -> torch.Tensor:
    """L409-426, without the lru_cache."""
    if start_pos == 0:
        end = torch.arange(seqlen).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat([torch.arange(oldest, window_size), torch.arange(oldest)])
        idxs = torch.where(idxs > start_pos, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def select_candidate_blocks(
    logits: torch.Tensor, compress_lens: torch.Tensor | int, topk_blocks: int, block_size: int
) -> torch.Tensor:
    """L579-606: a bool mask like logits keeping each query's topk_blocks best blocks."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    # the block with the query's newest position is only partly filled, so it is pinned in
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def make_identity_pre_mix(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """L1162-1166."""
    pre_mix = x.new_zeros(x.size(0), x.size(1), hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Block.hc_pre, L966-969."""
    y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)
    return y.to(x.dtype)


def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """Block.hc_post, L971-975."""
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return y.type_as(x)


# --- the port


class _Call:
    """One prefill or decode: its phase and position, and what layers hand down the stack (model.py's
    SharedAttentionRuntime, L1169-1183, per call)."""

    def __init__(self, phase: str, start_pos: int):
        self.phase, self.start_pos = phase, start_pos
        self.bsz = self.seqlen = 0
        self.chunks: list[slice] = []  # query chunks of query_chunk rows
        self.compress_kv: torch.Tensor | None = None
        self.index_k: torch.Tensor | None = None
        self.topk_idxs: torch.Tensor | None = None
        self.candidates: torch.Tensor | None = None
        self.engram_hash: torch.Tensor | None = None  # [B, T, n_engram_layers, n_hash_cols]


class _Layer:
    """A block's dense tensors, read from the source at its first run, and the hook helpers bound to its layer."""

    def __init__(self, model: "Model", layer: int):
        self.model, self.layer, self.args = model, layer, model.args
        self.prefix = f"layers.{layer}."
        self.w: dict[str, torch.Tensor] | None = None

    def load(self) -> None:
        if self.w is None:
            names = [
                n
                for n in self.model._layout
                if n.startswith(self.prefix) and ".experts." not in n and not n.endswith((".scale", "bias_vl"))
            ]
            self.w = {n.removeprefix(self.prefix): self.model._read(n) for n in names}

    def linear(self, x: torch.Tensor, key: str) -> torch.Tensor:
        return self.model._linear(x, self.prefix + key, self.w[key])

    def wants(self, name: str) -> bool:
        return self.model._hooks.wants(name)

    def fire(self, call: _Call, name: str, value: torch.Tensor) -> torch.Tensor:
        if not self.model._hooks.wants(name):
            return value
        return self.model._hooks.fire(HookContext(self.layer, call.phase, call.start_pos), name, value)


class Attention:
    """L629-797 over the layer's tensors, with caches that grow with the calls."""

    def __init__(self, layer: _Layer):
        self.L, args = layer, layer.args
        self.args = args
        self.n_heads, self.head_dim, self.rd = args.n_heads, args.head_dim, args.rope_head_dim
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer.layer]
        self.softmax_scale = self.head_dim**-0.5
        if self.compress_ratio:
            self.rope = (args.original_seq_len, args.compress_rope_theta)
        else:  # L701: no YaRN and the base theta in pure sliding-window attention
            self.rope = (0, args.rope_theta)
        layer_id = layer.layer
        self.is_kv_source = layer_id in args.kv_source_layers
        self.is_index_source = layer_id in args.index_source_layers
        self.owns_k = self.is_index_source and self.is_kv_source  # Indexer.owns_k, L500
        self.is_candidate_source = layer_id == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
        self.reset()

    def reset(self) -> None:
        self.window: torch.Tensor | None = None  # [B, window_size, head_dim], slot = position mod window_size
        self.compress_kv: torch.Tensor | None = None  # [B, Ctot, head_dim]
        self.index_k: torch.Tensor | None = None  # [B, Ctot, index_head_dim]
        self.kv_state: torch.Tensor | None = None  # [B, ratio, head_dim] fp32: the incomplete group
        self.score_state: torch.Tensor | None = None

    def _group_freqs(self, call: _Call, seqlen: int) -> torch.Tensor:
        """L532-537, L756-760: a latent stands for the first token of its group, so group j takes position j*ratio."""
        ratio, start_pos = self.compress_ratio, call.start_pos
        table = self.L.model._freqs(self.rope, start_pos + seqlen)
        if start_pos == 0:
            return table[: seqlen - seqlen % ratio : ratio]
        return table[start_pos + 1 - ratio].unsqueeze(0)

    def _compressor(self, call: _Call, x: torch.Tensor) -> torch.Tensor | None:
        """Compressor.forward, L457-484: the latent before RoPE, or None while the group is incomplete."""
        L, args = self.L, self.args
        bsz, seqlen, _ = x.size()
        ratio, dtype, start_pos = self.compress_ratio, x.dtype, call.start_pos
        norm = L.w["attn.compressor.norm.weight"]
        if ratio == 1:
            return rms_norm(F.linear(x, L.w["attn.compressor.wkv.weight"]), norm, args.norm_eps)

        x = x.float()
        kv, score = F.linear(x, L.w["attn.compressor.wkv.weight"]), F.linear(x, L.w["attn.compressor.wgate.weight"])
        if start_pos == 0:
            self.kv_state = torch.zeros(bsz, ratio, self.head_dim, dtype=torch.float32)
            self.score_state = torch.full((bsz, ratio, self.head_dim), -torch.inf, dtype=torch.float32)
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            if remainder:
                kv, self.kv_state[:, :remainder] = kv.split([cutoff, remainder], dim=1)
                score, self.score_state[:, :remainder] = score.split([cutoff, remainder], dim=1)
            if not should_compress:
                return None
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio))
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            slot = start_pos % ratio
            self.kv_state[:, slot] = kv.squeeze(1)
            self.score_state[:, slot] = score.squeeze(1)
            if not should_compress:
                return None
            kv = (self.kv_state * self.score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
        return rms_norm(kv.to(dtype), norm, args.norm_eps)

    def _index_keys(self, call: _Call, latent: torch.Tensor) -> None:
        """L530-541: index keys of the completed groups, appended to the index-key cache."""
        L, args = self.L, self.args
        k = rms_norm(F.linear(latent, L.w["attn.indexer.wk.weight"]), L.w["attn.indexer.k_norm.weight"], args.norm_eps)
        if k.size(1):
            k = apply_rotary_emb(k, self.rd, self._group_freqs(call, call.seqlen))
            if L.model.rounding.indexer:
                k = rounding.fp4_e8m0(k, 32)[0]
        k = L.fire(call, "indexer.k", k)
        self.index_k = torch.cat([self.index_k, k], dim=1)

    def _indexer(self, call: _Call, x: torch.Tensor, qr: torch.Tensor, offset: int) -> torch.Tensor:
        """Indexer.forward, L543-576: the top-k compressed positions of each query, shifted by offset."""
        L, args = self.L, self.args
        bsz, seqlen, _ = x.size()
        ratio, start_pos = self.compress_ratio, call.start_pos
        end_pos = start_pos + seqlen
        freqs = L.model._freqs(self.rope, end_pos)[start_pos:end_pos]

        q = L.linear(qr, "attn.indexer.wq_b.weight").unflatten(-1, (args.index_n_heads, args.index_head_dim))
        q = apply_rotary_emb(q, self.rd, freqs)
        if L.model.rounding.indexer:
            q = rounding.fp4_e8m0(q, 32)[0]
        q = L.fire(call, "indexer.q", q)

        index_k = call.index_k[:, : end_pos // ratio]
        scale = args.index_head_dim**-0.5 * args.index_n_heads**-0.5
        weights = L.fire(call, "indexer.weights", F.linear(x, L.w["attn.indexer.weights_proj.weight"]) * scale)

        def compress_lens(c: slice) -> torch.Tensor | int:
            """How many compressed positions each query of the chunk can see."""
            if start_pos == 0:
                return (torch.arange(c.start + 1, c.stop + 1) // ratio).unsqueeze(-1)
            return end_pos // ratio

        def score(c: slice) -> torch.Tensor:
            """What top-k receives for the chunk's queries: the causal mask, and the candidate mask if used."""
            index_score = torch.einsum("bshd,btd->bsht", q[:, c], index_k)
            index_score = (index_score.relu_() * weights[:, c].unsqueeze(-1)).sum(dim=2)
            if start_pos == 0:
                index_score.masked_fill_(torch.arange(seqlen // ratio) >= compress_lens(c), -torch.inf)
            if self.uses_candidates:
                index_score = index_score.masked_fill(~call.candidates[:, c], -torch.inf)
            return index_score

        def candidates(c: slice, index_score: torch.Tensor) -> torch.Tensor:
            return select_candidate_blocks(
                index_score, compress_lens(c), args.candidate_topk_blocks, args.candidate_block_size
            )

        # Loop 1 over query chunks: score, candidates (source layer), top-k. A subscribed point is assembled over
        # all chunks, fired, and the loop continues from the returned value.
        chunks = call.chunks
        get = score
        if L.wants("indexer.score"):  # model.py's bf16 values, fired as f32
            full = L.fire(call, "indexer.score", torch.cat([score(c) for c in chunks], dim=1).float()).bfloat16()
            get = lambda c: full[:, c]  # noqa: E731
        assemble_candidates = self.is_candidate_source and L.wants("indexer.candidates")
        if self.is_candidate_source:
            call.candidates = torch.empty(bsz, seqlen, index_k.size(1), dtype=torch.bool)
            if assemble_candidates:
                for c in chunks:
                    call.candidates[:, c] = candidates(c, get(c))
                call.candidates = L.fire(call, "indexer.candidates", call.candidates)

        topk = min(args.index_topk, end_pos // ratio)
        out = []
        for c in chunks:
            index_score = get(c)
            if self.is_candidate_source and not assemble_candidates:
                call.candidates[:, c] = candidates(c, index_score)
            idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            out.append(torch.where(idxs < compress_lens(c), idxs + offset, -1).int())
        return torch.cat(out, dim=1)

    def _compress_kv(self, call: _Call, x: torch.Tensor, qr: torch.Tensor, offset: int):
        """Attention._compress_kv and _compress_topk_idxs, L723-768: the shared compressed KV and the compressed
        positions every query attends to."""
        L = self.L
        bsz, seqlen, _ = x.size()
        ratio, start_pos = self.compress_ratio, call.start_pos
        compress_len = (start_pos + seqlen) // ratio
        if self.is_kv_source:
            if start_pos == 0:
                self.compress_kv = x.new_zeros(bsz, 0, self.head_dim)
                self.index_k = x.new_zeros(bsz, 0, self.args.index_head_dim)
            latent = self._compressor(call, x)
            if latent is None:
                latent = x.new_zeros(bsz, 0, self.head_dim)
            latent = L.fire(call, "attn.latent", latent)
            if self.owns_k:
                self._index_keys(call, latent)
                call.index_k = self.index_k

        if not self.is_index_source:
            idxs = call.topk_idxs
        else:
            if compress_len == 0:
                idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32)
            else:
                idxs = self._indexer(call, x, qr, offset)
            call.topk_idxs = idxs

        if self.is_kv_source:
            # the indexer needs the latent before RoPE, so it runs before the cache is written
            if latent.size(1):
                latent = apply_rotary_emb(latent, self.rd, self._group_freqs(call, seqlen))
                if L.model.rounding.compressed_kv:
                    latent = rounding.fp4_e4m3(latent, 16)[0]
            latent = L.fire(call, "attn.compress_kv", latent)
            self.compress_kv = torch.cat([self.compress_kv, latent], dim=1)
            call.compress_kv = self.compress_kv
        return call.compress_kv[:, :compress_len], idxs

    def _window_kv(self, call: _Call, x: torch.Tensor, freqs: torch.Tensor):
        """L703-721."""
        L, (bsz, seqlen, _) = self.L, x.size()
        win = self.window_size
        kv = rms_norm(L.linear(x, "attn.wkv.weight"), L.w["attn.kv_norm.weight"], self.args.norm_eps)
        kv = apply_rotary_emb(kv, self.rd, freqs)
        if L.model.rounding.window_kv:
            kv = rounding.fp8_e8m0(kv, 32)[0]
        kv = L.fire(call, "attn.kv", kv)
        if call.start_pos == 0:
            self.window = kv.new_zeros(bsz, win, self.head_dim)
            if seqlen <= win:
                self.window[:, :seqlen] = kv
            else:
                cutoff = seqlen % win
                self.window[:, cutoff:win], self.window[:, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            window_kv = kv
        else:
            self.window[:, call.start_pos % win] = kv.squeeze(1)
            window_kv = self.window
        return window_kv, get_window_topk_idxs(win, bsz, seqlen, call.start_pos)

    def forward(self, call: _Call, x: torch.Tensor) -> torch.Tensor:
        """L770-797."""
        L, args = self.L, self.args
        bsz, seqlen, _ = x.size()
        start_pos = call.start_pos
        freqs = L.model._freqs(self.rope, start_pos + seqlen)[start_pos : start_pos + seqlen]

        qr = rms_norm(L.linear(x, "attn.wq_a.weight"), L.w["attn.q_norm.weight"], args.norm_eps)
        qr = L.fire(call, "attn.qr", qr)
        q = L.linear(qr, "attn.wq_b.weight").unflatten(-1, (self.n_heads, self.head_dim))
        q = L.fire(call, "attn.q", apply_rotary_emb(q, self.rd, freqs))

        kv, topk_idxs = self._window_kv(call, x, freqs)
        if self.compress_ratio:
            compress_kv, compress_idxs = self._compress_kv(call, x, qr, kv.size(1))
            kv = torch.cat([kv, compress_kv], dim=1)
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
        topk_idxs = L.fire(call, "attn.topk", topk_idxs)

        # Loop 2 over query chunks: sparse attention against the whole KV.
        sink = L.w["attn.attn_sink"]
        o = torch.cat(
            [kernels.sparse_attn(q[:, c], kv, sink, topk_idxs[:, c], self.softmax_scale) for c in call.chunks], dim=1
        )
        o = L.fire(call, "attn.o", apply_rotary_emb(o, self.rd, freqs, inverse=True))

        groups = args.o_groups
        o = o.view(bsz, seqlen, groups, -1)
        if L.model.rounding.attn_out:
            o = rounding.fp8_e8m0(o, 32)[0]
        wo_a = L.w["attn.wo_a.weight"].view(groups, args.o_lora_rank, -1)
        o = L.fire(call, "attn.o_a", torch.einsum("bsgd,grd->bsgr", o, wo_a))
        return L.linear(o.flatten(2), "attn.wo_b.weight")


class MoE:
    """Gate, Expert and MoE, L800-906, with the Routed Experts streamed from the source one at a time."""

    def __init__(self, layer: _Layer):
        self.L, self.args = layer, layer.args

    def _hidden(self, x, weights, w1, w3, names):
        """Expert.forward up to w2's input, L852-861."""
        model, limit = self.L.model, self.args.swiglu_limit
        gate = model._linear(x, names[0], w1).float()
        up = model._linear(x, names[2], w3).float()
        if limit > 0:
            up = torch.clamp(up, min=-limit, max=limit)
            gate = torch.clamp(gate, max=limit)
        h = F.silu(gate) * up
        if weights is not None:
            h = weights * h
        return h.to(x.dtype)

    def _names(self, stem: str) -> list[str]:
        return [f"{self.L.prefix}ffn.{stem}.{w}.weight" for w in ("w1", "w2", "w3")]

    def _fire_rows(self, call: _Call, name: str, value: torch.Tensor) -> torch.Tensor:
        """Fires a value of the B*T rows as [B, T, ...]; returns it as rows again."""
        if not self.L.wants(name):
            return value
        rows = self.L.fire(call, name, value.view(call.bsz, call.seqlen, *value.shape[1:]))
        return rows.reshape(value.shape)

    def _gate(self, call: _Call, x: torch.Tensor):
        """Gate.forward, L813-829, firing the routing points: picks come from the returned scores, weights from the
        returned scores at the returned picks."""
        L, args = self.L, self.args
        scores = F.linear(x.float(), L.w["ffn.gate.weight"].float()) / args.gate_temp
        if args.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif args.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        scores = self._fire_rows(call, "router.scores", scores)
        indices = (scores + L.w["ffn.gate.bias"]).topk(args.n_activated_experts, dim=-1)[1]
        indices = self._fire_rows(call, "router.picks", indices)
        weights = scores.gather(1, indices)
        if args.norm_topk_prob and args.n_activated_experts > 1:
            weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
        weights *= args.route_scale
        return self._fire_rows(call, "router.weights", weights), indices

    def forward(self, call: _Call, x: torch.Tensor) -> torch.Tensor:
        """MoE.forward, L891-906. Each picked expert is read, run on its rows and released before the next, in
        ascending id; with routed.h subscribed, the picked w2 are kept until that hook returns."""
        L, args = self.L, self.args
        source = L.model.source
        shape = x.size()
        x = x.view(-1, args.dim)
        weights, indices = self._gate(call, x)
        y = torch.zeros_like(x, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=args.n_routed_experts).tolist()
        picked = [(i, *torch.where(indices == i)) for i in range(args.n_routed_experts) if counts[i]]
        want_h, want_each = L.wants("routed.h"), L.wants("routed.each")
        n, k = indices.shape

        def outputs():
            """(rows, slots, w2 output) per picked expert, in ascending id."""
            if not want_h:
                for i, idx, top in picked:
                    names = self._names(f"experts.{i}")
                    w1, w2, w3 = source.expert(L.layer, i)
                    h = self._hidden(x[idx], weights[idx, top, None], w1, w3, names)
                    del w1, w3
                    yield idx, top, L.model._linear(h, names[1], w2)
                    del w2
                return
            h_all = x.new_empty(n, k, args.moe_inter_dim)
            w2s = {}
            for i, idx, top in picked:
                w1, w2s[i], w3 = source.expert(L.layer, i)
                h_all[idx, top] = self._hidden(x[idx], weights[idx, top, None], w1, w3, self._names(f"experts.{i}"))
                del w1, w3
            h_all = self._fire_rows(call, "routed.h", h_all)
            for i, idx, top in picked:
                yield idx, top, L.model._linear(h_all[idx, top], self._names(f"experts.{i}")[1], w2s.pop(i))

        if want_each:
            each = x.new_empty(n, k, args.dim)
            for idx, top, out in outputs():
                each[idx, top] = out
            each = self._fire_rows(call, "routed.each", each)
            for _, idx, top in picked:  # the sum in ascending expert id, as model.py
                y[idx] += each[idx, top]
        else:
            for idx, _, out in outputs():
                y[idx] += out
        y = self._fire_rows(call, "routed.out", y)
        names = self._names("shared_experts")
        w1, w2, w3 = (L.w[n.removeprefix(L.prefix)] for n in names)
        shared = L.model._linear(self._hidden(x, None, w1, w3, names), names[1], w2)
        shared = self._fire_rows(call, "shared.out", shared)
        y = y + shared
        return y.type_as(x).view(shape)


class Block:
    """Block.forward, L977-1003."""

    def __init__(self, model: "Model", layer: int):
        self.L = _Layer(model, layer)
        self.attn = Attention(self.L)
        self.ffn = MoE(self.L)

    def reset(self) -> None:
        self.attn.reset()

    def _mixes(self, call: _Call, x: torch.Tensor, part: str):
        """Block.hc_mixes, L955-964."""
        L, args = self.L, self.L.args
        x = x.flatten(2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + args.norm_eps)
        mixes = F.linear(x, L.w[f"hc_{part}_fn"]) * rsqrt
        mix = kernels.hc_split_sinkhorn(
            mixes, L.w[f"hc_{part}_scale"], L.w[f"hc_{part}_base"], args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps
        )
        return [L.fire(call, f"{part}.mix.{k}", m) for k, m in zip(("pre", "post", "comb"), mix, strict=True)]

    def _fire_cache(self, call: _Call, name: str, cache: torch.Tensor) -> torch.Tensor:
        """A cache point: the hook gets a copy, and the cache keeps a copy of what it returns, since decode writes
        the cache in place."""
        if not self.L.wants(name):
            return cache
        return self.L.fire(call, name, cache.clone()).clone()

    def _fire_caches(self, call: _Call) -> None:
        a = self.attn
        a.window = self._fire_cache(call, "cache.window", a.window)
        if a.is_kv_source:  # a replacement also reaches the later layers of this prefill
            a.compress_kv = call.compress_kv = self._fire_cache(call, "cache.compress_kv", a.compress_kv)
            if a.owns_k:
                a.index_k = call.index_k = self._fire_cache(call, "cache.index_k", a.index_k)
            if a.compress_ratio > 1:
                a.kv_state = self._fire_cache(call, "cache.kv_state", a.kv_state)
                a.score_state = self._fire_cache(call, "cache.score_state", a.score_state)

    def forward(self, call: _Call, x: torch.Tensor, pre_mix: torch.Tensor):
        L, eps = self.L, self.L.args.norm_eps
        L.load()
        x = L.fire(call, "in", x)
        pre_mix = L.fire(call, "attn.pre_mix", pre_mix)
        residual = x
        attn_pre, attn_post, attn_comb = self._mixes(call, x, "attn")
        x = L.fire(call, "attn.x", rms_norm(hc_pre(x, pre_mix), L.w["attn_norm.weight"], eps))
        x = L.fire(call, "attn.out", self.attn.forward(call, x))
        x = L.fire(call, "attn.stream", hc_post(x, residual, attn_post, attn_comb))

        residual = x
        ffn_pre, ffn_post, ffn_comb = self._mixes(call, x, "ffn")
        x = L.fire(call, "ffn.x", rms_norm(hc_pre(x, attn_pre), L.w["ffn_norm.weight"], eps))
        x = L.fire(call, "ffn.out", self.ffn.forward(call, x))
        x = L.fire(call, "out", hc_post(x, residual, ffn_post, ffn_comb))
        if call.phase == "prefill":
            self._fire_caches(call)
        return x, ffn_pre


class Model:
    """DeepSeek-V4.1-Flash's backbone over a WeightSource: blocks 0..n_layers-1, then the head."""

    def __init__(
        self,
        source: WeightSource,
        *,
        n_layers: int | None = None,
        rounding: Rounding = _OFFICIAL,
        query_chunk: int = 1024,
        tokenizer: _tokenizer.Tokenizer | None = None,
    ):
        args = source.config()
        n = args.n_layers if n_layers is None else n_layers
        if not 1 <= n <= args.n_layers:
            raise ValueError(f"n_layers must be in 1..{args.n_layers}, not {n}")
        if query_chunk < 1:
            raise ValueError(f"query_chunk must be positive, not {query_chunk}")
        self.source, self._args, self._rounding, self.query_chunk = source, args, rounding, query_chunk
        self.n_layers = n
        # the blocks' dense tensor names; each Engram reads its own
        self._layout = checkpoint_layout(dataclasses.replace(args, engram_layer_ids=(), engram_num_embeddings=()))
        self._hooks = _Hooks()
        self._top: dict[str, torch.Tensor] = {}
        self._rope: dict[tuple[int, float], torch.Tensor] = {}
        self._blocks = [Block(self, layer) for layer in range(n)]
        # the hash covers every Engram layer, since the primes are drawn across layers; it runs only when n_layers
        # covers one, and only then is the tokenizer needed
        self._ngram: engram.NgramHash | None = None
        self._engrams: dict[int, engram.Engram] = {}
        if any(layer < n for layer in args.engram_layer_ids):
            layout = engram.EngramLayout.from_args(args)
            self._ngram = engram.NgramHash(args, layout, tokenizer if tokenizer is not None else _tokenizer.load())
            self._engrams = {
                layer: engram.Engram(self._blocks[layer].L, layout) for layer in args.engram_layer_ids if layer < n
            }
        self.reset()

    @property
    def args(self) -> ModelArgs:
        return self._args

    @property
    def rounding(self) -> Rounding:
        return self._rounding

    def add_hook(self, fn: Hook, points: Iterable[str] | None = None) -> _Handle:
        """Calls fn(ctx, point, value) at the given points and groups (None: every point); a returned tensor of the
        same shape and dtype replaces the value downstream."""
        names = None if points is None else _points.expand(points)
        return self._hooks.add(fn, names)

    def reset(self) -> None:
        """Drops caches and state; keeps the weights."""
        for b in self._blocks:
            b.reset()
        if self._ngram is not None:
            self._ngram.reset()
        self._bsz: int | None = None
        self._pos = 0

    # weights

    def _read(self, name: str) -> torch.Tensor:
        """A dense tensor in the dtype model.py declares where it calls F.linear or elementwise ops; tensors at
        linear()'s FP8 and FP4 call sites keep the source's dtype, since kernels.matmul works in fp32."""
        t = self.source.tensor(name)
        stored = checkpoint_dtype(name)
        fp32 = name == "head.weight" or (
            ".compressor.w" in name and self._args.compress_ratios[int(name.split(".")[1])] > 1
        )
        if stored == "F32" or fp32:
            return t.float()
        if stored == "BF16" or name.endswith("wo_a.weight"):
            return t.bfloat16()
        return t

    def _top_weight(self, name: str) -> torch.Tensor:
        if name not in self._top:
            self._top[name] = self._read(name)
        return self._top[name]

    def _linear(self, x: torch.Tensor, name: str, w: torch.Tensor) -> torch.Tensor:
        """linear(), L181-207: the checkpoint dtype decides, not the dtype the source returned."""
        if checkpoint_dtype(name) in _QUANTIZED:
            if self._rounding.linear:
                x = rounding.fp8_e8m0(x, 32)[0]
            return kernels.matmul(x, w)
        return F.linear(x, w)

    def _freqs(self, rope: tuple[int, float], end: int) -> torch.Tensor:
        """The RoPE table of (original_seq_len, theta), grown to at least `end` rows."""
        table = self._rope.get(rope)
        have = 0 if table is None else table.size(0)
        if have < end:
            a = self._args
            new = max(end, 2 * have)
            rows = precompute_freqs_cis(
                a.rope_head_dim, have, new, rope[0], rope[1], a.rope_factor, a.beta_fast, a.beta_slow
            )
            table = rows if table is None else torch.cat([table, rows])
            self._rope[rope] = table
        return table

    # calls

    def _fire_top(self, call: _Call, name: str, value: torch.Tensor) -> torch.Tensor:
        if not self._hooks.wants(name):
            return value
        return self._hooks.fire(HookContext(None, call.phase, call.start_pos), name, value)

    def _engram_hash(self, call: _Call, ids: torch.Tensor) -> None:
        """The Engram hash step, L1257."""
        if self._ngram is not None:
            call.engram_hash = self._ngram(ids, call.start_pos)

    def _engram(self, call: _Call, layer: int, h: torch.Tensor) -> torch.Tensor:
        """The Engram step before block `layer`, L1265-1266."""
        step = self._engrams.get(layer)
        return h if step is None else step.forward(call, h, call.engram_hash)

    def _forward(self, call: _Call, ids: torch.Tensor, logits: str | int) -> torch.Tensor | None:
        """Transformer.forward, L1245-1275."""
        args = self._args
        bsz, seqlen = ids.size()
        call.bsz, call.seqlen = bsz, seqlen
        call.chunks = [slice(i, min(i + self.query_chunk, seqlen)) for i in range(0, seqlen, self.query_chunk)]
        ids = self._fire_top(call, "ids", ids)
        self._engram_hash(call, ids)
        h = F.embedding(ids, self._top_weight("embed.weight"))
        h = self._fire_top(call, "embed", h)
        h = h.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        pre_mix = make_identity_pre_mix(h, args.hc_mult)
        for block in self._blocks:
            h = self._engram(call, block.L.layer, h)
            h, pre_mix = block.forward(call, h, pre_mix)
        if logits == "none" and not (self._hooks.wants("final.x") or self._hooks.wants("final.norm")):
            return None
        x = self._fire_top(call, "final.x", hc_pre(h, pre_mix))
        x = rms_norm(x, self._top_weight("norm.weight"), args.norm_eps)
        x = self._fire_top(call, "final.norm", x)
        if logits == "none":
            return None
        if logits != "all":
            x = x[:, -logits:]
        out = F.linear(x.float(), self._top_weight("head.weight"))
        out = self._fire_top(call, "logits", out)
        self._fire_top(call, "argmax", out.argmax(dim=-1))
        return out

    def prefill(self, ids: torch.Tensor, logits: Literal["all", "none"] | int = "all") -> torch.Tensor | None:
        """fp32 logits [B, T', V] from position 0 with fresh state: all T positions, the last n, or None."""
        if ids.ndim != 2 or ids.size(1) < 1:
            raise ValueError(f"ids must be [B, T] with T >= 1, not {tuple(ids.shape)}")
        if not (logits in ("all", "none") or (isinstance(logits, int) and 1 <= logits <= ids.size(1))):
            raise ValueError(f'logits must be "all", "none" or 1..{ids.size(1)}, not {logits!r}')
        self.reset()
        with torch.inference_mode():
            out = self._forward(_Call("prefill", 0), ids, logits)
        self._bsz, self._pos = ids.size(0), ids.size(1)
        return out

    def decode(self, ids: torch.Tensor) -> torch.Tensor:
        """fp32 logits [B, 1, V] at the next position, after a prefill with the same B."""
        if self._bsz is None:
            raise RuntimeError("decode needs a prefill first")
        if tuple(ids.shape) != (self._bsz, 1):
            raise ValueError(f"ids must be [{self._bsz}, 1], not {tuple(ids.shape)}")
        try:
            with torch.inference_mode():
                out = self._forward(_Call("decode", self._pos), ids, "all")
        except BaseException:
            self._bsz = None  # the layers that ran have changed their caches: decode needs a new prefill
            raise
        self._pos += 1
        return out

    def greedy(self, ids: torch.Tensor, n: int) -> list[int]:
        """n new ids for ids [1, T]: the argmax after the prefill, then n - 1 decode steps (lowest id on a tie)."""
        if ids.ndim != 2 or ids.size(0) != 1:
            raise ValueError(f"greedy takes ids [1, T], not {tuple(ids.shape)}")
        if n < 1:
            return []
        out = [int(self.prefill(ids, logits=1)[0, -1].argmax())]
        for _ in range(n - 1):
            out.append(int(self.decode(torch.tensor([[out[-1]]]))[0, -1].argmax()))
        return out
