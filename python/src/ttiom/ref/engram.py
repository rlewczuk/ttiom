# SPDX-License-Identifier: Apache-2.0
# Port of DeepSeek-V4.1-Flash-1017 inference/engram.py, MIT,
#   sha256 11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897,
# and of inference/model.py L296-365 (ParallelEngramEmbedding, Engram), MIT,
#   sha256 e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d.
# See THIRD_PARTY_NOTICES.md.
"""REF's Engram: engram.py's hash over the call history, and model.py's Engram step over a WeightSource.

find_next_prime, build_compressed_token_map, compute_hash_multipliers and EngramLayout are engram.py's (L9-126),
copied verbatim. Line numbers (Lnnn) are model.py's, E nnn engram.py's.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sympy import isprime


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """The smallest prime above `start` that has not been handed out yet."""
    candidate = start + 1
    while not isprime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse together.

    N-grams are hashed over these compressed ids, so " The", "the" and "THE" all hash the same way.
    Returns the lookup plus the size of the compressed vocab -- and that size matters beyond bounds
    checking, because every hash multiplier is derived from it.
    """
    from tokenizers import Regex, normalizers

    # a private-use char, so a token that is exactly one space survives Strip() instead of
    # collapsing to the empty string and merging with unrelated tokens
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # the raw Rust tokenizer, matching what training decodes with (no clean_up_tokenization_spaces)
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # a partial UTF-8 byte token: nothing to normalize, so key it by its raw form
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> torch.Tensor:
    """One multiplier per (layer, lookback), from a per-layer RNG so layers hash differently.

    Kept odd, and bounded so that `token_id * multiplier` cannot overflow int64.
    """
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    """Bucket layout of the n-gram hash tables.

    A position is hashed as `max_ngram_size - 1` n-grams (2-gram .. max_ngram_size-gram), each split
    over `n_heads` heads. Every (n-gram size, head) pair owns its own prime-sized bucket range in the
    layer's table; the primes are drawn in order and never reused, which keeps the ranges disjoint.
    """

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]  # table rows, per engram layer
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][n-gram size][head] bucket modulus
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args) -> "EngramLayout | None":
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = args.engram_max_ngram_size, args.engram_n_heads
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], args.engram_vocab_size - 1
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(args.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=args.engram_head_dim,
        )


# --- REF's parts

_TOKEN_MAPS: dict[Path, tuple[list[int], int]] = {}


def compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """build_compressed_token_map(tokenizer), built once per process for each tokenizer file (`tokenizer.path`);
    a tokenizer without a path gets a fresh map."""
    path = getattr(tokenizer, "path", None)
    if path is None:
        return build_compressed_token_map(tokenizer)
    key = Path(path).resolve()
    if key not in _TOKEN_MAPS:
        _TOKEN_MAPS[key] = build_compressed_token_map(tokenizer)
    return _TOKEN_MAPS[key]


class NgramHash:
    """NgramHashState, E 129-184, without the token mask (vision is out). Instead of the max_batch_size x
    max_seq_len cache it keeps the compressed ids of every call since the prefill, so decode looks back across
    steps and into the prefill."""

    def __init__(self, args, layout: EngramLayout, tokenizer):
        self.layout = layout
        token_map, vocab_size = compressed_token_map(tokenizer)
        # every hash multiplier derives from the compressed vocab size, so a mismatch rehashes the whole table
        assert vocab_size == args.engram_compressed_vocab_size, (vocab_size, args.engram_compressed_vocab_size)
        self.pad_id = token_map[args.engram_pad_id]
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        self.primes = torch.tensor(layout.primes)
        self.offsets = torch.tensor(np.array(offsets))
        self.multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
        self.token_map = torch.tensor(token_map)
        self.reset()

    def reset(self) -> None:
        self.history: torch.Tensor | None = None  # [B, start_pos] compressed ids

    def __call__(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        """The hash ids of input_ids [B, T] at start_pos, [B, T, n_engram_layers, n_hash_cols]. start_pos 0 starts
        a new history; any other start_pos must continue the history with the same B."""
        batch, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]
        if start_pos == 0:
            history = compressed
        else:
            have = None if self.history is None else tuple(self.history.shape)
            if have != (batch, start_pos):
                raise ValueError(f"start_pos {start_pos} with B = {batch} does not continue the history {have}")
            history = torch.cat([self.history, compressed], dim=1)
        self.history = history

        positions = torch.arange(start_pos, start_pos + seqlen).expand(batch, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = history.gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)  # [B, T, max_ngram_size]

        # E 177-184: the running XOR after step i is the hash of the (i+1)-gram, in its own prime-sized range
        products = tokens.unsqueeze(2) * self.multipliers  # [B, T, n_engram_layers, max_ngram_size]
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class Engram:
    """ParallelEngramEmbedding and Engram, L296-365, before block `layer.layer`: rows come from the source's
    engram_rows, wkv goes through the model's linear() call site. `layer` is the block's _Layer (fire, model)."""

    _DENSE = ("wkv.weight", "q_weight", "k_weight")

    def __init__(self, layer, layout: EngramLayout):
        self.L = layer
        self.index = layout.layer_ids.index(layer.layer)  # the layer's slice of the hash ids
        self.prefix = f"layers.{layer.layer}.engram."
        self.w: dict[str, torch.Tensor] | None = None

    def forward(self, call, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        """x [B, T, hc_mult, dim]; hash_ids [B, T, n_engram_layers, n_hash_cols], all Engram layers' ids."""
        L, model = self.L, self.L.model
        if self.w is None:
            self.w = {k: model._read(self.prefix + k) for k in self._DENSE}
        dim, hc_mult, eps = L.args.dim, L.args.hc_mult, L.args.norm_eps
        x = L.fire(call, "engram.in", x)
        hash_ids = L.fire(call, "engram.hash", hash_ids[:, :, self.index].contiguous())
        rows = L.fire(call, "engram.rows", model.source.engram_rows(L.layer, hash_ids))
        kv = model._linear(rows.flatten(-2), self.prefix + "wkv.weight", self.w["wkv.weight"])
        kv = L.fire(call, "engram.kv", kv)
        key, value = kv.split([hc_mult * dim, dim], dim=-1)
        key = key.float().unflatten(-1, (hc_mult, dim))
        weight = self.w["q_weight"].float() * self.w["k_weight"].float()
        h = x.float()
        # normalized per (token, hc copy) over dim, not jointly over the copies
        rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
        dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
        # signed sqrt before the sigmoid, matching the training kernel
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        gate = L.fire(call, "engram.gate", gate)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
