# SPDX-License-Identifier: Apache-2.0
"""The mini sources every CONVERT host test runs on: a small checkpoint in the original layout and the 4 ISTA IQ2_XS
shards, written deterministically from (shape, seed) with no model files."""

import dataclasses
import errno
import functools
import json
import math
import os
import re
from pathlib import Path

import gguf
import numpy as np
import tokenizers
import torch
from gguf import GGMLQuantizationType, GGUFValueType
from safetensors.torch import save_file
from tokenizers import AddedToken, decoders, models, pre_tokenizers

from ttiom.convert.hollow import filler_range, write_hollow_header  # noqa: F401 (the tests' hollow files)
from ttiom.ref import ista
from ttiom.ref import tokenizer as ref_tokenizer
from ttiom.ref.engram import EngramLayout, NgramHash, build_compressed_token_map
from ttiom.ref.testing import write_checkpoint
from ttiom.ref.tokenizer import Tokenizer
from ttiom.ref.weights import ModelArgs, config

ENGRAM_N_HEADS = 8
ENGRAM_MAX_NGRAM_SIZE = 4
ENGRAM_HEAD_DIM = 256  # LOADER's 264-B rows
ENGRAM_PAD_ID = 2
IQ_BLOCK = 256  # values per block of every IQ type, along K


@dataclasses.dataclass(frozen=True)
class MiniShape:
    layers: int = 4
    experts: int = 8
    hidden: int = 512
    intermediate: int = 256
    engram_layers: tuple[int, ...] = (0, 1)
    engram_vocab_size: int = 64
    hc_mult: int = 4  # the residual copies; sets the rows of each Engram wkv, hidden * (hc_mult + 1)

    def __post_init__(self):
        if self.layers < 4:
            raise ValueError(f"MiniShape: {self.layers} layers, at least 4 needed for every layer role")
        if self.experts < 1:
            raise ValueError(f"MiniShape: {self.experts} experts")
        if self.hc_mult < 1:
            raise ValueError(f"MiniShape: hc_mult {self.hc_mult}")
        for name in ("hidden", "intermediate"):
            value = getattr(self, name)
            if value <= 0 or value % IQ_BLOCK:
                raise ValueError(f"MiniShape: {name} {value} is not a positive multiple of {IQ_BLOCK}")
        layers = self.engram_layers
        if len(layers) != 2 or len(set(layers)) != 2 or not all(0 <= x < self.layers for x in layers):
            raise ValueError(f"MiniShape: Engram layers {layers} must be 2 distinct layers below {self.layers}")

    @property
    def engram_rows(self) -> tuple[int, ...]:
        """Per Engram layer, the sum of its 24 primes: every hashed row id is a row."""
        args = ModelArgs(
            engram_layer_ids=self.engram_layers,
            engram_max_ngram_size=ENGRAM_MAX_NGRAM_SIZE,
            engram_n_heads=ENGRAM_N_HEADS,
            engram_vocab_size=self.engram_vocab_size,
        )
        layout = EngramLayout.from_args(args)
        return tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in layout.primes)


DEFAULT_SHAPE = MiniShape()

# The tokenizer: ids 0-2 special (as the real one, also in the BPE vocab), the 256 byte tokens, then merges.
SPECIAL_TOKENS = ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>")
# Merges in rank order; every merged token is in the vocab after the byte tokens. "The"/"the"/"THE"/"Ġthe"/"thé"
# normalize alike, and the whitespace runs alike with "Ġ" or "Ċ".
_MERGES = [
    ("t", "h"),
    ("th", "e"),
    ("T", "h"),
    ("Th", "e"),
    ("T", "H"),
    ("TH", "E"),
    ("Ġ", "the"),
    ("Ã", "©"),
    ("th", "Ã©"),
    ("Ġ", "Ġ"),
    ("ĠĠ", "ĠĠ"),
    ("Ċ", "Ċ"),
]


def _bytes_to_unicode() -> list[str]:
    """GPT-2's printable character of each byte, in byte order (what ByteLevel maps bytes to)."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars, extra = {}, 0
    for b in range(256):
        if b in printable:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + extra)
            extra += 1
    return [chars[b] for b in range(256)]


def _tokenizer() -> tokenizers.Tokenizer:
    tokens = [*SPECIAL_TOKENS, *_bytes_to_unicode(), *(a + b for a, b in _MERGES)]
    vocab = {token: i for i, token in enumerate(tokens)}
    tok = tokenizers.Tokenizer(models.BPE(vocab, list(_MERGES)))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL_TOKENS])
    return tok


@functools.cache
def _compressed_vocab() -> tuple[int, int]:
    """(vocab size, compressed vocab size) of the fixed tokenizer."""
    tok = Tokenizer(_tokenizer())
    return len(tok), build_compressed_token_map(tok)[1]


def mini_args(shape: MiniShape = DEFAULT_SHAPE) -> ModelArgs:
    """The mini checkpoint's ModelArgs: layer 0 plain, 1 KV and index source with ratio 2, 2 KV and index source with
    ratio 1, 3 index source only, the rest plain; one MTP layer."""
    vocab, compressed = _compressed_vocab()
    return ModelArgs(
        vocab_size=vocab,
        dim=shape.hidden,
        moe_inter_dim=shape.intermediate,
        n_layers=shape.layers,
        n_mtp_layers=1,
        n_heads=8,
        n_routed_experts=shape.experts,
        n_activated_experts=2,
        q_lora_rank=128,
        head_dim=64,
        o_groups=2,
        o_lora_rank=64,
        compress_ratios=(0, 2, 1, 1) + (0,) * (shape.layers - 4) + (0,),
        kv_source_layers=(1, 2),
        index_source_layers=(1, 2, 3),
        index_n_heads=4,
        index_head_dim=32,
        hc_mult=shape.hc_mult,
        engram_layer_ids=shape.engram_layers,
        engram_num_embeddings=shape.engram_rows,
        engram_max_ngram_size=ENGRAM_MAX_NGRAM_SIZE,
        engram_vocab_size=shape.engram_vocab_size,
        engram_n_heads=ENGRAM_N_HEADS,
        engram_head_dim=ENGRAM_HEAD_DIM,
        engram_pad_id=ENGRAM_PAD_ID,
        engram_compressed_vocab_size=compressed,
    )


def _excluded(args: ModelArgs, seed: int) -> dict[str, torch.Tensor]:
    """The checkpoint tensors the converter leaves out (docs/formats.md § Mapping from the checkpoint, second table),
    under real names: MTP with an FP8 and an FP4 weight with their scales, vision, aligner and the image embeddings.
    Random values, FP8 without its NaN codes: nothing reads them but the exclusion check."""
    rng = np.random.default_rng(seed)
    d, inter, q = args.dim, args.moe_inter_dim, args.q_lora_rank

    def codes(*shape):
        x = rng.integers(0, 256, shape, dtype=np.uint8)
        while (nan := (x & 0x7F) == 0x7F).any():
            x[nan] = rng.integers(0, 256, int(nan.sum()), dtype=np.uint8)
        return torch.from_numpy(x)

    def scales(*shape):
        return torch.from_numpy(rng.integers(120, 131, shape, dtype=np.uint8)).view(torch.float8_e8m0fnu)

    def bf16(*shape):
        return torch.from_numpy(rng.standard_normal(shape, np.float32)).bfloat16()

    return {
        "mtp.0.attn.wq_a.weight": codes(q, d).view(torch.float8_e4m3fn),
        "mtp.0.attn.wq_a.scale": scales(-(-q // 32), -(-d // 32)),
        "mtp.0.ffn.experts.0.w1.weight": torch.from_numpy(rng.integers(-128, 128, (inter, d // 2), dtype=np.int8)),
        "mtp.0.ffn.experts.0.w1.scale": scales(inter, d // 32),
        "mtp.0.attn_norm.weight": bf16(d),
        "vision.patch_embed.proj.weight": bf16(64, 3 * 14 * 14),
        "aligner.w1.weight": bf16(d, 64),
        "aligner.w1.bias": bf16(d),
        **{f"image_{name}": bf16(d) for name in ("start", "end", "newline")},
    }


def _hf_config(args: ModelArgs) -> dict:
    """A small HF-style config.json; stored verbatim by the converter, parsed by nothing."""
    return {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "vocab_size": args.vocab_size,
        "hidden_size": args.dim,
        "moe_intermediate_size": args.moe_inter_dim,
        "num_hidden_layers": args.n_layers,
        "num_nextn_predict_layers": args.n_mtp_layers,
        "num_attention_heads": args.n_heads,
        "n_routed_experts": args.n_routed_experts,
        "num_experts_per_tok": args.n_activated_experts,
        "torch_dtype": "bfloat16",
    }


def write_mini_checkpoint(dir: Path | str, shape: MiniShape = DEFAULT_SHAPE, seed: int = 0) -> Path:
    """The mini checkpoint of mini_args(shape) in `dir`: write_checkpoint's shards plus one more with the excluded
    tensors, the index, inference/config.json, config.json and tokenizer.json. Returns `dir`."""
    root = Path(dir)
    args = mini_args(shape)
    write_checkpoint(root, args, seed)
    index_path = root / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    shards = sorted(set(weight_map.values()))
    n = len(shards) + 1
    renamed = {old: re.sub(r"-of-\d{5}\.", f"-of-{n:05d}.", old) for old in shards}
    for old, new in renamed.items():
        (root / old).rename(root / new)
    weight_map = {name: renamed[shard] for name, shard in weight_map.items()}
    excluded = _excluded(args, seed)
    last = f"model-{n:05d}-of-{n:05d}.safetensors"
    save_file(excluded, root / last)
    weight_map |= {name: last for name in excluded}
    total = sum(math.prod(t.shape) * t.element_size() for t in excluded.values())
    total += json.loads(index_path.read_text())["metadata"]["total_size"]
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    index_path.write_text(json.dumps(index, indent=2))
    (root / "config.json").write_text(json.dumps(_hf_config(args), indent=2))
    (root / "tokenizer.json").write_text(_tokenizer().to_str())
    return root


Q = GGMLQuantizationType
V = GGUFValueType
ISTA_ARCH = "deepseek41"
ISTA_STEM = ista.shard_files("IQ2_XS")[0].removesuffix(f"-00001-of-{ista.N_SHARDS:05d}.gguf")
MATRICES = ("gate", "up", "down")
STORED = ("gate", "down", "up")  # ISTA's order within a layer
# (gate = up, down) of layers 0-3, repeated by further layers: all four IQ types of the Host Variants, on gate and
# on down
TYPE_CYCLE = ((Q.IQ2_XXS, Q.IQ2_XXS), (Q.IQ2_XXS, Q.IQ2_XS), (Q.IQ2_S, Q.IQ2_XXS), (Q.IQ3_XXS, Q.IQ2_S))


def model_shape(shape: MiniShape = DEFAULT_SHAPE) -> dict:
    """LOADER's (and VERIFY's) ModelShape of the mini sources."""
    return {
        "layers": shape.layers,
        "experts": shape.experts,
        "hidden": shape.hidden,
        "intermediate": shape.intermediate,
        "ista_tensors": 4 + 4 * shape.layers + 1,
    }


def _ista_kvs(args: ModelArgs, tok: Tokenizer) -> list[tuple]:
    """Shard 1's keys after general.architecture, with the real shard 1's types; split.* follow from split mode."""
    backend = tok.backend_tokenizer
    p = f"{ISTA_ARCH}."
    return [
        (p + "block_count", V.UINT32, args.n_layers),
        (p + "expert_count", V.UINT32, args.n_routed_experts),
        (p + "embedding_length", V.UINT32, args.dim),
        (p + "expert_feed_forward_length", V.UINT32, args.moe_inter_dim),
        (p + "expert_used_count", V.UINT32, args.n_activated_experts),
        (p + "swiglu_clamp_exp", V.ARRAY, [float(args.swiglu_limit)] * args.n_layers, V.FLOAT32),
        (p + "engram.layer_ids", V.ARRAY, list(args.engram_layer_ids), V.INT32),
        (p + "engram.num_embeddings", V.ARRAY, list(args.engram_num_embeddings), V.INT32),
        (p + "engram_head_dim", V.UINT32, args.engram_head_dim),
        (p + "engram_n_heads", V.UINT32, args.engram_n_heads),
        (p + "engram_max_ngram_size", V.UINT32, args.engram_max_ngram_size),
        (p + "engram_vocab_size", V.UINT32, args.engram_vocab_size),
        (p + "engram_compressed_vocab_size", V.UINT32, args.engram_compressed_vocab_size),
        (p + "engram_pad_token_id", V.UINT32, args.engram_pad_id),
        ("tokenizer.ggml.model", V.STRING, "gpt2"),
        ("tokenizer.ggml.pre", V.STRING, "joyai-llm"),
        ("tokenizer.ggml.tokens", V.ARRAY, [backend.id_to_token(i) for i in range(len(tok))], V.STRING),
    ]


def _engram_tables(args: ModelArgs, tok: Tokenizer) -> list[tuple[str, np.ndarray]]:
    """ISTA's 4 hash tables, numpy order one row per table: ne [vocab], [24, 2], [24, 2], [4, 2]."""
    h = NgramHash(args, EngramLayout.from_args(args), tok)
    n = len(args.engram_layer_ids)
    return [
        ("engram_token_map.weight", h.token_map.numpy().astype(np.int32)),
        ("engram_primes.weight", h.primes.reshape(n, -1).numpy().astype(np.int64)),
        ("engram_offsets.weight", h.offsets.reshape(n, -1).numpy().astype(np.int64)),
        ("engram_multipliers.weight", h.multipliers.numpy().astype(np.int64)),
    ]


def write_mini_ista(
    dir: Path | str,
    checkpoint_dir: Path | str,
    types: dict[tuple[int, str], GGMLQuantizationType] | None = None,
    seed: int = 0,
) -> Path:
    """The 4 ISTA IQ2_XS shards for the checkpoint in `checkpoint_dir`, under the real names in `dir`, written in
    gguf-py's split mode, so shards 2-4 hold only the split keys. Layout: shard 1 = the 4 engram_* tensors and layer
    0; shard 2 = layer 1's attn_norm, gate and down; shard 3 = layer 1's up (a split layer, like real 21) and layers
    2 ... L/2; shard 4 = the other layers and output.weight. Each layer: attn_norm (F32), then gate, down, up.

    `types` maps (layer, matrix) to the expert matrix's type over TYPE_CYCLE; the payloads are random bytes of the
    type's size. Returns `dir`."""
    root = Path(dir)
    args = config(checkpoint_dir)
    tok = ref_tokenizer.load(Path(checkpoint_dir) / "tokenizer.json")
    layers, d, inter, experts = args.n_layers, args.dim, args.moe_inter_dim, args.n_routed_experts
    types = dict(types or {})
    unknown = [key for key in types if key[1] not in MATRICES or not 0 <= key[0] < layers]
    if unknown:
        raise ValueError(f"write_mini_ista: no expert matrix {unknown}")

    def expert(layer: int, matrix: str) -> tuple[str, GGMLQuantizationType, list[int]]:
        name = f"blk.{layer}.ffn_{matrix}_exps.weight"
        gate, down = TYPE_CYCLE[layer % len(TYPE_CYCLE)]
        t = types.get((layer, matrix), down if matrix == "down" else gate)
        ne = [inter, d, experts] if matrix == "down" else [d, inter, experts]
        if ne[0] % gguf.GGML_QUANT_SIZES[t][0]:
            raise ValueError(f"{name}: {t.name} blocks of {gguf.GGML_QUANT_SIZES[t][0]} do not divide K = {ne[0]}")
        return name, t, ne

    def layer(n: int, matrices=STORED, norm=True) -> list[tuple]:
        return [(f"blk.{n}.attn_norm.weight", Q.F32, [d])] * norm + [expert(n, m) for m in matrices]

    middle = range(2, layers // 2 + 1)
    shards = [
        layer(0),
        layer(1, ("gate", "down")),
        layer(1, ("up",), norm=False) + [s for n in middle for s in layer(n)],
        [s for n in range(middle.stop, layers) for s in layer(n)] + [("output.weight", Q.F32, [d, args.vocab_size])],
    ]
    kvs, tables = _ista_kvs(args, tok), _engram_tables(args, tok)

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(root / f"{ISTA_STEM}.gguf", ISTA_ARCH)
    for key, vtype, value, *sub in kvs:
        writer.add_key_value(key, value, vtype, sub[0] if sub else None)
    for name, table in tables:
        writer.add_tensor(name, table)
    for index, specs in enumerate(shards):
        if index:
            writer.tensors.append({})  # a shard boundary, as gguf-py's split mode makes one
        for name, t, ne in specs:
            block, size = gguf.GGML_QUANT_SIZES[t]
            byte_shape = (*reversed(ne[1:]), ne[0] // block * size)
            payload = np.frombuffer(rng.bytes(math.prod(byte_shape)), np.uint8).reshape(byte_shape)
            writer.add_tensor(name, payload, raw_dtype=t)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return root


MINI_PROFILE_TOKENS = 1000
MINI_PROFILE_SOURCE = "ttiom.convert.testing"


def write_mini_profile(path: Path | str, shape: MiniShape = DEFAULT_SHAPE, seed: int = 0) -> Path:
    """A Usage Profile of the mini layers × experts at `path`: per layer, k · tokens picks drawn uniformly over the
    experts (k = the mini n_activated_experts). Returns `path`."""
    from ttiom.convert.plan import MODEL_NAME
    from ttiom.ref import usage_profile

    k = mini_args(shape).n_activated_experts
    rng = np.random.default_rng(seed)
    counts = np.stack(
        [rng.multinomial(k * MINI_PROFILE_TOKENS, [1 / shape.experts] * shape.experts) for _ in range(shape.layers)]
    )
    profile = usage_profile.UsageProfile(counts, k, MINI_PROFILE_TOKENS, MINI_PROFILE_SOURCE, MODEL_NAME)
    usage_profile.write(path, profile)
    return Path(path)


@dataclasses.dataclass(frozen=True)
class MiniDir:
    checkpoint: Path
    ista: Path
    profile: Path
    model: Path
    model_shape: dict  # model_shape(shape): VERIFY's and LOADER's ModelShape


def build_mini_dir(
    root: Path | str, shape: MiniShape = DEFAULT_SHAPE, seed: int = 0, jobs: int = 2, host_pack: bool = True
) -> MiniDir:
    """The mini sources in root/checkpoint, root/ista and root/profile/usage-profile.shipped, and the Model
    Directory ttiom-convert build makes of them in root/model; host_pack False: without its Host Pack (build's
    HOST_PACK off for this build)."""
    from ttiom.convert import build

    root = Path(root)
    d = MiniDir(
        root / "checkpoint",
        root / "ista",
        root / "profile" / "usage-profile.shipped",
        root / "model",
        model_shape(shape),
    )
    write_mini_checkpoint(d.checkpoint, shape, seed)
    write_mini_ista(d.ista, d.checkpoint, seed=seed)
    d.profile.parent.mkdir(parents=True, exist_ok=True)
    write_mini_profile(d.profile, shape, seed)
    switch = build.HOST_PACK
    build.HOST_PACK = host_pack
    try:
        build.build(d.checkpoint, d.ista, d.model, jobs, False, profile=d.profile)
    finally:
        build.HOST_PACK = switch
    return d


# A test's copy of a Model Directory hard-links its files over this size (the Pack, the Engram File, the shards) to one
# shared writable copy, and copies only the smaller ones (docs/TESTING_MANUAL.md § Test disk writes).
LINKED = 64 << 10


def restore_blocks(path: Path | str, want: bytes, block: int = 4096) -> None:
    """path back to `want`'s bytes and size, rewriting only the blocks that differ: a test's in-place change to a
    shared copy is undone at the cost of the blocks it changed."""
    with open(path, "r+b") as f:
        have = f.read()
        for at in range(0, len(want), block):
            if have[at : at + block] != want[at : at + block]:
                f.seek(at)
                f.write(want[at : at + block])
        f.truncate(len(want))


def copy_sparse(src: Path | str, dst: Path | str, skip: tuple[int, int] = (0, 0)) -> Path:
    """dst, a copy of src that writes only src's data extents (SEEK_DATA / SEEK_HOLE), so that its holes stay holes: a
    test's copy of a header written by write_header costs its D bytes, not the file's size. skip: a byte range
    [start, end) left as a hole too."""
    with open(src, "rb") as f, open(dst, "wb") as g:
        size, at = os.fstat(f.fileno()).st_size, 0
        while at < size:
            try:
                start = os.lseek(f.fileno(), at, os.SEEK_DATA)
            except OSError as error:
                if error.errno != errno.ENXIO:  # ENXIO: only a hole is left
                    raise
                break
            end = os.lseek(f.fileno(), start, os.SEEK_HOLE)
            for a, b in (
                ((start, min(end, skip[0])), (max(start, skip[1]), end)) if skip[0] < skip[1] else ((start, end),)
            ):
                f.seek(a)
                g.seek(a)
                while a < b:
                    chunk = f.read(min(b - a, 1 << 24))
                    g.write(chunk)
                    a += len(chunk)
            at = end
        g.truncate(size)
    return Path(dst)


def hollow_copy(src: Path | str, dst: Path | str, arch: str) -> Path:
    """dst, a sparse copy of the fixed-D GGUF src (copy_sparse) without its filler's value, left as a hole."""
    return copy_sparse(src, dst, skip=filler_range(src, arch))
