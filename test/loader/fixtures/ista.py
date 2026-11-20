# SPDX-License-Identifier: Apache-2.0
"""The 4 synthetic ISTA IQ2_XS shards for IstaGguf, under the real names in OUT/model/.

Written with gguf-py's split mode, so shards 2-4 hold only the 3 split keys, as the real ones do.
Layout (L >= 3 layers, each layer: attn_norm, then gate, down, up as ISTA stores them):
shard 1 = the 4 engram tensors and layer 0; shard 2 = layer 1's norm, gate and down; shard 3 = layer 1's up
(the split layer, like real layer 21) and the next (L - 2) // 2 layers; shard 4 = the other layers and
output.weight. The expert types run round-robin over the layers through the 4 ISTA types, gate and up of one type
per layer, down the next type (the Host Pack's rule, docs/formats.md § Host Pack).

record["ista"]: "shape" (layers, experts, hidden, intermediate, tensors), "shards" (describe_gguf of each,
shard 1 with its "kv"), "experts" (per layer and matrix gate, up, down: name, shard, type, ne, offset, size,
slice_bytes), with the offsets computed here from the slice table and asserted against GGUFReader's.
"""

import argparse
from pathlib import Path

import gguf
import numpy as np

from . import common

V = gguf.GGUFValueType
T = gguf.GGMLQuantizationType
ARCH = "deepseek41"
STEM = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS"
SHARDS = 4
ALIGNMENT = 32  # gguf-py's default; the shards have no general.alignment

TYPES = [T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.IQ3_XXS]
SLICE_TABLE = {T.IQ2_XXS: (256, 66), T.IQ2_XS: (256, 74), T.IQ2_S: (256, 82), T.IQ3_XXS: (256, 98)}  # b, s
MATRICES = ["gate", "up", "down"]  # Matrix order
STORED = ["gate", "down", "up"]  # ISTA's order within a layer
N_TOKENS = 16
OUTPUT_ROWS = 16


def shard_name(index: int) -> str:
    return gguf.gguf_writer.SHARD_NAME_FORMAT.format(STEM, index + 1, SHARDS)


def expert_type(layer: int, matrix: str) -> T:
    return TYPES[(layer + (matrix == "down")) % len(TYPES)]


def expert_ne(args: argparse.Namespace, matrix: str) -> list[int]:
    """GGUF ne [K, N, X]."""
    if matrix == "down":
        return [args.intermediate, args.hidden, args.experts]
    return [args.hidden, args.intermediate, args.experts]


def slice_bytes(type_: T, ne: list[int]) -> int:
    """docs/formats.md § Host Variants: N * (K / b * s)."""
    b, s = SLICE_TABLE[type_]
    return ne[1] * (ne[0] // b * s)


def _shard1_kvs(args: argparse.Namespace) -> list[tuple]:
    """After general.architecture, with the real shard 1's key types; split.* follow from split mode."""
    tokens = [f"tok{i}" for i in range(N_TOKENS)]
    return [
        ("deepseek41.block_count", V.UINT32, args.layers),
        ("deepseek41.expert_count", V.UINT32, args.experts),
        ("deepseek41.embedding_length", V.UINT32, args.hidden),
        ("deepseek41.expert_feed_forward_length", V.UINT32, args.intermediate),
        ("deepseek41.expert_used_count", V.UINT32, min(6, args.experts)),
        ("deepseek41.swiglu_clamp_exp", V.ARRAY, [10.0] * args.layers, V.FLOAT32),
        ("deepseek41.swiglu_clamp_shexp", V.ARRAY, [10.0] * args.layers, V.FLOAT32),
        ("deepseek41.engram.layer_ids", V.ARRAY, [1, 14], V.INT32),
        ("deepseek41.engram.num_embeddings", V.ARRAY, [1009, 1013], V.INT32),
        ("deepseek41.engram_head_dim", V.UINT32, 32),
        ("deepseek41.engram_n_heads", V.UINT32, 8),
        ("deepseek41.engram_pad_token_id", V.UINT32, 2),
        ("tokenizer.ggml.model", V.STRING, "gpt2"),
        ("tokenizer.ggml.pre", V.STRING, "joyai-llm"),
        ("tokenizer.ggml.tokens", V.ARRAY, tokens, V.STRING),
    ]


def _payload(rng: np.random.Generator, type_: T, ne: list[int]) -> bytes:
    block_elems, block_bytes = gguf.GGML_QUANT_SIZES[type_]
    size = int(np.prod(ne)) // block_elems * block_bytes
    return rng.integers(0, 256, size, dtype=np.uint8).tobytes()


def _layer(args: argparse.Namespace, layer: int, matrices: list[str], norm: bool) -> list[tuple]:
    """(name, type, ne) of a layer's attn_norm (if norm) and the given expert matrices."""
    specs = [(f"blk.{layer}.attn_norm.weight", T.F32, [args.hidden])] if norm else []
    specs += [(f"blk.{layer}.ffn_{m}_exps.weight", expert_type(layer, m), expert_ne(args, m)) for m in matrices]
    return specs


def _shards(args: argparse.Namespace) -> list[list[tuple]]:
    """(name, type, ne) per shard, in file order (module docstring)."""
    engram = [
        ("engram_token_map.weight", T.I32, [N_TOKENS]),
        ("engram_primes.weight", T.I64, [24, 2]),
        ("engram_offsets.weight", T.I64, [24, 2]),
        ("engram_multipliers.weight", T.I64, [4, 2]),
    ]
    third_end = 2 + (args.layers - 2) // 2
    shard3 = _layer(args, 1, ["up"], norm=False)
    for layer in range(2, third_end):
        shard3 += _layer(args, layer, STORED, norm=True)
    shard4 = []
    for layer in range(third_end, args.layers):
        shard4 += _layer(args, layer, STORED, norm=True)
    shard4.append(("output.weight", T.F32, [args.hidden, OUTPUT_ROWS]))
    return [engram + _layer(args, 0, STORED, norm=True), _layer(args, 1, ["gate", "down"], norm=True), shard3, shard4]


def _padded(size: int) -> int:
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    model = out / "model"
    model.mkdir(exist_ok=True)  # ENGRAM and PACK write OUT/model/ too
    rng = np.random.default_rng(0x157A)
    shards = _shards(args)
    total = sum(len(s) for s in shards)
    kvs = _shard1_kvs(args)

    writer = common.Writer(model / f"{STEM}.gguf", ARCH)
    common.add_kvs(writer, kvs)
    for index, specs in enumerate(shards):
        if index:
            writer.tensors.append({})  # a shard boundary, as gguf-py's small_first_shard makes one
        for name, type_, ne in specs:
            common.add_raw_tensor(writer, name, type_, ne, _payload(rng, type_, ne))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    described = [common.describe_gguf(model / shard_name(i), out) for i in range(SHARDS)]
    split_kvs = [("split.no", V.UINT16, 0), ("split.count", V.UINT16, SHARDS), ("split.tensors.count", V.INT32, total)]
    described[0]["kv"] = [common.kv_record(*kv) for kv in [("general.architecture", V.STRING, ARCH), *kvs, *split_kvs]]
    for index in range(SHARDS):
        fields = gguf.GGUFReader(model / shard_name(index)).fields
        keys = [key for key in fields if not key.startswith("GGUF.")]  # gguf-py's pseudo-fields of the header
        expected = [kv["key"] for kv in described[0]["kv"]] if index == 0 else [k for k, *_ in split_kvs]
        assert keys == expected, f"shard {index + 1}: keys {keys}, expected {expected}"
        split = [fields[k].contents() for k, *_ in split_kvs]
        assert split == [index, SHARDS, total], f"shard {index + 1}: split keys {split}"

    # Offsets from the slice table and padded sizes on top of the data offset; GGUFReader must agree.
    experts = {}
    for index, specs in enumerate(shards):
        offset = described[index]["data_offset"]
        for (name, type_, ne), seen in zip(specs, described[index]["tensors"], strict=True):
            size = int(np.prod(ne)) // gguf.GGML_QUANT_SIZES[type_][0] * gguf.GGML_QUANT_SIZES[type_][1]
            assert (seen["name"], seen["offset"], seen["size"]) == (name, offset, size), (name, seen, offset, size)
            if "_exps." in name:
                one = slice_bytes(type_, ne)
                assert one * ne[2] == size, name
                experts[name] = {"shard": index, "type": type_.name, "ne": ne, "offset": offset, "size": size}
                experts[name]["slice_bytes"] = one
            offset += _padded(size)

    record["ista"] = {
        "shape": {
            "layers": args.layers,
            "experts": args.experts,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
            "tensors": total,
        },
        "shards": described,
        "experts": [
            {"layer": layer, "matrix": m, "name": name} | experts[name]
            for layer in range(args.layers)
            for m in MATRICES
            for name in [f"blk.{layer}.ffn_{m}_exps.weight"]
        ],
    }
