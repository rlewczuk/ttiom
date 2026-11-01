# SPDX-License-Identifier: Apache-2.0
"""Test helpers shared by REF's tests: a small checkpoint in the original checkpoint's layout."""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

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
