# SPDX-License-Identifier: Apache-2.0
"""The CPU side of the golden data in $TTIOM_DATA_DIR/refdata (docs/REFDATA.md): readers and comparison metrics.

Metrics take (a, b) with b the golden tensor. Nothing here needs a GPU, so it keeps working after v1.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from ttiom import paths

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


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b|| / ||b|| in float64."""
    _check(a, b)
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm()).item()


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| in float64."""
    _check(a, b)
    return (a.double() - b.double()).abs().max().item()
