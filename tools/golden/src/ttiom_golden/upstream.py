# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's inference/ code from $TTIOM_CHECKPOINT_DIR, checked against pinned sha256 values and imported
unmodified (Epic § Golden data). The pins are those of 002-ENGINE/REF/TOOLS's ttiom.ref.upstream."""

import hashlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path

from ttiom import paths

PINS = {
    "inference/model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "inference/kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "inference/engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "inference/convert.py": "035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76",
    "inference/config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "model.safetensors.index.json": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
    "encoding/encoding.py": "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
}

_LOADED: dict[str, types.ModuleType] = {}


class UpstreamMismatch(ValueError):
    pass


def check(root: Path | str | None = None) -> dict[str, str]:
    """sha256 of every pinned file under root (default $TTIOM_CHECKPOINT_DIR); raises UpstreamMismatch naming each
    file that is missing or differs."""
    root = Path(root) if root is not None else paths.checkpoint_dir()
    bad = []
    for rel, expected in PINS.items():
        path = root / rel
        if not path.is_file():
            bad.append(f"{rel}: missing under {root}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            bad.append(f"{rel}: sha256 {actual}, pinned {expected}")
    if bad:
        raise UpstreamMismatch("upstream sources differ from the pins:\n  " + "\n  ".join(bad))
    return dict(PINS)


def _stub_pil():
    """model.py imports vision.py, which imports PIL; MODEL's harness stubs it the same way."""
    if "PIL" in sys.modules or importlib.util.find_spec("PIL") is not None:
        return
    pil = types.ModuleType("PIL")
    for sub in ("Image", "ImageOps"):
        module = types.ModuleType(f"PIL.{sub}")
        setattr(pil, sub, module)
        sys.modules[f"PIL.{sub}"] = module
    sys.modules["PIL"] = pil


def load(names: list[str] | tuple[str, ...], root: Path | str | None = None) -> dict[str, types.ModuleType]:
    """Check every pinned file, then import the modules names (e.g. ["kernel"], ["model"]) from <root>/inference."""
    check(root)
    root = Path(root) if root is not None else paths.checkpoint_dir()
    inference = str(root / "inference")
    if inference not in sys.path:
        sys.path.insert(0, inference)
    _stub_pil()
    for name in names:
        if name not in _LOADED:
            _LOADED[name] = importlib.import_module(name)
    return {name: _LOADED[name] for name in names}


def sparse_attn_grouped(q, kv, attn_sink, topk_idxs, softmax_scale: float, group: int = 16):
    """kernel.py's sparse_attn called on groups of `group` heads and concatenated along the heads: h = 64 needs
    141 KB of shared memory, sm_120 allows 99 KB. A head's output does not depend on its group (checked bitwise at
    each capture, kernels manifest `checks`)."""
    import torch

    sparse_attn = load(["kernel"])["kernel"].sparse_attn
    h = q.size(2)
    return torch.cat(
        [
            sparse_attn(
                q[:, :, i : i + group].contiguous(), kv, attn_sink[i : i + group].contiguous(), topk_idxs, softmax_scale
            )
            for i in range(0, h, group)
        ],
        dim=2,
    )
