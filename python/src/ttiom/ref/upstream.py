# SPDX-License-Identifier: Apache-2.0
"""The sha256 pins of the upstream checkpoint files REF reads as code or as a recipe (Epic § Validation, tier 1)."""

import hashlib
from pathlib import Path

from ttiom import paths

# path relative to $TTIOM_CHECKPOINT_DIR -> sha256
PINS: dict[str, str] = {
    "inference/model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "inference/kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "inference/engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "inference/convert.py": "035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76",
    "inference/config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "model.safetensors.index.json": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
    "encoding/encoding.py": "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
}


class UpstreamMismatch(ValueError):
    pass


_hashes: dict[tuple[str, int, int], str] = {}  # (path, size, mtime_ns) -> sha256


def sha256(path: Path) -> str:
    """The sha256 of a file, cached by (path, size, mtime)."""
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _hashes:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        _hashes[key] = h.hexdigest()
    return _hashes[key]


def verify(*relpaths: str) -> None:
    """Raises UpstreamMismatch unless each file under paths.checkpoint_dir() has its pinned sha256."""
    root = paths.checkpoint_dir()
    for rel in relpaths:
        if rel not in PINS:
            raise ValueError(f"{rel} is not pinned in ttiom.ref.upstream.PINS")
        actual = sha256(root / rel)
        if actual != PINS[rel]:
            raise UpstreamMismatch(f"{root / rel}: {rel} has sha256 {actual}, expected {PINS[rel]}")
