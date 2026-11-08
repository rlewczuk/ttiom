# SPDX-License-Identifier: Apache-2.0
"""The overlap with the Teacher texts: token 13-grams, the texts tokenized raw with the same tokenizer."""

from pathlib import Path

import numpy as np

from ttiom.ref.calibration.render import Renderer

GRAM = 13
OVERLAP_METHOD = "token 13-grams vs the 5 Teacher texts, tokenized raw"


class Grams:
    """The token grams (13 ids by default) of a set of texts: a u64 rolling hash to find candidates, the exact grams
    to confirm them."""

    _P = np.uint64(0x9E3779B97F4A7C15)

    def __init__(self, texts: list[np.ndarray], gram: int = GRAM):
        self.gram = gram
        self._exact = {g for ids in texts for g in self._windows(ids)}
        self._hashes = np.unique(np.concatenate([self._hash(ids) for ids in texts] or [np.zeros(0, np.uint64)]))

    def _hash(self, ids: np.ndarray) -> np.ndarray:
        n = len(ids) - self.gram + 1
        if n <= 0:
            return np.zeros(0, np.uint64)
        x = ids.astype(np.uint64)
        h = np.zeros(n, np.uint64)
        for j in range(self.gram):
            h = h * self._P + x[j : j + n]
        return h

    def _windows(self, ids: np.ndarray) -> list[bytes]:
        ids = ids.astype(np.uint32)
        return [ids[i : i + self.gram].tobytes() for i in range(len(ids) - self.gram + 1)]

    def positions(self, ids: np.ndarray) -> list[int]:
        """The sorted start indices of the windows of ids that are also grams of the texts."""
        ids = np.asarray(ids).astype(np.uint32)
        hits = np.flatnonzero(np.isin(self._hash(ids), self._hashes))
        return [int(i) for i in hits if ids[i : i + self.gram].tobytes() in self._exact]

    def shared(self, ids: np.ndarray) -> set[bytes]:
        """The grams of ids that are also grams of the texts."""
        ids = np.asarray(ids).astype(np.uint32)
        return {ids[i : i + self.gram].tobytes() for i in self.positions(ids)}


def teacher_texts(teacher_dir: Path) -> list[Path]:
    files = sorted(Path(teacher_dir).glob("*.txt"))
    if not files:
        raise ValueError(f"{teacher_dir}: no Teacher texts (*.txt)")
    return files


def teacher_grams(teacher_dir: Path, renderer: Renderer) -> Grams:
    """The Teacher texts tokenized raw, without BOS (parent spec § Calibration Set)."""
    return Grams([renderer.encode(f.read_text(encoding="utf-8")) for f in teacher_texts(teacher_dir)])
