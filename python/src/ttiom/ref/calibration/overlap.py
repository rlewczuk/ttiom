# SPDX-License-Identifier: Apache-2.0
"""The overlap with the Teacher texts: token 13-grams, the texts tokenized raw with the same tokenizer."""

from pathlib import Path

import numpy as np

from ttiom.ref.calibration.render import Renderer

GRAM = 13
OVERLAP_METHOD = "token 13-grams vs the 5 Teacher texts, tokenized raw"


class Grams:
    """The token 13-grams of a set of texts: a u64 rolling hash to find candidates, the exact grams to confirm them."""

    _P = np.uint64(0x9E3779B97F4A7C15)

    def __init__(self, texts: list[np.ndarray]):
        self._exact = {g for ids in texts for g in self._windows(ids)}
        self._hashes = np.unique(np.concatenate([self._hash(ids) for ids in texts] or [np.zeros(0, np.uint64)]))

    @classmethod
    def _hash(cls, ids: np.ndarray) -> np.ndarray:
        n = len(ids) - GRAM + 1
        if n <= 0:
            return np.zeros(0, np.uint64)
        x = ids.astype(np.uint64)
        h = np.zeros(n, np.uint64)
        for j in range(GRAM):
            h = h * cls._P + x[j : j + n]
        return h

    @staticmethod
    def _windows(ids: np.ndarray) -> list[bytes]:
        ids = ids.astype(np.uint32)
        return [ids[i : i + GRAM].tobytes() for i in range(len(ids) - GRAM + 1)]

    def shared(self, ids: np.ndarray) -> set[bytes]:
        """The 13-grams of ids that are also grams of the texts."""
        ids = ids.astype(np.uint32)
        hits = np.flatnonzero(np.isin(self._hash(ids), self._hashes))
        return {g for i in hits if (g := ids[i : i + GRAM].tobytes()) in self._exact}


def teacher_texts(teacher_dir: Path) -> list[Path]:
    files = sorted(Path(teacher_dir).glob("*.txt"))
    if not files:
        raise ValueError(f"{teacher_dir}: no Teacher texts (*.txt)")
    return files


def teacher_grams(teacher_dir: Path, renderer: Renderer) -> Grams:
    """The Teacher texts tokenized raw, without BOS (parent spec § Calibration Set)."""
    return Grams([renderer.encode(f.read_text(encoding="utf-8")) for f in teacher_texts(teacher_dir)])
