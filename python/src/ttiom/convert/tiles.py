# SPDX-License-Identifier: Apache-2.0
"""Tile layout of docs/formats.md § Layout and § Tile byte layout: 32 × 32 tiles, 16 × 16 faces."""

import numpy as np

TILE = 32
FACE = 16


def _as_3d(m: np.ndarray) -> np.ndarray:
    if m.ndim == 2:
        return m[None]
    if m.ndim != 3:
        raise ValueError(f"expected a [B, R, C] or [R, C] array, got shape {m.shape}")
    return m


def to_tiles(m: np.ndarray) -> np.ndarray:
    """[B, R, C] (or [R, C]) → a new [n, 32, 32]: zero-padded to whole tiles, tiles in order (b, tr, tc)."""
    m = _as_3d(np.asarray(m))
    b, r, c = m.shape
    rt, ct = -(-r // TILE), -(-c // TILE)
    if (r, c) != (rt * TILE, ct * TILE):
        padded = np.zeros((b, rt * TILE, ct * TILE), dtype=m.dtype)
        padded[:, :r, :c] = m
        m = padded
    t = m.reshape(b, rt, TILE, ct, TILE).transpose(0, 1, 3, 2, 4)
    # Always a copy: with Ct = 1 and no padding the transpose is already contiguous, a view of m.
    return t.copy().reshape(b * rt * ct, TILE, TILE)


def from_tiles(tiles: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of to_tiles: [n, 32, 32] → a new [B, R, C] of `shape` ((B, R, C) or (R, C)), padding dropped."""
    if len(shape) == 2:
        shape = (1, *shape)
    b, r, c = shape
    rt, ct = -(-r // TILE), -(-c // TILE)
    if tiles.shape != (b * rt * ct, TILE, TILE):
        raise ValueError(f"{tiles.shape[0]} tiles do not make a matrix of shape {shape}")
    m = tiles.reshape(b, rt, ct, TILE, TILE).transpose(0, 1, 3, 2, 4).reshape(b, rt * TILE, ct * TILE)
    return m[:, :r, :c].copy()  # a copy even where the slice is a contiguous view of tiles


def to_faces(tiles: np.ndarray) -> np.ndarray:
    """[n, 32, 32] → [n, 1024] in TILED_NFACES order: element (i, j) at m = 256f + 16fr + fc."""
    n = tiles.shape[0]
    f = tiles.reshape(n, 2, FACE, 2, FACE).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(f).reshape(n, TILE * TILE)


def from_faces(faces: np.ndarray) -> np.ndarray:
    """Inverse of to_faces: [n, 1024] → [n, 32, 32]."""
    n = faces.shape[0]
    t = faces.reshape(n, 2, 2, FACE, FACE).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(t).reshape(n, TILE, TILE)
