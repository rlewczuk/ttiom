# SPDX-License-Identifier: Apache-2.0
# Tile layout of docs/formats.md § Layout and § Tile byte layout.
import numpy as np
import pytest

from ttiom.convert import tiles


def test_formats_example_element_40_50_is_tile_161_face_index_386():
    m = np.zeros((2304, 5120), dtype=np.float32)
    m[40, 50] = 1.0
    faces = tiles.to_faces(tiles.to_tiles(m))
    assert faces.shape == (72 * 160, 1024)
    assert list(zip(*np.nonzero(faces), strict=True)) == [(161, 386)]


def test_a_1_by_64_matrix_pads_to_32_by_64():
    m = np.arange(1, 65, dtype=np.float32).reshape(1, 64)
    t = tiles.to_tiles(m)
    assert t.shape == (2, 32, 32)
    padded = np.concatenate([t[0], t[1]], axis=1)
    assert padded.shape == (32, 64)
    assert np.array_equal(padded[0], m[0])
    assert not padded[1:].any()


def test_a_1_by_3_matrix_is_one_tile():
    t = tiles.to_tiles(np.array([[1, 2, 3]], dtype=np.uint16))
    assert t.shape == (1, 32, 32)
    assert t.dtype == np.uint16
    assert list(t[0, 0, :4]) == [1, 2, 3, 0]
    assert t.sum() == 6


def test_tiles_are_in_logical_order_over_b_tile_rows_tile_columns():
    b, r, c = 8, 40, 50
    rt, ct = 2, 2
    values = np.arange(1, b * r * c + 1, dtype=np.uint32).reshape(b, r, c)
    t = tiles.to_tiles(values)
    assert t.shape == (b * rt * ct, 32, 32)
    assert t.flags.c_contiguous
    for bi, ri, ci in [(0, 0, 0), (3, 39, 49), (7, 33, 1), (5, 2, 45), (1, 31, 31), (6, 32, 32)]:
        index = bi * rt * ct + (ri // 32) * ct + ci // 32
        assert t[index, ri % 32, ci % 32] == values[bi, ri, ci]
    assert t.astype(np.int64).sum() == values.astype(np.int64).sum()


def test_to_faces_puts_element_i_j_at_256f_plus_16fr_plus_fc():
    i, j = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    tile = (i * 32 + j).astype(np.int32)[None]
    faces = tiles.to_faces(tile)
    assert faces.shape == (1, 1024)
    m = 256 * (2 * (i // 16) + j // 16) + 16 * (i % 16) + j % 16
    assert np.array_equal(faces[0, m], tile[0])


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("shape", [(1, 3), (64, 96), (3, 40, 50), (2, 32, 32)])
def test_tiles_and_faces_round_trip(dtype, shape):
    rng = np.random.default_rng(1)
    m = rng.integers(1, 1000, size=shape).astype(dtype)
    t = tiles.to_tiles(m)
    back = tiles.from_tiles(t, shape)
    expected = m if m.ndim == 3 else m[None]
    assert back.dtype == dtype
    assert back.shape == expected.shape
    assert np.array_equal(back, expected)
    assert np.array_equal(tiles.from_faces(tiles.to_faces(t)), t)


@pytest.mark.parametrize("shape", [(256, 32, 32), (4, 64, 32), (64, 32), (2, 64, 64)])
def test_to_tiles_and_from_tiles_return_a_new_array(shape):
    m = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    m.flags.writeable = False  # like a read-only mapped source tensor
    t = tiles.to_tiles(m)
    assert not np.shares_memory(t, m)
    assert t.flags.c_contiguous and t.flags.writeable
    t.flags.writeable = False
    back = tiles.from_tiles(t, shape)
    assert not np.shares_memory(back, t)
    assert back.flags.c_contiguous and back.flags.writeable
