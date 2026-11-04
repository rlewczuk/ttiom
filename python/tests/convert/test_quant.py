# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.quant against ttiom.ref.quant (torch), the independent oracle."""

import numpy as np
import pytest
import torch

from ttiom.convert import quant
from ttiom.ref import quant as ref

CODES = np.arange(256, dtype=np.uint8)
NAN_E4M3 = (0x7F, 0xFF)


def assert_bits_equal(got: np.ndarray, want: torch.Tensor):
    """Equal shape and dtype float32, equal NaN masks, equal bit patterns elsewhere (plan.md decision 2)."""
    want = want.numpy()
    assert got.dtype == np.float32 and want.dtype == np.float32
    assert got.shape == want.shape
    nan = np.isnan(want)
    np.testing.assert_array_equal(np.isnan(got), nan)
    np.testing.assert_array_equal(got[~nan].view(np.uint32), want[~nan].view(np.uint32))


def test_e4m3_all_codes():
    assert_bits_equal(quant.e4m3_to_f32(CODES), ref.e4m3_to_float(torch.from_numpy(CODES)))
    assert np.isnan(quant.e4m3_to_f32(np.array(NAN_E4M3, np.uint8))).all()


def test_e8m0_all_codes():
    assert_bits_equal(quant.e8m0_to_f32(CODES), ref.e8m0_to_float(torch.from_numpy(CODES)))
    assert np.isnan(quant.e8m0_to_f32(np.array([0xFF], np.uint8))).all()


def test_fp4_all_bytes():
    assert_bits_equal(quant.fp4_to_f32(CODES), ref.unpack_fp4(torch.from_numpy(CODES)))
    assert quant.fp4_to_f32(CODES).shape == (512,)


def test_int8_is_viewed_as_uint8():
    signed = CODES.view(np.int8).reshape(16, 16)
    assert_bits_equal(quant.e4m3_to_f32(signed), ref.e4m3_to_float(torch.from_numpy(signed)))
    assert_bits_equal(quant.fp4_to_f32(signed), ref.unpack_fp4(torch.from_numpy(signed)))
    assert_bits_equal(quant.e8m0_to_f32(signed), ref.e8m0_to_float(torch.from_numpy(CODES.reshape(16, 16))))


@pytest.mark.parametrize("fn", [quant.e4m3_to_f32, quant.e8m0_to_f32, quant.fp4_to_f32])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int32])
def test_decoders_reject_other_dtypes(fn, dtype):
    with pytest.raises(TypeError):
        fn(np.zeros(4, dtype))


def _fp8_codes(rng, shape) -> np.ndarray:
    """Random E4M3 codes without the two NaN codes."""
    codes = rng.integers(0, 256, shape, dtype=np.uint8)
    while (bad := np.isin(codes, NAN_E4M3)).any():
        codes[bad] = rng.integers(0, 256, int(bad.sum()), dtype=np.uint8)
    return codes


def _scales(rng, shape) -> np.ndarray:
    return rng.integers(100, 155, shape, dtype=np.uint8)


@pytest.mark.parametrize("shape", [(1000, 1000), (3, 200, 70), (64, 96)])
def test_dequant_fp8(shape):
    rng = np.random.default_rng(sum(shape))
    w = _fp8_codes(rng, shape)
    scale = _scales(rng, (*shape[:-2], -(-shape[-2] // 32), -(-shape[-1] // 32)))
    want = ref.dequant_fp8(torch.from_numpy(w), torch.from_numpy(scale)).float()
    assert_bits_equal(quant.dequant_fp8(w, scale), want)


def test_dequant_fp8_other_block():
    rng = np.random.default_rng(7)
    w, scale = _fp8_codes(rng, (5, 300)), _scales(rng, (5, 10))
    want = ref.dequant_fp8(torch.from_numpy(w), torch.from_numpy(scale), block=(1, 32)).float()
    assert_bits_equal(quant.dequant_fp8(w, scale, block=(1, 32)), want)


@pytest.mark.parametrize("shape", [(2000, 256), (2, 64, 48)])
def test_dequant_fp4(shape):
    rng = np.random.default_rng(shape[-1])
    w = rng.integers(0, 256, shape, dtype=np.uint8)
    scale = _scales(rng, (*shape[:-1], shape[-1] * 2 // 32))
    want = ref.dequant_fp4(torch.from_numpy(w), torch.from_numpy(scale)).float()
    assert_bits_equal(quant.dequant_fp4(w, scale), want)
    assert_bits_equal(quant.dequant_fp4(w.view(np.int8), scale), want)


def test_dequant_rejects_mismatching_scale_shapes():
    w = np.zeros((64, 70), np.uint8)
    for bad in [(2, 2), (3, 3), (2, 3, 1), (2,)]:
        with pytest.raises(ValueError):
            quant.dequant_fp8(w, np.zeros(bad, np.uint8))
    with pytest.raises(ValueError):
        quant.dequant_fp4(np.zeros((4, 32), np.uint8), np.zeros((4, 1), np.uint8))
    with pytest.raises(ValueError):
        quant.dequant_fp4(np.zeros((4, 32), np.uint8), np.zeros((3, 2), np.uint8))


def test_dequant_rejects_float_inputs():
    with pytest.raises(TypeError):
        quant.dequant_fp8(np.zeros((32, 32), np.float32), np.zeros((1, 1), np.uint8))
    with pytest.raises(TypeError):
        quant.dequant_fp8(np.zeros((32, 32), np.uint8), np.ones((1, 1), np.float32))
    with pytest.raises(TypeError):
        quant.dequant_fp4(np.zeros((4, 16), np.float32), np.zeros((4, 1), np.uint8))
    with pytest.raises(TypeError):
        quant.dequant_fp4(np.zeros((4, 16), np.uint8), np.ones((4, 1), np.float32))
