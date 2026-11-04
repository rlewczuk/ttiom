# SPDX-License-Identifier: Apache-2.0
# Long (docs/TESTING_MANUAL.md § Which language). Default coverage: convert/test_quant.py (ttiom.convert.quant, built
# independently from the bit layouts, equals it on every byte).
import numpy as np
import pytest
import torch

from ttiom.ref import quant

from . import numpy_ref as ref
from .deepseek_src import fp4_table

pytestmark = pytest.mark.long

ALL_BYTES = torch.arange(256, dtype=torch.uint8)


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_fp4_table_is_convert_py_table():
    assert quant.FP4_TABLE.dtype == torch.float32
    assert quant.FP4_TABLE.tolist() == fp4_table()


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_unpack_fp4_decodes_every_byte_through_the_table_low_nibble_first():
    table = fp4_table()
    expected = [v for byte in range(256) for v in (table[byte & 0xF], table[byte >> 4])]

    got = quant.unpack_fp4(ALL_BYTES.view(2, 128))

    assert got.dtype == torch.float32
    assert got.shape == (2, 256)
    assert got.flatten().tolist() == expected


def test_pack_fp4_puts_the_first_code_in_the_low_nibble_for_every_byte():
    codes = torch.stack([ALL_BYTES & 0xF, ALL_BYTES >> 4], dim=-1).view(2, 256)

    packed = quant.pack_fp4(codes)

    assert packed.dtype == torch.uint8
    assert torch.equal(packed.flatten(), ALL_BYTES)


def test_pack_fp4_rejects_codes_that_are_not_nibbles():
    with pytest.raises(ValueError):
        quant.pack_fp4(torch.tensor([3, 16], dtype=torch.uint8))
    with pytest.raises(TypeError):
        quant.pack_fp4(torch.tensor([3, 1], dtype=torch.int32))


def test_unpack_fp4_reads_int8_u8_and_float4_x2_alike():
    expected = quant.unpack_fp4(ALL_BYTES)

    assert torch.equal(quant.unpack_fp4(ALL_BYTES.view(torch.int8)), expected)
    assert torch.equal(quant.unpack_fp4(ALL_BYTES.view(torch.float4_e2m1fn_x2)), expected)


def test_e8m0_to_float_maps_exponent_bytes_to_powers_of_two():
    got = quant.e8m0_to_float(torch.tensor([0, 127, 255], dtype=torch.uint8))

    assert got.dtype == torch.float32
    assert got[0].item() == 2.0**-127
    assert got[1].item() == 1.0
    assert got[2].isnan()


def test_e8m0_to_float_decodes_every_byte_as_ml_dtypes_does():
    expected = ref.e8m0(ALL_BYTES.numpy())

    for x in (ALL_BYTES, ALL_BYTES.view(torch.float8_e8m0fnu)):
        np.testing.assert_array_equal(quant.e8m0_to_float(x).double().numpy(), expected)


def test_e4m3_to_float_decodes_every_byte_as_ml_dtypes_does():
    expected = ref.e4m3(ALL_BYTES.numpy())

    for x in (ALL_BYTES, ALL_BYTES.view(torch.int8), ALL_BYTES.view(torch.float8_e4m3fn)):
        got = quant.e4m3_to_float(x)
        assert got.dtype == torch.float32
        np.testing.assert_array_equal(got.double().numpy(), expected)
        assert torch.equal(got.signbit(), torch.from_numpy(np.signbit(expected)))


def test_decoders_reject_other_dtypes():
    with pytest.raises(TypeError):
        quant.e8m0_to_float(torch.ones(2))
    with pytest.raises(TypeError):
        quant.e4m3_to_float(torch.ones(2, dtype=torch.bfloat16))
    with pytest.raises(TypeError):
        quant.unpack_fp4(torch.ones(2, dtype=torch.int32))


def _finite_e4m3_bytes(gen: np.random.Generator, shape) -> np.ndarray:
    codes = gen.integers(0, 256, size=shape, dtype=np.uint8)
    return np.where((codes & 0x7F) == 0x7F, codes & 0xFE, codes).astype(np.uint8)  # no NaN codes


def _exponents(gen: np.random.Generator, shape) -> np.ndarray:
    return gen.integers(107, 148, size=shape, dtype=np.uint8)


def _expected_blocks(values: np.ndarray, exponents: np.ndarray, br: int, bc: int) -> np.ndarray:
    """values[..., i, j] * 2^(e[..., i // br, j // bc] - 127) in float64."""
    rows = np.arange(values.shape[-2])[:, None] // br
    cols = np.arange(values.shape[-1])[None, :] // bc
    return values * np.exp2(exponents[..., rows, cols].astype(np.float64) - 127)


@pytest.mark.parametrize(
    ("shape", "block"),
    [((70, 100), (32, 32)), ((2, 64, 96), (32, 32)), ((5, 100), (1, 32)), ((3, 4, 64), (1, 32))],
)
def test_dequant_fp8_is_code_times_block_scale_exactly_in_bf16(shape, block):
    gen = np.random.default_rng(1)
    br, bc = block
    codes = _finite_e4m3_bytes(gen, shape)
    exps = _exponents(gen, (*shape[:-2], -(-shape[-2] // br), -(-shape[-1] // bc)))
    expected = _expected_blocks(ref.e4m3(codes), exps, br, bc)

    w, s = torch.from_numpy(codes), torch.from_numpy(exps)
    for w_in, s_in in ((w, s), (w.view(torch.float8_e4m3fn), s.view(torch.float8_e8m0fnu))):
        got = quant.dequant_fp8(w_in, s_in, block)
        assert got.dtype == torch.bfloat16
        assert got.shape == shape
        np.testing.assert_array_equal(got.double().numpy(), expected)


@pytest.mark.parametrize("shape", [(6, 96), (3, 80), (2, 4, 64)])
def test_dequant_fp4_is_code_times_per_32_scale_exactly_in_bf16(shape):
    gen = np.random.default_rng(2)
    packed = gen.integers(0, 256, size=(*shape[:-1], shape[-1] // 2), dtype=np.uint8)
    exps = _exponents(gen, (*shape[:-1], -(-shape[-1] // 32)))
    nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(shape)
    expected = ref.e2m1(nibbles) * np.exp2(exps[..., np.arange(shape[-1]) // 32].astype(np.float64) - 127)

    w, s = torch.from_numpy(packed), torch.from_numpy(exps)
    for w_in, s_in in ((w.view(torch.int8), s), (w.view(torch.float4_e2m1fn_x2), s.view(torch.float8_e8m0fnu))):
        got = quant.dequant_fp4(w_in, s_in)
        assert got.dtype == torch.bfloat16
        assert got.shape == shape
        np.testing.assert_array_equal(got.double().numpy(), expected)


def test_dequant_rejects_a_scale_of_the_wrong_shape():
    with pytest.raises(ValueError):
        quant.dequant_fp8(torch.zeros(64, 64, dtype=torch.uint8), torch.zeros(2, 3, dtype=torch.uint8))
    with pytest.raises(ValueError):
        quant.dequant_fp4(torch.zeros(4, 32, dtype=torch.int8), torch.zeros(4, 1, dtype=torch.uint8))
