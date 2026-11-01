# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file

from ttiom.ref import golden


def _bf16(*bits: int) -> torch.Tensor:
    return torch.tensor(bits, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def test_read_restores_the_dtype_of_raw_bytes_and_keeps_the_others(tmp_path):
    # E4M3 0x38 = 1.0, 0xB8 = -1.0; E8M0 0x7F = 2^0, 0x80 = 2^1; FP4 0x21 = (0.5, 1.0) low nibble first.
    tensors = {
        "a": torch.tensor([0x38, 0xB8], dtype=torch.uint8),
        "a_s": torch.tensor([0x7F, 0x80], dtype=torch.uint8),
        "b": torch.tensor([[0x21]], dtype=torch.uint8),
        "c": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
    }
    metadata = {
        "set": "gemm",
        "dtype.a": "float8_e4m3fn",
        "dtype.a_s": "float8_e8m0fnu",
        "dtype.b": "float4_e2m1fn_x2",
    }
    save_file(tensors, tmp_path / "case.safetensors", metadata=metadata)

    got, meta = golden.read(tmp_path / "case.safetensors")

    assert meta == metadata
    assert got["a"].dtype == torch.float8_e4m3fn and got["a"].float().tolist() == [1.0, -1.0]
    assert got["a_s"].dtype == torch.float8_e8m0fnu and got["a_s"].float().tolist() == [1.0, 2.0]
    assert got["b"].dtype == torch.float4_e2m1fn_x2 and got["b"].view(torch.uint8).tolist() == [[0x21]]
    assert got["c"].dtype == torch.bfloat16 and got["c"].tolist() == [1.5, -2.0]


def test_refdata_dir_and_manifest_read_under_the_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    (tmp_path / "refdata" / "kernels" / "gemm").mkdir(parents=True)
    (tmp_path / "refdata" / "kernels" / "gemm" / "manifest.json").write_text(json.dumps({"cases": ["x"]}))

    assert golden.refdata_dir() == tmp_path / "refdata"
    assert golden.manifest("kernels/gemm") == {"cases": ["x"]}


def test_ulp_distance_counts_bf16_steps_across_zero():
    # 0x3F80 = 1.0 and its neighbour 0x3F81; 0x0001 the smallest positive subnormal next to +0 (0x0000) and
    # -0 (0x8000); 0x8001 its negative, next to both zeros; 0x7F7F the largest finite value, 0x3F80 vs 0xBF80 = 1 vs -1.
    a = _bf16(0x3F80, 0x0001, 0x0001, 0x8001, 0x8001, 0x0000, 0x3F80, 0x0001)
    b = _bf16(0x3F81, 0x0000, 0x8000, 0x0000, 0x8000, 0x8000, 0xBF80, 0x8001)

    got = golden.ulp_distance(a, b)

    assert got.dtype == torch.int64
    assert got.tolist() == [1, 1, 1, 1, 1, 0, 2 * 0x3F80, 2]


def test_ulp_distance_rejects_other_dtypes():
    with pytest.raises(TypeError):
        golden.ulp_distance(torch.zeros(2), torch.zeros(2))


def test_identical_fraction_counts_bit_identical_values_with_signed_zeros_equal():
    a = torch.tensor([1.0, 0.0, -0.0, 2.0], dtype=torch.bfloat16)
    b = torch.tensor([1.0, -0.0, 0.0, 2.015625], dtype=torch.bfloat16)

    assert golden.identical_fraction(a, b) == 0.75


def test_identical_fraction_of_fp32_compares_bits():
    a = torch.tensor([1.0, 1.0 + 2**-23, 0.0, float("nan")])
    b = torch.tensor([1.0, 1.0, -0.0, float("nan")])

    assert golden.identical_fraction(a, b) == 0.75


def test_rel_l2_and_max_abs_take_the_second_argument_as_the_golden():
    a = torch.tensor([3.0, 4.0, 1.0])
    b = torch.tensor([0.0, 4.0, 1.0])  # |a - b| = (3, 0, 0), |b| = sqrt(17)

    assert golden.rel_l2(a, b) == pytest.approx(3 / 17**0.5, rel=1e-15)
    assert golden.max_abs(a, b) == 3.0
    assert golden.max_abs(b, a) == 3.0


def test_metrics_require_equal_shapes():
    with pytest.raises(ValueError):
        golden.rel_l2(torch.zeros(2), torch.zeros(3))
