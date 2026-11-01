# SPDX-License-Identifier: Apache-2.0
"""The CPU case builders of the kernel sets (spec § Kernel sets). The kernels themselves run only on the GPU."""

import json

import pytest
import torch

from ttiom_golden import kernels

from ttiom.ref import rounding  # isort: skip  (python/src: ttiom_golden puts it on sys.path)

GEMM_M = (1, 32, 77, 300)
GEMM_NK = ((256, 5120), (5120, 2304))


def _by_name(set_name):
    return {case.name: case for case in kernels.build(set_name)}


def test_sets_and_case_names():
    assert kernels.SETS == ("rounding", "gemm", "sparse_attn", "sinkhorn")
    assert list(_by_name("rounding")) == ["fp8_e8m0_32", "fp4_e8m0_32", "fp4_e4m3_16"]
    assert list(_by_name("gemm")) == [
        f"{kernel}_m{m}_n{n}_k{k}" for kernel in ("fp8_gemm", "fp4_gemm") for n, k in GEMM_NK for m in GEMM_M
    ]
    assert list(_by_name("sparse_attn")) == ["n900_topk640", "n4096_topk640", "n300_topk128"]
    assert list(_by_name("sinkhorn")) == ["rows1024"]


def test_every_case_has_metadata_for_its_file():
    for set_name in kernels.SETS:
        for case in kernels.build(set_name):
            assert case.metadata["set"] == set_name and case.metadata["case"] == case.name
            assert case.metadata["kernel"] == case.kernel
            json.loads(case.metadata["args"])


@pytest.mark.parametrize(
    "name, variant, block",
    [("fp8_e8m0_32", "fp8_e8m0", 32), ("fp4_e8m0_32", "fp4_e8m0", 32), ("fp4_e4m3_16", "fp4_e4m3", 16)],
)
def test_rounding_inputs_are_the_shared_rounding_cases(name, variant, block):
    case = _by_name("rounding")[name]

    assert torch.equal(case.inputs["x"].view(torch.int16), rounding.cases(variant, 2**20).view(torch.int16))
    assert {k: case.metadata[k] for k in ("variant", "block", "n_random", "seed")} == {
        "variant": variant,
        "block": str(block),
        "n_random": str(2**20),
        "seed": "0",
    }


def test_gemm_operands_have_model_py_shapes_and_dtypes():
    for name, case in _by_name("gemm").items():
        kernel, m, n, k = name.split("_m")[0], *(int(p[1:]) for p in name.split("_")[-3:])
        a, a_s, b, b_s = (case.inputs[key] for key in ("a", "a_s", "b", "b_s"))
        assert (a.dtype, a.shape) == (torch.float8_e4m3fn, (m, k))
        assert (a_s.dtype, a_s.shape) == (torch.float8_e8m0fnu, (m, k // 32))
        if kernel == "fp8_gemm":
            assert (b.dtype, b.shape) == (torch.float8_e4m3fn, (n, k))
            assert (b_s.dtype, b_s.shape) == (torch.float8_e8m0fnu, (n // 32, k // 32))
            assert not torch.isin(b.view(torch.uint8), torch.tensor([0x7F, 0xFF], dtype=torch.uint8)).any()
        else:
            assert (b.dtype, b.shape) == (torch.float4_e2m1fn_x2, (n, k // 2))
            assert (b_s.dtype, b_s.shape) == (torch.float8_e8m0fnu, (n, k // 32))
        weight_exponents = b_s.view(torch.uint8)
        assert weight_exponents.min() >= 120 and weight_exponents.max() <= 129  # 2^-7 .. 2^2


def test_gemm_activations_are_act_quant_of_rows_with_log_uniform_magnitudes():
    case = _by_name("gemm")["fp8_gemm_m300_n256_k5120"]
    a = case.inputs["a"].float() * case.inputs["a_s"].float().repeat_interleave(32, dim=-1)

    row_rms = a.pow(2).mean(-1).sqrt().log2()
    assert row_rms.min() >= -4.5 and row_rms.max() <= 4.5
    assert row_rms.max() - row_rms.min() > 6  # spread over most of [2^-4, 2^4]


def test_sparse_attn_inputs_have_the_spec_shapes_and_edge_rows():
    for name, (n, topk) in {
        "n900_topk640": (900, 640),
        "n4096_topk640": (4096, 640),
        "n300_topk128": (300, 128),
    }.items():
        inputs = _by_name("sparse_attn")[name].inputs
        q, kv, sink, idx = inputs["q"], inputs["kv"], inputs["attn_sink"], inputs["topk_idxs"]
        assert (q.dtype, q.shape) == (torch.bfloat16, (1, 16, 64, 512))
        assert (kv.dtype, kv.shape) == (torch.bfloat16, (1, n, 512))
        assert (sink.dtype, sink.shape) == (torch.float32, (64,))
        assert sink.min() >= -4 and sink.max() <= 4
        assert (idx.dtype, idx.shape) == (torch.int32, (1, 16, topk))
        rows = idx[0]
        assert (rows[0] == -1).all()
        assert (rows[1, 48:] == -1).all() and (rows[1, :48] >= 0).all()
        for row in rows:
            valid = row[row >= 0]
            assert (valid < n).all() and len(valid.unique()) == len(valid)


def test_only_the_n900_case_masks_about_a_tenth_of_its_slots():
    for name, case in _by_name("sparse_attn").items():
        masked = (case.inputs["topk_idxs"][0, 2:] == -1).float().mean().item()
        if name == "n900_topk640":
            assert 0.08 < masked < 0.12
        else:
            assert masked == 0


def test_sinkhorn_inputs_follow_config_json():
    case = _by_name("sinkhorn")["rows1024"]

    assert {k: (v.dtype, tuple(v.shape)) for k, v in case.inputs.items()} == {
        "mixes": (torch.float32, (1, 1024, 24)),
        "hc_scale": (torch.float32, (3,)),
        "hc_base": (torch.float32, (24,)),
    }
    assert json.loads(case.metadata["args"]) == {"hc_mult": 4, "sinkhorn_iters": 20, "eps": 1e-6}


def test_building_twice_gives_the_same_bytes():
    for set_name in kernels.SETS:
        for first, second in zip(kernels.build(set_name), kernels.build(set_name), strict=True):
            for key, t in first.inputs.items():
                assert torch.equal(t.view(torch.uint8), second.inputs[key].view(torch.uint8)), (first.name, key)


def test_inputs_do_not_depend_on_the_default_dtype():
    # The capture runs kernel.py under bf16 as the default dtype (generate.py's).
    for set_name in kernels.SETS:
        expected = kernels.build(set_name)
        before = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            got = kernels.build(set_name)
        finally:
            torch.set_default_dtype(before)
        for e, g in zip(expected, got, strict=True):
            for key, t in e.inputs.items():
                assert g.inputs[key].dtype == t.dtype, (e.name, key)
                assert torch.equal(t.view(torch.uint8), g.inputs[key].view(torch.uint8)), (e.name, key)
