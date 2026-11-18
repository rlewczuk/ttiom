# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack packer (coded.py) at its pure seams: the pages of one matrix, the plan, and one tensor written to a
file. Expected bytes come from docs/formats.md § Coded Pack (its example 2, the nibble table, the region formulas)
and from the tests' own decoder (coded_decode.py), never from the packer."""

import os
import types

import numpy as np
import pytest
from gguf import GGMLQuantizationType

from ttiom.convert import coded, quant
from ttiom.convert.plan import PlanError
from ttiom.convert.sources import Checkpoint, TensorInfo

from . import coded_decode

D = 16_777_216
PAGE = 1088
CONV = "ttiom-convert 0.0.0+g0000000"


def _pad4096(n: int) -> int:
    return -(-n // 4096) * 4096


def _matrix(n: int, k: int, seed: int = 0, lo: int = 110, hi: int = 135) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, k // 2), dtype=np.uint8), rng.integers(lo, hi + 1, (n, k // 32), dtype=np.uint8)


def test_example_2_element_40_50_lands_at_its_bytes():
    # § Page layout, Example: element (40, 50) of a gate matrix (Ct = 160) is the low nibble of matrix byte 87,809,
    # the mapped low nibble of .weight[40, 25]; its exponent is byte 87,592, .scale[40, 1] + 1.
    codes, scales = _matrix(64, 5120)
    flat = coded.pages(codes, scales).reshape(-1)
    nib = {5: 6, 6: 5, 13: 14, 14: 13, 8: 0}
    low = int(codes[40, 25]) & 15
    assert int(flat[87_809]) & 15 == nib.get(low, low)
    assert int(flat[87_592]) == int(scales[40, 1]) + 1


def test_every_nibble_maps_as_the_table_says():
    # § Page layout, Codes: 5 <-> 6, 13 <-> 14, 8 -> 0, every other nibble unchanged; both nibbles of a byte.
    table = {5: 6, 6: 5, 13: 14, 14: 13, 8: 0}
    for c in range(16):
        codes = np.full((32, 32), c | (c << 4), np.uint8)
        out = coded.pages(codes, np.full((32, 2), 120, np.uint8))
        want = table.get(c, c)
        assert set(np.unique(out[:, :512])) | set(np.unique(out[:, 576:])) == {want | (want << 4)}, c


@pytest.mark.parametrize(("byte", "ok"), [(2, False), (3, True), (252, True), (253, False)])
def test_scale_bytes_outside_3_252_fail_naming_the_tensor_and_range(byte, ok):
    codes, scales = _matrix(32, 128)
    scales[5, 1] = byte
    if ok:
        assert coded.pages(codes, scales, "layers.0.ffn.experts.0.w1.weight").shape == (2, PAGE)
        return
    lo, hi = min(byte, int(scales.min())), max(byte, int(scales.max()))
    with pytest.raises(ValueError, match=rf"layers\.0\.ffn\.experts\.0\.w1\.weight: scale bytes {lo}\.\.{hi}"):
        coded.pages(codes, scales, "layers.0.ffn.experts.0.w1.weight")


def test_a_bfp4_b_tile_unpacks_to_hand_computed_values():
    # 64 face-row exponents, then 512 bytes of nibbles, low nibble first, in face order (§ Page layout's bfp4_b
    # facts): sign bit 3, magnitude q in bits 0-2, value (-1)^s · q · 2^(e - 129).
    t = np.zeros((1, 576), np.uint8)
    t[0, :64] = 127
    t[0, 0] = 130  # face 0 row 0
    t[0, 16] = 120  # face 1 row 0
    t[0, 64 + 0] = 0x9 | 0x3 << 4  # elements (0, 0) = -1 · 2^1, (0, 1) = 3 · 2^1
    t[0, 64 + 1] = 0x8  # element (0, 2): sign and q = 0, -0
    t[0, 64 + 8] = 0x4  # element m = 16, face 0 row 1, at (1, 0) = 4 · 2^-2
    t[0, 64 + 128] = 0x7  # element m = 256, face 1 row 0, at (0, 16) = 7 · 2^-9
    want = np.zeros((1, 32, 32), np.float32)
    want[0, 0, :3] = [-2.0, 6.0, -0.0]
    want[0, 1, 0] = 1.0
    want[0, 0, 16] = 7 / 512
    assert np.array_equal(coded_decode.unpack_bfp4_b(t).view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize(("n", "k"), [(64, 128), (96, 256), (32, 64)])
def test_the_pages_decode_to_the_checkpoint_bytes_and_values(n, k):
    codes, scales = _matrix(n, k, seed=n + k, lo=3, hi=252)
    out = coded.pages(codes, scales)
    assert out.shape == (n * k // 2048, PAGE)
    weight, scale = coded_decode.to_checkpoint(out, n, k)
    minus_zero = {8: 0}
    plus0 = np.vectorize(lambda b: minus_zero.get(b & 15, b & 15) | (minus_zero.get(b >> 4, b >> 4) << 4))
    assert np.array_equal(weight, plus0(codes).astype(np.uint8))
    assert np.array_equal(scale, scales)
    ref = coded_decode.plus_zero(quant.dequant_fp4(codes, scales))
    assert np.array_equal(coded_decode.to_values(out, n, k).view(np.uint32), ref.view(np.uint32))
    assert np.array_equal(coded_decode.device_path(out, n, k).view(np.uint32), ref.view(np.uint32))


# The plan, from header-only checkpoints: an object with Checkpoint's fields and no files.


def _checkpoint(layers: int, experts: int, hidden: int, inter: int, drop=(), change=None) -> types.SimpleNamespace:
    files = [f"model-{i:05d}-of-00003.safetensors" for i in (1, 2, 3)]
    tensors = {}
    for layer in range(layers):
        for e in range(experts):
            for w in ("w1", "w3", "w2"):
                n, k = (hidden, inter) if w == "w2" else (inter, hidden)
                stem = f"layers.{layer}.ffn.experts.{e}.{w}"
                file = files[1 + layer % 2]
                tensors[f"{stem}.weight"] = TensorInfo(file, "I8", (n, k // 2), 0, n * k // 2)
                tensors[f"{stem}.scale"] = TensorInfo(file, "F8_E8M0", (n, k // 32), 0, n * k // 32)
    for name in drop:
        del tensors[name]
    if change:
        tensors.update(change)
    args = types.SimpleNamespace(n_layers=layers, n_routed_experts=experts)
    return types.SimpleNamespace(args=args, files=files, tensors=tensors, config_hf="{}", config_inference="{}")


def test_the_mini_plan_follows_the_expert_region_formulas():
    # hidden 256, intermediate 256: P = 32 pages, 34,816 B, each padded to 36,864 (pad4096, § Expert regions)
    p = coded.make_plan(_checkpoint(2, 3, 256, 256), CONV)
    size = 256 * 256 // 2048 * PAGE
    assert size == 34_816
    names = [f"layers.{la}.ffn.experts.{e}.{w}.weight" for la in range(2) for e in range(3) for w in ("w1", "w3", "w2")]
    assert [e.name for e in p.entries] == names
    for i, e in enumerate(p.entries):
        assert (e.index, e.offset, e.bytes, e.ne) == (i, D + i * _pad4096(size), size, (PAGE, 32))
        assert e.ggml_type == GGMLQuantizationType.I8 and e.shape == (256, 256)
        assert e.sources == (e.name, e.name.removesuffix("weight") + "scale")
        assert e.source_file == 1 + (i // 9) % 2
    assert p.bytes == D + 18 * _pad4096(size)
    assert p.sources == ("model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors")


def test_the_real_plan_has_example_2s_offsets_and_size():
    p = coded.make_plan(_checkpoint(40, 384, 5120, 2304), CONV)
    assert len(p.entries) == 46_080
    last = p.entries[-3:]
    assert [e.name for e in last] == [f"layers.39.ffn.experts.383.{w}.weight" for w in ("w1", "w3", "w2")]
    assert [e.offset for e in last] == [288_775_806_976, 288_782_073_856, 288_788_340_736]
    assert {e.ne for e in p.entries} == {(PAGE, 5760)}
    assert [e.shape for e in last] == [(2304, 5120), (2304, 5120), (5120, 2304)]
    assert p.bytes == 288_794_607_616
    assert p.header < D  # the header with its filler fits D


def _name(w="w1", what="weight", layer=1, e=0):
    return f"layers.{layer}.ffn.experts.{e}.{w}.{what}"


@pytest.mark.parametrize(
    ("drop", "change", "match"),
    [
        ([_name()], None, rf"{_name()}: missing"),
        ([_name(what="scale")], None, rf"{_name(what='scale')}: missing"),
        ([], {_name(): TensorInfo("model-00002-of-00003.safetensors", "BF16", (256, 128), 0, 0)}, "expected I8"),
        ([], {_name(): TensorInfo("model-00002-of-00003.safetensors", "I8", (256,), 0, 0)}, "expected I8"),
        ([], {_name(what="scale"): TensorInfo("x", "F8_E8M0", (256, 4), 0, 0)}, r"expected F8_E8M0 \[256, 8\]"),
        ([], {_name(what="scale"): TensorInfo("x", "U8", (256, 8), 0, 0)}, "expected F8_E8M0"),
        (
            [],
            {
                _name(): TensorInfo("model-00003-of-00003.safetensors", "I8", (48, 128), 0, 0),
                _name(what="scale"): TensorInfo("model-00003-of-00003.safetensors", "F8_E8M0", (48, 8), 0, 0),
            },
            "N must be a multiple of 32",
        ),
        (
            [],
            {
                _name(): TensorInfo("model-00003-of-00003.safetensors", "I8", (256, 80), 0, 0),
                _name(what="scale"): TensorInfo("model-00003-of-00003.safetensors", "F8_E8M0", (256, 5), 0, 0),
            },
            "K of 64",
        ),
        ([], {_name(what="scale"): TensorInfo("x", "F8_E8M0", (256, 8), 0, 0)}, "but its weight"),
    ],
)
def test_a_matrix_the_pages_cannot_hold_fails_the_plan_naming_it(drop, change, match):
    with pytest.raises(PlanError, match=match):
        coded.make_plan(_checkpoint(2, 2, 256, 256, drop, change), CONV)


# One tensor written and read back, on the mini checkpoint.


@pytest.fixture(scope="module")
def mini(mini_checkpoint):
    ckpt = Checkpoint(mini_checkpoint)
    return ckpt, coded.make_plan(ckpt, CONV)


def _written(tmp_path, entry, ckpt, budget=coded.CHUNK_BUDGET) -> tuple[bytes, bytes]:
    """The tensor written into a sparse file of its end's size (no header): (its digest, its bytes)."""
    path = tmp_path / "t"
    path.write_bytes(b"")
    os.truncate(path, entry.offset + _pad4096(entry.bytes))
    digest = coded.write_tensor(path, entry, ckpt, budget)
    with open(path, "rb") as f:
        f.seek(entry.offset)
        return digest, f.read(entry.bytes)


def test_one_tensor_written_decodes_to_its_checkpoint_matrix(mini, tmp_path):
    from ttiom.convert.gguf import cs

    ckpt, p = mini
    entry = p.entries[5]  # down of expert 1: [hidden, intermediate]
    digest, data = _written(tmp_path, entry, ckpt)
    assert digest == cs(data)
    n, k = entry.shape
    weight, scale = (ckpt.read(s) for s in entry.sources)
    got = coded_decode.to_values(np.frombuffer(data, np.uint8), n, k)
    assert np.array_equal(got.view(np.uint32), coded_decode.plus_zero(quant.dequant_fp4(weight, scale)).view(np.uint32))
    # bands of one tile row give the same bytes
    assert _written(tmp_path, entry, ckpt, budget=1) == (digest, data)
