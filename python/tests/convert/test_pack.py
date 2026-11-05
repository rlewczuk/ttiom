# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.pack on the mini sources and, as a `model` test, on the real head.weight. Expected values come from
independent sources: ttiom.ref.quant (torch) for FP8 and FP4, the raw bytes through safetensors.safe_open for BF16
and F32, orientations transposed here, tile byte offsets computed here from docs/formats.md § Tile byte layout."""

import dataclasses
import filecmp
import inspect
import json
import logging
import os
import random
import re
import shutil
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from safetensors import safe_open

from ttiom import paths
from ttiom.convert import bfp, pack, testing
from ttiom.convert import plan as plan_mod
from ttiom.convert.gguf import Hasher, cs, lohi
from ttiom.convert.plan import PACK_D, ROW_MAJOR, Entry, Format, Orientation
from ttiom.convert.sources import Checkpoint, Ista
from ttiom.convert.tiles import from_faces, from_tiles, to_tiles
from ttiom.ref import quant as ref_quant

ROOT = Path(__file__).resolve().parents[3]
CHECKSUM_KEY = "ttiom-pack.tensor.checksum"


def test_interface():
    assert pack.CHUNK_BUDGET == 64 << 20
    params = {
        "write_header": ["path", "plan"],
        "payload": ["entry", "checkpoint", "budget"],
        "write_tensor": ["path", "entry", "checkpoint", "budget"],
        "patch_checksums": ["path", "plan", "digests"],
    }
    for name, want in params.items():
        sig = inspect.signature(getattr(pack, name))
        assert list(sig.parameters) == want, name
        if "budget" in want:
            assert sig.parameters["budget"].default == pack.CHUNK_BUDGET


# --- header and checksum patch


# 16 MiB written: a Pack header is D bytes by the format (docs/formats.md), and write_header is the code under test.
@pytest.fixture(scope="module")
def header(mini_plan, tmp_path_factory):
    path = tmp_path_factory.mktemp("header") / "device-pack.gguf"
    path.write_bytes(b"stale bytes, longer than nothing")
    pack.write_header(path, mini_plan)
    return path


def _fields(reader: gguf.GGUFReader) -> dict:
    return {name: field for name, field in reader.fields.items() if not name.startswith("GGUF.")}


def _value(field: gguf.ReaderField):
    value = field.contents()
    return list(value) if isinstance(value, list) else value


def test_header_opens(header, mini_plan):
    reader = gguf.GGUFReader(header)
    assert reader.data_offset == 16_777_216 == PACK_D
    fields = _fields(reader)
    names = list(fields)
    assert names[:2] == ["general.architecture", "general.alignment"]
    assert _value(fields["general.architecture"]) == "ttiom-pack"
    assert _value(fields["general.alignment"]) == 4096
    assert names[-1] == "ttiom-pack.header_pad"
    assert set(_value(fields["ttiom-pack.header_pad"])) == {" "}
    kvs = mini_plan.pack_kvs
    assert names[2:-1] == [kv[0] for kv in kvs]
    for key, vtype, value, *sub in kvs:
        field = fields[key]
        assert field.types[0] == vtype, key
        if sub:
            assert field.types[1] == sub[0], key
        assert _value(field) == (list(value) if isinstance(value, list) else value), key
    assert all(v == 0 for v in _value(fields[CHECKSUM_KEY]))


def test_header_tensor_infos(header, mini_plan):
    reader = gguf.GGUFReader(header)
    assert len(reader.tensors) == len(mini_plan.pack)
    for t, e in zip(reader.tensors, mini_plan.pack, strict=True):
        assert t.name == e.name
        assert t.tensor_type == gguf.GGMLQuantizationType.I8
        assert tuple(int(x) for x in t.shape) == tuple(e.ne)
        assert int(t.data_offset) == e.offset
        assert int(t.n_bytes) == e.bytes
        assert e.offset % 4096 == 0
    last = mini_plan.pack[-1]
    assert os.path.getsize(header) == mini_plan.pack_bytes == last.offset + -(-last.bytes // 4096) * 4096


def test_header_is_sparse_zeros_after_d(header, mini_plan):
    with open(header, "rb") as f:
        f.seek(PACK_D)
        rest = f.read()
    assert len(rest) == mini_plan.pack_bytes - PACK_D
    assert rest.count(0) == len(rest)
    assert os.stat(header).st_blocks * 512 < mini_plan.pack_bytes // 2


def test_patch_checksums(mini_plan, header, tmp_path):
    path = testing.copy_sparse(header, tmp_path / "device-pack.gguf")  # its D bytes, not the sparse file's ~97 MB
    digests = {e.name: cs(e.name.encode()) for e in mini_plan.pack}
    pack.patch_checksums(path, mini_plan, digests)
    got = _value(gguf.GGUFReader(path).fields[CHECKSUM_KEY])
    assert got == [v for e in mini_plan.pack for v in lohi(digests[e.name])]


def test_patch_checksums_names(mini_plan, header, tmp_path):
    path = testing.copy_sparse(header, tmp_path / "device-pack.gguf")  # its D bytes, not the sparse file's ~97 MB
    digests = {e.name: bytes(16) for e in mini_plan.pack}
    missing = dict(digests)
    del missing[mini_plan.pack[3].name]
    with pytest.raises(ValueError, match=mini_plan.pack[3].name.replace(".", r"\.")):
        pack.patch_checksums(path, mini_plan, missing)
    with pytest.raises(ValueError, match="no.such"):
        pack.patch_checksums(path, mini_plan, {**digests, "no.such": bytes(16)})
    assert path.read_bytes() == header.read_bytes()


# --- payload values against the oracles

TILE_BYTES = {Format.bf16: 2048, Format.fp32: 4096, Format.bfp8_b: 1088, Format.bfp4_b: 576}
BITS = {Format.bf16: np.dtype("<u2"), Format.fp32: np.dtype("<u4")}
NEG_ZERO = {Format.bf16: 0x8000, Format.fp32: 0x80000000}


@pytest.fixture(scope="module")
def checkpoint(mini_checkpoint):
    return Checkpoint(mini_checkpoint)


def write_pack(path, plan, checkpoint, order, threads=1) -> dict[str, bytes]:
    pack.write_header(path, plan)
    with ThreadPoolExecutor(threads) as pool:
        written = pool.map(lambda e: pack.write_tensor(path, e, checkpoint), order)
        digests = dict(zip((e.name for e in order), written, strict=True))
    pack.patch_checksums(path, plan, digests)
    return digests


PINNED_CONVERTER = "ttiom-convert 0.0.0+gtesting"


@pytest.fixture(scope="module")
def pack_plan(mini_checkpoint, mini_ista):
    """The mini plan with a fixed converter string: the real one names the commit, so a Pack written with it would
    differ after every commit. Its tensors and offsets are mini_plan's."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(plan_mod, "converter", lambda: PINNED_CONVERTER)
        return plan_mod.make_plan(Checkpoint(mini_checkpoint), Ista(mini_ista))


# test_bf16_f32_nk, its first user, pays it: ~0.05 s quiet (load ~2), 11.3 s at load ~30; no faster version keeps its
# coverage, the module reads the whole Pack anyway (002-ENGINE/CONVERT-BFP-PACK-SLOW-UNDER-LOAD)
@pytest.fixture(scope="module")
def mini_pack(pack_plan, checkpoint, cached_dir):
    """The mini Pack of pack_plan: the header, every tensor in a shuffled order on 4 threads, then the checksums; and
    its digests. ~97 MB, a generated input: the Pack of the default mini sources (D, 16 MiB, and every expert of the
    default shape, which the reader tests below index), written once per machine while ttiom's Python and the
    committed Usage Profile its plan reads stay the same (cached_dir, docs/TESTING_MANUAL.md § Test disk writes). Read
    only."""

    def write(out):
        order = list(pack_plan.pack)
        random.Random(3).shuffle(order)
        digests = write_pack(out / "device-pack.gguf", pack_plan, checkpoint, order, threads=4)
        (out / "digests.json").write_text(json.dumps({name: d.hex() for name, d in digests.items()}))

    root = cached_dir("mini_pack", write, [ROOT / "data" / "usage-profile"])
    digests = json.loads((root / "digests.json").read_text())
    return root / "device-pack.gguf", {name: bytes.fromhex(d) for name, d in digests.items()}


@pytest.fixture(scope="module")
def payloads(mini_pack, mini_plan):
    data = np.fromfile(mini_pack[0], np.uint8)
    return {e.name: data[e.offset : e.offset + e.bytes] for e in mini_plan.pack}


def source_tensor(checkpoint, name: str) -> torch.Tensor:
    with safe_open(checkpoint.dir / checkpoint.tensors[name].file, framework="pt") as f:
        return f.get_tensor(name)


def dtype_of(checkpoint, entry) -> str:
    return checkpoint.tensors[entry.sources[0]].dtype


def expected(checkpoint, entry) -> np.ndarray:
    """The stored [B, R, C] from the oracles: bits for bf16 and fp32 (-0 as +0), fp32 values for bfp."""
    w = source_tensor(checkpoint, entry.sources[0])
    dtype = dtype_of(checkpoint, entry)
    if dtype == "BF16":
        v = w.view(torch.int16).numpy().view(np.uint16)
    elif dtype == "F32":
        v = w.view(torch.int32).numpy().view(np.uint32)
    elif dtype == "F8_E4M3":
        v = ref_quant.dequant_fp8(w, source_tensor(checkpoint, entry.sources[1])).view(torch.int16).numpy()
        v = v.view(np.uint16)
    elif dtype == "I8":
        v = ref_quant.dequant_fp4(w, source_tensor(checkpoint, entry.sources[1])).float().numpy()
    else:
        raise AssertionError(f"{entry.name}: {dtype}")
    v = v.reshape(1, -1) if v.ndim == 1 else v
    b = entry.shape[0]
    v = v.reshape(b, v.shape[0] // b, v.shape[1])
    if entry.orientation == Orientation.kn:
        v = v.transpose(0, 2, 1)
    v = v.copy()
    if entry.format in NEG_ZERO:
        v[v == NEG_ZERO[entry.format]] = 0
    assert v.shape == entry.shape
    return v


def unpacked(entry, data: np.ndarray) -> np.ndarray:
    """A bf16 or fp32 tile payload as the padded [B, R, C] of bits, through BFP's face and tile inverses."""
    bits = data.view(BITS[entry.format]).reshape(-1, 1024)
    return from_tiles(from_faces(bits), entry.padded_shape)


def check_tiled(entry, data: np.ndarray, want: np.ndarray) -> None:
    assert data.dtype == np.uint8 and data.size == entry.bytes, entry.name
    got = unpacked(entry, data)
    _, r, c = entry.shape
    np.testing.assert_array_equal(got[:, :r, :c], want, err_msg=entry.name)
    padding = got.copy()
    padding[:, :r, :c] = 0
    assert not padding.any(), f"{entry.name}: padding not zero"


def dense(plan, *dtypes, orientation=None, checkpoint=None):
    out = []
    for e in plan.pack:
        if ".experts." in e.name or e.tile == ROW_MAJOR:
            continue
        if orientation is not None and e.orientation != orientation:
            continue
        if dtype_of(checkpoint, e) in dtypes:
            out.append(e)
    return out


def test_bf16_f32_nk(payloads, mini_plan, checkpoint):
    entries = dense(mini_plan, "BF16", "F32", orientation=Orientation.nk, checkpoint=checkpoint)
    names = {e.name for e in entries}
    assert {"layers.0.engram.q_weight", "layers.0.engram.k_weight", "layers.0.attn.attn_sink"} <= names
    for e in entries:
        check_tiled(e, payloads[e.name], expected(checkpoint, e))


def test_one_d_is_row_zero(payloads, mini_plan, checkpoint):
    one_d = [e for e in mini_plan.pack if len(checkpoint.tensors[e.sources[0]].shape) == 1]
    assert {e.format for e in one_d} == {Format.bf16, Format.fp32}
    for e in one_d:
        assert e.shape[:2] == (1, 1)
        got = unpacked(e, payloads[e.name])
        raw = source_tensor(checkpoint, e.name)
        bits = raw.view(torch.int16 if e.format == Format.bf16 else torch.int32).numpy().view(BITS[e.format])
        np.testing.assert_array_equal(got[0, 0, : e.shape[2]], bits)
        assert not got[0, 1:].any() and not got[0, 0, e.shape[2] :].any()


def test_tile_byte_layout(payloads, mini_plan, checkpoint):
    """docs/formats.md § Tile byte layout: element (r, c) at t·tb + es·m, with t, f, fr, fc and m computed here."""
    rng = np.random.default_rng(7)
    entries = [e for e in mini_plan.pack if e.format in BITS and e.tile != ROW_MAJOR]
    for e in entries:
        data, want = payloads[e.name], expected(checkpoint, e)
        b_, r_, c_ = e.shape
        rt, ct = e.padded_shape[1] // 32, e.padded_shape[2] // 32
        tb, es = TILE_BYTES[e.format], BITS[e.format].itemsize
        b, r, c = (rng.integers(n, size=100) for n in (b_, r_, c_))
        t = (r // 32) * ct + c // 32
        i, j = r % 32, c % 32
        f = 2 * (i // 16) + j // 16
        m = 256 * f + 16 * (i % 16) + j % 16
        at = b * rt * ct * tb + t * tb + es * m
        got = data[at[:, None] + np.arange(es)].copy().view(BITS[e.format])[:, 0]
        np.testing.assert_array_equal(got, want[b, r, c], err_msg=e.name)


def test_embed_row_major(payloads, mini_plan, checkpoint):
    (e,) = [e for e in mini_plan.pack if e.tile == ROW_MAJOR]
    assert e.name == "embed.weight"
    raw = source_tensor(checkpoint, e.name).view(torch.int16).numpy().tobytes()
    assert payloads[e.name].tobytes() == raw


def test_bf16_f32_kn(payloads, mini_plan, checkpoint):
    entries = dense(mini_plan, "BF16", "F32", orientation=Orientation.kn, checkpoint=checkpoint)
    names = {e.name for e in entries}
    assert {"head.weight", "layers.0.ffn.gate.weight", "layers.0.hc_attn_fn", "layers.0.hc_ffn_fn"} <= names
    hc = next(e for e in entries if e.name == "layers.0.hc_attn_fn")
    assert hc.format == Format.fp32 and hc.shape[2] == 24 and hc.padded_shape[2] == 32
    for e in entries:
        check_tiled(e, payloads[e.name], expected(checkpoint, e))


def as_nk(entry):
    """The entry stored nk instead: PLAN plans no such FP8 or FP4 tensor (plan.md decision 4)."""
    b, r, c = entry.shape
    if entry.orientation == Orientation.kn:
        r, c = c, r
    padded = (b, -(-r // 32) * 32, -(-c // 32) * 32)
    tb = TILE_BYTES[entry.format]
    n = b * padded[1] * padded[2] // 1024
    return dataclasses.replace(
        entry, orientation=Orientation.nk, shape=(b, r, c), padded_shape=padded, bytes=n * tb, ne=(tb, n)
    )


def as_kn(entry):
    b, r, c = entry.shape
    padded = (b, -(-c // 32) * 32, -(-r // 32) * 32)
    return dataclasses.replace(entry, orientation=Orientation.kn, shape=(b, c, r), padded_shape=padded)


def test_fp8_kn(payloads, mini_plan, checkpoint):
    entries = dense(mini_plan, "F8_E4M3", checkpoint=checkpoint)
    assert entries and all(e.orientation == Orientation.kn and e.format == Format.bf16 for e in entries)
    wo_a = [e for e in entries if e.name.endswith("attn.wo_a.weight")]
    assert wo_a and all(e.shape[0] == 2 for e in wo_a)
    for e in entries:
        check_tiled(e, payloads[e.name], expected(checkpoint, e))


def test_fp8_nk(mini_plan, checkpoint):
    for name in ("layers.0.attn.wq_a.weight", "layers.1.attn.wo_a.weight"):
        e = as_nk(next(e for e in mini_plan.pack if e.name == name))
        want = expected(checkpoint, e)
        if e.shape[0] > 1:  # group g is source rows [N·g, N·(g+1))
            raw = ref_quant.dequant_fp8(source_tensor(checkpoint, name), source_tensor(checkpoint, e.sources[1]))
            np.testing.assert_array_equal(want[1], raw[e.shape[1] :].view(torch.int16).numpy().view(np.uint16))
        check_tiled(e, np.concatenate(list(pack.payload(e, checkpoint))), want)


VARIANT = {
    gguf.GGMLQuantizationType.IQ2_XXS: Format.bfp4_b,
    gguf.GGMLQuantizationType.IQ2_XS: Format.bfp8_b,
    gguf.GGMLQuantizationType.IQ2_S: Format.bfp8_b,
    gguf.GGMLQuantizationType.IQ3_XXS: Format.bfp8_b,
}
MATRIX = {"w1": "gate", "w3": "up", "w2": "down"}


def experts(plan):
    return [e for e in plan.pack if ".experts." in e.name]


def test_routed_experts(payloads, mini_plan, checkpoint, mini_ista):
    ista = Ista(mini_ista)
    entries = experts(mini_plan)
    assert len(entries) == 3 * 4 * 8
    types = set()
    for e in entries:
        parts = e.name.split(".")
        qtype = ista.expert_type(int(parts[1]), MATRIX[parts[5]])
        types.add(qtype)
        assert e.format == VARIANT[qtype], e.name
        assert e.orientation == Orientation.nk
        want = bfp.pack(to_tiles(expected(checkpoint, e)), e.format.name).reshape(-1)
        got = payloads[e.name]
        assert got.dtype == np.uint8 and got.size == e.bytes == want.size, e.name
        np.testing.assert_array_equal(got, want, err_msg=e.name)
    assert types == set(VARIANT)


def test_fp4_kn(mini_plan, checkpoint):
    e = as_kn(experts(mini_plan)[2])
    want = bfp.pack(to_tiles(expected(checkpoint, e)), e.format.name).reshape(-1)
    np.testing.assert_array_equal(np.concatenate(list(pack.payload(e, checkpoint))), want)


# --- bad values, written into a copy of the mini checkpoint: one tensor per case

# name -> (source row, source column, bytes written there, stored (b, r, c) of the first bad element)
PATCHES = {
    "layers.0.ffn.gate.weight": (3, 100, 0x8000, (0, 100, 3)),  # BF16 -0, kn
    "layers.0.hc_attn_fn": (5, 70, 0x80000000, (0, 70, 5)),  # F32 -0, kn
    "layers.0.attn.wq_a.weight": (40, 300, 0x80, (0, 300, 40)),  # FP8 -0
    "layers.0.attn.q_norm.weight": (0, 7, 0x7FC0, (0, 0, 7)),  # BF16 NaN, 1-D
    "head.weight": (200, 33, 0x7F80, (0, 33, 200)),  # BF16 Inf
    "layers.0.attn.attn_sink": (0, 2, 0x7FC00000, (0, 0, 2)),  # F32 NaN, 1-D
    "layers.1.hc_ffn_fn": (10, 1000, 0xFF800000, (0, 1000, 10)),  # F32 -Inf
    "layers.1.attn.wo_a.weight": (70, 9, 0x7F, (1, 9, 6)),  # FP8 NaN in group 1 (N = 64)
    "layers.0.attn.wo_b.scale": (2, 3, 0xFF, (0, 96, 64)),  # E8M0 0xFF of an FP8 block
    "layers.2.ffn.experts.3.w2.scale": (17, 5, 0xFF, (0, 17, 160)),  # E8M0 0xFF of an FP4 group
}
NEG_ZEROS = ["layers.0.ffn.gate.weight", "layers.0.hc_attn_fn", "layers.0.attn.wq_a.weight"]
RAISES = [name for name in PATCHES if name not in NEG_ZEROS]


@pytest.fixture(scope="module")
def bad(mini_checkpoint, mini_plan, tmp_path_factory):
    root = tmp_path_factory.mktemp("bad")
    # Symlinks into the cache (on disk; tmp_path may be on tmpfs), and a copy of its own of each shard a patch
    # changes: a full copy wrote ~45 MB. With the header (D, 16 MiB) ~24 MiB.
    shutil.copytree(mini_checkpoint, root / "checkpoint", copy_function=os.symlink)
    good = Checkpoint(mini_checkpoint)
    for file in {good.tensors[name].file for name in PATCHES}:
        (root / "checkpoint" / file).unlink()
        shutil.copyfile(mini_checkpoint / file, root / "checkpoint" / file)
    for name, (row, col, value, _) in PATCHES.items():
        info = good.tensors[name]
        itemsize = info.nbytes // np.prod(info.shape)
        cols = info.shape[-1] if len(info.shape) > 1 else info.shape[0]
        with open(root / "checkpoint" / info.file, "r+b") as f:
            f.seek(info.offset + (row * cols + col) * itemsize)
            f.write(int(value).to_bytes(itemsize, "little"))
    path = root / "device-pack.gguf"
    pack.write_header(path, mini_plan)
    return Checkpoint(root / "checkpoint"), path


def entry_of(plan, name):
    weight = name.removesuffix(".scale") + ".weight" if name.endswith(".scale") else name
    return next(e for e in plan.pack if e.name == weight)


@pytest.mark.parametrize("name", NEG_ZEROS)
def test_negative_zero_becomes_zero(name, mini_plan, bad, checkpoint):
    ck, _ = bad
    e = entry_of(mini_plan, name)
    got = unpacked(e, np.concatenate(list(pack.payload(e, ck))))
    b, r, c = PATCHES[name][3]
    assert got[b, r, c] == 0
    want = expected(checkpoint, e)
    want[b, r, c] = 0
    _, rr, cc = e.shape
    np.testing.assert_array_equal(got[:, :rr, :cc], want)


@pytest.mark.parametrize("name", RAISES)
def test_bad_value_raises(name, mini_plan, bad):
    ck, path = bad
    e = entry_of(mini_plan, name)
    stored = ", ".join(str(x) for x in PATCHES[name][3])
    with pytest.raises(ValueError, match=rf"^{re.escape(e.name)}: .*\({stored}\)"):
        pack.write_tensor(path, e, ck)


def test_shape_mismatch_raises(mini_plan, checkpoint):
    e = next(e for e in mini_plan.pack if e.name == "layers.0.attn.wq_a.weight")
    b, r, c = e.shape
    for shape in ((b, r + 32, c), (2, r // 2, c), (b, c, r)):
        with pytest.raises(ValueError, match=re.escape(e.name)):
            list(pack.payload(dataclasses.replace(e, shape=shape), checkpoint))


def test_other_dtype_raises(mini_plan, checkpoint):
    e = next(e for e in mini_plan.pack if e.name == "layers.0.attn.wq_a.weight")
    odd = dataclasses.replace(e, sources=("layers.0.attn.wq_a.scale",))
    with pytest.raises(ValueError, match=r"layers\.0\.attn\.wq_a\.weight: .*F8_E8M0"):
        list(pack.payload(odd, checkpoint))


# --- the whole mini Pack


def test_mini_pack_reader(mini_pack, pack_plan):
    mini_plan = pack_plan  # whose header the cached mini Pack has
    path, digests = mini_pack
    reader = gguf.GGUFReader(path)
    assert reader.data_offset == 16_777_216
    fields = _fields(reader)
    assert list(fields) == [
        "general.architecture",
        "general.alignment",
        *(kv[0] for kv in mini_plan.pack_kvs),
        "ttiom-pack.header_pad",
    ]
    for key, vtype, value, *sub in mini_plan.pack_kvs:
        assert fields[key].types == [vtype, *sub], key
        if key == CHECKSUM_KEY:
            value = [v for e in mini_plan.pack for v in lohi(digests[e.name])]
        assert _value(fields[key]) == value, key
    assert len(reader.tensors) == len(mini_plan.pack)
    for t, e in zip(reader.tensors, mini_plan.pack, strict=True):
        assert (t.name, t.tensor_type, tuple(int(x) for x in t.shape)) == (e.name, gguf.GGMLQuantizationType.I8, e.ne)
        assert (int(t.data_offset), int(t.n_bytes)) == (e.offset, e.bytes)
        assert e.offset % 4096 == 0
    assert os.path.getsize(path) == mini_plan.pack_bytes


def test_mini_pack_padding_and_digests(mini_pack, mini_plan):
    path, digests = mini_pack
    data = np.fromfile(path, np.uint8)
    ends = [e.offset for e in mini_plan.pack[1:]] + [mini_plan.pack_bytes]
    for e, end in zip(mini_plan.pack, ends, strict=True):
        assert not data[e.offset + e.bytes : end].any(), f"{e.name}: padding not zero"
        assert digests[e.name] == cs(data[e.offset : e.offset + e.bytes]), e.name
    assert any(end > e.offset + e.bytes for e, end in zip(mini_plan.pack, ends, strict=True))


# A second whole mini Pack (~97 MB), so opt-in (docs/TESTING_MANUAL.md § Test disk writes); its crucial aspect is the
# default test below. Run: set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m long
# python/tests/convert/test_pack.py -k reproducible
@pytest.mark.long
def test_mini_pack_reproducible(mini_pack, pack_plan, checkpoint, tmp_path):
    mini_plan = pack_plan  # whose header the cached mini Pack has
    path, digests = mini_pack
    again = tmp_path / "device-pack.gguf"
    assert write_pack(again, mini_plan, checkpoint, list(mini_plan.pack)) == digests
    assert filecmp.cmp(path, again, shallow=False)
    for e in (mini_plan.pack[0], next(e for e in mini_plan.pack if e.name == "head.weight")):
        assert pack.write_tensor(again, e, checkpoint) == digests[e.name]
    assert filecmp.cmp(path, again, shallow=False)


def test_a_tensor_written_alone_gives_the_bytes_and_digest_of_the_shuffled_threaded_pack(
    mini_pack, mini_plan, checkpoint, tmp_path
):
    # The crucial aspect of test_mini_pack_reproducible: a tensor's bytes and digest depend neither on the order, the
    # threads nor the other tensors. Three tensors (the first, a routed expert's, head) in a fresh header: ~16 MiB, D.
    path, digests = mini_pack
    again = tmp_path / "device-pack.gguf"
    pack.write_header(again, mini_plan)
    picks = [mini_plan.pack[0], next(e for e in mini_plan.pack if ".ffn.experts." in e.name)]
    picks.append(next(e for e in mini_plan.pack if e.name == "head.weight"))
    with open(path, "rb") as reference, open(again, "rb") as written:
        for e in picks:
            assert pack.write_tensor(again, e, checkpoint) == digests[e.name], e.name
            reference.seek(e.offset)
            written.seek(e.offset)
            assert written.read(e.bytes) == reference.read(e.bytes), e.name


def test_write_tensor_needs_the_file(mini_plan, checkpoint, tmp_path):
    with pytest.raises(FileNotFoundError):
        pack.write_tensor(tmp_path / "none.gguf", mini_plan.pack[0], checkpoint)


# --- chunks and memory


def row_bytes(e) -> int:
    """The bytes of one tile row (Ct·tb), or of one row for row-major."""
    if e.tile == ROW_MAJOR:
        return e.shape[2] * BITS[e.format].itemsize
    return e.padded_shape[2] // 32 * TILE_BYTES[e.format]


def test_chunks_at_budget_one(payloads, mini_plan, checkpoint):
    for e in mini_plan.pack:
        chunks = list(pack.payload(e, checkpoint, budget=1))
        rows = e.shape[1] if e.tile == ROW_MAJOR else e.padded_shape[1] // 32
        assert len(chunks) == e.shape[0] * rows, e.name
        if rows > 1:
            assert len(chunks) > 1, e.name
        assert all(c.dtype == np.uint8 and c.ndim == 1 and c.size == row_bytes(e) for c in chunks), e.name
        np.testing.assert_array_equal(np.concatenate(chunks), payloads[e.name], err_msg=e.name)


def bound(e, checkpoint, budget: int) -> int:
    """spec.md § Chunks and memory: 8 · M + the scale's bytes, M the largest of the budget, the fp32 bytes of one
    tile row and the fp32 bytes of 32 source rows."""
    info = checkpoint.tensors[e.sources[0]]
    k = info.shape[-1] * (2 if info.dtype == "I8" else 1)
    m = max(budget, 32 * e.padded_shape[2] * 4, 32 * k * 4)
    return 8 * m + sum(checkpoint.tensors[s].nbytes for s in e.sources[1:])


def traced_peak(e, checkpoint, budget: int) -> int:
    """tracemalloc's peak while draining payload, the chunks dropped as they come."""
    tracemalloc.start()
    try:
        for chunk in pack.payload(e, checkpoint, budget):
            del chunk
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_memory_bound(mini_plan, checkpoint):
    budget = 64 << 10
    fp8_kn = dense(mini_plan, "F8_E4M3", orientation=Orientation.kn, checkpoint=checkpoint)
    largest = max(fp8_kn, key=lambda e: e.bytes)
    assert largest.name.endswith("engram.wkv.weight")
    head = next(e for e in mini_plan.pack if e.name == "head.weight")
    for _ in pack.payload(head, checkpoint, budget):  # untraced first: one-off interning is not the payload's
        pass
    for e in (head, largest):
        peak, limit = traced_peak(e, checkpoint, budget), bound(e, checkpoint, budget)
        assert peak <= limit, f"{e.name}: peak {peak} B over {limit} B"


# --- the real head.weight (`model`)

# docs/formats.md § Mapping from the checkpoint, the head.weight row
REAL_HEAD = dict(
    name="head.weight",
    ggml_type=gguf.GGMLQuantizationType.I8,
    ne=(2048, 646_400),
    bytes=1_323_827_200,
    sources=("head.weight",),
    format=Format.bf16,
    orientation=Orientation.kn,
    tile=(32, 32, 16, 16),
    shape=(1, 5120, 129_280),
    padded_shape=(1, 5120, 129_280),
)


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_real_head(caplog):
    checkpoint = Checkpoint(paths.checkpoint_dir())
    file = checkpoint.tensors["head.weight"].file
    e = Entry(index=0, offset=0, source_file=checkpoint.files.index(file), **REAL_HEAD)
    rt, ct = 5120 // 32, 129_280 // 32
    rng = np.random.default_rng(11)
    picks = {(0, 0), (0, ct - 1), (rt - 1, 0), (rt - 1, ct - 1)}
    while len(picks) < 68:
        picks.add((int(rng.integers(rt)), int(rng.integers(ct))))
    got, hasher, done = {}, Hasher(), 0
    caplog.set_level(logging.DEBUG, logger="ttiom.convert.pack")
    tracemalloc.start()
    try:
        for chunk in pack.payload(e, checkpoint):
            hasher.update(chunk)
            first, n = done // 2048, chunk.size // 2048
            for tr, tc in picks:
                if first <= tr * ct + tc < first + n:
                    at = (tr * ct + tc - first) * 2048
                    got[tr, tc] = chunk[at : at + 2048].copy()
            done += chunk.size
            del chunk
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert done == 1_323_827_200
    assert peak <= 8 * pack.CHUNK_BUDGET, peak
    passes = [r.getMessage() for r in caplog.records if "kn pass" in r.getMessage()]
    assert len(passes) == 40 and passes[-1] == "head.weight: kn pass 40/40"
    assert set(got) == picks
    with safe_open(checkpoint.dir / file, framework="pt") as f:
        head = f.get_slice("head.weight")
        for (tr, tc), data in got.items():
            # stored kn: element (i, j) of tile (tr, tc) is source (32·tc + j, 32·tr + i)
            src = head[32 * tc : 32 * tc + 32, 32 * tr : 32 * tr + 32]
            want = src.view(torch.int16).numpy().view(np.uint16).T.copy()
            want[want == 0x8000] = 0
            np.testing.assert_array_equal(from_faces(data.view("<u2").reshape(1, 1024))[0], want, err_msg=str((tr, tc)))
