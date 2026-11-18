# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack that ttiom-convert build writes into the mini Model Directory, and the Coded Pack in verify's checks.
The base directory (build_mini_dir) is written once per machine (cached_dir); every scenario works in a directory of
symlinks to its read-only files, copying only what it writes. Expected values come from docs/formats.md § Coded Pack,
the checkpoint read directly and the tests' own decoder (coded_decode.py), never from coded.py. The build's journal,
resume, restart and manifest are test_build.py's."""

import json
import os
import shutil
from pathlib import Path

import gguf
import numpy as np
import pytest

from ttiom.convert import build, journal, plan, quant, testing, verify
from ttiom.convert.gguf import cs, cs_file
from ttiom.convert.sources import Checkpoint

from . import coded_decode, forked

# test_build.py's shape: two experts, hidden and intermediate 256, so each matrix is 32 pages of 34,816 B, padded to
# 36,864 B in the file (pad4096 exercised). The Coded Pack is D + 24 × 36,864 B ≈ 16.8 MiB, its header D most of it.
SHAPE = testing.MiniShape(experts=2, hidden=256, hc_mult=1)
D = 16_777_216
PAGE = 1088
CODED, MANIFEST = "coded-pack.gguf", "manifest.json"
MATRICES = ("w1", "w3", "w2")
N_TENSORS = 3 * SHAPE.layers * SHAPE.experts


def _pad4096(n: int) -> int:
    return -(-n // 4096) * 4096


forkserver_workers = forked.forkserver_workers("ttiom.convert.build")


def _link_dir(dst: Path, src: Path, copy=(MANIFEST,), skip=()) -> Path:
    """dst with a symlink to each file of src (to its real file), but the names in `copy` copied (writable)."""
    dst.mkdir()
    for p in sorted(src.iterdir()):
        if p.name in skip:
            continue
        if p.name in copy:
            shutil.copyfile(p, dst / p.name)
            shutil.copystat(p, dst / p.name)
            os.chmod(dst / p.name, 0o644)
        else:
            os.symlink(p.resolve(), dst / p.name)
    return dst


@pytest.fixture(scope="module")
def base(cached_dir) -> Path:
    """build_mini_dir at SHAPE: base/checkpoint, base/ista, base/profile and base/model. The converter names the
    commit and so enters the manifest and the plan hash."""
    return cached_dir(
        "coded-base", lambda out: testing.build_mini_dir(out, SHAPE), extra=f"{SHAPE!r} {plan.converter()}"
    )


@pytest.fixture(scope="module")
def result(base) -> Path:
    return base / "model"


@pytest.fixture(scope="module")
def checkpoint(base) -> Checkpoint:
    return Checkpoint(base / "checkpoint")


def _shape() -> verify.ModelShape:
    return verify.ModelShape(**testing.model_shape(SHAPE))


def _names() -> list[str]:
    return [
        f"layers.{la}.ffn.experts.{e}.{w}.weight"
        for la in range(SHAPE.layers)
        for e in range(SHAPE.experts)
        for w in MATRICES
    ]


def _nk(name: str) -> tuple[int, int]:
    """W [N, K] of an expert matrix at SHAPE: gate and up [intermediate, hidden], down [hidden, intermediate]."""
    return (SHAPE.hidden, SHAPE.intermediate) if ".w2." in name else (SHAPE.intermediate, SHAPE.hidden)


# --- the Coded Pack: layout, keys, values


def test_the_layout_and_keys_follow_formats_md(result, base, checkpoint):
    reader = gguf.GGUFReader(result / CODED)
    assert int(reader.data_offset) == D
    names = _names()
    assert [t.name for t in reader.tensors] == names
    at = D
    for t in reader.tensors:
        n, k = _nk(t.name)
        pages = n * k // 2048
        assert (t.tensor_type, t.shape.tolist(), int(t.n_bytes)) == (
            gguf.GGMLQuantizationType.I8,
            [PAGE, pages],
            pages * PAGE,
        )
        assert int(t.data_offset) == at, t.name
        at += _pad4096(pages * PAGE)
    assert pages * PAGE == 34_816 and at == D + N_TENSORS * 36_864
    assert (result / CODED).stat().st_size == at

    a = "ttiom-coded"
    keys = [k for k in reader.fields if not k.startswith("GGUF.")]
    assert keys == [
        "general.architecture",
        "general.alignment",
        "general.name",
        *(f"{a}.{k}" for k in ("version_major", "version_minor", "converter", "config.hf", "config.inference")),
        *(f"{a}.{k}" for k in ("expert.layers", "expert.count", "source.files", "tensor.shape", "tensor.source")),
        *(f"{a}.{k}" for k in ("tensor.source_file", "tensor.checksum", "header_pad")),
    ]

    def value(k):
        return reader.get_field(k).contents()

    ckpt = base / "checkpoint"
    files = sorted(set(json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"].values()))
    assert (value("general.architecture"), value("general.alignment"), value("general.name")) == (
        a,
        4096,
        "DeepSeek-V4.1-Flash-1017",
    )
    assert (value(f"{a}.version_major"), value(f"{a}.version_minor"), value(f"{a}.converter")) == (
        1,
        0,
        plan.converter(),
    )
    assert value(f"{a}.config.hf") == (ckpt / "config.json").read_text()
    assert value(f"{a}.config.inference") == (ckpt / "inference" / "config.json").read_text()
    assert (value(f"{a}.expert.layers"), value(f"{a}.expert.count")) == (SHAPE.layers, SHAPE.experts)
    assert value(f"{a}.source.files") == files
    assert value(f"{a}.tensor.shape") == [v for name in names for v in _nk(name)]
    assert value(f"{a}.tensor.source") == [f"{n},{n.removesuffix('weight')}scale" for n in names]
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    assert value(f"{a}.tensor.source_file") == [files.index(index[n]) for n in names]
    checksums = value(f"{a}.tensor.checksum")
    for i, t in enumerate(reader.tensors):
        lo, hi = checksums[2 * i], checksums[2 * i + 1]
        assert f"{hi:016x}{lo:016x}" == cs(np.asarray(t.data)).hex(), t.name
    assert set(value(f"{a}.header_pad")) == {" "}


def test_every_tensor_decodes_to_the_checkpoint_bitwise_and_inverts_to_its_bytes(result, checkpoint):
    reader = gguf.GGUFReader(result / CODED)
    minus_zero = np.arange(256, dtype=np.uint8)
    lo, hi = minus_zero & 15, minus_zero >> 4
    minus_zero = (np.where(lo == 8, 0, lo) | (np.where(hi == 8, 0, hi) << 4)).astype(np.uint8)  # -0 codes as +0
    negative_zeros = 0
    for t in reader.tensors:
        n, k = _nk(t.name)
        pages = np.asarray(t.data)
        weight = checkpoint.read(t.name)
        scale = checkpoint.read(t.name.removesuffix("weight") + "scale")
        ref = coded_decode.plus_zero(quant.dequant_fp4(weight, scale))
        assert np.array_equal(coded_decode.to_values(pages, n, k).view(np.uint32), ref.view(np.uint32)), t.name
        got_w, got_s = coded_decode.to_checkpoint(pages, n, k)
        assert np.array_equal(got_w, minus_zero[weight]), t.name
        assert np.array_equal(got_s, scale), t.name
        negative_zeros += int(np.count_nonzero(weight != minus_zero[weight]))
    assert negative_zeros  # the mini checkpoint has -0 codes: their mapping to +0 is exercised


# --- verify


def test_quick_and_full_check_pass_and_cover_every_coded_pack_tensor(result, base):
    shape = _shape()
    verify.quick_check(result, shape=shape)
    report = verify.full_check(result, shape=shape, threads=4)
    pack = gguf.GGUFReader(result / "device-pack.gguf")
    engram = gguf.GGUFReader(result / "engram.gguf")
    assert (report.files, report.tensors) == (8, len(pack.tensors) + len(engram.tensors) + N_TENSORS)


@pytest.fixture(scope="module")
def pristine(result) -> dict:
    return {name: (result / name).read_bytes() for name in (CODED, MANIFEST)}


# ~17 MiB: one writable copy of the Coded Pack for the module, D most of it; each test's changes are undone in place.
@pytest.fixture(scope="module")
def writable_dir(result, tmp_path_factory) -> Path:
    return _link_dir(tmp_path_factory.mktemp("coded-writable") / "model", result, copy=(CODED, MANIFEST))


@pytest.fixture
def writable(writable_dir, pristine, result):
    """result's directory with its own writable Coded Pack and manifest, restored after the test."""
    yield writable_dir
    for name, want in pristine.items():
        path = writable_dir / name
        testing.restore_blocks(path, want)
        assert cs_file(path) == cs(want), f"{name} not restored"


def _flip(path: Path, offset: int) -> None:
    with open(path, "r+b") as f:
        f.seek(offset)
        b = f.read(1)
        f.seek(offset)
        f.write(bytes([b[0] ^ 0xFF]))


def test_a_flipped_payload_byte_fails_the_full_check_naming_file_and_tensor(writable):
    t = gguf.GGUFReader(writable / CODED).tensors[7]
    _flip(writable / CODED, int(t.data_offset) + 100)
    verify.quick_check(writable, shape=_shape())
    with pytest.raises(verify.VerifyError) as e:
        verify.full_check(writable, shape=_shape(), threads=2)
    assert (e.value.file, e.value.tensor) == (CODED, t.name)


def test_a_flipped_header_byte_fails_the_quick_check_naming_the_file(writable):
    _flip(writable / CODED, D - 10)  # in the filler
    with pytest.raises(verify.VerifyError, match="checksum") as e:
        verify.quick_check(writable, shape=_shape())
    assert (e.value.file, e.value.tensor) == (CODED, None)


def test_a_wrong_size_fails_the_quick_check_naming_the_file(writable):
    os.truncate(writable / CODED, (writable / CODED).stat().st_size - 4096)
    with pytest.raises(verify.VerifyError, match="size") as e:
        verify.quick_check(writable, shape=_shape())
    assert e.value.file == CODED


def test_tensors_beyond_the_expert_matrices_fail_the_quick_check_naming_the_file(writable):
    # expert.layers one less: the last layer's matrices are then tensors beyond the expert matrices (§ Coded Pack: the
    # Routed Experts "and nothing else"). The manifest's header checksum follows, so only that rule can fail.
    r = gguf.GGUFReader(writable / CODED, "r+")
    field = r.get_field("ttiom-coded.expert.layers")
    field.parts[field.data[0]][0] = SHAPE.layers - 1
    r.data.flush()
    del r
    m = json.loads((writable / MANIFEST).read_text())
    m["files"][-1]["checksum"] = cs_file(writable / CODED, 0, D).hex()
    (writable / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(verify.VerifyError, match="nothing else") as e:
        verify.quick_check(writable, shape=_shape())
    assert e.value.file == CODED


def test_a_coded_pack_of_another_model_fails_the_same_model_check(writable):
    m = json.loads((writable / MANIFEST).read_text())
    m["files"][-1]["sources"][0]["size"] += 1
    (writable / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(verify.VerifyError, match="not among|Device Pack's has") as e:
        verify.quick_check(writable, shape=_shape())
    assert e.value.file == CODED


def test_a_scale_byte_of_253_fails_the_build_naming_the_tensor_and_range(base, tmp_path, checkpoint):
    # A resume that redoes one Coded Pack tensor from a checkpoint with one scale byte 253: the copied shard keeps its
    # size and mtime, so the plan hash holds. The worker checks the scales before any write, so the model directory's
    # files stay symlinks to the read-only cache; only the journal is copied.
    tensor = "layers.1.ffn.experts.1.w3.scale"
    weight = tensor.removesuffix("scale") + "weight"
    own = tmp_path / "sources"
    (own / "checkpoint").mkdir(parents=True)
    for p in sorted((base / "checkpoint").iterdir()):
        os.symlink(p.resolve(), own / "checkpoint" / p.name)
    for d in ("ista", "profile"):
        os.symlink((base / d).resolve(), own / d)
    shard = own / "checkpoint" / checkpoint.tensors[tensor].file
    shard.unlink()
    shutil.copyfile(base / "checkpoint" / shard.name, shard)
    info = checkpoint.tensors[tensor]
    with open(shard, "r+b") as f:
        f.seek(info.offset + 7)
        f.write(bytes([253]))
    st = (base / "checkpoint" / shard.name).stat()
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))

    model = _link_dir(tmp_path / "model", base / "model", copy=(journal.NAME,), skip=(MANIFEST,))
    lines = (model / journal.NAME).read_text().splitlines(keepends=True)
    (line,) = [x for x in lines if x.startswith(f"tensor {CODED} ") and f" {weight} " in x]
    lines.remove(line)
    (model / journal.NAME).write_text("".join(lines))
    lo = int(checkpoint.read(tensor).min())
    with pytest.raises(ValueError, match=rf"layers\.1\.ffn\.experts\.1\.w3\.weight: scale bytes {lo}\.\.253"):
        build.build(
            own / "checkpoint", own / "ista", model, 2, False, profile=own / "profile" / "usage-profile.shipped"
        )
    assert not (model / MANIFEST).exists() and not (model / build.MANIFEST_TMP).exists()
