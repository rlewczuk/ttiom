# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert coded-pack on the mini Model Directory: the step through coded_pack.coded_pack and cli.main, and the
Coded Pack in verify's checks. A base directory (build_mini_dir) and the step's result on it are written once per
machine (cached_dir); every scenario works in a directory of symlinks to their read-only files, copying only what it
writes. Expected values come from docs/formats.md § Coded Pack and § Manifest, the checkpoint read directly and the
tests' own decoder (coded_decode.py), never from coded.py."""

import json
import os
import re
import shutil
import signal
from pathlib import Path

import gguf
import numpy as np
import pytest

from ttiom.convert import build, cli, coded_pack, journal, plan, quant, testing, verify
from ttiom.convert.build import BuildError
from ttiom.convert.gguf import cs, cs_file
from ttiom.convert.sources import Checkpoint

from . import coded_decode, forked
from .forked import fork_cli, unlink_semaphores

# test_build.py's shape: two experts, hidden and intermediate 256, so each matrix is 32 pages of 34,816 B, padded to
# 36,864 B in the file (pad4096 exercised). The Coded Pack is D + 24 × 36,864 B ≈ 16.8 MiB, its header D most of it.
SHAPE = testing.MiniShape(experts=2, hidden=256, hc_mult=1)
D = 16_777_216
PAGE = 1088
CODED, JOURNAL, MANIFEST = "coded-pack.gguf", ".ttiom-coded-pack.journal", "manifest.json"
MATRICES = ("w1", "w3", "w2")
N_TENSORS = 3 * SHAPE.layers * SHAPE.experts


def _pad4096(n: int) -> int:
    return -(-n // 4096) * 4096


forkserver_workers = forked.forkserver_workers("ttiom.convert.coded_pack")


def _snapshot(model: Path) -> dict:
    """name -> (cs hex, size, mtime_ns) of every file, through symlinks."""
    out = {}
    for p in sorted(model.iterdir()):
        st = p.stat()
        out[p.name] = (cs_file(p).hex(), st.st_size, st.st_mtime_ns)
    return out


def _write_base(out: Path) -> None:
    d = testing.build_mini_dir(out, SHAPE)
    (out / "snapshot.json").write_text(json.dumps(_snapshot(d.model)))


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


def _step(checkpoint: Path, model: Path, jobs: int = 2, restart: bool = False) -> build.Summary:
    return coded_pack.coded_pack(checkpoint, model, jobs, restart)


@pytest.fixture(scope="module")
def key() -> str:
    """What the cached directories depend on beyond the Python sources: the shape and the converter, which names the
    commit and so enters the manifest and the plan hash."""
    return f"{SHAPE!r} {plan.converter()}"


@pytest.fixture(scope="module")
def base(cached_dir, key) -> Path:
    """build_mini_dir at SHAPE: base/checkpoint, base/model, and base/snapshot.json of base/model before any step."""
    return cached_dir("coded-base", _write_base, extra=key)


@pytest.fixture(scope="module")
def result(cached_dir, base, key) -> Path:
    """The step's result on base: result/model, symlinks to base/model's files but for the manifest, the Coded Pack and
    its journal."""

    def write(out: Path) -> None:
        model = _link_dir(out / "model", base / "model")
        _step(base / "checkpoint", model)

    return cached_dir("coded-result", write, extra=key) / "model"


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


# --- the result: files, manifest, layout, values


def test_the_step_adds_only_the_coded_pack_and_its_journal(base, result):
    before = json.loads((base / "snapshot.json").read_text())
    assert sorted(os.listdir(result)) == sorted([*before, CODED, JOURNAL])
    now = _snapshot(result)
    assert {name: now[name] for name in before if name != MANIFEST} == {
        name: tuple(v) for name, v in before.items() if name != MANIFEST
    }
    assert all(os.path.islink(result / name) for name in before if name != MANIFEST)  # read-only files: never written


def test_the_manifest_is_the_old_one_plus_the_coded_pack_entry(base, result, checkpoint):
    old = json.loads((base / "model" / MANIFEST).read_text())
    new = json.loads((result / MANIFEST).read_text())
    assert new["version"] == [1, 1] and old["version"] == [1, 0]
    assert {k: v for k, v in new.items() if k not in ("version", "files")} == {
        k: v for k, v in old.items() if k not in ("version", "files")
    }
    assert new["files"][:-1] == old["files"]
    entry = new["files"][-1]
    # § Manifest, The Coded Pack's entry: sources = the checkpoint shards holding the expert matrices
    index = json.loads((base / "checkpoint" / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(
        {f for name, f in index.items() if re.fullmatch(r"layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight", name)}
    )
    assert entry == {
        "name": CODED,
        "role": "coded-pack",
        "format": "ttiom-coded",
        "version": [1, 0],
        "size": (result / CODED).stat().st_size,
        "checksum": cs_file(result / CODED, 0, D).hex(),
        "covers": "header",
        "header_bytes": D,
        "sources": [{"name": s, "size": (base / "checkpoint" / s).stat().st_size, "checksum": None} for s in shards],
    }
    assert list(entry) == ["name", "role", "format", "version", "size", "checksum", "covers", "header_bytes", "sources"]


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


def test_quick_and_full_check_pass_with_and_without_the_coded_pack(base, result):
    shape = _shape()
    verify.quick_check(result, shape=shape)
    with_coded = verify.full_check(result, shape=shape, threads=4)
    without = verify.full_check(base / "model", shape=shape, threads=4)
    verify.quick_check(base / "model", shape=shape)
    assert (with_coded.files, with_coded.tensors) == (without.files + 1, without.tensors + N_TENSORS)
    only = verify.full_check(result, shape=shape, threads=4, files={CODED})
    assert only.tensors == N_TENSORS


@pytest.fixture(scope="module")
def pristine(result) -> dict:
    return {name: (result / name).read_bytes() for name in (CODED, JOURNAL, MANIFEST)}


# ~17 MiB: one writable copy of the Coded Pack for the module, D most of it; each test's changes are undone in place.
# The three step tests that write a Coded Pack afresh (restart, scale byte 253, killed run) write it here, over it.
@pytest.fixture(scope="module")
def writable_dir(result, tmp_path_factory) -> Path:
    return _link_dir(tmp_path_factory.mktemp("coded-writable") / "model", result, copy=(CODED, JOURNAL, MANIFEST))


@pytest.fixture
def writable(writable_dir, pristine, result):
    """result's directory with its own writable Coded Pack, journal and manifest, restored after the test."""
    yield writable_dir
    for name, want in pristine.items():
        path = writable_dir / name
        if not path.exists():
            path.write_bytes(want)
        else:
            testing.restore_blocks(path, want)
        assert cs_file(path) == cs(want), f"{name} not restored"
    for extra in set(os.listdir(writable_dir)) - set(os.listdir(result)):
        (writable_dir / extra).unlink()


def _as_base(writable: Path, base: Path) -> Path:
    """writable in base/model's state: base's manifest, no Coded Pack and no journal (the teardown restores them)."""
    shutil.copyfile(base / "model" / MANIFEST, writable / MANIFEST)
    (writable / CODED).unlink()
    (writable / JOURNAL).unlink()
    return writable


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


# --- the step's states


def test_after_a_later_build_the_rerun_only_re_adds_the_entry(base, result, writable):
    # A later build writes its manifest without the entry; the journal is intact.
    shutil.copyfile(base / "model" / MANIFEST, writable / MANIFEST)
    summary = _step(base / "checkpoint", writable)
    assert (summary.converted, summary.skipped, summary.rehashed, summary.mismatches) == (0, N_TENSORS, 2, 0)
    assert (writable / MANIFEST).read_bytes() == (result / MANIFEST).read_bytes()
    assert cs_file(writable / CODED) == cs_file(result / CODED)


def test_a_listed_coded_pack_that_fails_the_quick_check_asks_for_restart(base, writable):
    _flip(writable / CODED, D - 10)
    before = _snapshot(writable)
    with pytest.raises(BuildError, match="--restart"):
        _step(base / "checkpoint", writable)
    assert _snapshot(writable) == before


def test_a_finished_directory_is_up_to_date_and_untouched(base, result, tmp_path, capsys):
    model = _link_dir(tmp_path / "model", result, copy=())
    before = _snapshot(model)
    argv = ["coded-pack", "--checkpoint-dir", str(base / "checkpoint"), "--model-dir", str(model), "--jobs", "2"]
    assert cli.main(argv) == 0
    assert capsys.readouterr().out.startswith("up to date\n")
    assert _snapshot(model) == before


def test_a_coded_pack_without_its_journal_refuses(base, result, tmp_path):
    model = _link_dir(tmp_path / "model", result, copy=(), skip=(JOURNAL,))
    before = _snapshot(model)
    with pytest.raises(BuildError, match=f"no journal {JOURNAL}.*--restart"):
        _step(base / "checkpoint", model)
    assert _snapshot(model) == before


@pytest.mark.parametrize("missing", ["manifest", "dir"])
def test_a_directory_without_manifest_is_refused_naming_it(base, tmp_path, missing):
    model = tmp_path / "model"
    if missing == "manifest":
        _link_dir(model, base / "model", copy=(), skip=(MANIFEST,))
    before = sorted(os.listdir(model)) if model.exists() else None
    with pytest.raises(BuildError, match=f"{model / MANIFEST}: missing"):
        _step(base / "checkpoint", model)
    assert (sorted(os.listdir(model)) if model.exists() else None) == before


def _own_checkpoint(base: Path, tmp_path: Path, tensor: str) -> tuple[Path, Path]:
    """A checkpoint of symlinks to base's, with the shard holding `tensor` a copy of its own: (dir, that shard)."""
    own = tmp_path / "checkpoint"
    shutil.copytree(base / "checkpoint", own, copy_function=os.symlink)
    shard = own / Checkpoint(base / "checkpoint").tensors[tensor].file
    shard.unlink()
    shutil.copyfile(base / "checkpoint" / shard.name, shard)
    return own, shard


# In writable: the --restart writes the mini Coded Pack (~17 MiB) afresh over the module's one shared copy.
def test_a_changed_source_mtime_refuses_until_restart_which_rewrites_only_the_coded_pack(
    base, result, tmp_path, writable, monkeypatch
):
    own, shard = _own_checkpoint(base, tmp_path, "layers.0.ffn.experts.0.w1.weight")
    st = shard.stat()
    os.utime(shard, ns=(st.st_atime_ns, (base / "checkpoint" / shard.name).stat().st_mtime_ns + 10**9))
    model = writable
    before = _snapshot(model)
    with pytest.raises(BuildError, match="rerun with --restart"):
        _step(own, model)
    assert _snapshot(model) == before

    # --restart first drops the entry, so a restart killed before its end leaves a manifest naming no missing file
    def stop(*args):
        raise RuntimeError("stopped")

    monkeypatch.setattr(coded_pack.coded, "write_header", stop)
    with pytest.raises(RuntimeError, match="stopped"):
        _step(own, model, restart=True)
    assert json.loads((model / MANIFEST).read_text()) == json.loads((base / "model" / MANIFEST).read_text())
    assert CODED not in os.listdir(model)
    monkeypatch.undo()

    summary = _step(own, model, restart=True)
    assert summary.converted == N_TENSORS
    assert cs_file(model / CODED) == cs_file(result / CODED)
    assert (model / MANIFEST).read_bytes() == (result / MANIFEST).read_bytes()
    others = {name for name in before if name not in (CODED, JOURNAL, MANIFEST)}
    assert {name: v for name, v in _snapshot(model).items() if name in others} == {
        name: before[name] for name in others
    }


# In writable: the header (D, ~16 MiB) is written before the worker finds the scale byte, over the shared copy.
def test_a_scale_byte_of_253_fails_the_step_naming_the_tensor_and_range(base, tmp_path, checkpoint, writable):
    tensor = "layers.1.ffn.experts.1.w3.scale"
    own, shard = _own_checkpoint(base, tmp_path, tensor)
    info = checkpoint.tensors[tensor]
    with open(shard, "r+b") as f:
        f.seek(info.offset + 7)
        f.write(bytes([253]))
    model = _as_base(writable, base)
    lo = int(checkpoint.read(tensor).min())
    with pytest.raises(ValueError, match=rf"layers\.1\.ffn\.experts\.1\.w3\.weight: scale bytes {lo}\.\.253"):
        _step(own, model)
    assert not (model / build.MANIFEST_TMP).exists()
    assert (model / MANIFEST).read_bytes() == (base / "model" / MANIFEST).read_bytes()


# In writable: one Coded Pack (~17 MiB), written by the killed run and its rerun over the shared copy.
def test_a_killed_run_resumes_to_the_same_coded_pack(base, result, writable):
    model = _as_base(writable, base)
    kill_after = 5
    argv = ["coded-pack", "--checkpoint-dir", str(base / "checkpoint"), "--model-dir", str(model), "--jobs", "2"]

    def before() -> None:
        append, count = journal.Writer.append, []

        def killing(self, line):
            append(self, line)
            if isinstance(line, journal.Tensor):
                count.append(line)
                if len(count) == kill_after:
                    os.killpg(0, signal.SIGKILL)

        journal.Writer.append = killing

    pid = fork_cli(argv, before=before)
    try:
        status = os.waitpid(pid, 0)[1]
    finally:
        unlink_semaphores(pid)
    assert os.waitstatus_to_exitcode(status) == -signal.SIGKILL
    lines = journal.read(model / JOURNAL).lines
    assert sum(isinstance(line, journal.Tensor) for line in lines) == kill_after
    assert (model / MANIFEST).read_bytes() == (base / "model" / MANIFEST).read_bytes()

    summary = _step(base / "checkpoint", model)
    assert (summary.skipped, summary.rehashed, summary.mismatches) == (kill_after, 2, 0)
    assert summary.converted == N_TENSORS - kill_after
    assert cs_file(model / CODED) == cs_file(result / CODED)
    assert (model / MANIFEST).read_bytes() == (result / MANIFEST).read_bytes()
