# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert host-pack on the mini Model Directory, and its layout at the real shape. host-result is the step run
once on hard links of coded-base's model directory (written once per machine, cached_dir); the other scenarios work in
directories of links to coded-base, copying only what they write, and write the header hollow (its filler a file
hole, testing.write_hollow_header). Expected values come from docs/formats.md § Host Pack and § Host Variants' slice
formula over gguf-py's reading of the shards, never from host.py."""

import contextlib
import errno
import json
import os
import shutil
import signal
import time
from pathlib import Path

import gguf
import numpy as np
import pytest

from ttiom.convert import build, host, journal, plan, step, testing, verify
from ttiom.convert.gguf import cs, cs_file
from ttiom.convert.plan import PlanError

from . import forked
from .forked import fork_cli, unlink_semaphores

Q = gguf.GGMLQuantizationType
SHAPE = testing.MiniShape(experts=2, hidden=256, hc_mult=1)  # coded-base's
D = 16_777_216
HOST, MANIFEST, JOURNAL = "host-pack.gguf", "manifest.json", ".ttiom-host-pack.journal"
SHARDS = [verify.shard_name(i) for i in range(4)]
S = {Q.IQ2_XXS: 66, Q.IQ2_XS: 74, Q.IQ2_S: 82, Q.IQ3_XXS: 98}  # § Host Variants, bytes per 256-value block
N_RECORDS = SHAPE.layers * SHAPE.experts


def _pad(x: int) -> int:
    return -(-x // 4096) * 4096


forkserver_workers = forked.forkserver_workers("ttiom.convert.host")


@pytest.fixture
def hollow(monkeypatch):
    """The step writes its header hollow (a few KiB instead of D) and reserves nothing: on pytest_host's tmpfs a
    reservation holds the file's ~16.5 MiB. A forked child inherits both."""
    monkeypatch.setattr(host, "write_gguf_header", testing.write_hollow_header)
    monkeypatch.setattr(step, "fallocate", lambda path, size: None)


# --- the layout at the real shape (§ Records, offsets and example 2), without files

# § Records' table: layer -> (gate = up, down), typed in from docs/formats.md.
_REAL = {
    **dict.fromkeys([0, 1, 2, 3, 4, 5, 6, 7, 13, 15, 19, 20, 33, 35, 36, 37], (Q.IQ2_XXS, Q.IQ2_XXS)),
    **dict.fromkeys([11, 14, 18, 28, 29, 34], (Q.IQ2_XXS, Q.IQ2_XS)),
    **dict.fromkeys([8, 10, 16, 21, 22, 32, 39], (Q.IQ2_XXS, Q.IQ2_S)),
    31: (Q.IQ2_XS, Q.IQ2_XXS),
    **dict.fromkeys([9, 12, 26, 27], (Q.IQ2_XS, Q.IQ2_XS)),
    **dict.fromkeys([24, 38], (Q.IQ2_XS, Q.IQ2_S)),
    30: (Q.IQ2_S, Q.IQ2_XXS),
    17: (Q.IQ2_S, Q.IQ2_XS),
    23: (Q.IQ2_XS, Q.IQ3_XXS),
    25: (Q.IQ2_S, Q.IQ2_S),
}


def test_the_real_layout_gives_example_2_and_the_file_size():
    assert sorted(_REAL) == list(range(40))
    types = [(g, g, d) for g, d in (_REAL[layer] for layer in range(40))]
    lay = host.layout(types, 384, 5120, 2304)
    off = lay.off(39, 383)
    assert off == 149_098_692_608 and lay.rec[39] == 9_861_120
    gate, up, down = lay.matrix_bytes[39]
    assert (off, off + gate, off + gate + up, off + gate + up + down) == (
        149_098_692_608,
        149_101_733_888,
        149_104_775_168,
        149_108_553_728,
    )
    assert off - D == 149_081_915_392
    assert lay.file_bytes == 149_108_555_776
    assert sorted({_pad(r) for r in lay.rec}) == [
        9_125_888,
        9_494_528,
        9_863_168,
        10_231_808,
        10_600_448,
        10_969_088,
        11_337_728,
    ]


def test_the_mini_layout_uses_the_general_pad():
    types = [(Q.IQ2_XXS,) * 3, (Q.IQ2_XS, Q.IQ2_XS, Q.IQ3_XXS)]
    lay = host.layout(types, 3, 256, 256)
    rec = [3 * 256 * 66, 2 * 256 * 74 + 256 * 98]
    assert lay.rec == tuple(rec) and [r % 4096 for r in rec] != [2048, 2048]
    assert [lay.off(1, e) for e in range(3)] == [D + 3 * _pad(rec[0]) + e * _pad(rec[1]) for e in range(3)]
    assert lay.file_bytes == D + 3 * (_pad(rec[0]) + _pad(rec[1]))


@pytest.mark.parametrize(
    ("types", "match"),
    [
        ([(Q.IQ2_XXS,) * 3, (Q.IQ2_XS, Q.IQ2_S, Q.IQ2_S)], "layer 1: gate IQ2_XS and up IQ2_S differ"),
        ([(Q.IQ2_XXS,) * 3, (Q.Q8_0, Q.Q8_0, Q.IQ2_S)], "layer 1: gate type Q8_0, not IQ2_XXS"),
    ],
)
def test_the_layout_refuses_naming_the_layer(types, match):
    with pytest.raises(PlanError, match=match):
        host.layout(types, 2, 256, 256)


# --- the step on the mini Model Directory


def _link_model(dst: Path, src: Path, copy=(MANIFEST,), skip=()) -> Path:
    """dst with a hard link to each file of src (a symlink to it across file systems, as from pytest_host's tmpfs),
    but the names in `copy` copied (writable, mtime kept)."""
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name in skip:
            continue
        if p.name in copy:
            shutil.copy2(p, dst / p.name)
            os.chmod(dst / p.name, 0o644)
        else:
            try:
                os.link(p, dst / p.name)
            except OSError as e:
                if e.errno != errno.EXDEV:
                    raise
                os.symlink(p.resolve(), dst / p.name)
    return dst


def _snapshot(model: Path) -> dict:
    return {p.name: (cs_file(p).hex(), p.stat().st_mtime_ns) for p in sorted(model.iterdir())}


def _write_result(out: Path, base: Path) -> None:
    model = _link_model(out / "model", base / "model", skip=(".ttiom-convert.journal",))
    (out / "snapshot.json").write_text(json.dumps(_snapshot(model)))
    host.host_pack(model, 2)


# ~16.5 MiB: the step's Host Pack at coded-base's shape, D most of it, written in full; once per machine.
@pytest.fixture(scope="module")
def result_root(cached_dir, coded_base) -> Path:
    return cached_dir("host-result", lambda out: _write_result(out, coded_base), extra=f"{SHAPE!r} {plan.converter()}")


@pytest.fixture(scope="module")
def result(result_root) -> Path:
    return result_root / "model"


def _shape() -> verify.ModelShape:
    return verify.ModelShape(**testing.model_shape(SHAPE))


def _expected(model: Path) -> list[dict]:
    """Per record, in (layer, expert) order: name, rec, off and its three slices' bytes, from gguf-py's shards and
    § Host Variants' slice formula."""
    readers = [gguf.GGUFReader(model / name) for name in SHARDS]
    tensors = {t.name: (i, t) for i, r in enumerate(readers) for t in r.tensors}
    out, at = [], D
    for layer in range(SHAPE.layers):
        parts = []
        for m in ("gate", "up", "down"):
            shard, t = tensors[f"blk.{layer}.ffn_{m}_exps.weight"]
            k, n = int(t.shape[0]), int(t.shape[1])
            size = n * (k // 256 * S[t.tensor_type])
            parts.append((shard, int(t.data_offset), size, t.tensor_type))
        rec = sum(p[2] for p in parts)
        for e in range(SHAPE.experts):
            data = b"".join(
                bytes(np.asarray(readers[shard].data[a + e * size : a + (e + 1) * size])) for shard, a, size, _ in parts
            )
            out.append({"name": f"blk.{layer}.ffn_exps.{e}", "rec": rec, "off": at, "data": data, "types": parts})
            at += _pad(rec)
    return out


def test_every_record_is_its_three_slices_and_every_padding_byte_is_zero(result):
    data = (result / HOST).read_bytes()
    expected = _expected(result)
    assert len(data) == expected[-1]["off"] + _pad(expected[-1]["rec"])
    for x in expected:
        assert data[x["off"] : x["off"] + x["rec"]] == x["data"], x["name"]
        assert set(data[x["off"] + x["rec"] : x["off"] + _pad(x["rec"])]) <= {0}, x["name"]


def test_the_header_follows_formats_md(result, result_root):
    reader = gguf.GGUFReader(result / HOST)
    expected = _expected(result)
    assert int(reader.data_offset) == D and len(reader.tensors) == N_RECORDS
    for t, x in zip(reader.tensors, expected, strict=True):
        assert (t.name, t.tensor_type, t.shape.tolist(), int(t.data_offset)) == (
            x["name"],
            Q.I8,
            [x["rec"], 1],
            x["off"],
        )
    a = "ttiom-host"
    keys = [k for k in reader.fields if not k.startswith("GGUF.")]
    assert keys == [
        "general.architecture",
        "general.alignment",
        "general.name",
        *(f"{a}.{k}" for k in ("version_major", "version_minor", "converter", "config.hf", "config.inference")),
        *(f"{a}.{k}" for k in ("expert.layers", "expert.count", "block_count", "expert_used_count")),
        *(f"{a}.{k}" for k in ("swiglu_clamp_exp", "layer.types", "source.files", "source.checksum")),
        *(f"{a}.{k}" for k in ("tensor.checksum", "header_pad")),
    ]

    def value(k):
        return reader.get_field(k).contents()

    pack = gguf.GGUFReader(result / "device-pack.gguf")
    shard1 = gguf.GGUFReader(result / SHARDS[0])
    manifest = json.loads((result / MANIFEST).read_text())
    by_name = {f["name"]: f for f in manifest["files"]}
    assert (value("general.architecture"), value("general.alignment")) == (a, 4096)
    assert value("general.name") == pack.get_field("general.name").contents()
    assert (value(f"{a}.version_major"), value(f"{a}.version_minor"), value(f"{a}.converter")) == (
        1,
        0,
        plan.converter(),
    )
    for k in ("config.hf", "config.inference"):
        assert value(f"{a}.{k}") == pack.get_field(f"ttiom-pack.{k}").contents()
    assert (value(f"{a}.expert.layers"), value(f"{a}.expert.count")) == (SHAPE.layers, SHAPE.experts)
    for k in ("block_count", "expert_used_count", "swiglu_clamp_exp"):
        assert value(f"{a}.{k}") == shard1.get_field(f"deepseek41.{k}").contents(), k
    assert len(value(f"{a}.swiglu_clamp_exp")) == SHAPE.layers
    first = [x for x in expected if x["name"].endswith(".0")]
    assert value(f"{a}.layer.types") == [int(p[3]) for x in first for p in x["types"]]
    assert value(f"{a}.source.files") == SHARDS
    sums = value(f"{a}.source.checksum")
    assert [f"{sums[2 * i + 1]:016x}{sums[2 * i]:016x}" for i in range(4)] == [by_name[n]["checksum"] for n in SHARDS]
    sums = value(f"{a}.tensor.checksum")
    assert [f"{sums[2 * i + 1]:016x}{sums[2 * i]:016x}" for i in range(N_RECORDS)] == [
        cs(x["data"]).hex() for x in expected
    ]
    assert set(value(f"{a}.header_pad")) == {" "}


def test_other_files_are_unchanged_and_the_manifest_gains_exactly_the_entry(result, result_root, coded_base):
    before = json.loads((result_root / "snapshot.json").read_text())
    after = _snapshot(result)
    assert sorted(after) == sorted([*before, HOST, JOURNAL])
    for name, (digest, mtime) in before.items():
        if name != MANIFEST:
            assert list(after[name]) == [digest, mtime], name
    old = json.loads((coded_base / "model" / MANIFEST).read_text())
    new = json.loads((result / MANIFEST).read_text())
    *files, entry = new["files"]
    assert {**new, "files": files} == {**old, "version": [1, 2]}
    by_name = {f["name"]: f for f in old["files"]}
    assert entry == {
        "name": HOST,
        "role": "host-pack",
        "format": "ttiom-host",
        "version": [1, 0],
        "size": (result / HOST).stat().st_size,
        "checksum": cs_file(result / HOST, 0, D).hex(),
        "covers": "header",
        "header_bytes": D,
        "sources": [{k: by_name[n][k] for k in ("name", "size", "checksum")} for n in SHARDS],
    }
    verify.quick_check(result, shape=_shape())
    report = verify.full_check(result, shape=_shape(), threads=4)
    assert report.files == 9


# --- resume, refuse, restart, up to date, failure: on links of coded-base, the header hollow


def _fresh(tmp_path: Path, coded_base: Path, copy=(MANIFEST,)) -> Path:
    return _link_model(tmp_path / "model", coded_base / "model", copy=copy, skip=(".ttiom-convert.journal",))


def _filler(path: Path) -> tuple[int, int]:
    return testing.filler_range(path, "ttiom-host")


def _without_filler(path: Path) -> bytes:
    data = path.read_bytes()
    a, b = _filler(path)
    return data[:a] + data[b:]


def _entry(model: Path) -> dict:
    entry = json.loads((model / MANIFEST).read_text())["files"][-1]
    return {k: v for k, v in entry.items() if k != "checksum"}  # the header checksum covers the filler


def _item_lines(path: Path) -> int:
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        return 0
    return sum(1 for line in text.split(b"\n")[:-1] if line.startswith(b"tensor "))


HOLD = 60.0  # s the killed child waits before its full check: past any kill, bounded for an orphan


# ~0.4 MiB: two hollow runs of the step, one SIGKILLed after some record lines. The killed child spawns its 2 workers
# in its own process group (an interpreter start each), so the case takes ~2-4 s.
def test_a_killed_run_resumes_to_the_file_of_an_uninterrupted_run(coded_base, result, tmp_path, hollow):
    model = _fresh(tmp_path, coded_base)
    old = (model / MANIFEST).read_bytes()
    full_check = verify.full_check

    def child() -> None:
        host.write_gguf_header = testing.write_hollow_header

        def held(*args, **kwargs):
            time.sleep(HOLD)
            return full_check(*args, **kwargs)

        verify.full_check = held

    at = int(np.random.default_rng(20261120).integers(1, N_RECORDS + 1))
    pid = fork_cli(["host-pack", "--model-dir", str(model), "--jobs", "2"], before=child)
    try:
        deadline = time.monotonic() + 60
        while _item_lines(model / JOURNAL) < at:
            assert os.waitpid(pid, os.WNOHANG) == (0, 0), "the run exited before its kill"
            assert time.monotonic() < deadline
            time.sleep(0.002)
        os.killpg(pid, signal.SIGKILL)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
        unlink_semaphores(pid)
    held = _item_lines(model / JOURNAL)
    assert (model / MANIFEST).read_bytes() == old and held >= at
    summary = host.host_pack(model, 2)
    assert (summary.skipped, summary.converted) == (held, N_RECORDS - held)
    assert _without_filler(model / HOST) == _without_filler(result / HOST)
    assert set((model / HOST).read_bytes()[slice(*_filler(model / HOST))]) == {0}
    assert _entry(model) == _entry(result)
    verify.full_check(model, shape=_shape(), threads=2)


def _partial(model: Path, monkeypatch) -> None:
    """A run stopped after its last record line, before the patch: the journal and the Host Pack, the manifest old."""
    old = (model / MANIFEST).read_bytes()

    def stop(*args):
        raise RuntimeError("stopped")

    with monkeypatch.context() as mp:
        mp.setattr(host, "patch_checksums", stop)
        with pytest.raises(RuntimeError, match="stopped"):
            host.host_pack(model, 2)
    assert (model / MANIFEST).read_bytes() == old
    assert _item_lines(model / JOURNAL) == N_RECORDS


def test_a_changed_shard_mtime_is_refused_writing_nothing(coded_base, tmp_path, hollow, monkeypatch):
    model = _fresh(tmp_path, coded_base, copy=(MANIFEST, SHARDS[3]))
    _partial(model, monkeypatch)
    shard = model / SHARDS[3]
    st = shard.stat()
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    before = _snapshot(model)
    with pytest.raises(step.BuildError, match="rerun with --restart"):
        host.host_pack(model, 2)
    assert _snapshot(model) == before


def test_a_host_pack_without_its_journal_is_refused_writing_nothing(coded_base, tmp_path):
    model = _fresh(tmp_path, coded_base)
    (model / HOST).write_bytes(b"left over")
    before = _snapshot(model)
    with pytest.raises(step.BuildError, match=f"{HOST} is there but no journal {JOURNAL}.*--restart"):
        host.host_pack(model, 2)
    assert _snapshot(model) == before


def test_a_record_failing_the_full_check_drops_its_line_and_a_rerun_redoes_only_it(
    coded_base, result, tmp_path, hollow, monkeypatch
):
    model = _fresh(tmp_path, coded_base)
    old = (model / MANIFEST).read_bytes()
    patch, bad = host.patch_checksums, {}

    def flipping(path, p, digests):
        patch(path, p, digests)
        bad["entry"] = e = p.entries[N_RECORDS // 2]
        with open(path, "r+b") as f:
            f.seek(e.offset)
            byte = f.read(1)[0]
            f.seek(e.offset)
            f.write(bytes([byte ^ 1]))

    with monkeypatch.context() as mp:
        mp.setattr(host, "patch_checksums", flipping)
        with pytest.raises(step.BuildError, match="its journal line is dropped") as raised:
            host.host_pack(model, 2)
    name = bad["entry"].name
    assert name in str(raised.value)
    assert (model / MANIFEST).read_bytes() == old and not (model / step.MANIFEST_TMP).exists()
    assert name not in (model / JOURNAL).read_text() and _item_lines(model / JOURNAL) == N_RECORDS - 1
    summary = host.host_pack(model, 2)
    assert (summary.converted, summary.skipped, summary.mismatches) == (1, N_RECORDS - 1, 0)
    assert _without_filler(model / HOST) == _without_filler(result / HOST)
    verify.full_check(model, shape=_shape(), threads=2)


@pytest.mark.parametrize(("listed", "restart"), [(HOST, True), ("usage-profile.shipped", False)])
def test_a_listed_host_pack_in_a_failing_directory_is_refused_advising_restart_only_for_its_own_failure(
    result, tmp_path, listed, restart
):
    model = _link_model(tmp_path / "model", result, copy=(MANIFEST,))
    m = json.loads((model / MANIFEST).read_text())
    entry = next(f for f in m["files"] if f["name"] == listed)
    entry["size"] += 1
    (model / MANIFEST).write_text(json.dumps(m))
    before = _snapshot(model)
    with pytest.raises(step.BuildError, match=listed) as raised:
        host.host_pack(model, 2)
    assert ("--restart" in str(raised.value)) == restart
    assert _snapshot(model) == before


def test_restart_removes_only_the_host_pack_and_its_journal(coded_base, tmp_path, hollow, monkeypatch):
    model = _fresh(tmp_path, coded_base)
    old = json.loads((model / MANIFEST).read_text())
    host.host_pack(model, 2)
    before = _snapshot(model)

    def stop(*args):
        raise RuntimeError("stopped")

    monkeypatch.setattr(plan, "check_room", stop)  # right after the removals
    with pytest.raises(RuntimeError, match="stopped"):
        host.host_pack(model, 2, restart=True)
    after = _snapshot(model)
    assert sorted(before) == sorted([*after, HOST, JOURNAL])
    assert {k: v for k, v in before.items() if k not in (HOST, JOURNAL, MANIFEST)} == {
        k: v for k, v in after.items() if k != MANIFEST
    }
    assert json.loads((model / MANIFEST).read_text()) == {**old, "version": [1, 2]}  # without the entry


def test_a_second_run_on_a_finished_directory_is_up_to_date_and_writes_nothing(result, tmp_path):
    model = _link_model(tmp_path / "model", result, copy=())
    before = _snapshot(model)
    summary = host.host_pack(model, 2)
    assert summary.up_to_date and summary.lines()[0] == "up to date"
    assert _snapshot(model) == before


def test_a_directory_without_manifest_is_refused_naming_it(coded_base, tmp_path):
    model = _fresh(tmp_path, coded_base, copy=())
    (model / MANIFEST).unlink()
    before = _snapshot(model)
    with pytest.raises(step.BuildError, match="no manifest.json"):
        host.host_pack(model, 2)
    assert _snapshot(model) == before


def test_a_manifest_without_a_shard_entry_is_refused_naming_it(coded_base, tmp_path):
    model = _fresh(tmp_path, coded_base)
    m = json.loads((model / MANIFEST).read_text())
    m["files"] = [f for f in m["files"] if f["name"] != SHARDS[2]]
    (model / MANIFEST).write_text(json.dumps(m))
    before = _snapshot(model)
    with pytest.raises(step.BuildError, match=f"no entry for {SHARDS[2]}"):
        host.host_pack(model, 2)
    assert _snapshot(model) == before


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_worker_failure_leaves_the_old_manifest(coded_base, tmp_path, hollow, monkeypatch):
    model = _fresh(tmp_path, coded_base)
    old = (model / MANIFEST).read_bytes()

    def broken(fd, offset, size, what):
        raise OSError(f"{what}: broken read")

    monkeypatch.setattr(host, "_read", broken)
    monkeypatch.setattr(step, "START_METHOD", "fork")  # the workers see the patch
    with pytest.raises(OSError, match="broken read"):
        host.host_pack(model, 2)
    assert (model / MANIFEST).read_bytes() == old
    assert not (model / step.MANIFEST_TMP).exists()


def test_build_runs_the_step_also_when_up_to_date(coded_base, tmp_path, hollow):
    model = _link_model(tmp_path / "model", coded_base / "model", copy=(MANIFEST, journal.NAME))
    summary = build.build(
        coded_base / "checkpoint",
        coded_base / "ista",
        model,
        2,
        False,
        profile=coded_base / "profile" / "usage-profile.shipped",
    )
    assert not summary.up_to_date and summary.files[HOST] == (model / HOST).stat().st_size
    manifest = json.loads((model / MANIFEST).read_text())
    assert manifest["version"] == [1, 2] and manifest["files"][-1]["name"] == HOST
    verify.quick_check(model, shape=_shape())
