# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.engram on the mini sources, read back with gguf-py, safetensors and xxhash directly; as `model`
tests, on the real sources. Expected values come from docs/formats.md § Engram File, not from engram.py."""

import copy
import filecmp
import inspect
import json
import os
import random
import shutil
import time
import tracemalloc

import gguf
import numpy as np
import pytest
import torch
import xxhash
from safetensors import safe_open

from ttiom import paths
from ttiom.convert import engram
from ttiom.convert.engram import EngramMismatch
from ttiom.convert.gguf import combine_pieces, lohi
from ttiom.convert.plan import make_plan
from ttiom.convert.sources import KV, Checkpoint, Ista


@pytest.fixture(scope="module")
def sources(mini_checkpoint, mini_ista):
    return Checkpoint(mini_checkpoint), Ista(mini_ista)


Q = gguf.GGMLQuantizationType
P = 1 << 28  # docs/formats.md § Checksum
HASH_TABLES = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight")


def _ista_copy(mini_ista, dst, change: tuple[str, int] | None = None):
    """The mini ISTA in `dst`: a copy of shard 1, with byte `change[1]` of tensor `change[0]` flipped, and
    symlinks to shards 2-4."""
    ista = Ista(mini_ista)
    dst.mkdir()
    shutil.copyfile(mini_ista / ista.files[0], dst / ista.files[0])
    for file in ista.files[1:]:
        (dst / file).symlink_to(mini_ista / file)
    if change is not None:
        name, byte = change
        with open(dst / ista.files[0], "r+b") as f:
            f.seek(ista.tensors[name].offset + byte)
            old = f.read(1)[0]
            f.seek(-1, 1)
            f.write(bytes([old ^ 1]))
    return Ista(dst)


def _with_ista_key(ista: Ista, key: str, kv: KV | None) -> Ista:
    """A copy of `ista` whose engram key `key` is replaced (None: removed)."""
    out = copy.copy(ista)
    out.engram_keys = {k: v for k, v in ista.engram_keys.items() if k != key}
    if kv is not None:
        out.engram_keys[key] = kv
    return out


def _with_config(checkpoint: Checkpoint, **changes) -> Checkpoint:
    out = copy.copy(checkpoint)
    out.config_inference = json.dumps({**json.loads(checkpoint.config_inference), **changes})
    return out


def _with_shape(checkpoint: Checkpoint, name: str, shape: tuple[int, ...]) -> Checkpoint:
    out = copy.copy(checkpoint)
    out.tensors = {**checkpoint.tensors, name: checkpoint.tensors[name]._replace(shape=shape)}
    return out


def test_interfaces():
    functions = {
        "write_header": ["path", "plan", "checkpoint", "ista"],
        "check_keys": ["plan", "checkpoint", "ista"],
        "hash_tables": ["checkpoint", "ista"],
        "piece_count": ["entry", "piece"],
        "write_rows": ["path", "entry", "checkpoint", "pieces", "piece", "chunk_blocks"],
        "write_tensor": ["path", "entry", "checkpoint", "ista"],
        "patch_checksums": ["path", "plan", "digests"],
    }
    for name, params in functions.items():
        assert list(inspect.signature(getattr(engram, name)).parameters) == params, name
    params = inspect.signature(engram.write_rows).parameters
    assert params["piece"].default == 1 << 28 and params["chunk_blocks"].default == engram.CHUNK_BLOCKS
    assert inspect.signature(engram.piece_count).parameters["piece"].default == 1 << 28
    assert engram.CHUNK_BLOCKS == 4096
    assert issubclass(EngramMismatch, ValueError)


def test_check_keys_passes_on_true_sources(mini_plan, sources):
    engram.check_keys(mini_plan, *sources)


@pytest.mark.parametrize(
    "case, item",
    [
        ("ista_n_heads", "deepseek41.engram_n_heads"),
        ("ista_pad_removed", "deepseek41.engram_pad_token_id"),
        ("config_pad_id", "engram_pad_id"),
        ("rows", "layers.1.engram.embed.weight"),
    ],
)
def test_check_keys_names_the_mismatch(mini_plan, sources, case, item):
    checkpoint, ista = sources
    if case == "ista_n_heads":
        kv = ista.engram_keys[item]
        ista = _with_ista_key(ista, item, kv._replace(value=kv.value + 1))
    elif case == "ista_pad_removed":
        ista = _with_ista_key(ista, item, None)
    elif case == "config_pad_id":
        checkpoint = _with_config(checkpoint, engram_pad_id=3)
    else:
        rows, width = checkpoint.tensors[item].shape
        checkpoint = _with_shape(checkpoint, item, (rows + 1, width))
    with pytest.raises(EngramMismatch) as e:
        engram.check_keys(mini_plan, checkpoint, ista)
    assert item in e.value.item and item in str(e.value)


def test_hash_tables_equal_ista(sources):
    checkpoint, ista = sources
    tables = engram.hash_tables(checkpoint, ista)
    assert list(tables) == list(HASH_TABLES)
    for name, data in tables.items():
        ttype, ne, payload = ista.engram_tensor(name)
        assert data == payload, name
        assert isinstance(data, bytes)
    # docs/formats.md § Engram File § Tensors: I32 [vocab] and I64 [24, 2], [24, 2], [4, 2]
    assert [ista.engram_tensor(n)[:2] for n in HASH_TABLES] == [
        (Q.I32, (checkpoint.args.vocab_size,)),
        (Q.I64, (24, 2)),
        (Q.I64, (24, 2)),
        (Q.I64, (4, 2)),
    ]


@pytest.mark.parametrize(
    "name, byte, item",
    [
        ("engram_primes.weight", 3 * 8, "engram_primes.weight[0, 3]"),
        ("engram_token_map.weight", 5 * 4, "engram_token_map.weight[5]"),
    ],
)
def test_hash_tables_name_the_first_differing_element(mini_checkpoint, mini_ista, tmp_path, name, byte, item):
    ista = _ista_copy(mini_ista, tmp_path / "ista", (name, byte))
    with pytest.raises(EngramMismatch) as e:
        engram.hash_tables(Checkpoint(mini_checkpoint), ista)
    assert e.value.item == item
    assert e.value.expected == e.value.found ^ 1


def test_hash_tables_are_computed_once_per_sources(mini_checkpoint, mini_ista, tmp_path, monkeypatch):
    checkpoint, ista = Checkpoint(mini_checkpoint), _ista_copy(mini_ista, tmp_path / "ista")
    first = engram.hash_tables(checkpoint, ista)

    def refuse(*args, **kwargs):
        raise AssertionError("the hash was rebuilt")

    monkeypatch.setattr(engram, "NgramHash", refuse)
    assert engram.hash_tables(checkpoint, ista) == first


def test_write_header_writes_a_sparse_file_of_the_planned_size(mini_plan, sources, tmp_path):
    path = tmp_path / "engram.gguf"
    engram.write_header(path, mini_plan, *sources)
    reader = gguf.GGUFReader(path)
    assert int(reader.data_offset) == 65536
    assert [t.name for t in reader.tensors] == [e.name for e in mini_plan.engram]
    assert path.stat().st_size == mini_plan.engram_bytes
    assert path.stat().st_blocks * 512 < mini_plan.engram_bytes // 4


@pytest.mark.parametrize(
    "case, item",
    [
        ("primes", "engram_primes.weight"),
        ("token_map", "engram_token_map.weight"),
        ("ista_n_heads", "deepseek41.engram_n_heads"),
        ("ista_pad_removed", "deepseek41.engram_pad_token_id"),
        ("config_pad_id", "engram_pad_id"),
        ("rows", "layers.0.engram.embed.scale"),
    ],
)
def test_write_header_writes_nothing_on_a_mismatch(mini_plan, mini_checkpoint, mini_ista, tmp_path, case, item):
    checkpoint, ista = Checkpoint(mini_checkpoint), Ista(mini_ista)
    if case == "primes":
        ista = _ista_copy(mini_ista, tmp_path / "ista", (item, 7 * 8))
    elif case == "token_map":
        ista = _ista_copy(mini_ista, tmp_path / "ista", (item, 0))
    elif case == "ista_n_heads":
        kv = ista.engram_keys[item]
        ista = _with_ista_key(ista, item, kv._replace(value=kv.value * 2))
    elif case == "ista_pad_removed":
        ista = _with_ista_key(ista, item, None)
    elif case == "config_pad_id":
        checkpoint = _with_config(checkpoint, engram_pad_id=0)
    else:
        rows, width = checkpoint.tensors[item].shape
        checkpoint = _with_shape(checkpoint, item, (rows - 1, width))
    path = tmp_path / "engram.gguf"
    with pytest.raises(EngramMismatch) as e:
        engram.write_header(path, mini_plan, checkpoint, ista)
    assert item in e.value.item
    assert not path.exists()


def _payload(path, entry) -> bytes:
    with open(path, "rb") as f:
        f.seek(entry.offset)
        return f.read(entry.bytes)


def _row_tables(plan):
    return [e for e in plan.engram if e.name.endswith(".engram.rows")]


def _thirds(n: int) -> list[range]:
    """Three disjoint ranges covering range(n), last first."""
    a, b = n // 3, 2 * n // 3
    return [range(b, n), range(a, b), range(0, a)]


def test_row_tables_hold_weight_then_scale_rows_in_zeroed_blocks(mini_plan, mini_checkpoint, sources, tmp_path):
    path = tmp_path / "engram.gguf"
    engram.write_header(path, mini_plan, *sources)
    for entry in _row_tables(mini_plan):
        engram.write_tensor(path, entry, sources[0], sources[1])
    for entry in _row_tables(mini_plan):
        weight_name, scale_name = entry.sources
        with safe_open(mini_checkpoint / sources[0].tensors[weight_name].file, "pt") as f:
            weight = f.get_tensor(weight_name).view(torch.uint8).numpy()
            scale = f.get_tensor(scale_name).view(torch.uint8).numpy()
        rows = len(weight)
        assert rows % 15 != 0 and rows == entry.rows
        blocks = np.frombuffer(_payload(path, entry), np.uint8).reshape(-1, 4096)
        assert len(blocks) == -(-rows // 15)
        assert not blocks[:, 3960:].any()
        slots = blocks[:, :3960].reshape(-1, 264)
        np.testing.assert_array_equal(slots[:rows, :256], weight)
        np.testing.assert_array_equal(slots[:rows, 256:], scale)
        assert not slots[rows:].any()


def test_split_tables_equal_one_write_tensor_per_table(mini_plan, sources, tmp_path):
    checkpoint, ista = sources
    split, whole = tmp_path / "split.gguf", tmp_path / "whole.gguf"
    piece = 8 * 4096
    for path in (split, whole):
        engram.write_header(path, mini_plan, checkpoint, ista)
    for entry in _row_tables(mini_plan):
        n = engram.piece_count(entry, piece)
        assert n == -(-entry.bytes // piece) and n > 3
        digests = {}
        for pieces in _thirds(n):
            got = engram.write_rows(split, entry, checkpoint, pieces, piece=piece, chunk_blocks=2)
            assert len(got) == len(pieces)
            digests.update(zip(pieces, got, strict=True))
        digest = engram.write_tensor(whole, entry, checkpoint, ista)

        payload = _payload(split, entry)
        pieced = [xxhash.xxh3_128_digest(payload[i : i + piece]) for i in range(0, len(payload), piece)]
        assert [digests[i] for i in range(n)] == pieced
        assert combine_pieces([digests[i] for i in range(n)]) == xxhash.xxh3_128_digest(b"".join(pieced))
        assert engram.piece_count(entry) == 1
        assert digest == xxhash.xxh3_128_digest(payload)
    assert filecmp.cmp(split, whole, shallow=False)


def test_write_rows_peak_memory_is_bounded_by_its_chunk(mini_plan, sources, tmp_path):
    checkpoint, ista = sources
    path = tmp_path / "engram.gguf"
    engram.write_header(path, mini_plan, checkpoint, ista)
    entry = _row_tables(mini_plan)[1]
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        engram.write_rows(path, entry, checkpoint, range(engram.piece_count(entry)), chunk_blocks=4)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= 4 * 4 * 4096 + (1 << 20)


@pytest.mark.parametrize(
    "pieces, piece",
    [(range(0, 1), 4096 + 1), (range(0, 1), 2 * P), (range(0, 1), 0), (range(0, 3, 2), 4096), (range(0, 500), 4096)],
)
def test_write_rows_refuses_bad_pieces(mini_plan, sources, tmp_path, pieces, piece):
    path = tmp_path / "engram.gguf"
    engram.write_header(path, mini_plan, *sources)
    with pytest.raises(ValueError):
        engram.write_rows(path, _row_tables(mini_plan)[0], sources[0], pieces, piece=piece)


@pytest.fixture(scope="module")
def mini_file(mini_plan, sources, tmp_path_factory):
    """The mini Engram File, its tensors written in a shuffled order, and the digests write_tensor returned."""
    path = tmp_path_factory.mktemp("engram") / "engram.gguf"
    engram.write_header(path, mini_plan, *sources)
    entries = list(mini_plan.engram)
    random.Random(0).shuffle(entries)
    assert entries != list(mini_plan.engram)
    digests = {e.name: engram.write_tensor(path, e, *sources) for e in entries}
    engram.patch_checksums(path, mini_plan, digests)
    return path, digests


def test_mini_file_keys(mini_plan, mini_file):
    path, digests = mini_file
    reader = gguf.GGUFReader(path)
    assert int(reader.data_offset) == 65536
    fields = {k: f for k, f in reader.fields.items() if not k.startswith("GGUF.")}
    a = "ttiom-engram"
    assert list(fields) == [
        "general.architecture",
        "general.alignment",
        *[kv[0] for kv in mini_plan.engram_kvs],
        f"{a}.header_pad",
    ]
    assert len(fields) == 22
    assert fields["general.architecture"].contents() == a
    assert fields["general.alignment"].contents() == 4096
    for key, vtype, value, *sub in mini_plan.engram_kvs:
        field = fields[key]
        assert field.types[0] == vtype, key
        if vtype == gguf.GGUFValueType.ARRAY:
            assert field.types[1] == sub[0], key
        found = field.contents()
        if key == f"{a}.tensor.checksum":
            value = [v for e in mini_plan.engram for v in lohi(digests[e.name])]
            assert any(value)
        assert (list(found) if vtype == gguf.GGUFValueType.ARRAY else found) == value, key
    pad = fields[f"{a}.header_pad"]
    assert pad.types == [gguf.GGUFValueType.STRING] and set(pad.contents()) == {" "}


def test_mini_file_tensors_and_payloads(mini_plan, mini_file, sources):
    path, digests = mini_file
    reader = gguf.GGUFReader(path)
    infos = [
        (t.name, t.tensor_type, tuple(int(x) for x in t.shape), int(t.data_offset), int(t.n_bytes))
        for t in reader.tensors
    ]
    assert infos == [(e.name, e.ggml_type, e.ne, e.offset, e.bytes) for e in mini_plan.engram]
    assert all(e.offset % 4096 == 0 for e in mini_plan.engram)
    assert path.stat().st_size == mini_plan.engram_bytes
    for entry in mini_plan.engram:
        payload = _payload(path, entry)
        assert entry.bytes <= P and digests[entry.name] == xxhash.xxh3_128_digest(payload), entry.name
        if entry.rows is None:
            assert payload == sources[1].engram_tensor(entry.name)[2], entry.name


def test_write_tensor_is_idempotent(mini_plan, mini_file, sources):
    path, digests = mini_file
    before = path.read_bytes()
    for entry in (mini_plan.engram[1], mini_plan.engram[3]):
        assert engram.write_tensor(path, entry, *sources) == digests[entry.name]
    assert path.read_bytes() == before


def test_write_tensor_needs_the_header(mini_plan, sources, tmp_path):
    with pytest.raises(FileNotFoundError):
        engram.write_tensor(tmp_path / "engram.gguf", mini_plan.engram[2], *sources)
    assert not (tmp_path / "engram.gguf").exists()


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_patch_checksums_refuses_other_names(mini_plan, sources, tmp_path, change):
    path = tmp_path / "engram.gguf"
    engram.write_header(path, mini_plan, *sources)
    digests = {e.name: bytes(16) for e in mini_plan.engram}
    if change == "missing":
        del digests[mini_plan.engram[4].name]
    else:
        digests["layers.9.engram.rows"] = bytes(16)
    with pytest.raises(ValueError, match="engram_offsets.weight" if change == "missing" else "layers.9.engram.rows"):
        engram.patch_checksums(path, mini_plan, digests)


@pytest.fixture(scope="module")
def real():
    """(checkpoint, ista, plan) of the real sources, built once."""
    checkpoint, ista = Checkpoint(paths.checkpoint_dir()), Ista(paths.ista_dir())
    return checkpoint, ista, make_plan(checkpoint, ista)


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR")
def test_real_keys_and_hash_tables_pass(real):
    checkpoint, ista, plan = real
    engram.check_keys(plan, checkpoint, ista)
    tables = engram.hash_tables(checkpoint, ista)
    # docs/formats.md § Engram File § Tensors
    assert {name: len(data) for name, data in tables.items()} == dict(
        zip(HASH_TABLES, (517120, 384, 384, 64), strict=True)
    )


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR")
def test_real_write_rows_of_eight_pieces(real, capsys):
    checkpoint, _, plan = real
    entry = plan.engram[0]
    assert entry.name == "layers.1.engram.rows"
    rows = 8 * 983040  # 8 pieces of 65,536 blocks of 15 rows (spec § Row tables)
    paths.model_dir().mkdir(parents=True, exist_ok=True)
    path = paths.model_dir() / ".ttiom-test-engram-rows"
    try:
        with open(path, "wb"):
            pass
        os.truncate(path, entry.offset + 8 * P)
        tracemalloc.start()
        try:
            start = time.perf_counter()
            digests = engram.write_rows(path, entry, checkpoint, range(8))
            elapsed = time.perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert len(digests) == 8
        assert peak <= 65 << 20, f"peak {peak} B"
        with capsys.disabled():
            print(
                f"\nwrite_rows: {8 * P / elapsed / 1e6:.0f} MB/s ({8 * P} B in {elapsed:.1f} s),"
                f" peak {peak / 2**20:.1f} MiB"
            )

        weight, scale = entry.sources
        sample = np.random.default_rng(0).integers(0, rows, 10_000)
        fd = os.open(path, os.O_RDONLY)
        try:
            with safe_open(checkpoint.dir / checkpoint.tensors[weight].file, "pt") as f:
                w, s = f.get_slice(weight), f.get_slice(scale)
                for r in map(int, sample):
                    want = np.concatenate(
                        [w[r : r + 1].view(torch.uint8).numpy(), s[r : r + 1].view(torch.uint8).numpy()], axis=1
                    )
                    got = os.pread(fd, 264, entry.offset + r // 15 * 4096 + r % 15 * 264)
                    assert got == want.tobytes(), f"row {r}"
        finally:
            os.close(fd)
    finally:
        path.unlink(missing_ok=True)
