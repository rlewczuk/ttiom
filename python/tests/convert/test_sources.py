# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.sources on the mini sources, against safetensors' and gguf-py's own readers."""

import json
import os
import pickle
import re
import struct

import gguf
import numpy as np
import pytest
import torch
from safetensors import safe_open

from ttiom import paths
from ttiom.convert import quant, testing
from ttiom.convert.sources import KV, Checkpoint, Ista, IstaTensor, SourceError
from ttiom.convert.testing import MiniShape, mini_args
from ttiom.ref import tokenizer
from ttiom.ref.engram import EngramLayout, NgramHash
from ttiom.ref.ista import shard_files
from ttiom.ref.weights import CheckpointSource

from ..ref.formats_doc import section

Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType


def _linked_copy(src, dst):
    """dst with a symlink to every entry of src, so a test can replace single files."""
    dst.mkdir(exist_ok=True)
    for entry in src.iterdir():
        (dst / entry.name).symlink_to(entry)
    return dst


def _replace(path, data: bytes | str):
    path.unlink()
    path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data)


def _stored_bytes(root, shard, name) -> np.ndarray:
    with safe_open(root / shard, "pt") as f:
        return f.get_tensor(name).view(torch.uint8).numpy()


def _fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.fixture(scope="module")
def checkpoint(mini_checkpoint):
    return Checkpoint(mini_checkpoint)


def test_checkpoint_index_matches_safetensors(mini_checkpoint, checkpoint):
    index = json.loads((mini_checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    assert checkpoint.dir == mini_checkpoint
    assert checkpoint.args == mini_args()
    assert checkpoint.files == sorted(set(index.values())) and checkpoint.files[0] == "model-00001-of-00009.safetensors"
    assert set(checkpoint.tensors) == set(index)
    for shard in checkpoint.files:
        with safe_open(mini_checkpoint / shard, "pt") as f:
            for name in f.keys():
                info = checkpoint.tensors[name]
                assert info.file == shard
                assert (info.dtype, list(info.shape)) == (f.get_slice(name).get_dtype(), f.get_slice(name).get_shape())
                stored = f.get_tensor(name).view(torch.uint8).numpy()
                assert info.nbytes == stored.nbytes
                got = checkpoint.read(name)
                assert got.dtype == np.uint8 and got.shape == stored.shape, name
                np.testing.assert_array_equal(got, stored)
                with open(mini_checkpoint / shard, "rb") as raw:
                    raw.seek(info.offset)
                    assert raw.read(info.nbytes) == stored.tobytes()


def test_checkpoint_reads_rows(mini_checkpoint, checkpoint):
    rng = np.random.default_rng(3)
    names = [
        "layers.1.attn.wq_a.weight",
        "layers.1.attn.wq_a.scale",
        "layers.0.engram.embed.weight",
        "layers.1.engram.embed.scale",
        "layers.2.ffn.experts.5.w2.weight",
        "layers.0.hc_attn_fn",
    ]
    cases = 0
    for name in names:
        stored = _stored_bytes(mini_checkpoint, checkpoint.tensors[name].file, name)
        n = stored.shape[0]
        ranges = [range(0, n), range(n, n), range(n - 1, n)]
        ranges += [range(a, b) for a, b in np.sort(rng.integers(0, n + 1, (3, 2)), axis=1)]
        for rows in ranges:
            np.testing.assert_array_equal(checkpoint.read(name, rows=rows), stored[rows.start : rows.stop])
            cases += 1
    assert cases >= 20


@pytest.mark.parametrize(
    "name, rows",
    [
        ("layers.1.attn.wq_a.weight", range(0, 4, 2)),
        ("layers.1.attn.wq_a.weight", range(0, 129)),
        ("layers.1.attn.wq_a.weight", range(-1, 3)),
        ("layers.1.attn.wq_a.weight", range(5, 3)),
        ("layers.1.attn.wq_a.weight", [0, 1]),
        ("layers.0.attn.attn_sink", range(0, 1)),
    ],
)
def test_checkpoint_rejects_bad_rows(checkpoint, name, rows):
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        checkpoint.read(name, rows=rows)


def test_checkpoint_metadata(mini_checkpoint, checkpoint):
    assert checkpoint.config_hf == (mini_checkpoint / "config.json").read_text(encoding="utf-8")
    assert checkpoint.config_inference == (mini_checkpoint / "inference" / "config.json").read_text(encoding="utf-8")
    names = ["model.safetensors.index.json", "config.json", "inference/config.json", "tokenizer.json"]
    names += checkpoint.files
    expected = [(n, (s := os.stat(mini_checkpoint / n)).st_size, s.st_mtime_ns) for n in names]
    assert list(checkpoint.stat()) == expected


def _edit_index(root, fn):
    path = root / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    fn(index["weight_map"])
    _replace(path, json.dumps(index))


def test_checkpoint_name_missing_from_shard(mini_checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    _edit_index(root, lambda m: m.update({"layers.0.bogus.weight": "model-00002-of-00009.safetensors"}))
    with pytest.raises(SourceError, match=r"layers\.0\.bogus\.weight"):
        Checkpoint(root)


def test_checkpoint_name_missing_from_index(mini_checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    _edit_index(root, lambda m: m.pop("layers.0.attn.attn_sink"))
    with pytest.raises(SourceError, match=r"layers\.0\.attn\.attn_sink"):
        Checkpoint(root)


def test_checkpoint_name_in_another_shard(mini_checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    _edit_index(root, lambda m: m.update({"layers.0.attn.attn_sink": "model-00001-of-00009.safetensors"}))
    with pytest.raises(SourceError, match=r"layers\.0\.attn\.attn_sink"):
        Checkpoint(root)


def test_checkpoint_byte_range_does_not_match_shape(mini_checkpoint, checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    name = "layers.0.attn.attn_sink"
    shard = root / checkpoint.tensors[name].file
    data = shard.read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    header = data[8 : 8 + length].decode()
    entry = header.index(f'"{name}"')
    shape = header.index('"shape":[8]', entry)
    patched = header[:shape] + '"shape":[9]' + header[shape + len('"shape":[9]') :]
    assert len(patched) == len(header)
    _replace(shard, data[:8] + patched.encode() + data[8 + length :])
    with pytest.raises(SourceError, match=name.replace(".", r"\.")):
        Checkpoint(root)


def test_checkpoint_short_file_raises(mini_checkpoint, checkpoint, tmp_path):
    root = _linked_copy(mini_checkpoint, tmp_path / "c")
    last = sorted(checkpoint.tensors.items(), key=lambda kv: kv[1].offset)
    name, info = next((n, i) for n, i in reversed(last) if i.file == checkpoint.files[0])
    shard = root / info.file
    _replace(shard, shard.read_bytes()[: info.offset + info.nbytes - 1])
    with pytest.raises(SourceError, match=name.replace(".", r"\.")):
        Checkpoint(root).read(name)


def test_checkpoint_pickles_and_holds_no_fd(checkpoint, mini_checkpoint):
    before = _fd_count()
    fresh = Checkpoint(mini_checkpoint)
    assert _fd_count() == before
    name = "layers.1.attn.wq_b.weight"
    first = fresh.read(name, rows=range(3, 9))
    assert _fd_count() == before
    clone = pickle.loads(pickle.dumps(fresh))
    np.testing.assert_array_equal(clone.read(name, rows=range(3, 9)), first)
    assert clone.tensors == fresh.tensors and clone.files == fresh.files
    assert _fd_count() == before


@pytest.fixture(scope="module")
def ista(mini_ista):
    return Ista(mini_ista)


def _slice_table() -> dict[Q, tuple[int, int]]:
    """docs/formats.md § Host Variants: T -> (b, s), values per block and bytes per block."""
    rows = re.findall(r"^\| (IQ\w+) \| (\d+) \| (\d+) \|$", section("Host Variants: the ISTA shards"), re.M)
    assert len(rows) == 4
    return {Q[t]: (int(b), int(s)) for t, b, s in rows}


def test_ista_index_matches_gguf_reader(mini_ista, ista):
    assert ista.files == shard_files("IQ2_XS")
    assert ista.tensor_count == testing.model_shape(MiniShape())["ista_tensors"]
    seen = {}
    for i, name in enumerate(ista.files):
        reader = gguf.GGUFReader(mini_ista / name)
        data = (mini_ista / name).read_bytes()
        assert ista.header_bytes(i) == data[: reader.data_offset]
        for t in reader.tensors:
            ne = tuple(int(x) for x in t.shape)
            seen[t.name] = IstaTensor(i, t.tensor_type, ne, int(t.data_offset), int(t.n_bytes))
        del reader
    assert ista.tensors == seen
    assert all(type(t.type) is Q for t in ista.tensors.values())


def test_ista_expert_slices(ista):
    table = _slice_table()
    args = mini_args()
    for layer in range(args.n_layers):
        for matrix in ("gate", "up", "down"):
            t = ista.tensors[f"blk.{layer}.ffn_{matrix}_exps.weight"]
            k, n = (args.moe_inter_dim, args.dim) if matrix == "down" else (args.dim, args.moe_inter_dim)
            assert t.ne == (k, n, args.n_routed_experts)
            b, s = table[t.type]
            assert t.nbytes == args.n_routed_experts * n * (k // b * s)


def test_ista_expert_types(mini_checkpoint, ista, tmp_path):
    cycle = testing.TYPE_CYCLE
    for layer in range(4):
        gate, down = cycle[layer]
        assert [ista.expert_type(layer, m) for m in ("gate", "up", "down")] == [gate, gate, down]
    custom = {(2, "down"): Q.Q8_0, (0, "gate"): Q.IQ2_S}
    other = Ista(testing.write_mini_ista(tmp_path / "i", mini_checkpoint, types=custom))
    for layer in range(4):
        gate, down = cycle[layer]
        for matrix, t in (("gate", gate), ("up", gate), ("down", down)):
            assert other.expert_type(layer, matrix) == custom.get((layer, matrix), t)
    with pytest.raises(KeyError):
        ista.expert_type(4, "gate")
    with pytest.raises(KeyError):
        ista.expert_type(0, "shared")


def test_ista_engram_keys(ista):
    args = mini_args()
    p = "deepseek41."
    assert ista.engram_keys == {
        p + "engram.layer_ids": KV(V.ARRAY, [0, 1], V.INT32),
        p + "engram.num_embeddings": KV(V.ARRAY, list(MiniShape().engram_rows), V.INT32),
        p + "engram_n_heads": KV(V.UINT32, 8, None),
        p + "engram_head_dim": KV(V.UINT32, 256, None),
        p + "engram_max_ngram_size": KV(V.UINT32, 4, None),
        p + "engram_vocab_size": KV(V.UINT32, 64, None),
        p + "engram_compressed_vocab_size": KV(V.UINT32, args.engram_compressed_vocab_size, None),
        p + "engram_pad_token_id": KV(V.UINT32, 2, None),
    }


def test_ista_engram_tensors(mini_checkpoint, ista):
    args = mini_args()
    h = NgramHash(args, EngramLayout.from_args(args), tokenizer.load(mini_checkpoint / "tokenizer.json"))
    expected = {
        "engram_token_map.weight": (Q.I32, (args.vocab_size,), h.token_map.numpy().astype("<i4")),
        "engram_primes.weight": (Q.I64, (24, 2), h.primes.reshape(2, -1).numpy().astype("<i8")),
        "engram_offsets.weight": (Q.I64, (24, 2), h.offsets.numpy().astype("<i8")),
        "engram_multipliers.weight": (Q.I64, (4, 2), h.multipliers.numpy().astype("<i8")),
    }
    for name, (t, ne, values) in expected.items():
        assert ista.engram_tensor(name) == (t, ne, values.tobytes()), name
    with pytest.raises(KeyError):
        ista.engram_tensor("blk.0.attn_norm.weight")


def test_ista_stat(mini_ista, ista):
    expected = [(n, (s := os.stat(mini_ista / n)).st_size, s.st_mtime_ns) for n in shard_files("IQ2_XS")]
    assert list(ista.stat()) == expected


def test_ista_missing_shard(mini_ista, tmp_path):
    root = _linked_copy(mini_ista, tmp_path / "i")
    (root / shard_files("IQ2_XS")[2]).unlink()
    with pytest.raises(SourceError, match=shard_files("IQ2_XS")[2]):
        Ista(root)


def _patch_field(root, shard: int, key: str, value: int):
    """Rewrite one scalar field's value in place (same type, same length)."""
    path = root / shard_files("IQ2_XS")[shard]
    reader = gguf.GGUFReader(path)
    field = reader.fields[key]
    at = field.offset + sum(part.nbytes for part in field.parts[:-1])
    raw = field.parts[-1].dtype.type(value).tobytes()
    del reader, field
    data = bytearray(path.read_bytes())
    data[at : at + len(raw)] = raw
    _replace(path, bytes(data))


@pytest.mark.parametrize(
    "key, value, message",
    [("split.no", 3, "split.no"), ("split.count", 5, "split.count"), ("split.tensors.count", 20, "split.tensors")],
)
def test_ista_wrong_split_keys(mini_ista, tmp_path, key, value, message):
    root = _linked_copy(mini_ista, tmp_path / "i")
    _patch_field(root, 2, key, value)
    assert gguf.GGUFReader(root / shard_files("IQ2_XS")[2]).fields[key].contents() == value
    with pytest.raises(SourceError, match=message):
        Ista(root)


def test_ista_ignores_other_builds(mini_ista, tmp_path):
    root = _linked_copy(mini_ista, tmp_path / "i")
    (root / shard_files("IQ1_M")[0]).write_bytes(b"not a gguf")
    assert Ista(root).tensors == Ista(mini_ista).tensors


def _maps(path) -> int:
    return sum(str(path) in line for line in open("/proc/self/maps"))


def test_ista_pickles_and_holds_no_fd_or_mapping(mini_ista):
    before = _fd_count()
    fresh = Ista(mini_ista)
    assert _fd_count() == before and _maps(mini_ista) == 0
    head = fresh.header_bytes(3)
    table = fresh.engram_tensor("engram_primes.weight")
    assert _fd_count() == before and _maps(mini_ista) == 0
    clone = pickle.loads(pickle.dumps(fresh))
    assert (clone.header_bytes(3), clone.engram_tensor("engram_primes.weight")) == (head, table)
    assert clone.tensors == fresh.tensors and clone.engram_keys == fresh.engram_keys
    assert _fd_count() == before


# --- the real sources (`model`): headers only, one tensor


def _numbers(text: str) -> list[int]:
    """'[24, 20,480]' -> [24, 20480]: dimensions separated by ', ', thousands by ','."""
    return [int(x.replace(",", "")) for x in text.split(", ")]


def _layer_set(text: str) -> list[int]:
    """'0–7, 13, 15' -> [0, ..., 7, 13, 15]."""
    out = []
    for part in re.findall(r"\d+(?:–\d+)?", text):
        a, _, b = part.partition("–")
        out += range(int(a), int(b or a) + 1)
    return out


def _mapping_table() -> list[tuple[str, str, tuple, tuple | None, list[int] | None, list[int] | None]]:
    """§ Mapping from the checkpoint, first table: (name pattern, dtype, shape, scale shape or None if not listed,
    layers, experts) per name; layers None for a name without one."""
    rows, last = [], None
    for line in section("Mapping from the checkpoint").splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) != 9 or not cells[0].startswith("`"):
            continue
        names = [n for n in re.findall(r"`([^`]+)`", cells[0]) if n != ".scale"]
        if cells[1] == "as w1":
            dtype, shape, scale = last
        else:
            stored = re.findall(r"(\w+) \[([\d, ]+(?:,\d+)*)\]", cells[1])
            dtype, shape = stored[0][0], tuple(_numbers(stored[0][1]))
            scale = next((tuple(_numbers(d)) for t, d in stored[1:] if t == "E8M0"), None)
        last = dtype, shape, scale
        layers_text, _, experts_text = cells[2].partition(", E ")
        layers = None if cells[2] == "—" else _layer_set(layers_text)
        experts = _layer_set(experts_text) if experts_text else None
        rows += [(name, dtype, shape, scale, layers, experts) for name in names]
    return rows


@pytest.mark.model
@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_real_checkpoint():
    root = paths.checkpoint_dir()
    checkpoint = Checkpoint(root)
    assert len(checkpoint.tensors) == 96_085
    for file in checkpoint.files:
        ranges = sorted((t.offset, t.offset + t.nbytes) for t in checkpoint.tensors.values() if t.file == file)
        assert all(end <= begin for (_, end), (begin, _) in zip(ranges, ranges[1:], strict=False)), file
        assert ranges[-1][1] == (root / file).stat().st_size, file
    rows = _mapping_table()
    assert len(rows) == 37
    checked = 0
    for pattern, dtype, shape, scale, layers, experts in rows:
        for layer in layers or [None]:
            for expert in experts or [None]:
                name = pattern.replace("layers.L.", f"layers.{layer}.").replace(".experts.E.", f".experts.{expert}.")
                info = checkpoint.tensors[name]
                assert (info.dtype, info.shape) == (dtype, shape), name
                if scale is not None:
                    s = checkpoint.tensors[name.removesuffix(".weight") + ".scale"]
                    assert (s.dtype, s.shape) == ("F8_E8M0", scale), name
                checked += 1
    assert checked > 46_080
    name = "layers.0.attn.attn_sink"
    np.testing.assert_array_equal(checkpoint.read(name), _stored_bytes(root, checkpoint.tensors[name].file, name))
    stem = "layers.0.ffn.experts.0.w1"
    got = quant.dequant_fp4(checkpoint.read(f"{stem}.weight"), checkpoint.read(f"{stem}.scale"))
    want = CheckpointSource(root).tensor(f"{stem}.weight").float()
    assert_bits_equal(got, want)


def assert_bits_equal(got: np.ndarray, want: torch.Tensor):
    want = want.numpy()
    assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


def _expert_regions() -> list[tuple[list[int], str, str]]:
    """§ Expert regions and example 1's table: (layers, gate and up format, down format)."""
    out = []
    for line in section("Expert regions and example 1").splitlines():
        m = re.match(r"\| ([\d–, ]+) \(\d+(?: layers)?\) \| (bfp\w+) \| (bfp\w+) \|", line)
        if m:
            out.append((_layer_set(m.group(1)), m.group(2), m.group(3)))
    return out


@pytest.mark.model
@pytest.mark.needs("TTIOM_ISTA_DIR")
def test_real_ista():
    ista = Ista(paths.ista_dir())
    assert [len(ista.header_bytes(i)) for i in range(4)] == [5_265_632, 2_496, 2_336, 56_384]
    assert ista.tensor_count == len(ista.tensors) == 1_008
    regions = _expert_regions()
    assert sorted(layer for layers, _, _ in regions for layer in layers) == list(range(40))
    for layers, gate_up, down in regions:
        for layer in layers:
            gate, up, d = (ista.expert_type(layer, m) for m in ("gate", "up", "down"))
            assert gate == up, layer
            assert (gate == Q.IQ2_XXS, d == Q.IQ2_XXS) == (gate_up == "bfp4_b", down == "bfp4_b"), layer
    counts = {}
    for layer in range(40):
        for m in ("gate", "up", "down"):
            counts[ista.expert_type(layer, m)] = counts.get(ista.expert_type(layer, m), 0) + 1
    assert counts == {Q.IQ2_XXS: 76, Q.IQ2_XS: 27, Q.IQ2_S: 16, Q.IQ3_XXS: 1}
    assert ista.expert_type(23, "down") == Q.IQ3_XXS
    # research/source-header-facts.md
    keys = dict(ista.engram_keys)
    assert keys.pop("deepseek41.engram.source").type == V.STRING
    p = "deepseek41."
    assert keys == {
        p + "engram.present": KV(V.BOOL, True, None),
        p + "engram.layer_ids": KV(V.ARRAY, [1, 14], V.INT32),
        p + "engram.num_embeddings": KV(V.ARRAY, [384_006_168, 384_016_682], V.INT32),
        p + "engram_head_dim": KV(V.UINT32, 256, None),
        p + "engram_n_heads": KV(V.UINT32, 8, None),
        p + "engram_max_ngram_size": KV(V.UINT32, 4, None),
        p + "engram_vocab_size": KV(V.UINT32, 16_000_000, None),
        p + "engram_compressed_vocab_size": KV(V.UINT32, 99_092, None),
        p + "engram_pad_token_id": KV(V.UINT32, 2, None),
        p + "engram.file": KV(V.STRING, "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf", None),
    }
    expected = {
        "engram_token_map.weight": (Q.I32, (129_280,), 517_120),
        "engram_primes.weight": (Q.I64, (24, 2), 384),
        "engram_offsets.weight": (Q.I64, (24, 2), 384),
        "engram_multipliers.weight": (Q.I64, (4, 2), 64),
    }
    for name, (t, ne, size) in expected.items():
        got_t, got_ne, payload = ista.engram_tensor(name)
        assert (got_t, got_ne, len(payload)) == (t, ne, size), name
