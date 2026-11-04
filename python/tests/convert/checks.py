# SPDX-License-Identifier: Apache-2.0
"""Content checks of a built Model Directory, independent of the writers: the files are read with gguf-py's
GGUFReader, the sources with safetensors and decoded with ttiom.ref.quant (torch), the pages repacked with BFP's
tiles and bfp. Never imports pack, engram or build. Each check raises AssertionError naming the first bad tensor or
row. Run on the mini directory by test_build.py and on the real one by REAL-BUILD."""

import json
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open

from ttiom.convert import bfp, tiles
from ttiom.convert.gguf import cs_file
from ttiom.ref import quant

PACK = "device-pack.gguf"
ENGRAM = "engram.gguf"
FORMATS = ("bf16", "fp32", "bfp8_b", "bfp4_b")
MATRICES = ("w1", "w3", "w2")
_BITS = {"bf16": (np.uint16, torch.int16), "fp32": (np.uint32, torch.int32)}
_NEG_ZERO = {"bf16": 0x8000, "fp32": 0x80000000}
_HASH_TABLES = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight")
_ROWS_PER_BLOCK, _ROW_BYTES, _BLOCK_BYTES, _ROW_VALUES = 15, 264, 4096, 256


def _array(reader: gguf.GGUFReader, key: str) -> list:
    field = reader.get_field(key)
    assert field is not None, f"no key {key}"
    return field.contents()


def _payload(tensor) -> np.ndarray:
    return np.asarray(tensor.data).view(np.uint8).reshape(-1)


class _Pack:
    """The Pack's tensors with the per-tensor keys of docs/formats.md § Device Pack § Keys."""

    def __init__(self, model_dir: Path):
        self.reader = gguf.GGUFReader(model_dir / PACK)
        k = "ttiom-pack."
        n = len(self.reader.tensors)
        self.format = [FORMATS[int(f)] for f in _array(self.reader, k + "tensor.format")]
        self.orientation = [["nk", "kn"][int(o)] for o in _array(self.reader, k + "tensor.orientation")]
        tile = _array(self.reader, k + "tensor.tile")
        self.row_major = [tuple(tile[4 * i : 4 * i + 4]) == (0, 0, 0, 0) for i in range(n)]
        shape = _array(self.reader, k + "tensor.shape")
        self.shape = [tuple(int(x) for x in shape[3 * i : 3 * i + 3]) for i in range(n)]
        self.source = [s.split(",") for s in _array(self.reader, k + "tensor.source")]
        files = _array(self.reader, k + "source.files")
        self.source_file = [files[int(i)] for i in _array(self.reader, k + "tensor.source_file")]
        self.index = {t.name: i for i, t in enumerate(self.reader.tensors)}


class _Checkpoint:
    def __init__(self, checkpoint_dir: Path):
        self.dir = Path(checkpoint_dir)
        self.weight_map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]

    def get(self, name: str, file: str | None = None) -> torch.Tensor:
        where = self.weight_map[name]
        assert file is None or file == where, f"{name}: the Pack names source file {file}, the index {where}"
        with safe_open(self.dir / where, framework="pt") as f:
            return f.get_tensor(name)

    def rows(self, name: str, rows: list[int]) -> np.ndarray:
        """The raw bytes of `rows` of a 2-D tensor, uint8 [len(rows), row bytes]."""
        with safe_open(self.dir / self.weight_map[name], framework="pt") as f:
            s = f.get_slice(name)
            out = [s[r : r + 1].view(torch.uint8).numpy() for r in rows]
        return np.concatenate(out) if out else np.zeros((0, 0), np.uint8)


def _stored(values: torch.Tensor, shape: tuple[int, int, int], orientation: str) -> torch.Tensor:
    """Source values [N, K] (or [n]) as the stored [B, R, C] of docs/formats.md § Layout."""
    b, r, c = shape
    if values.ndim == 1:
        return values.reshape(1, 1, -1)
    if orientation == "nk":
        return values.reshape(b, r, c)
    return values.reshape(b, c, r).transpose(1, 2)


def _rel_l2(got: np.ndarray, want: np.ndarray) -> float:
    norm = float(np.linalg.norm(want.reshape(-1)))
    return float(np.linalg.norm((got - want).reshape(-1))) / norm if norm else 0.0


_EXPERT_BATCH = 16  # experts dequantized per torch call: few calls, bounded memory on the real model


def device_variants(model_dir, checkpoint_dir, layers) -> list[tuple]:
    """Every Device Variant page of `layers` equals bfp.pack of the dequantized FP4 matrix in its orientation and
    tile order, and a bfp8_b matrix unpacks exactly to it. Returns (layer, matrix, format, mean and max relative L2
    error over the experts of ‖unpack(page) − W‖₂ / ‖W‖₂) per (layer, matrix)."""
    p, ckpt = _Pack(Path(model_dir)), _Checkpoint(checkpoint_dir)
    experts = int(p.reader.get_field("ttiom-pack.expert.count").contents())
    out = []
    for layer in layers:
        for w in MATRICES:
            errors, formats = [], set()
            for first in range(0, experts, _EXPERT_BATCH):
                names = [
                    f"layers.{layer}.ffn.experts.{e}.{w}.weight"
                    for e in range(first, min(first + _EXPERT_BATCH, experts))
                ]
                missing = [name for name in names if name not in p.index]
                assert not missing, f"{PACK}: no tensor {missing[0]}"
                index = [p.index[name] for name in names]
                weights = torch.stack([ckpt.get(p.source[i][0], p.source_file[i]) for i in index])
                scales = torch.stack([ckpt.get(p.source[i][1]) for i in index])
                values = quant.dequant_fp4(weights, scales).float()
                for name, i, v in zip(names, index, values, strict=True):
                    fmt, shape = p.format[i], p.shape[i]
                    formats.add(fmt)
                    assert fmt in bfp.FORMATS and not p.row_major[i], f"{PACK}: {name}: {fmt}, not a tiled bfp format"
                    stored = _stored(v, shape, p.orientation[i]).contiguous().numpy()
                    page = _payload(p.reader.tensors[i])
                    want = bfp.pack(tiles.to_tiles(stored), fmt).reshape(-1)
                    if not np.array_equal(page, want):
                        at = int(np.flatnonzero(page != want)[0])
                        raise AssertionError(f"{PACK}: {name}: byte {at} is {page[at]}, bfp.pack gives {want[at]}")
                    got = tiles.from_tiles(bfp.unpack(page, fmt), shape)
                    if fmt == "bfp8_b":
                        assert np.array_equal(got, stored), f"{PACK}: {name}: bfp8_b does not unpack exactly to W"
                    errors.append(_rel_l2(got, stored))
            assert len(formats) == 1, f"{PACK}: layer {layer} {w}: formats {sorted(formats)} over the experts"
            out.append((layer, w, formats.pop(), float(np.mean(errors)), float(np.max(errors))))
    return out


def _expected_bits(ckpt: _Checkpoint, sources: list[str], file: str, fmt: str) -> torch.Tensor:
    w = ckpt.get(sources[0], file)
    if w.dtype == torch.float8_e4m3fn:
        assert len(sources) == 2, f"{sources[0]}: FP8 without its scale"
        values = quant.dequant_fp8(w, ckpt.get(sources[1]))
    else:
        assert len(sources) == 1, f"{sources[0]}: {w.dtype} with a scale {sources[1:]}"
        values = w
    want = {"bf16": torch.bfloat16, "fp32": torch.float32}[fmt]
    assert values.dtype == want, f"{sources[0]}: {values.dtype} values for a {fmt} tensor"
    return values.view(_BITS[fmt][1])


def dense(model_dir, checkpoint_dir) -> None:
    """Every dense Pack tensor and embed.weight, untiled and unpadded, equals the dequantized checkpoint values bit
    for bit (−0 as +0)."""
    p, ckpt = _Pack(Path(model_dir)), _Checkpoint(checkpoint_dir)
    for i, t in enumerate(p.reader.tensors):
        fmt = p.format[i]
        if fmt in bfp.FORMATS:
            continue
        np_bits = _BITS[fmt][0]
        bits = _stored(_expected_bits(ckpt, p.source[i], p.source_file[i], fmt), p.shape[i], p.orientation[i])
        want = bits.contiguous().numpy().view(np_bits).copy()
        want[want == _NEG_ZERO[fmt]] = 0
        payload = _payload(t).view(np_bits)
        if p.row_major[i]:
            got = payload.reshape(p.shape[i])
        else:
            b, r, c = p.shape[i]
            rt, ct = -(-r // 32), -(-c // 32)
            got = tiles.from_tiles(tiles.from_faces(payload.reshape(-1, 1024)), (b, rt * 32, ct * 32))
            assert not got[:, r:, :].any() and not got[:, :, c:].any(), f"{PACK}: {t.name}: nonzero padding"
            got = got[:, :r, :c]
        if not np.array_equal(got, want):
            at = tuple(int(x) for x in np.argwhere(got != want)[0])
            raise AssertionError(f"{PACK}: {t.name}: stored {at} is {got[at]:#x}, the checkpoint gives {want[at]:#x}")


def engram_rows(model_dir, checkpoint_dir, n: int, seed: int) -> None:
    """n seeded random rows per Engram layer (all rows if it has fewer) equal the checkpoint's weight and scale
    bytes at their block and slot (docs/formats.md § Rows and blocks)."""
    reader, ckpt = gguf.GGUFReader(Path(model_dir) / ENGRAM), _Checkpoint(checkpoint_dir)
    layers = [int(x) for x in _array(reader, "ttiom-engram.layer_ids")]
    counts = [int(x) for x in _array(reader, "ttiom-engram.num_embeddings")]
    by_name = {t.name: t for t in reader.tensors}
    rng = np.random.default_rng(seed)
    for layer, rows in zip(layers, counts, strict=True):
        name = f"layers.{layer}.engram.rows"
        assert name in by_name, f"{ENGRAM}: no tensor {name}"
        payload = _payload(by_name[name])
        picked = sorted(int(r) for r in rng.choice(rows, size=min(n, rows), replace=False))
        weight = ckpt.rows(f"layers.{layer}.engram.embed.weight", picked)
        scale = ckpt.rows(f"layers.{layer}.engram.embed.scale", picked)
        for j, r in enumerate(picked):
            at = r // _ROWS_PER_BLOCK * _BLOCK_BYTES + r % _ROWS_PER_BLOCK * _ROW_BYTES
            row = payload[at : at + _ROW_BYTES]
            ok = np.array_equal(row[:_ROW_VALUES], weight[j]) and np.array_equal(row[_ROW_VALUES:], scale[j])
            assert ok, f"{ENGRAM}: {name}: row {r} differs from the checkpoint's weight and scale bytes"


def hash_tables(model_dir, ista_dir) -> None:
    """The Engram File's 4 hash tables equal ISTA shard 1's engram_* tensors: type, shape and bytes."""
    ours = {t.name: t for t in gguf.GGUFReader(Path(model_dir) / ENGRAM).tensors}
    shard1 = sorted(Path(ista_dir).glob("*-IQ2_XS-00001-of-00004.gguf"))
    assert len(shard1) == 1, f"{ista_dir}: ISTA shard 1 found {len(shard1)} times"
    theirs = {t.name: t for t in gguf.GGUFReader(shard1[0]).tensors}
    for name in _HASH_TABLES:
        assert name in ours, f"{ENGRAM}: no tensor {name}"
        a, b = ours[name], theirs[name]
        assert a.tensor_type == b.tensor_type, f"{ENGRAM}: {name}: type {a.tensor_type.name}, ISTA {b.tensor_type.name}"
        assert list(a.shape) == list(b.shape), f"{ENGRAM}: {name}: ne {list(a.shape)}, ISTA {list(b.shape)}"
        assert np.array_equal(_payload(a), _payload(b)), f"{ENGRAM}: {name}: bytes differ from ISTA shard 1's"


def _committed_profile() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "usage-profile" / "usage-profile.shipped"


def copies(model_dir, ista_dir, profile=None) -> None:
    """Each copy (the 4 ISTA shards, usage-profile.shipped) hashes like its source and like its manifest entry.
    `profile`: the profile's source (default the committed data/usage-profile/usage-profile.shipped)."""
    model_dir = Path(model_dir)
    manifest = {f["name"]: f for f in json.loads((model_dir / "manifest.json").read_text())["files"]}
    sources = {p.name: p for p in Path(ista_dir).glob("*-IQ2_XS-0000?-of-00004.gguf")}
    assert len(sources) == 4, f"{ista_dir}: {len(sources)} ISTA IQ2_XS shards"
    sources["usage-profile.shipped"] = Path(profile) if profile is not None else _committed_profile()
    for name, source in sorted(sources.items()):
        got, want = cs_file(model_dir / name).hex(), cs_file(source).hex()
        assert got == want, f"{name}: checksum {got}, its source {source} {want}"
        assert manifest[name]["checksum"] == got, f"{name}: checksum {got}, manifest {manifest[name]['checksum']}"
