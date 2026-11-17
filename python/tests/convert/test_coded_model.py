# SPDX-License-Identifier: Apache-2.0
"""The real Coded Pack in $TTIOM_MODEL_DIR against the checkpoint (004-IQUANTS/CODED-PACK), run as
  set -a; . .cswd/machine.env; set +a
  uv run --project python pytest -m model -s python/tests/convert/test_coded_model.py
Budget: at most 20 min, at most 8 MiB written, under 16 GB of RSS (one spawned process per layer, each well under
2 GB). It reads ≈ 43 GB: the 3 × 1,152 matrices of layers 0, 9 and 39 from both files. Values are decoded by the
tests' own decoder (coded_decode.py); the layout's numbers come from docs/formats.md § Coded Pack. Every test skips
while manifest.json does not list the Coded Pack."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import gguf
import pytest

from ttiom import paths

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_MODEL_DIR")]

CODED = "coded-pack.gguf"
D = 16_777_216
LAYERS, EXPERTS = 40, 384
MATRICES = ("w1", "w3", "w2")  # gate, up, down
MATRIX_BYTES = 6_266_880  # 5,760 pages of 1,088 B
REGION = 18_800_640  # § Expert regions and example 2


@pytest.fixture(scope="module")
def model_dir() -> Path:
    d = paths.model_dir()
    manifest = d / "manifest.json"
    if not manifest.exists() or CODED not in [f["name"] for f in json.loads(manifest.read_text())["files"]]:
        pytest.skip(f"{manifest} does not list {CODED}; it is written by ttiom-convert coded-pack")
    return d


def _matrix(layer: int, expert: int, m: int) -> tuple[str, int, int, int]:
    """(name, file offset, N, K) by § Expert regions: off(L, E) = D + (384 L + E) · 18,800,640."""
    n, k = (5120, 2304) if m == 2 else (2304, 5120)
    offset = D + (EXPERTS * layer + expert) * REGION + m * MATRIX_BYTES
    return f"layers.{layer}.ffn.experts.{expert}.{MATRICES[m]}.weight", offset, n, k


def _compare(model_dir: Path, groups: list[list[tuple]], device: bool, monkeypatch) -> list[tuple[int, int]]:
    monkeypatch.syspath_prepend(str(Path(__file__).parent))  # spawned children import coded_decode by this path
    import coded_decode

    with ProcessPoolExecutor(len(groups), mp_context=get_context("spawn")) as pool:
        parts = [
            pool.submit(coded_decode.differing, model_dir / CODED, paths.checkpoint_dir(), g, device) for g in groups
        ]
        return [p.result() for p in parts]


def test_every_matrix_of_layers_0_9_39_decodes_to_the_checkpoint(model_dir, monkeypatch):
    """Layers 0, 9 and 39 (bfp4_b, bfp8_b and mixed Device Variants today): gate, up and down of every expert."""
    layers = [0, 9, 39]
    groups = [[_matrix(la, e, m) for e in range(EXPERTS) for m in range(3)] for la in layers]
    rows = _compare(model_dir, groups, False, monkeypatch)
    print("\nCoded Pack pages decoded on the host vs dequant_fp4 of the checkpoint, bitwise, -0 as +0")
    for layer, (compared, differing) in zip(layers, rows, strict=True):
        print(f"layer {layer:>2}: {compared} matrices compared, {differing} values differing")
    assert rows == [(3 * EXPERTS, 0)] * len(layers)


def test_the_12_probe_matrices_decode_through_the_device_path(model_dir, monkeypatch):
    """MXFP4-PROBE findings.md § Losslessness: (layer, expert) 0,0; 9,0; 20,100; 39,383, all three matrices, through
    the reader's bfp4_b tiles, bfp.unpack and v += 3·(v & 2^21)."""
    groups = [[_matrix(la, e, m) for m in range(3)] for la, e in ((0, 0), (9, 0), (20, 100), (39, 383))]
    rows = _compare(model_dir, groups, True, monkeypatch)
    print(f"\ndevice-path emulation: {sum(c for c, _ in rows)} matrices, {sum(d for _, d in rows)} values differing")
    assert rows == [(3, 0)] * 4


def test_the_real_layout_follows_formats_md(model_dir):
    """§ Coded Pack § File layout, Tensor order and names, Expert regions and example 2, Sizes."""
    assert os.stat(model_dir / CODED).st_size == 288_794_607_616 == D + 288_777_830_400
    reader = gguf.GGUFReader(model_dir / CODED)
    assert int(reader.data_offset) == D
    assert len(reader.tensors) == 3 * LAYERS * EXPERTS == 46_080
    for i, t in enumerate(reader.tensors):
        name, offset, n, k = _matrix(i // (3 * EXPERTS), i // 3 % EXPERTS, i % 3)
        assert (t.name, int(t.data_offset), t.shape.tolist(), int(t.n_bytes)) == (
            name,
            offset,
            [1088, 5760],
            MATRIX_BYTES,
        ), i
    last = reader.tensors[-3:]
    assert [int(t.data_offset) for t in last] == [288_775_806_976, 288_782_073_856, 288_788_340_736]  # example 2
    shape = reader.get_field("ttiom-coded.tensor.shape").contents()
    assert shape[:6] == [2304, 5120, 2304, 5120, 5120, 2304] and len(shape) == 2 * 46_080
    a = "ttiom-coded"
    keys = [k for k in reader.fields if not k.startswith("GGUF.")]
    assert keys == [  # § Keys, in order
        "general.architecture",
        "general.alignment",
        "general.name",
        *(f"{a}.{k}" for k in ("version_major", "version_minor", "converter", "config.hf", "config.inference")),
        *(f"{a}.{k}" for k in ("expert.layers", "expert.count", "source.files", "tensor.shape", "tensor.source")),
        *(f"{a}.{k}" for k in ("tensor.source_file", "tensor.checksum", "header_pad")),
    ]

    def value(k):
        return reader.get_field(k).contents()

    assert (value("general.architecture"), value("general.alignment"), value("general.name")) == (
        a,
        4096,
        "DeepSeek-V4.1-Flash-1017",
    )
    assert (value(f"{a}.version_major"), value(f"{a}.version_minor")) == (1, 0)
    assert (value(f"{a}.expert.layers"), value(f"{a}.expert.count")) == (40, 384)
    index = json.loads((paths.checkpoint_dir() / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted(set(index.values()))
    assert value(f"{a}.source.files") == files and len(files) == 48
    assert len(value(f"{a}.tensor.source")) == len(value(f"{a}.tensor.source_file")) == 46_080
    assert len(value(f"{a}.tensor.checksum")) == 2 * 46_080
