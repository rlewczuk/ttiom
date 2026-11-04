# SPDX-License-Identifier: Apache-2.0
"""The real Model Directory in $TTIOM_MODEL_DIR against its sources (002-ENGINE/CONVERT/REAL-BUILD acceptance 2), run as
  set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m model -s python/tests/convert/test_model.py
(21 min at load 3–22; each test under 16 GB of anonymous RSS, the mapped GGUF pages aside). The content tests
call checks.py, BUILD's checks that the mini directory's test_build.py runs by default; the layout test takes its
numbers from docs/formats.md and ISTA's types, never from plan, pack or build. Each test skips while the directory has
no manifest.json."""

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import gguf
import pytest
from gguf import GGMLQuantizationType as Q

from ttiom import paths
from ttiom.convert.sources import Ista

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR")]

PACK, ENGRAM = "device-pack.gguf", "engram.gguf"
D = 16_777_216  # the Pack's data offset
LAYERS, EXPERTS = 40, 384
MATRICES = (("w1", "gate"), ("w3", "up"), ("w2", "down"))
TILES = 11_520  # per expert matrix, [5120, 2304] or [2304, 5120]
TILE_BYTES = {"bfp4_b": 576, "bfp8_b": 1088}
VARIANT = {Q.IQ2_XXS: "bfp4_b", Q.IQ2_XS: "bfp8_b", Q.IQ2_S: "bfp8_b", Q.IQ3_XXS: "bfp8_b"}  # the Device Variant rule
FORMATS = ("bf16", "fp32", "bfp8_b", "bfp4_b")  # ttiom-pack.tensor.format values


@pytest.fixture(scope="module")
def model_dir() -> Path:
    d = paths.model_dir()
    if not (d / "manifest.json").exists():
        pytest.skip(f"no {d / 'manifest.json'}; the Model Directory is built by 002-ENGINE/CONVERT")
    return d


def test_device_variants(model_dir, monkeypatch):
    """Layers 0, 23 and 39 (bfp4_b, bfp8_b and mixed), all experts: pages equal bfp.pack of the dequantized FP4
    weights, bfp8_b exactly. The longest test (> 15 min): it reads and repacks 1,152 × 3 real matrices, and no
    smaller check covers the real pages. One spawned process per layer (10 GB anonymous RSS together): 936 s at
    load 5–22, where layer 0 alone in one process took 1,086 s at load 28."""
    layers = [0, 23, 39]
    monkeypatch.syspath_prepend(str(Path(__file__).parent))  # spawned children import checks by this path
    import checks

    ckpt = paths.checkpoint_dir()
    with ProcessPoolExecutor(len(layers), mp_context=get_context("spawn")) as pool:
        parts = [pool.submit(checks.device_variants, model_dir, ckpt, [layer]) for layer in layers]
        rows = [row for part in parts for row in part.result()]
    print("\nrelative L2 error of the Device Variants, ‖unpack(page) − W‖₂ / ‖W‖₂ over the experts")
    print(f"{'layer':>5} {'matrix':<6} {'format':<7} {'mean':>10} {'max':>10}")
    for layer, matrix, fmt, mean, worst in rows:
        print(f"{layer:>5} {matrix:<6} {fmt:<7} {mean:>10.6f} {worst:>10.6f}")
    assert [r[:2] for r in rows] == [(la, w) for la in layers for w, _ in MATRICES]


def test_dense(model_dir):
    from . import checks

    checks.dense(model_dir, paths.checkpoint_dir())


def test_engram_rows(model_dir):
    from . import checks

    checks.engram_rows(model_dir, paths.checkpoint_dir(), n=10_000, seed=0x1017)


def test_hash_tables(model_dir):
    from . import checks

    checks.hash_tables(model_dir, paths.ista_dir())


def test_copies(model_dir):
    """The 4 ISTA shards and the committed data/usage-profile/usage-profile.shipped."""
    from . import checks

    checks.copies(model_dir, paths.ista_dir())


def _tiles(shape: tuple[int, int, int]) -> int:
    b, r, c = shape
    return b * -(-r // 32) * -(-c // 32)


def test_layout(model_dir):
    """The file sizes of docs/formats.md § Total size; the 15,360 expert regions of § Expert regions and example 1,
    adjacent from D in (layer, expert) order, each matrix in the format the Device Variant rule gives for ISTA's
    type of its (layer, matrix)."""
    assert os.stat(model_dir / PACK).st_size == 422_201_688_064
    assert os.stat(model_dir / ENGRAM).st_size == 209_722_044_416

    reader = gguf.GGUFReader(model_dir / PACK)
    fmt = [FORMATS[int(f)] for f in reader.get_field("ttiom-pack.tensor.format").contents()]
    shape = reader.get_field("ttiom-pack.tensor.shape").contents()
    ista = Ista(paths.ista_dir())
    want = {(layer, w): VARIANT[ista.expert_type(layer, m)] for layer in range(LAYERS) for w, m in MATRICES}
    assert sum(1 for f in want.values() if f == "bfp4_b") == 76  # § Expert regions: 76 IQ2_XXS pairs, 44 others

    at = D
    for i, t in enumerate(reader.tensors[: LAYERS * EXPERTS * 3]):
        layer, expert, (w, _) = i // (EXPERTS * 3), i // 3 % EXPERTS, MATRICES[i % 3]
        name = f"layers.{layer}.ffn.experts.{expert}.{w}.weight"
        assert t.name == name, f"tensor {i}: {t.name}, expected {name}"
        assert fmt[i] == want[layer, w], f"{name}: {fmt[i]}, ISTA's {ista.expert_type(layer, MATRICES[i % 3][1])}"
        assert _tiles(tuple(int(x) for x in shape[3 * i : 3 * i + 3])) == TILES, f"{name}: not {TILES} tiles"
        assert int(t.data_offset) == at, f"{name}: at {t.data_offset}, its region continues at {at}"
        assert int(t.n_bytes) == TILES * TILE_BYTES[fmt[i]], f"{name}: {t.n_bytes} B for {fmt[i]}"
        at += int(t.n_bytes)
    assert at - D == 405_421_424_640
