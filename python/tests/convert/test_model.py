# SPDX-License-Identifier: Apache-2.0
"""The real Model Directory in $TTIOM_MODEL_DIR against its sources (002-ENGINE/CONVERT/REAL-BUILD acceptance 2), run as
  set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m model -s python/tests/convert/test_model.py
(each test under 16 GB of anonymous RSS, the mapped GGUF pages aside). The content tests call checks.py, BUILD's
checks that the mini directory's test_build.py runs by default; the layout test takes its numbers from
docs/formats.md, never from plan, pack or build. Each test skips while the directory has no manifest.json."""

import os
from pathlib import Path

import gguf
import pytest

from ttiom import paths

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR")]

PACK, ENGRAM = "device-pack.gguf", "engram.gguf"
D = 16_777_216  # the Pack's data offset
EMBED_AT, PACK_BYTES = 15_456_436_224, 16_780_263_424  # § Device Pack § File layout


@pytest.fixture(scope="module")
def model_dir() -> Path:
    d = paths.model_dir()
    if not (d / "manifest.json").exists():
        pytest.skip(f"no {d / 'manifest.json'}; the Model Directory is built by 002-ENGINE/CONVERT")
    return d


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


def test_layout(model_dir):
    """The file sizes of docs/formats.md § Total size; § Device Pack § File layout: major 2, 883 dense tensors from D,
    adjacent, then embed.weight to the end, every one bf16 or fp32 and none a Routed Expert."""
    assert os.stat(model_dir / PACK).st_size == PACK_BYTES
    assert os.stat(model_dir / ENGRAM).st_size == 209_722_044_416

    reader = gguf.GGUFReader(model_dir / PACK)
    assert reader.get_field("ttiom-pack.version_major").contents() == 2
    assert set(reader.get_field("ttiom-pack.tensor.format").contents()) == {0, 1}
    tensors = reader.tensors
    assert len(tensors) == 884 and tensors[-1].name == "embed.weight"
    assert [t.name for t in tensors[-3:-1]] == ["head.weight", "norm.weight"]
    assert not [t.name for t in tensors if ".ffn.experts." in t.name]
    at = D
    for t in tensors:
        assert int(t.data_offset) == at, f"{t.name}: at {t.data_offset}, expected {at}"
        at += -(-int(t.n_bytes) // 4096) * 4096
        if t.name == "norm.weight":
            assert at == EMBED_AT
    assert at == PACK_BYTES
