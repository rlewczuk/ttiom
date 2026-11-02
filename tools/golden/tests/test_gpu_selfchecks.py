# SPDX-License-Identifier: Apache-2.0
"""GOLDEN-MODEL spec § Self-checks, on the RTX 5090: deselected by default, run under the locks (docs/REFDATA.md):

    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 14400 \\
        <the golden uv run> pytest -m gpu tools/golden/tests/test_gpu_selfchecks.py -v

Each model run is its own `python -I` process (runner.py), so the determinism and allocator checks compare processes:
every tensor's bytes and every metadata entry.
"""

import json
import os
import struct
from pathlib import Path

import pytest
import torch

from ttiom.ref.testing import SITES  # isort: skip  (python/src: ttiom_golden puts it on sys.path)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not os.environ.get("TTIOM_CHECKPOINT_DIR"), reason="needs TTIOM_CHECKPOINT_DIR"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def _content(path: Path):
    """A file's bytes; for safetensors, (header as a dict, data bytes): safetensors writes the metadata in its Rust
    HashMap's order, which differs between processes."""
    data = path.read_bytes()
    if path.suffix != ".safetensors":
        return data
    n = struct.unpack("<Q", data[:8])[0]
    return json.loads(data[8 : 8 + n]), data[8 + n :]


def _files(root: Path) -> dict[str, object]:
    return {p.relative_to(root).as_posix(): _content(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _assert_same_files(a: Path, b: Path):
    fa, fb = _files(a), _files(b)
    fa.pop("manifest.json"), fb.pop("manifest.json")
    assert fa.keys() == fb.keys()
    assert [name for name in fa if fa[name] != fb[name]] == []
    return len(fa)


@pytest.fixture(scope="module")
def small_engram(tmp_path_factory, run):
    return run("streamed_vs_whole", tmp_path_factory.mktemp("stream"), "cuda", timeout=3600)


def test_streamed_equals_whole_on_small_engram_bitwise(small_engram, read_set):
    whole, streamed = read_set(small_engram / "whole"), read_set(small_engram / "streamed")
    a, b = torch.load(small_engram / "streamed.pt")["logits"], torch.load(small_engram / "whole.pt")["logits"]

    assert whole.keys() == streamed.keys() and {name for _, _, name in whole} == SITES.keys()
    assert [key for key, (v, _) in streamed.items() if not torch.equal(v, whole[key][0])] == []
    assert len(a) == len(b) == 3 and all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert all(x.isfinite().all() for x in a)


def test_engram_gather_equals_the_full_table_on_the_gpu(small_engram):
    engram = torch.load(small_engram / "engram.pt")

    assert len(engram["full"]) == 2
    assert all(torch.equal(g, f) for g, f in zip(engram["gathered"], engram["full"], strict=True))


def test_s1_with_4_decode_steps_is_bitwise_identical_across_processes(tmp_path, run):
    first = run("real", tmp_path / "a", "s1", "4", "default", timeout=3600)
    second = run("real", tmp_path / "b", "s1", "4", "default", timeout=3600)

    n = _assert_same_files(first / "s1", second / "s1")
    assert n == 1 + 5 * 41  # ids.json, then 40 layer files and top per call
    ids = json.loads((first / "s1" / "ids.json").read_text())
    assert len(ids["decode"]) == 5


def test_s2_prefill_is_bitwise_identical_under_the_managed_allocator(tmp_path, run):
    default = run("real", tmp_path / "default", "s2", "0", "default", timeout=3600)
    managed = run("real", tmp_path / "managed", "s2", "0", "managed", timeout=3600)

    n = _assert_same_files(default / "s2", managed / "s2")
    assert n > 1 + 41  # with s2's call records
    assert json.loads((managed / "s2" / "manifest.json").read_text())["peak_gpu_bytes"] > 0


def test_the_managed_peak_restarts_at_the_bytes_held_after_a_reset(tmp_path, run):
    peaks = json.loads((run("managed_peak", tmp_path, timeout=600) / "peaks.json").read_text())

    assert peaks["first"] >= 256 << 20
    assert peaks["held"] <= peaks["after_reset"] < 256 << 20
