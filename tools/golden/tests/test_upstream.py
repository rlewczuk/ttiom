# SPDX-License-Identifier: Apache-2.0
import os
import shutil
from pathlib import Path

import pytest

from ttiom_golden import upstream

CHECKPOINT = os.environ.get("TTIOM_CHECKPOINT_DIR")
pytestmark = pytest.mark.skipif(not CHECKPOINT, reason="needs TTIOM_CHECKPOINT_DIR")


@pytest.fixture
def copy(tmp_path):
    for rel in upstream.PINS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(CHECKPOINT) / rel, tmp_path / rel)
    return tmp_path


def test_pins_cover_the_upstream_sources():
    assert sorted(upstream.PINS) == [
        "encoding/encoding.py",
        "inference/config.json",
        "inference/convert.py",
        "inference/engram.py",
        "inference/kernel.py",
        "inference/model.py",
        "model.safetensors.index.json",
        "tokenizer.json",
    ]


def test_an_unchanged_copy_passes_the_check(copy):
    assert upstream.check(copy) == upstream.PINS


def test_load_refuses_a_kernel_py_with_one_changed_byte_naming_it(copy):
    kernel = copy / "inference" / "kernel.py"
    data = bytearray(kernel.read_bytes())
    data[100] ^= 0x20
    kernel.write_bytes(bytes(data))

    with pytest.raises(upstream.UpstreamMismatch, match="inference/kernel.py"):
        upstream.load(["kernel"], copy)


def test_load_refuses_a_missing_pinned_file_naming_it(copy):
    (copy / "tokenizer.json").unlink()

    with pytest.raises(upstream.UpstreamMismatch, match="tokenizer.json"):
        upstream.load(["kernel"], copy)


def test_load_can_be_called_again(copy):
    # sparse_attn_grouped loads kernel.py on every call; the PIL stub must not break the next load.
    upstream.load([], copy)
    upstream.load([], copy)
