# SPDX-License-Identifier: Apache-2.0
"""The `long` fixture: its last 32 prefill rows show candidate filtering in layer 20 and full compressed top-k in
layers 20 and 24."""

import pytest

from ttiom import paths
from ttiom.ref import dump

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_DATA_DIR")]

ROWS, FIRST_POS, WINDOW, TOPK = 32, 16968, 128, 512


def _prefill(layer: int):
    return dump.read(paths.data_dir() / "ref" / "long" / "l1" / "prefill" / f"L{layer:02d}.safetensors")


def test_the_prefill_files_hold_the_last_32_rows():
    assert len(dump.load_ids("long", "l1")["prompt"]) == FIRST_POS + ROWS
    for layer in range(20, 25):
        tensors, meta = _prefill(layer)
        assert meta["first_pos"] == str(FIRST_POS), layer
        assert {tuple(t.shape)[0] for t in tensors.values()} == {ROWS}, layer


def test_layer_20_filters_the_candidates_of_every_row():
    candidates = _prefill(20)[0]["indexer.candidates"]
    assert candidates.shape == (ROWS, FIRST_POS + ROWS)  # ratio 1: Ctot is the prompt length
    for row in range(ROWS):
        p = FIRST_POS + row  # the row's position reaches positions 0..p
        assert 0 < int(candidates[row, : p + 1].sum()) < p + 1, row


@pytest.mark.parametrize("layer", [20, 24])
def test_the_compressed_top_k_is_full_in_every_row(layer):
    topk = _prefill(layer)[0]["attn.topk"]
    assert topk.shape == (ROWS, WINDOW + TOPK)
    assert not (topk[:, -TOPK:] == -1).any()
