# SPDX-License-Identifier: Apache-2.0
"""The committed fixture of TESTKIT's C++ tests is what dense_testkit_expected.py computes from the golden sets."""

from pathlib import Path

import pytest
import torch

from ttiom.ref import dump

from . import dense_testkit_expected

FIXTURE = Path(__file__).resolve().parents[3] / "test" / "data" / "dense_testkit_expected.safetensors"


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_the_committed_fixture_is_what_the_generator_computes():
    assert FIXTURE.stat().st_size <= 1 << 20
    tensors, metadata = dump.read(FIXTURE)
    assert metadata == dense_testkit_expected.METADATA

    expected = dense_testkit_expected.tensors()

    assert tensors.keys() == expected.keys()
    for name, t in expected.items():
        assert tensors[name].dtype == t.dtype, name
        assert torch.equal(tensors[name], t), name
