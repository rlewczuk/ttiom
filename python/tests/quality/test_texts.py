# SPDX-License-Identifier: Apache-2.0
"""data/teacher's texts are Strata's data/quant_quality/v1 files at 46c152a1, byte for byte."""

import hashlib
import json

import pytest

from ttiom.quality import SEGMENTS, TEXTS_DIR
from ttiom.ref import golden

# sha256sum of Strata's data/quant_quality/v1/*.txt at 46c152a1 (research/planning-probes.md)
STRATA_SHA256 = {
    "code": "771c273db1143780056f5fe02083114d305380578407095acf9ee08cacf3a10c",
    "docs": "ccc3b5154a1e42d5f7b0722cf115cc517ff00d5694c093795f9f63e9119a47e1",
    "english": "4672c132cf32da85dcfccf366517b56e8b1383884650e35da3a336a2a10419ef",
    "multilingual": "36d84363d86cebed04412309d94b696d6cffb1c56af1b25411e7fb6d7dbb0e69",
    "agent": "6fca56b41ecf5ef3b2ddec29b3d19633e2b9df18f1a21795911a00b8c7fa0206",
}


def _sha256(name: str) -> str:
    return hashlib.sha256((TEXTS_DIR / f"{name}.txt").read_bytes()).hexdigest()


def test_segments_are_strata_s_in_order():
    assert SEGMENTS == ("code", "docs", "english", "multilingual", "agent")


@pytest.mark.parametrize("name", STRATA_SHA256)
def test_text_is_strata_s(name):
    assert _sha256(name) == STRATA_SHA256[name]


@pytest.mark.needs("TTIOM_DATA_DIR")
@pytest.mark.parametrize("name", STRATA_SHA256)
def test_text_is_the_golden_capture_s(name):
    prompts = json.loads((golden.refdata_dir() / "model" / "prompts.json").read_text())
    sources = prompts[f"teacher-{name}"]["source_files"]
    (sha,) = [v for k, v in sources.items() if k.endswith(f"/data/quant_quality/v1/{name}.txt")]
    assert _sha256(name) == sha
