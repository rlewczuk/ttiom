# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality ids and the committed data/teacher/set.ids.json, against HF tokenizers called directly and against
the golden capture's ids."""

import hashlib
import json
import shutil

import pytest
from tokenizers import Tokenizer

from ttiom import paths
from ttiom.quality import SEGMENTS, TEXTS_DIR, cli
from ttiom.ref import golden

COMMITTED = TEXTS_DIR / "set.ids.json"


def _tokenizer():
    return paths.checkpoint_dir() / "tokenizer.json"


def test_committed_file_layout():
    data = json.loads(COMMITTED.read_text())
    assert list(data) == ["version", "seg_tokens", "tokenizer", "segments"]
    assert (data["version"], data["seg_tokens"]) == ("v1", 1000)
    assert [s["name"] for s in data["segments"]] == list(SEGMENTS)
    assert all(list(s) == ["name", "ids"] and len(s["ids"]) == 1000 for s in data["segments"])


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_regenerates_the_committed_file(tmp_path):
    out = tmp_path / "set.ids.json"
    assert cli.main(["ids", "--tokenizer", str(_tokenizer()), "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(COMMITTED.read_text())
    assert json.loads(out.read_text())["tokenizer"] == hashlib.sha256(_tokenizer().read_bytes()).hexdigest()


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_ids_are_the_first_1000_of_hf_tokenizers():
    tok = Tokenizer.from_file(str(_tokenizer()))
    for s in json.loads(COMMITTED.read_text())["segments"]:
        text = (TEXTS_DIR / f"{s['name']}.txt").read_text(encoding="utf-8")
        assert s["ids"] == tok.encode(text, add_special_tokens=False).ids[:1000], s["name"]


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_seg_tokens_and_default_out(tmp_path):
    for name in SEGMENTS:
        shutil.copy(TEXTS_DIR / f"{name}.txt", tmp_path)
    assert cli.main(["ids", "--tokenizer", str(_tokenizer()), "--set", str(tmp_path), "--seg-tokens", "7"]) == 0
    data = json.loads((tmp_path / "set.ids.json").read_text())
    want = json.loads(COMMITTED.read_text())["segments"]
    assert data["seg_tokens"] == 7
    assert [s["ids"] for s in data["segments"]] == [s["ids"][:7] for s in want]


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_a_short_text_exits_1_naming_it(tmp_path, capsys):
    for name in SEGMENTS:
        shutil.copy(TEXTS_DIR / f"{name}.txt", tmp_path)
    (tmp_path / "english.txt").write_text("Too short.")
    assert cli.main(["ids", "--tokenizer", str(_tokenizer()), "--set", str(tmp_path)]) == 1
    assert "english" in capsys.readouterr().err
    assert not (tmp_path / "set.ids.json").exists()


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_ids_equal_the_golden_ids():
    for s in json.loads(COMMITTED.read_text())["segments"]:
        assert s["ids"] == golden.golden_prompt(f"teacher-{s['name']}")["ids"], s["name"]
