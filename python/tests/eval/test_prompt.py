# SPDX-License-Identifier: Apache-2.0
"""The speed prompt: the 32-id overlap check, --make-ids on a crafted tokenizer, and the committed files."""

import hashlib
import json

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from ttiom import paths
from ttiom.eval import cli, prompt
from ttiom.eval.runs import RunError
from ttiom.ref.calibration.overlap import GRAM, Grams

WORDS = 9000


def _ids(n: int, start: int) -> np.ndarray:
    return np.arange(start, start + n, dtype=np.uint32)


# --- overlap


def test_overlap_finds_a_planted_32_window_at_its_position():
    text = _ids(100, 1_000_000)
    other = _ids(500, 2_000_000)
    other[300:332] = text[40:72]
    assert prompt.overlaps(text, {"a": other, "b": _ids(500, 3_000_000)}) == [("a", 300, 40)]
    assert Grams([text], gram=32).positions(other) == [300]


def test_overlap_ignores_a_shared_31_window():
    text = _ids(100, 1_000_000)
    other = _ids(500, 2_000_000)
    other[300:331] = text[40:71]
    assert prompt.overlaps(text, {"a": other}) == []


def test_grams_default_is_13_and_shared_matches_positions():
    text = _ids(50, 10)
    other = _ids(60, 5000)
    other[7:20] = text[3:16]
    g = Grams([text])
    assert (g.gram, GRAM) == (13, 13)
    assert g.positions(other) == [7]
    assert g.shared(other) == {text[3:16].tobytes()}
    other[7] = 1
    assert g.positions(other) == [] and g.shared(other) == set()


# --- make_ids on crafted inputs


@pytest.fixture
def crafted(tmp_path):
    """(tokenizer, text, data dir): a word-level tokenizer over w0..w{WORDS-1}, a text of each word once, and a
    Calibration Set of unrelated ids under a tmp TTIOM_DATA_DIR."""
    vocab = {"[UNK]": 0, **{f"w{i}": 10_000 + i for i in range(WORDS)}}
    tok = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    text = tmp_path / "text.txt"
    text.write_text(" ".join(f"w{i}" for i in range(WORDS)) + "\n")
    data = tmp_path / "data"
    _calibration(data, _ids(1000, 900_000))
    return tok_path, text, data


def _calibration(data, ids: np.ndarray) -> None:
    (data / "calibration").mkdir(parents=True, exist_ok=True)
    raw = ids.astype("<u4").tobytes()
    (data / "calibration" / "ids.u32").write_bytes(raw)
    (data / "calibration" / "calibration.json").write_text(json.dumps({"ids_sha256": hashlib.sha256(raw).hexdigest()}))


def test_make_ids(crafted):
    tok, text, data = crafted
    d = prompt.make_ids(tok, text, data)
    assert list(d) == ["version", "tokens", "tokenizer", "text_sha256", "calibration_ids_sha256", "ids"]
    assert (d["version"], d["tokens"]) == ("v1", 8192)
    assert d["ids"] == [0, *range(10_000, 10_000 + 8191)]
    assert d["tokenizer"] == hashlib.sha256(tok.read_bytes()).hexdigest()
    assert d["text_sha256"] == hashlib.sha256(text.read_bytes()).hexdigest()
    raw = (data / "calibration" / "ids.u32").read_bytes()
    assert d["calibration_ids_sha256"] == hashlib.sha256(raw).hexdigest()


def test_make_ids_short_text(crafted):
    tok, text, data = crafted
    text.write_text("w1 w2 w3\n")
    with pytest.raises(ValueError, match="only 3 ids"):
        prompt.make_ids(tok, text, data)


def test_make_ids_sha_mismatch(crafted):
    tok, text, data = crafted
    (data / "calibration" / "calibration.json").write_text(json.dumps({"ids_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="sha256"):
        prompt.make_ids(tok, text, data)


def test_make_ids_overlap_names_set_and_position(crafted):
    tok, text, data = crafted
    cal = _ids(1000, 900_000)
    cal[500:532] = np.arange(10_000 + 70, 10_000 + 102)
    _calibration(data, cal)
    with pytest.raises(RunError, match=r"calibration at 500 \(prompt text id 70\)"):
        prompt.make_ids(tok, text, data)


def _make_ids_argv(tok, text, out):
    return ["speed", "--make-ids", "--tokenizer", str(tok), "--text", str(text), "--ids", str(out)]


def test_make_ids_command(crafted, tmp_path, monkeypatch):
    tok, text, data = crafted
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    out = tmp_path / "speed-prompt.ids.json"
    assert cli.main(_make_ids_argv(tok, text, out)) == 0
    assert json.loads(out.read_text()) == prompt.make_ids(tok, text, data)
    assert not list(tmp_path.glob("*.tmp")) and not (data / "eval").exists()


def test_make_ids_command_overlap_exits_1_writing_nothing(crafted, tmp_path, monkeypatch, capsys):
    tok, text, data = crafted
    cal = _ids(1000, 900_000)
    cal[10:42] = np.arange(10_000 + 5000, 10_000 + 5032)
    _calibration(data, cal)
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    out = tmp_path / "speed-prompt.ids.json"
    assert cli.main(_make_ids_argv(tok, text, out)) == 1
    assert "calibration at 10 (prompt text id 5000)" in capsys.readouterr().err
    assert not out.exists() and not list(tmp_path.glob("*.tmp"))


# --- the committed files


def _committed() -> dict:
    return json.loads(prompt.IDS.read_text())


def test_committed_ids_file():
    d = _committed()
    assert list(d) == ["version", "tokens", "tokenizer", "text_sha256", "calibration_ids_sha256", "ids"]
    assert (d["version"], d["tokens"], len(d["ids"]), d["ids"][0]) == ("v1", 8192, 8192, 0)
    assert d["text_sha256"] == hashlib.sha256(prompt.TEXT.read_bytes()).hexdigest()
    assert prompt.read_prompt() == d["ids"]


def test_committed_prompt_shares_no_window_with_the_teacher_set():
    assert prompt.overlaps(_committed()["ids"][1:], prompt.teacher_sets()) == []


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_committed_ids_equal_hf_tokenizers():
    path = paths.checkpoint_dir() / "tokenizer.json"
    d = _committed()
    text = prompt.TEXT.read_text(encoding="utf-8")
    assert d["ids"] == [0, *Tokenizer.from_file(str(path)).encode(text, add_special_tokens=False).ids[:8191]]
    assert d["tokenizer"] == hashlib.sha256(path.read_bytes()).hexdigest()


# Long: reads PROFILE's generated Calibration Set (7 MB under $TTIOM_DATA_DIR), which no default test reads.
# set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m long python/tests/eval/test_prompt.py
@pytest.mark.long
@pytest.mark.needs("TTIOM_DATA_DIR")
def test_committed_prompt_shares_no_window_with_the_calibration_set():
    cal, sha = prompt.calibration(paths.data_dir())
    d = _committed()
    assert sha == d["calibration_ids_sha256"]
    assert prompt.overlaps(d["ids"][1:], {"calibration": cal}) == []
