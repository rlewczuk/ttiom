# SPDX-License-Identifier: Apache-2.0
"""The speed prompt: the 32-id overlap check, --make-ids on a crafted tokenizer, and the committed files."""

import hashlib
import json

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from ttiom import paths
from ttiom.eval import cli, prompt, speed
from ttiom.eval.runs import RunError
from ttiom.ref.calibration.overlap import GRAM, Grams

WORDS = 9000
WORDS_32K = 33_000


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


def _crafted(tmp_path, words: int):
    """(tokenizer, text, data dir): a word-level tokenizer over w0..w{words-1}, a text of each word once, and a
    Calibration Set of unrelated ids under a tmp TTIOM_DATA_DIR."""
    vocab = {"[UNK]": 0, **{f"w{i}": 10_000 + i for i in range(words)}}
    tok = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))
    text = tmp_path / "text.txt"
    text.write_text(" ".join(f"w{i}" for i in range(words)) + "\n")
    data = tmp_path / "data"
    _calibration(data, _ids(1000, 900_000))
    return tok_path, text, data


@pytest.fixture
def crafted(tmp_path):
    return _crafted(tmp_path, WORDS)


@pytest.fixture
def crafted_32k(tmp_path):
    return _crafted(tmp_path, WORDS_32K)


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


def test_make_ids_32k(crafted_32k):
    tok, text, data = crafted_32k
    d = prompt.make_ids(tok, text, data, tokens=32768)
    assert d["tokens"] == 32768
    assert d["ids"] == [0, *range(10_000, 10_000 + 32767)]


def test_make_ids_32k_refuses_a_text_under_32767_ids(crafted):
    tok, text, data = crafted
    with pytest.raises(ValueError, match=r"only 9000 ids \(< 32767\)"):
        prompt.make_ids(tok, text, data, tokens=32768)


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


def test_make_ids_command_32k(crafted_32k, tmp_path, monkeypatch):
    tok, text, data = crafted_32k
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    out = tmp_path / "speed-prompt-32k.ids.json"
    assert cli.main([*_make_ids_argv(tok, text, out), "--prompt-tokens", "32768"]) == 0
    assert json.loads(out.read_text())["tokens"] == 32768


def test_make_ids_command_32k_short_text_exits_1_writing_nothing(crafted, tmp_path, monkeypatch, capsys):
    tok, text, data = crafted
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    out = tmp_path / "speed-prompt-32k.ids.json"
    assert cli.main([*_make_ids_argv(tok, text, out), "--prompt-tokens", "32768"]) == 1
    assert "only 9000 ids (< 32767)" in capsys.readouterr().err
    assert not out.exists() and not list(tmp_path.glob("*.tmp"))


def test_prompt_tokens_picks_the_committed_pair_unless_a_file_is_given(tmp_path):
    def files(*argv):
        return speed.prompt_files(cli.parser().parse_args(["speed", *argv]))

    assert files() == (prompt.TEXT, prompt.IDS)
    assert files("--prompt-tokens", "32768") == (prompt.TEXT_32K, prompt.IDS_32K)
    ids = tmp_path / "mine.ids.json"
    assert files("--prompt-tokens", "32768", "--ids", str(ids)) == (prompt.TEXT_32K, ids)
    assert files("--text", str(ids)) == (ids, prompt.IDS)


def test_prompt_tokens_other_than_the_pairs_is_a_usage_error(capsys):
    assert cli.main(["speed", "--prompt-tokens", "4096", "--fake"]) == 2
    assert "invalid choice" in capsys.readouterr().err


# --- the committed files

PAIRS = pytest.mark.parametrize(
    ("text", "ids", "tokens"),
    [(prompt.TEXT, prompt.IDS, 8192), (prompt.TEXT_32K, prompt.IDS_32K, 32768)],
    ids=["8k", "32k"],
)


def _committed(ids) -> dict:
    return json.loads(ids.read_text())


@PAIRS
def test_committed_ids_file(text, ids, tokens):
    d = _committed(ids)
    assert list(d) == ["version", "tokens", "tokenizer", "text_sha256", "calibration_ids_sha256", "ids"]
    assert (d["version"], d["tokens"], len(d["ids"]), d["ids"][0]) == ("v1", tokens, tokens, 0)
    assert d["text_sha256"] == hashlib.sha256(text.read_bytes()).hexdigest()
    assert prompt.read_prompt(ids) == d["ids"]
    assert prompt.PAIRS[tokens] == (text, ids)


def test_read_prompt_default_is_the_8k_pair():
    assert prompt.read_prompt() == _committed(prompt.IDS)["ids"]


@PAIRS
def test_committed_prompt_shares_no_window_with_the_teacher_set(text, ids, tokens):
    assert prompt.overlaps(_committed(ids)["ids"][1:], prompt.teacher_sets()) == []


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
@PAIRS
def test_committed_ids_equal_hf_tokenizers(text, ids, tokens):
    path = paths.checkpoint_dir() / "tokenizer.json"
    d = _committed(ids)
    raw = text.read_text(encoding="utf-8")
    assert d["ids"] == [0, *Tokenizer.from_file(str(path)).encode(raw, add_special_tokens=False).ids[: tokens - 1]]
    assert d["tokenizer"] == hashlib.sha256(path.read_bytes()).hexdigest()


@PAIRS
def test_committed_text_has_no_added_token_strings(text, ids, tokens):
    raw = text.read_text(encoding="utf-8")
    assert "<think>" not in raw and "<｜" not in raw


# Long: reads PROFILE's generated Calibration Set (7 MB under $TTIOM_DATA_DIR), which no default test reads.
# set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m long python/tests/eval/test_prompt.py
@pytest.mark.long
@pytest.mark.needs("TTIOM_DATA_DIR")
@PAIRS
def test_committed_prompt_shares_no_window_with_the_calibration_set(text, ids, tokens):
    cal, sha = prompt.calibration(paths.data_dir())
    d = _committed(ids)
    assert sha == d["calibration_ids_sha256"]
    assert prompt.overlaps(d["ids"][1:], {"calibration": cal}) == []
