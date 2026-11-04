# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.journal on files in tmp_path: the line grammar of BUILD's spec § Journal, the torn tail and the
atomic rewrite."""

import os

import pytest

from ttiom.convert import journal
from ttiom.convert.journal import Copy, Header, JournalError, Tensor

HASH = "0123456789abcdef0123456789abcdef"
D1, D2 = bytes(range(16)), bytes(range(16, 32))
LINES = [
    Header("device-pack.gguf"),
    Header("engram.gguf"),
    Tensor("device-pack.gguf", 0, "layers.0.ffn.experts.0.w1.weight", D1),
    Copy("usage-profile.shipped", D2),
    Tensor("engram.gguf", 5, "engram_multipliers.weight", D2),
]
TEXT = (
    f"ttiom-convert-journal 1 {HASH}\n"
    "header device-pack.gguf\n"
    "header engram.gguf\n"
    f"tensor device-pack.gguf 0 layers.0.ffn.experts.0.w1.weight {D1.hex()}\n"
    f"copy usage-profile.shipped {D2.hex()}\n"
    f"tensor engram.gguf 5 engram_multipliers.weight {D2.hex()}\n"
)


def test_rewrite_writes_the_grammar_and_leaves_no_tmp(tmp_path):
    path = tmp_path / journal.NAME
    journal.rewrite(path, HASH, LINES)
    assert path.read_text() == TEXT
    assert os.listdir(tmp_path) == [journal.NAME]


def test_read_round_trips_every_line_kind(tmp_path):
    path = tmp_path / journal.NAME
    path.write_text(TEXT)
    j = journal.read(path)
    assert (j.plan_hash, j.lines, j.torn) == (HASH, LINES, False)


def test_keys_name_items():
    assert LINES[2].key == ("tensor", "device-pack.gguf", "layers.0.ffn.experts.0.w1.weight")
    assert LINES[3].key == ("copy", "usage-profile.shipped")
    assert LINES[0].key == ("header", "device-pack.gguf")


def test_writer_appends_lines(tmp_path):
    path = tmp_path / journal.NAME
    journal.rewrite(path, HASH, LINES[:2])
    with journal.Writer(path) as w:
        for line in LINES[2:]:
            w.append(line)
        w.sync(force=True)
    assert path.read_text() == TEXT


@pytest.mark.parametrize(
    "tail", ["copy usage-profile.shipped 0011", "tensor device-pack.gguf 3 x " + "f" * 32 + " z\n"]
)
def test_a_last_line_without_newline_or_unparsable_is_torn_and_cut(tmp_path, tail):
    path = tmp_path / journal.NAME
    path.write_text(TEXT + tail)
    j = journal.read(path)
    assert (j.lines, j.torn) == (LINES, True)
    journal.cut_torn(path, j)
    assert path.read_text() == TEXT
    assert journal.read(path).torn is False


@pytest.mark.parametrize(
    "bad",
    [
        "header\n",
        "copy x 00\n",
        "tensor device-pack.gguf -1 x " + "0" * 32 + "\n",
        "frob x\n",
        f"copy usage-profile.shipped {D1.hex()}\n",  # a duplicate item
    ],
)
def test_a_bad_line_before_the_last_makes_the_journal_unreadable(tmp_path, bad):
    path = tmp_path / journal.NAME
    path.write_text(TEXT + bad + "header engram2.gguf\n")
    with pytest.raises(JournalError, match="line 7"):
        journal.read(path)


@pytest.mark.parametrize(
    "first", [f"ttiom-journal 1 {HASH}\n", f"ttiom-convert-journal 2 {HASH}\n", "ttiom-convert-journal 1 xyz\n", ""]
)
def test_a_wrong_first_line_makes_the_journal_unreadable(tmp_path, first):
    path = tmp_path / journal.NAME
    path.write_text(first + "header engram.gguf\n")
    with pytest.raises(JournalError, match="line 1"):
        journal.read(path)
