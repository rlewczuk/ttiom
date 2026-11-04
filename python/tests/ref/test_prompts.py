# SPDX-License-Identifier: Apache-2.0
# Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ref/test_calibration.py (prompts through the
# calibration renderer).
import pytest

from ttiom import paths
from ttiom.ref import prompts, tokenizer

pytestmark = [pytest.mark.long, pytest.mark.needs("TTIOM_CHECKPOINT_DIR")]


@pytest.fixture(scope="module")
def tok():
    return tokenizer.load()


def _source(name: str) -> str:
    inference = paths.checkpoint_dir() / "inference"
    files = {
        "s2": [inference / "README.md"],
        "m1": [inference / "model.py"],
        "l1": [inference / "model.py", inference / "kernel.py", paths.checkpoint_dir() / "encoding" / "encoding.py"],
    }[name]
    return "".join(f.read_text(encoding="utf-8") for f in files)


def test_s1_is_the_chat_template_of_the_question(tok):
    literal = (
        "<｜begin▁of▁sentence｜><｜User｜>What is the capital of France? Answer in one word.<｜Assistant｜></think>"
    )
    assert prompts.ids("s1") == tok.encode(literal)
    assert prompts.ids("s1")[0] == 0


@pytest.mark.parametrize(("name", "n"), [("s2", 200), ("m1", 1200), ("l1", 17000)])
def test_text_prompts_are_bos_then_a_prefix_of_their_source(tok, name, n):
    ids = prompts.ids(name)
    assert len(ids) == n and ids[0] == 0
    text = tok.decode(ids[1:]).removesuffix("�")
    assert _source(name).startswith(text)
    assert len(text) > n  # the prefix is real text, not a handful of characters


def test_two_calls_return_equal_lists():
    for name in prompts.NAMES:
        a, b = prompts.ids(name), prompts.ids(name)
        assert a == b and a is not b


def test_chat_and_tokenize():
    assert prompts.chat("Hi")[:2] == [0, prompts.tokenize("<｜User｜>")[0]]
    assert prompts.tokenize("Hello world") and 0 not in prompts.tokenize("Hello world")


def test_names_and_unknown_name():
    assert prompts.NAMES == ("s1", "s2", "m1", "l1")
    with pytest.raises(ValueError, match="x9"):
        prompts.ids("x9")
