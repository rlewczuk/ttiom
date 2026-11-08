# SPDX-License-Identifier: Apache-2.0
"""The chat CLI: run_session on one build/ttiom --fake-backend engine (fake.eos_after=8: 8 byte pieces, then the
EOS), with generate wrapped to record each request's text; one subprocess run of python -m ttiom.client.chat."""

import io
import os
import subprocess
import sys

import pytest

from ttiom.client import Engine, Token
from ttiom.client.chat import main, run_session
from ttiom.client.encoding import encode_messages, eos_token, parse_message_from_completion_text

from .conftest import T

SETS = ["fake.eos_after=8"]


def user(content: str) -> dict:
    return {"role": "user", "content": content}


@pytest.fixture(scope="module")
def engine(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=SETS) as engine:
        engine.wait_ready(timeout=T)
        yield engine
        assert engine.close(timeout=T) == 0


@pytest.fixture
def sent(engine, monkeypatch):
    """(text, Generation) of each generate request, and the cancel calls (their Generation ids)."""
    record = {"requests": [], "cancels": []}
    generate = engine.generate

    def recording(text, **kwargs):
        generation = generate(text, timeout=T, **kwargs)
        cancel = generation.cancel

        def recording_cancel():
            record["cancels"].append(generation.id)
            cancel()

        generation.cancel = recording_cancel
        record["requests"].append((text, generation))
        return generation

    monkeypatch.setattr(engine, "generate", recording)
    return record


def joined(generation) -> str:
    return "".join(t.text for t in generation.tokens)


def test_two_turns_keep_parsed_replies(engine, sent):  # AC 3 a-b
    out, err = io.StringIO(), io.StringIO()
    history = run_session(engine, ["Hi\n", "\n", "again\n"], out, err=err)
    (text1, gen1), (text2, gen2) = sent["requests"]
    assert gen1.final["finish_reason"] == gen2.final["finish_reason"] == "stop"
    reply1 = parse_message_from_completion_text(joined(gen1), "chat")
    reply2 = parse_message_from_completion_text(joined(gen2), "chat")
    assert history == [user("Hi"), reply1, user("again"), reply2]
    assert text1 == encode_messages([user("Hi")], "chat")
    assert text2 == encode_messages([user("Hi"), reply1, user("again")], "chat")
    # Every piece but the EOS, then a newline, per reply.
    assert gen1.tokens[-1].text.endswith(eos_token)
    assert out.getvalue() == joined(gen1).removesuffix(eos_token) + "\n" + joined(gen2).removesuffix(eos_token) + "\n"
    assert err.getvalue() == ""


class OneReply:
    """An engine whose generate yields these pieces, then a final with finish_reason stop."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.tokens = []
        self.final = None

    def generate(self, text, **kwargs):
        return self

    def __iter__(self):
        for i, piece in enumerate(self.pieces):
            self.tokens.append(Token(i, piece, 0.0))
            yield self.tokens[-1]
        self.final = {"finish_reason": "stop"}


def test_eos_after_incomplete_bytes_is_not_printed():
    # ByteCodec flushes bytes left incomplete as U+FFFD into the EOS piece; the EOS itself is never printed.
    out = io.StringIO()
    history = run_session(OneReply(["a", "b", "\ufffd" + eos_token]), ["Hi"], out, err=io.StringIO())
    assert out.getvalue() == "ab\ufffd\n"
    assert history[1]["content"] == "ab\ufffd"


def test_thinking_with_effort_renders_it(engine, sent):  # AC 4
    err = io.StringIO()
    history = run_session(engine, ["Hi"], io.StringIO(), thinking=True, effort=50, err=err)
    [(text, _)] = sent["requests"]
    assert text == encode_messages([user("Hi")], thinking_mode="thinking", reasoning_effort=50)
    assert "Reasoning Effort: 50" in text and text.endswith("<think>")
    # The fake never ends its thinking with </think>, so the parser rejects the reply.
    assert history == [] and err.getvalue().startswith("[reply not kept: parse")


def test_reply_cut_by_max_tokens_is_not_kept(engine, sent):  # AC 5
    err = io.StringIO()
    history = run_session(engine, ["Hi", "again"], io.StringIO(), max_tokens=4, err=err)
    (_, gen1), (text2, gen2) = sent["requests"]
    assert gen1.final["finish_reason"] == "length" and len(gen1.tokens) == 4
    assert text2 == encode_messages([user("again")], "chat")
    assert history == []
    assert err.getvalue() == "[reply not kept: length]\n" * 2


def test_system_message_is_first_and_stays(engine, sent):
    history = run_session(engine, ["Hi"], io.StringIO(), system="Be brief.", max_tokens=4, err=io.StringIO())
    system = {"role": "system", "content": "Be brief."}
    assert sent["requests"][0][0] == encode_messages([system, user("Hi")], "chat")
    assert history == [system]


class InterruptOnce(io.StringIO):
    """Its first write raises KeyboardInterrupt, as a Ctrl-C while the reply streams would."""

    def __init__(self):
        super().__init__()
        self.interrupted = False

    def write(self, s):
        if not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt
        return super().write(s)


def test_interrupt_cancels_and_the_session_goes_on(engine, sent):
    out, err = InterruptOnce(), io.StringIO()
    history = run_session(engine, ["Hi", "again"], out, err=err)
    (_, gen1), (text2, gen2) = sent["requests"]
    assert sent["cancels"] == [gen1.id]
    assert gen1.final is not None  # drained: the fake may finish before the cancel lands
    assert text2 == encode_messages([user("again")], "chat")
    assert history == [user("again"), parse_message_from_completion_text(joined(gen2), "chat")]
    assert err.getvalue() == "[reply not kept: cancel]\n"
    # Nothing of the cancelled reply was printed but its newline.
    assert out.getvalue() == "\n" + joined(gen2).removesuffix(eos_token) + "\n"


def test_request_error_is_reported_and_the_session_goes_on(engine, sent):
    err = io.StringIO()
    history = run_session(engine, ["Hi", "again"], io.StringIO(), temperature=-1, err=err)
    assert len(sent["requests"]) == 2
    assert history == []
    lines = err.getvalue().splitlines()
    assert len(lines) == 2 and "temperature" in lines[0]


@pytest.mark.parametrize("argv", [["--fake", "--effort", "50"], ["--fake", "--thinking", "--effort", "0"]])
def test_bad_effort_is_a_usage_error(argv, capsys):  # AC 4: before any engine starts
    with pytest.raises(SystemExit) as exit_:
        main(argv)
    assert exit_.value.code == 2
    assert "--effort" in capsys.readouterr().err


def test_cli_piped_session(engine, engine_bin):  # AC 3 c
    # --temperature 0, so that the output equals an in-process greedy session's (the default draws a seed).
    lines = ["Hi", "again"]
    expected = io.StringIO()
    run_session(engine, lines, expected, temperature=0, err=io.StringIO())
    argv = ["--fake", "--engine", str(engine_bin), "--temperature", "0", *[a for s in SETS for a in ("--set", s)]]
    run = subprocess.run(
        [sys.executable, "-m", "ttiom.client.chat", *argv],
        input="".join(line + "\n" for line in lines),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=T,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout == expected.getvalue()
    assert run.stdout.count("\n") == 2
