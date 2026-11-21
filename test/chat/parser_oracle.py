# SPDX-License-Identifier: Apache-2.0
"""The oracle of ttiom_chat's output parser: DeepSeek's own parse_message_from_completion_text over the cases below.

    uv run --project python python test/chat/parser_oracle.py --write   rewrite test/data/chat/parser_cases.jsonl
    uv run --project python python test/chat/parser_oracle.py --check   fail unless it is current

Each case is an assistant message after a short chat, in one mode. Its completion is what encode_messages renders
after the prompt (the text following the prompt's <think> or </think>, EOS included), and `expected` is
parse_message_from_completion_text's result: content, reasoning and each call's name, namespace ("" for none) and
arguments. Each line is {"name", "mode", "completion", "expected"}. No client text holds a special-token string:
the C++ test splits `completion` on them.
"""

import argparse
import json
import sys
from pathlib import Path

from ttiom.client import encoding

OUT = Path(__file__).resolve().parents[2] / "test" / "data" / "chat" / "parser_cases.jsonl"

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


def call(name, arguments, namespace=None):
    c = {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
    if namespace is not None:
        c["namespace"] = namespace
    return c


def assistant(content, reasoning=None, calls=None):
    m = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if calls:
        m["tool_calls"] = calls
    return m


WEATHER_PARIS = call("get_weather", {"city": "Paris"})
VALUES = {
    "i": 42,
    "f": 2.5,
    "neg": -0.001,
    "t": True,
    "n": None,
    "a": [1, "x", {"k": 0.1}],
    "o": {"z": 1, "a": "b"},
    "s": "text",
}
MARKUP = {
    "lt": "a < b",
    "close": "x</y> and </ alone",
    "gt": "-> >> >",
    "html": "<b>bold</b>",
    "ends_lt": "trailing <",
    "ends_close": "trailing </",
}
ESCAPES = {"q": 'say "hi"', "bs": "C:\\dir\\", "nl": "line one\nline two", "tab": "a\tb", "ctl": "bell\x07 \x01"}
CODE = {"path": "/tmp/a.py", "body": "def f(x):\n    return x < 3\n\nprint(f(2))\n" * 4}

# (mode, assistant message)
CASES = {
    "chat_plain": ("chat", assistant("Hello! How can I help?")),
    "thinking_plain": ("thinking", assistant("The answer is 4.", "2 + 2 = 4.")),
    "chat_one_call": ("chat", assistant("", calls=[WEATHER_PARIS])),
    "chat_content_and_call": ("chat", assistant("Let me check.", calls=[WEATHER_PARIS])),
    "thinking_one_call": ("thinking", assistant("", "Need the weather.", [WEATHER_PARIS])),
    "thinking_content_and_call": ("thinking", assistant("Checking.", "Call it.", [WEATHER_PARIS])),
    "chat_three_calls": (
        "chat",
        assistant(
            "",
            calls=[
                call("get_weather", {"city": "Paris"}),
                call("get_weather", {"city": "Rome", "days": 3}),
                call("get_time", {"zone": "Europe/Oslo"}),
            ],
        ),
    ),
    "thinking_two_calls": (
        "thinking",
        assistant("", "Two lookups.", [call("lookup", {"q": "a"}), call("lookup", {"q": "b"})]),
    ),
    "value_types": ("chat", assistant("", calls=[call("typed", VALUES)])),
    "value_types_thinking": ("thinking", assistant("Done.", "Types.", [call("typed", VALUES)])),
    "namespaces": (
        "chat",
        assistant(
            "",
            calls=[
                call("search", {"q": "ttiom"}, namespace="web"),
                call("files::read", {"path": "/tmp/a"}),
                call("noop", {}),
            ],
        ),
    ),
    "no_arguments": ("thinking", assistant("", "Ping.", [call("ping", {})])),
    "empty_string_value": ("chat", assistant("", calls=[call("search", {"q": "", "lang": "en"})])),
    "cjk_and_emoji": (
        "thinking",
        assistant("北京今天晴 ☀️", "用户问天气 🤔", [call("天气", {"城市": "北京 🏙", "备注": "晴到多云"})]),
    ),
    "markup_in_values": ("chat", assistant("", calls=[call("markup", MARKUP)])),
    "markup_in_text": (
        "thinking",
        assistant("<b>bold</b> and x < y, a</b", "Is a < b? Maybe </think not; x > y.", [call("markup", MARKUP)]),
    ),
    "escapes": ("chat", assistant("", calls=[call("escape", ESCAPES)])),
    "long_code_value": ("thinking", assistant("Writing it.", "Write the file.", [call("write_file", CODE)])),
    "multiline_content": ("chat", assistant("Line one.\n\nLine two:\n- a\n- b")),
}


def completion(mode: str, message: dict) -> str:
    messages = [SYSTEM, {"role": "user", "content": "Hi"}]
    prompt = encoding.encode_messages(messages, thinking_mode=mode)
    full = encoding.encode_messages(messages + [message], thinking_mode=mode)
    assert full.startswith(prompt), "the assistant turn changed the prompt"
    return full[len(prompt) :]


def expected(mode: str, text: str) -> dict:
    m = encoding.parse_message_from_completion_text(text, mode)
    calls = [
        {
            "name": c["function"]["name"],
            "namespace": c.get("namespace") or "",
            "arguments": c["function"]["arguments"],
        }
        for c in m["tool_calls"]
    ]
    return {"content": m["content"], "reasoning": m["reasoning_content"], "tool_calls": calls}


def lines() -> str:
    assert len(CASES) >= 15
    out = []
    for name, (mode, message) in CASES.items():
        text = completion(mode, message)
        line = {"name": name, "mode": mode, "completion": text, "expected": expected(mode, text)}
        out.append(json.dumps(line, ensure_ascii=False) + "\n")
    return "".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = lines()
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text, encoding="utf-8")
        return 0
    if OUT.read_text(encoding="utf-8") != text:
        print(f"{OUT} is not current: run {Path(__file__).name} --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
