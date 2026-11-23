# SPDX-License-Identifier: Apache-2.0
"""The oracle of ttiom_chat's port of encoding.py: DeepSeek's own encode_messages over the cases below.

    uv run --project python python test/chat/encoding_oracle.py --write   rewrite test/data/chat/encoding_cases.jsonl
    uv run --project python python test/chat/encoding_oracle.py --check   fail unless it is current

Each line is {"name", "case", "expected"}: `case` in the JSON shape of DeepSeek's tests/ inputs (load_cases: top-level
tools onto messages[0], thinking_mode chat by default) plus an optional drop_thinking; `expected` is
encode_messages' text. No client text here holds a special-token string: the C++ test splits `expected` on them.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

from ttiom.client import encoding

OUT = Path(__file__).resolve().parents[2] / "test" / "data" / "chat" / "encoding_cases.jsonl"


def tool(name, description="", properties=None, namespace=None, **extra):
    function = {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties or {}},
    }
    function.update(extra)
    t = {"type": "function", "function": function}
    if namespace is not None:
        t["namespace"] = namespace
    return t


def call(name, arguments, id=None, namespace=None):
    c = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if id is not None:
        c["id"] = id
    if namespace is not None:
        c["namespace"] = namespace
    return c


WEATHER = tool("get_weather", "Get the weather", {"city": {"type": "string"}})
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


def user(content, **extra):
    return {"role": "user", "content": content, **extra}


def assistant(content, reasoning=None, **extra):
    m = {"role": "assistant", "content": content, **extra}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return m


def tool_result(content, call_id=None):
    m = {"role": "tool", "content": content}
    if call_id is not None:
        m["tool_call_id"] = call_id
    return m


CASES = {
    "chat_basic": {"messages": [SYSTEM, user("Hello"), assistant("Hi!"), user("How are you?")]},
    "thinking_basic": {
        "thinking_mode": "thinking",
        "messages": [SYSTEM, user("Hello"), assistant("Hi!", "Greet."), user("How are you?")],
    },
    "effort_1": {"thinking_mode": "thinking", "reasoning_effort": 1, "messages": [SYSTEM, user("Hi")]},
    "effort_50_no_system": {"thinking_mode": "thinking", "reasoning_effort": 50, "messages": [user("Hi")]},
    "effort_100": {"thinking_mode": "thinking", "reasoning_effort": 100, "messages": [SYSTEM, user("Hi")]},
    "effort_in_chat_mode": {"reasoning_effort": 100, "messages": [SYSTEM, user("Hi")]},
    "drop_thinking_two_turns": {
        "thinking_mode": "thinking",
        "messages": [user("Q1"), assistant("A1", "R1"), user("Q2"), assistant("A2", "R2")],
    },
    "drop_thinking_two_turns_tools": {
        "thinking_mode": "thinking",
        "tools": [WEATHER],
        "messages": [SYSTEM, user("Q1"), assistant("A1", "R1"), user("Q2"), assistant("A2", "R2")],
    },
    "drop_thinking_off": {
        "thinking_mode": "thinking",
        "drop_thinking": False,
        "messages": [user("Q1"), assistant("A1", "R1"), user("Q2")],
    },
    "tool_results_reordered": {
        "thinking_mode": "thinking",
        "tools": [WEATHER],
        "messages": [
            SYSTEM,
            user("Weather in three cities?"),
            assistant(
                "",
                "Call three.",
                tool_calls=[
                    call("get_weather", '{"city": "Paris"}', id="c1"),
                    call("get_weather", '{"city": "Rome"}', id="c2"),
                    call("get_weather", '{"city": "Oslo"}', id="c3"),
                ],
            ),
            tool_result("Oslo: 2C", "c3"),
            tool_result("Paris: 12C", "c1"),
            tool_result("Rome: 18C", "c2"),
        ],
    },
    "user_and_tool_merging": {
        "tools": [WEATHER],
        "messages": [
            SYSTEM,
            user("First."),
            user("Second."),
            assistant("", tool_calls=[call("get_weather", '{"city": "Paris"}', id="a")]),
            tool_result("Sunny", "a"),
            user("Thanks, and tomorrow?"),
        ],
    },
    "list_tool_content": {
        "tools": [WEATHER],
        "messages": [
            user("Weather?"),
            assistant("", tool_calls=[call("get_weather", '{"city": "Paris"}')]),
            tool_result([{"type": "text", "text": "line one"}, {"type": "text", "text": "line two"}]),
        ],
    },
    "list_user_content": {
        "thinking_mode": "thinking",
        "messages": [SYSTEM, user([{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}])],
    },
    "mid_conversation_system_last": {
        "thinking_mode": "thinking",
        "messages": [SYSTEM, user("Hi"), assistant("Hello", "Greet."), {"role": "system", "content": "Be brief."}],
    },
    "latest_reminder": {
        "thinking_mode": "thinking",
        "messages": [
            SYSTEM,
            {"role": "latest_reminder", "content": "2026-11-20, Warsaw"},
            user("What day is it?"),
        ],
    },
    "namespaces": {
        "tools": [
            tool("search", "Search the web", {"q": {"type": "string"}}, namespace="web"),
            tool(
                "open",
                "Open a page",
                {"url": {"type": "string"}},
                namespace={"name": "web", "description": "Web tools"},
            ),
            tool("files::read", "Read a file", {"path": {"type": "string"}}),
            tool("noop", namespace={"name": "misc", "description": "Misc tools"}),
        ],
        "messages": [
            SYSTEM,
            user("Search and read."),
            assistant(
                "",
                tool_calls=[
                    call("search", '{"q": "ttiom"}', namespace="web"),
                    call("files::read", '{"path": "/tmp/a"}'),
                    call("web::open", '{"url": "https://example.com"}'),
                ],
            ),
            tool_result("found"),
            tool_result("contents"),
            tool_result("page"),
        ],
    },
    "argument_values": {
        "tools": [WEATHER],
        "messages": [
            user("Call it."),
            assistant(
                "Calling.",
                tool_calls=[
                    call(
                        "get_weather",
                        '{"i": 42, "f": 2.5, "big": 1e16, "small": 1e-05, "neg_zero": -0.0, "three": 3.0, "b": true,'
                        ' "n": null, "a": [1, "x", {"k": 0.1}], "o": {"z": 1, "a": "b"}, "s": "text"}',
                    ),
                    call("get_weather", json.dumps(json.dumps({"city": "Paris", "days": 3}))),
                    call("get_weather", "not json at all"),
                    call("get_weather", "[1, 2]"),
                    call("get_weather", {"city": "Rome", "units": ["C"]}),
                ],
            ),
        ],
    },
    "empty_and_missing_reasoning_and_content": {
        "thinking_mode": "thinking",
        "tools": [WEATHER],
        "messages": [
            SYSTEM,
            user("Q1"),
            assistant("", ""),
            user("Q2"),
            {"role": "assistant"},
            user("Q3"),
            assistant(None, None, tool_calls=[call("get_weather", '{"city": "Oslo"}')]),
            tool_result(""),
        ],
    },
    "response_format_on_system": {
        "messages": [
            {
                "role": "system",
                "content": "Answer as JSON.",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
                    },
                },
            },
            user("2+2?"),
        ],
    },
    "unicode_and_floats_in_schemas": {
        "thinking_mode": "thinking",
        "tools": [
            tool(
                "天气",
                '查询天气 🌦 tab\there, bell\x07, esc\x1b, quote " and backslash \\',
                {
                    "城市": {"type": "string", "description": "城市名 😀"},
                    "f": {"type": "number", "enum": [0.1, 1e-05, 1e15, 1e16, -0.0, 3.0]},
                },
            )
        ],
        "messages": [
            {
                "role": "system",
                "content": "系统提示。",
                "response_format": {"type": "object", "minimum": 1e-05, "maximum": 1e16, "title": "标题 🚀\n\x01"},
            },
            user("你好 👋"),
        ],
    },
    "task_action_chat": {"messages": [SYSTEM, user("Search for hot springs", task="action"), assistant("Search")]},
    "task_action_thinking": {
        "thinking_mode": "thinking",
        "messages": [SYSTEM, user("Search for hot springs", task="action"), assistant("Search")],
    },
    "tasks_other": {
        "messages": [
            SYSTEM,
            user("Name this chat", task="title"),
            assistant("Hot springs"),
            user("What to search?", task="query"),
            assistant("hot springs list"),
            user("Is it authoritative?", task="authority"),
            assistant("yes"),
            user("Which domain?", task="domain"),
            assistant("travel"),
            user("Read this URL?", task="read_url"),
            assistant("no"),
        ],
    },
    # render()'s request tools without a leading system message: an empty system message carries them.
    "request_tools_empty_system_chat": {
        "messages": [{"role": "system", "content": "", "tools": [WEATHER]}, user("Hi")],
    },
    "request_tools_empty_system_thinking": {
        "thinking_mode": "thinking",
        "reasoning_effort": 50,
        "messages": [{"role": "system", "content": "", "tools": [WEATHER]}, user("Hi")],
    },
    "ends_with_assistant": {
        "thinking_mode": "thinking",
        "messages": [SYSTEM, user("Hi"), assistant("Hello there", "Greet back.")],
    },
}


def encode(case: dict) -> str:
    messages = copy.deepcopy(case["messages"])
    if "tools" in case:
        messages[0]["tools"] = case["tools"]
    return encoding.encode_messages(
        messages,
        thinking_mode=case.get("thinking_mode") or "chat",
        drop_thinking=case.get("drop_thinking", True),
        reasoning_effort=case.get("reasoning_effort"),
    )


def lines() -> str:
    assert len(CASES) >= 20
    out = []
    for name, case in CASES.items():
        out.append(json.dumps({"name": name, "case": case, "expected": encode(case)}, ensure_ascii=False) + "\n")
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
