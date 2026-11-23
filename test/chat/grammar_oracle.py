# SPDX-License-Identifier: Apache-2.0
"""The oracle of ttiom_chat's output grammars: assistant turns rendered by DeepSeek's own encode_messages.

    uv run --project python python test/chat/grammar_oracle.py --write   rewrite test/data/chat/grammar_cases.jsonl
    uv run --project python python test/chat/grammar_oracle.py --check   fail unless it is current

Each line is {"name", "constraint", "output", "accept"}. `output` is the text encode_messages adds for the final
assistant turn (the conversation with it minus the conversation without it), without the trailing EOS; `constraint`
is ttiom::chat::OutputConstraint as JSON (reasoning, json, calls none|optional|required, tools [{name, parameters}]
with the names tools_from_openai_format gives, first_tool, single_invoke). The accepted cases come from encoding.py;
the refused ones (accept false) are str.replace edits of an accepted output or another constraint on it.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

from ttiom.client import encoding

OUT = Path(__file__).resolve().parents[2] / "test" / "data" / "chat" / "grammar_cases.jsonl"
EOS = "<｜end▁of▁sentence｜>"


def tool(name, properties=None, namespace=None, required=None):
    parameters = {"type": "object", "properties": properties or {}}
    if required:
        parameters["required"] = required
    t = {"type": "function", "function": {"name": name, "description": "", "parameters": parameters}}
    if namespace is not None:
        t["namespace"] = namespace
    return t


def call(name, arguments, namespace=None):
    c = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if namespace is not None:
        c["namespace"] = namespace
    return c


WEATHER = tool(
    "get_weather",
    {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"enum": ["C", "F"]}},
    required=["city"],
)
SEARCH = tool("search", {"q": {"type": "string"}}, namespace="web")
OPEN = tool("open", {"url": {"type": "string"}}, namespace={"name": "web", "description": "Web tools"})
READ = tool("files::read", {"path": {"type": "string"}})
NOOP = tool("noop", namespace={"name": "misc", "description": "Misc tools"})
# A custom tool as src/server/generation.cpp custom_parameters() declares it.
PATCH = {
    "type": "function",
    "function": {
        "name": "apply_patch",
        "description": "Apply a patch.",
        "parameters": {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]},
    },
}
# A schema the argument_values of encoding_oracle.py satisfy.
RECORD = tool(
    "record",
    {
        "i": {"type": "integer"},
        "f": {"type": "number"},
        "big": {"type": "number"},
        "small": {"type": "number"},
        "neg_zero": {"type": "number"},
        "three": {"type": "number"},
        "b": {"type": "boolean"},
        "n": {"type": "null"},
        "a": {"type": "array", "items": {"anyOf": [{"type": "integer"}, {"type": "string"}, {"type": "object"}]}},
        "o": {"type": "object", "properties": {"z": {"type": "integer"}, "a": {"type": "string"}}},
        "s": {"type": "string"},
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "units": {"type": "array", "items": {"enum": ["C", "F"]}},
        "arguments": {"anyOf": [{"type": "string"}, {"type": "array"}]},
    },
)
ANSWER = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}, "tags": {"type": "array"}},
    "required": ["answer"],
}

PARIS = call("get_weather", '{"city": "Paris"}')
ROME = call("get_weather", '{"city": "Rome", "days": 3, "units": "C"}')


def assistant(content, reasoning=None, tool_calls=None):
    m = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if tool_calls:
        m["tool_calls"] = tool_calls
    return m


# name → (thinking, tools, assistant turn, constraint fields beyond reasoning and tools)
ACCEPTED = {
    "chat_content_only": (False, [], assistant("Hello! <b>How</b> can I help?\n\nAsk away."), {}),
    "thinking_content_only": (True, [], assistant("Hi.", "The user greets; a < b,\nreply 中文 😀."), {}),
    "chat_content_and_block": (False, [WEATHER], assistant("Checking.", tool_calls=[PARIS]), {"calls": "optional"}),
    "thinking_content_and_block": (
        True,
        [WEATHER],
        assistant("Let me check.", "Need the weather.", [ROME]),
        {"calls": "optional"},
    ),
    "chat_empty_content_and_block": (False, [WEATHER], assistant("", tool_calls=[PARIS]), {"calls": "optional"}),
    "chat_required": (False, [WEATHER], assistant("", tool_calls=[PARIS]), {"calls": "required"}),
    "thinking_required": (True, [WEATHER], assistant("", "Call it.", [ROME]), {"calls": "required"}),
    "three_invokes": (
        False,
        [WEATHER, SEARCH],
        assistant("Three.", tool_calls=[PARIS, call("search", '{"q": "ttiom"}', namespace="web"), ROME]),
        {"calls": "optional"},
    ),
    "zero_parameter_invoke": (
        True,
        [WEATHER, NOOP],
        assistant("", "Nothing to pass.", [call("noop", "{}", namespace="misc"), PARIS]),
        {"calls": "optional"},
    ),
    "namespaced": (
        False,
        [SEARCH, OPEN, READ],
        assistant(
            "",
            tool_calls=[
                call("search", '{"q": "ttiom"}', namespace="web"),
                call("files::read", '{"path": "/tmp/a"}'),
                call("web::open", '{"url": "https://example.com"}'),
            ],
        ),
        {"calls": "optional"},
    ),
    "custom_tool_input": (
        False,
        [PATCH],
        assistant(
            "",
            tool_calls=[
                call(
                    "apply_patch",
                    json.dumps({"input": '*** Begin Patch\n*** Add File: a.txt\n+<x> "y"\n*** End Patch\n'}),
                )
            ],
        ),
        {"calls": "required"},
    ),
    "argument_values": (
        False,
        [RECORD],
        assistant(
            "Recording.",
            tool_calls=[
                call(
                    "record",
                    '{"i": 42, "f": 2.5, "big": 1e16, "small": 1e-05, "neg_zero": -0.0, "three": 3.0, "b": true,'
                    ' "n": null, "a": [1, "x", {"k": 0.1}], "o": {"z": 1, "a": "b"}, "s": "text"}',
                ),
                call("record", json.dumps(json.dumps({"city": "Paris", "days": 3}))),
                call("record", "not json at all"),
                call("record", "[1, 2]"),
                call("record", {"city": "Rome", "units": ["C"]}),
            ],
        ),
        {"calls": "optional"},
    ),
    "first_tool": (
        False,
        [WEATHER, SEARCH],
        assistant("", tool_calls=[call("search", '{"q": "x"}', namespace="web"), PARIS]),
        {"calls": "required", "first_tool": "web::search"},
    ),
    "single_invoke": (
        False,
        [WEATHER],
        assistant("One.", tool_calls=[PARIS]),
        {"calls": "optional", "single_invoke": True},
    ),
    "json_chat": (False, [], assistant('{"answer": "4", "confidence": 0.9}'), {"json": ANSWER}),
    "json_thinking": (True, [], assistant('{"answer": "4", "tags": ["math"]}', "2+2 is 4."), {"json": ANSWER}),
    "json_indented": (
        False,
        [],
        assistant(json.dumps({"answer": "4", "tags": ["a", 1]}, indent=2)),
        {"json": ANSWER},
    ),
    "json_and_block": (
        True,
        [WEATHER],
        assistant('{"answer": "checking"}', "Answer and call.", [PARIS]),
        {"json": ANSWER, "calls": "optional"},
    ),
    "json_empty_and_block": (
        False,
        [WEATHER],
        assistant("", tool_calls=[PARIS]),
        {"json": ANSWER, "calls": "optional"},
    ),
    "json_object": (False, [], assistant('{"a": {"b": [1, null]}, "c": "d"}'), {"json": {"type": "object"}}),
}

# name → (accepted case, constraint changes, (old, new) edits of its output)
REFUSED = {
    "undeclared_tool": ("chat_content_and_block", {}, [('name="get_weather"', 'name="get_time"')]),
    "bare_name_of_namespaced_tool": ("namespaced", {}, [('name="web::search"', 'name="search"')]),
    "other_invoke_than_first_tool_first": ("three_invokes", {"calls": "required", "first_tool": "web::search"}, []),
    "second_invoke_with_single_invoke": ("three_invokes", {"single_invoke": True}, []),
    "undeclared_parameter": ("chat_content_and_block", {}, [('name="city"', 'name="town"')]),
    "string_value_as_json": ("chat_content_and_block", {}, [('string="true">Paris', 'string="false">Paris')]),
    "integer_value_as_string": ("thinking_content_and_block", {}, [('"days" string="false"', '"days" string="true"')]),
    "mistyped_json_value": ("argument_values", {}, [('string="false">42<', 'string="false">"42"<')]),
    "malformed_json_value": ("argument_values", {}, [('{"k": 0.1}]', '{"k": 0.1}')]),
    "enum_value_outside": ("thinking_content_and_block", {}, [('string="true">C<', 'string="true">K<')]),
    "mistyped_json_content": ("json_chat", {}, [('"confidence": 0.9', '"confidence": "high"')]),
    "malformed_json_content": ("json_chat", {}, [("0.9}", "0.9")]),
    "json_content_missing_required": ("json_thinking", {}, [('"answer": "4", ', "")]),
    "space_after_block": ("chat_content_and_block", {}, [("</｜DSML｜ calls>", "</｜DSML｜ calls> ")]),
    "newline_after_block": ("thinking_content_and_block", {}, [("</｜DSML｜ calls>", "</｜DSML｜ calls>\n")]),
    "text_after_block": ("three_invokes", {}, [("</｜DSML｜ calls>", "</｜DSML｜ calls>Done.")]),
    "call_with_calls_none": ("chat_content_and_block", {"calls": "none"}, []),
    "content_with_calls_required": ("chat_content_and_block", {"calls": "required"}, []),
    "special_in_reasoning": ("thinking_content_only", {}, [("reply", "<think>reply")]),
    "empty_output_with_json": ("json_object", {}, [('{"a": {"b": [1, null]}, "c": "d"}', "")]),
    "extra_newline_between_tags": ("three_invokes", {}, [("</｜DSML｜ invoke>\n<", "</｜DSML｜ invoke>\n\n<")]),
}


def render(thinking, tools, turn):
    messages = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Go."}]
    if tools:
        messages[0]["tools"] = copy.deepcopy(tools)
    mode = "thinking" if thinking else "chat"
    prompt = encoding.encode_messages(messages, thinking_mode=mode)
    full = encoding.encode_messages(messages + [copy.deepcopy(turn)], thinking_mode=mode)
    assert full.startswith(prompt) and full.endswith(EOS)
    return full[len(prompt) : -len(EOS)]


def constraint(thinking, tools, fields):
    c = {
        "reasoning": thinking,
        "json": None,
        "calls": "none",
        "tools": [
            {"name": f["name"], "parameters": f.get("parameters")}
            for f in encoding.tools_from_openai_format(copy.deepcopy(tools))
        ],
        "first_tool": None,
        "single_invoke": False,
    }
    c.update(fields)
    return c


def cases():
    out = []
    accepted = {}
    for name, (thinking, tools, turn, fields) in ACCEPTED.items():
        accepted[name] = (constraint(thinking, tools, fields), render(thinking, tools, turn))
        out.append({"name": name, "constraint": accepted[name][0], "output": accepted[name][1], "accept": True})
    for name, (base, changes, edits) in REFUSED.items():
        c, output = copy.deepcopy(accepted[base][0]), accepted[base][1]
        c.update(changes)
        for old, new in edits:
            assert old in output, (name, old)
            output = output.replace(old, new, 1)
        out.append({"name": name, "constraint": c, "output": output, "accept": False})
    return out


def lines() -> str:
    assert len(ACCEPTED) >= 16
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases())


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
