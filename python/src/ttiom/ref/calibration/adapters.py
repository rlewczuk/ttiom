# SPDX-License-Identifier: Apache-2.0
"""One adapter per dataset key: a source row (a dict of its columns) -> a Sample, or FILTER when a filter of the
dataset's `filters` drops it. Every conversation ends at its last assistant message, so every decode span closes."""

import dataclasses
import json
import re
from collections.abc import Callable

FILTER = "filter"


@dataclasses.dataclass(frozen=True)
class Sample:
    messages: list[dict] | None = None  # OpenAI-format messages for encode_messages
    text: str | None = None  # raw text, rendered after BOS


def _until_last_assistant(messages: list[dict]) -> list[dict]:
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
    return messages[: last + 1]


def _tool_text(content: str) -> str:
    """The text of a tool result: MCP text blocks ({"type": "text", "text": ...}, alone or in a list) unwrapped."""
    try:
        value = json.loads(content)
    except ValueError:
        return content
    blocks = value if isinstance(value, list) else [value]
    if blocks and all(
        isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str) for b in blocks
    ):
        return "\n".join(b["text"] for b in blocks)
    return content


def toucan(row: dict, filters: dict) -> Sample | str:
    configs = json.loads(row["metadata"])["synthetic_data_gen_configs"]
    judges, generators = set(filters["judge_steps"]), set(filters["generator_models"])
    if any(c["model"] not in generators for c in configs if c["generation_params"].get("step") not in judges):
        return FILTER  # text in the row from a model outside the allowed generators
    tools = json.loads(row["available_tools"])
    out: list[dict] = [{"role": "system", "content": "", "tools": tools}]
    turn: dict | None = None  # the assistant turn being merged
    pending: list[str] = []  # the call ids of the last turn, matched to its tool results in order
    for m in json.loads(row["messages"]):
        role = m["role"]
        if role == "assistant":
            if turn is None:
                turn = {"role": "assistant", "content": [], "reasoning_content": [], "tool_calls": []}
                out.append(turn)
                pending = []
            if m.get("reasoning_content"):
                turn["reasoning_content"].append(m["reasoning_content"])
            if m.get("function_call"):
                fc = m["function_call"]
                call = {"name": fc["name"], "arguments": fc["arguments"]}
                turn["tool_calls"].append({"id": fc["call_id"], "type": "function", "function": call})
                pending.append(fc["call_id"])
            if m.get("content"):
                turn["content"].append(m["content"])
            continue
        turn = None
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
        elif role == "function":
            if not pending:
                return FILTER  # a tool result without its call
            out.append({"role": "tool", "tool_call_id": pending.pop(0), "content": m["content"]})
        elif role != "system":  # Toucan's Hermes system prompt is replaced by the tools above
            return FILTER
    for m in out:
        if m["role"] == "assistant":
            m["content"] = "\n\n".join(m["content"])
            for key in ("reasoning_content", "tool_calls"):
                if not m[key]:
                    del m[key]
                elif key == "reasoning_content":
                    m[key] = "\n\n".join(m[key])
    out = _until_last_assistant(out)
    results = [m["content"] for m in out if m["role"] == "tool"]
    error = re.compile(filters["error_pattern"])
    if not results or all(error.search(_tool_text(r)) for r in results):
        return FILTER
    return Sample(messages=out)


def github_code(row: dict, filters: dict) -> Sample | str:
    return Sample(text=row["code"]) if row["license"] in filters["licenses"] else FILTER


def _best_reply(node: dict) -> dict | None:
    """The lowest rank; ties to the lowest message_id; unranked replies after ranked ones."""
    replies = node.get("replies") or []
    return min(replies, key=lambda r: (r["rank"] is None, r["rank"] or 0, r["message_id"]), default=None)


def oasst2(row: dict, filters: dict) -> Sample | str:
    messages, node = [], row["prompt"]
    while node is not None:
        messages.append({"role": "user" if node["role"] == "prompter" else "assistant", "content": node["text"]})
        node = _best_reply(node)
    messages = _until_last_assistant(messages)
    return Sample(messages=messages) if messages else FILTER


def openr1_math(row: dict, filters: dict) -> Sample | str:
    verified, complete = row["correctness_math_verify"] or [], row["is_reasoning_complete"] or []
    for gen, ok, done in zip(row["generations"], verified, complete, strict=False):
        if ok and done:
            head, sep, rest = gen.partition("</think>")
            if not sep or not head.lstrip().startswith("<think>"):
                return FILTER
            reasoning = head.lstrip().removeprefix("<think>").strip()
            assistant = {"role": "assistant", "content": rest.strip(), "reasoning_content": reasoning}
            return Sample(messages=[{"role": "user", "content": row["problem"]}, assistant])
    return FILTER


def wikipedia(row: dict, filters: dict) -> Sample | str:
    return Sample(text=f"{row['title']}\n\n{row['text']}")


def arxiv(row: dict, filters: dict) -> Sample | str:
    return Sample(text=row["text"]) if row["metadata"]["license"] in filters["licenses"] else FILTER


ADAPTERS: dict[str, Callable[[dict, dict], Sample | str]] = {
    "toucan": toucan,
    "github-code-clean": github_code,
    "oasst2": oasst2,
    "openr1-math": openr1_math,
    "wikipedia": wikipedia,
    "arxiv": arxiv,
}
# the parquet columns each adapter reads (JSONL rows are read whole)
COLUMNS: dict[str, list[str]] = {
    "toucan": ["messages", "available_tools", "metadata"],
    "github-code-clean": ["code", "license"],
    "openr1-math": ["problem", "generations", "correctness_math_verify", "is_reasoning_complete"],
    "wikipedia": ["title", "text"],
}
