# SPDX-License-Identifier: Apache-2.0
"""Constrained decoding through the openai Python SDK (003-SERVER/CONSTRAINED-DECODING/DEVICE-RUNS spec § SDK checks).

    constrained_check.py [--fake] [--only NAME]                  starts its own run (budget 1800 s)
    constrained_check.py --base-url URL --api-key KEY [--only NAME]   a running server (no no-grammar-fallback check)

`json-*`: 5 non-streaming `json_schema` Requests each (schemas 1-5; Chat Completions with seeds 1-5, Responses with
no seed: the server takes `seed` on Chat Completions only); every output must parse, validate against its schema with
`jsonschema`'s Draft202012Validator and finish `stop` (`completed`), and in thinking mode carry non-empty reasoning.
`required-*`: `tool_choice` `required` in thinking mode; non-empty reasoning and at least one call whose arguments
validate against that tool's parameters. `no-grammar-fallback`: no `grammar_fallback` warning in the server's log.

One PASS / FAIL / SKIP (fake) line per check; exit 0 only when none failed. Every Request's output is kept in the run
directory as `<check>.jsonl`. With `--fake` the checks on content are `SKIP (fake)`; a schema that is not valid
Draft 2020-12 is a FAIL even then.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from openai import OpenAI

import serverrun
from serverrun import Report, Run

CHAT_MODE = {"thinking": {"type": "disabled"}}
MAX_TOKENS = {"chat": 1024, "thinking": 2048}  # the spec's ceiling is 4096

# Between them: nested objects, an array of objects, enum + required, anyOf + a local $ref, type as an array.
SCHEMAS: dict[int, tuple[str, dict[str, Any]]] = {
    1: (
        "A fictional person who lives in Lisbon, with their address.",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "address": {
                    "type": "object",
                    "properties": {
                        "street": {"type": "string"},
                        "city": {"type": "string"},
                        "postcode": {"type": "string"},
                    },
                    "required": ["street", "city", "postcode"],
                    "additionalProperties": False,
                },
            },
            "required": ["name", "age", "address"],
            "additionalProperties": False,
        },
    ),
    2: (
        "A shopping list of four fruits, each with how many to buy and its colour.",
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "fruit": {"type": "string"},
                            "count": {"type": "integer"},
                            "colour": {"enum": ["red", "yellow", "green", "orange", "purple"]},
                        },
                        "required": ["fruit", "count", "colour"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    ),
    3: (
        "Two shapes for a drawing: one circle and one rectangle, with their sizes in centimetres.",
        {
            "$defs": {
                "circle": {
                    "type": "object",
                    "properties": {"kind": {"const": "circle"}, "radius": {"type": "number"}},
                    "required": ["kind", "radius"],
                    "additionalProperties": False,
                },
                "rectangle": {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "rectangle"},
                        "width": {"type": "number"},
                        "height": {"type": "number"},
                    },
                    "required": ["kind", "width", "height"],
                    "additionalProperties": False,
                },
            },
            "type": "object",
            "properties": {
                "shapes": {
                    "type": "array",
                    "items": {"anyOf": [{"$ref": "#/$defs/circle"}, {"$ref": "#/$defs/rectangle"}]},
                }
            },
            "required": ["shapes"],
            "additionalProperties": False,
        },
    ),
    4: (
        "A book record for 'Moby-Dick' by Herman Melville; its subtitle is unknown, so give null for it.",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "subtitle": {"type": ["string", "null"]},
                "author": {"type": "string"},
                "year": {"type": ["integer", "null"]},
            },
            "required": ["title", "subtitle", "author", "year"],
            "additionalProperties": False,
        },
    ),
    5: (
        "A support ticket: a customer cannot log in after changing their password.",
        {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "priority": {"enum": ["low", "medium", "high"]},
                "status": {"enum": ["open", "pending", "closed"]},
                "tags": {"type": "array", "items": {"type": "string"}},
                "reporter": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "email": {"type": ["string", "null"]}},
                    "required": ["name", "email"],
                    "additionalProperties": False,
                },
            },
            "required": ["summary", "priority", "status", "tags", "reporter"],
            "additionalProperties": False,
        },
    ),
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_weather",
        "description": "The weather forecast for a city over the next days.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city", "days"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_time",
        "description": "The current local time in a timezone.",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string", "description": "An IANA name, e.g. Europe/Paris"}},
            "required": ["timezone"],
            "additionalProperties": False,
        },
    },
]
TOOLS_PROMPT = "I am travelling to Oslo. What will the weather be there over the next 3 days?"


def schema_error(schema: dict[str, Any]) -> str | None:
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as e:
        return e.message
    return None


def validate(schema: dict[str, Any], text: str) -> str | None:
    """None when text is a JSON value valid against schema; else why not."""
    try:
        value = json.loads(text)
    except ValueError as e:
        return f"does not parse: {e}"
    try:
        Draft202012Validator(schema).validate(value)
    except ValidationError as e:
        return f"invalid at {list(e.absolute_path)}: {e.message}"
    return None


def prompt(task: str) -> str:
    return f"{task} Answer with JSON only."


@dataclass
class Ctx:
    base_url: str
    api_key: str
    fake: bool
    report: Report
    out: Path | None = None
    run: Run | None = None
    model: str = ""

    def __post_init__(self) -> None:
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def tokens(self, mode: str) -> int:
        return 48 if self.fake else MAX_TOKENS[mode]

    def content(self, name: str, ok: bool, detail: str = "") -> None:
        if self.fake:
            self.report.skip_fake(name, detail)
        else:
            self.report.check(name, ok, detail)

    def keep(self, name: str, record: dict[str, Any]) -> None:
        if self.out is not None:
            with (self.out / f"{name}.jsonl").open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -- one Request each ----------------------------------------------------------------------------------------------
@dataclass
class Output:
    text: str
    reasoning: str
    finish: str  # stop / length / tool_calls (chat); completed / incomplete (responses)
    calls: list[tuple[str, str]]  # (name, arguments)
    usage: Any


def chat_reasoning(msg: Any) -> str:
    return getattr(msg, "reasoning_content", None) or (msg.model_extra or {}).get("reasoning_content") or ""


def chat_json(c: Ctx, mode: str, seed: int) -> Output:
    task, schema = SCHEMAS[seed]
    r = c.client.chat.completions.create(
        model=c.model,
        messages=[{"role": "user", "content": prompt(task)}],
        response_format={"type": "json_schema", "json_schema": {"name": f"schema_{seed}", "schema": schema}},
        seed=seed,
        max_tokens=c.tokens(mode),
        **({"extra_body": CHAT_MODE} if mode == "chat" else {"reasoning_effort": "low"}),
    )
    msg = r.choices[0].message
    return Output(msg.content or "", chat_reasoning(msg), r.choices[0].finish_reason, [], r.usage.model_dump())


def responses_reasoning(output: list[dict[str, Any]]) -> str:
    return "".join(p.get("text", "") for i in output if i["type"] == "reasoning" for p in i.get("content") or [])


def responses_json(c: Ctx, mode: str, seed: int) -> Output:
    task, schema = SCHEMAS[seed]
    raw = c.client.responses.with_raw_response.create(
        model=c.model,
        input=prompt(task),
        text={"format": {"type": "json_schema", "name": f"schema_{seed}", "schema": schema}},
        reasoning={"effort": "none" if mode == "chat" else "low"},
        max_output_tokens=c.tokens(mode),
    )
    body = raw.http_response.json()
    text = "".join(
        p.get("text", "")
        for i in body["output"]
        if i["type"] == "message"
        for p in i.get("content") or []
        if p.get("type") == "output_text"
    )
    return Output(text, responses_reasoning(body["output"]), body["status"], [], body.get("usage"))


def chat_required(c: Ctx) -> Output:
    r = c.client.chat.completions.create(
        model=c.model,
        messages=[{"role": "user", "content": TOOLS_PROMPT}],
        tools=[{"type": "function", "function": t} for t in TOOLS],
        tool_choice="required",
        reasoning_effort="low",
        max_tokens=c.tokens("thinking"),
    )
    msg = r.choices[0].message
    calls = [(k.function.name, k.function.arguments) for k in msg.tool_calls or []]
    return Output(msg.content or "", chat_reasoning(msg), r.choices[0].finish_reason, calls, r.usage.model_dump())


def responses_required(c: Ctx) -> Output:
    raw = c.client.responses.with_raw_response.create(
        model=c.model,
        input=TOOLS_PROMPT,
        tools=[{"type": "function", **t} for t in TOOLS],
        tool_choice="required",
        reasoning={"effort": "low"},
        max_output_tokens=c.tokens("thinking"),
    )
    body = raw.http_response.json()
    calls = [(i["name"], i["arguments"]) for i in body["output"] if i["type"] == "function_call"]
    return Output("", responses_reasoning(body["output"]), body["status"], calls, body.get("usage"))


# -- the checks ----------------------------------------------------------------------------------------------------
def json_check(api: str, mode: str) -> Callable[[Ctx, str], None]:
    call = chat_json if api == "cc" else responses_json
    done = "stop" if api == "cc" else "completed"

    def check(c: Ctx, name: str) -> None:
        bad_schemas = {seed: e for seed, (_, s) in SCHEMAS.items() if (e := schema_error(s))}
        if bad_schemas:
            c.report.check(name, False, f"schemas not valid Draft 2020-12: {bad_schemas}")
            return
        problems = []
        for seed, (_, schema) in SCHEMAS.items():
            out = call(c, mode, seed)
            why = validate(schema, out.text)
            if out.finish != done:
                why = f"finish {out.finish}" + (f"; {why}" if why else "")
            if mode == "thinking" and not out.reasoning.strip():
                why = "no reasoning" + (f"; {why}" if why else "")
            c.keep(name, {"schema": seed, **out.__dict__, "problem": why})
            if why:
                problems.append(f"schema {seed}: {why}")
        c.content(name, not problems, "; ".join(problems)[:600] or f"{len(SCHEMAS)} outputs valid, finish {done}")

    return check


def required_check(api: str) -> Callable[[Ctx, str], None]:
    call = chat_required if api == "cc" else responses_required
    params = {t["name"]: t["parameters"] for t in TOOLS}

    def check(c: Ctx, name: str) -> None:
        bad = {n: e for n, s in params.items() if (e := schema_error(s))}
        if bad:
            c.report.check(name, False, f"parameters not valid Draft 2020-12: {bad}")
            return
        out = call(c)
        valid = [(n, a) for n, a in out.calls if n in params and validate(params[n], a) is None]
        c.keep(name, {**out.__dict__, "valid_calls": len(valid)})
        c.content(
            name,
            bool(out.reasoning.strip()) and bool(valid),
            f"finish {out.finish}, reasoning {len(out.reasoning)} chars, calls {out.calls}, {len(valid)} valid"[:600],
        )

    return check


def check_no_fallback(c: Ctx, name: str) -> None:
    assert c.run is not None
    fallbacks = [w for w in c.run.log_lines("warning") if w.get("code") == "grammar_fallback"]
    c.report.check(name, not fallbacks, json.dumps(fallbacks)[:600] if fallbacks else "no grammar_fallback warning")


CHECKS: dict[str, Callable[[Ctx, str], None]] = {
    "json-cc-chat": json_check("cc", "chat"),
    "json-cc-thinking": json_check("cc", "thinking"),
    "json-r-chat": json_check("r", "chat"),
    "json-r-thinking": json_check("r", "thinking"),
    "required-cc-thinking": required_check("cc"),
    "required-r-thinking": required_check("r"),
    "no-grammar-fallback": check_no_fallback,
}


def run_checks(c: Ctx, only: str | None) -> None:
    c.model = c.client.models.list().data[0].id
    c.report.say(f"constrained_check: model {c.model}")
    for name, fn in CHECKS.items():
        if (only and name not in (only, "no-grammar-fallback")) or (name == "no-grammar-fallback" and c.run is None):
            continue
        try:
            fn(c, name)
        except Exception as e:  # noqa: BLE001 - one failed check must not stop the others
            c.report.check(name, False, f"{type(e).__name__}: {e}"[:400])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--only", choices=[n for n in CHECKS if n != "no-grammar-fallback"])
    parser.add_argument("--base-url")
    parser.add_argument("--api-key", default=os.environ.get("TTIOM_API_KEY", "none"))
    args = parser.parse_args()
    if args.base_url:
        report = Report()
        run_checks(Ctx(args.base_url, args.api_key, args.fake, report), args.only)
        return 1 if report.failed else 0

    run = Run(
        "constrained-fake" if args.fake else "constrained",
        budget_s=1800,
        fake=args.fake,
        fake_keys={"step_ms": 20, "eos_after": -1},
    )

    def body(run: Run, report: Report) -> None:
        run_checks(Ctx(run.base_url, run.api_key, run.fake, report, out=run.dir, run=run), args.only)

    return serverrun.run_script(run, body)


if __name__ == "__main__":
    sys.exit(main())
