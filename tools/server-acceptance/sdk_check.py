# SPDX-License-Identifier: Apache-2.0
"""The openai Python SDK against ttiom-server (003-SERVER/ACCEPTANCE spec § SDK script), and the curl examples.

    sdk_check.py [--fake] [--only NAME]          starts its own run (queue.max 1; HTTPS on 127.0.0.1:8443 for curl)
    sdk_check.py --base-url URL --api-key KEY [--only NAME]   a running server (no curl stage)

One PASS / FAIL / SKIP (fake) line per check; exit 0 only when none failed. The SDK keeps its default timeout and
retries, except `max_retries=0` for the 429 Request. With `--fake` the checks that depend on the model's content are
`SKIP (fake)`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx2
import openai
from openai import OpenAI

import serverrun
from serverrun import Report, Run

WEATHER_FN = {
    "name": "get_weather",
    "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
WEATHER_PROMPT = "What is the weather in Paris right now? Use the get_weather tool."
WEATHER_RESULT = '{"city": "Paris", "temperature_c": 18, "sky": "clear"}'
CHAT_MODE = {"thinking": {"type": "disabled"}}
CONTEXT = 131072
CONTEXT_MESSAGE = re.compile(
    rf"^This model's maximum context length is {CONTEXT} tokens\. However, your messages resulted in (\d+) tokens"
)
RESPONSE_KEYS = (
    "id object created_at completed_at status incomplete_details model previous_response_id instructions output error"
    " tools tool_choice truncation parallel_tool_calls text top_p presence_penalty frequency_penalty top_logprobs"
    " temperature reasoning max_output_tokens max_tool_calls metadata safety_identifier prompt_cache_key store"
    " background service_tier usage"
).split()


class TeeStream(httpx2.SyncByteStream):
    def __init__(self, inner: httpx2.SyncByteStream, sink: bytearray):
        self.inner, self.sink = inner, sink

    def __iter__(self):
        for chunk in self.inner:
            self.sink += chunk
            yield chunk

    def close(self) -> None:
        self.inner.close()


class TeeTransport(httpx2.HTTPTransport):
    """Keeps each response's raw bytes (the SDK hides `[DONE]`)."""

    def __init__(self) -> None:
        super().__init__()
        self.bodies: list[bytearray] = []

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        resp = super().handle_request(request)
        sink = bytearray()
        self.bodies.append(sink)
        return httpx2.Response(
            resp.status_code,
            headers=resp.headers,
            stream=TeeStream(resp.stream, sink),
            extensions=resp.extensions,
            request=request,
        )


@dataclass
class Ctx:
    base_url: str
    api_key: str
    fake: bool
    report: Report
    model: str = ""
    tee: TeeTransport = field(default_factory=TeeTransport)
    run: Run | None = None

    def __post_init__(self) -> None:
        self.client = OpenAI(
            base_url=self.base_url, api_key=self.api_key, http_client=openai.DefaultHttpxClient(transport=self.tee)
        )

    def health(self) -> dict[str, Any]:
        return serverrun.health(self.base_url.removesuffix("/").removesuffix("/v1")) or {}

    def tokens(self, n: int) -> int:
        """max_tokens: the device's, or a few with --fake (whose output is random bytes)."""
        return min(n, 48) if self.fake else n

    def content(self, name: str, ok: bool, detail: str = "") -> None:
        """A check of the model's content: SKIP (fake) under --fake."""
        if self.fake:
            self.report.skip_fake(name, detail)
        else:
            self.report.check(name, ok, detail)


def wait_for(pred: Callable[[], bool], timeout: float, step: float = 0.2) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


# -- basic -------------------------------------------------------------------------------------------------------
def check_chat(c: Ctx) -> None:
    r = c.client.chat.completions.create(
        model=c.model,
        messages=[{"role": "user", "content": "Name three prime numbers."}],
        max_tokens=c.tokens(64),
        extra_body=CHAT_MODE,
    )
    fin = r.choices[0].finish_reason
    c.report.check("chat", fin in ("stop", "length"), f"finish_reason {fin}, usage {r.usage.model_dump()}")


def check_chat_stream(c: Ctx) -> None:
    stream = c.client.chat.completions.create(
        model=c.model,
        messages=[{"role": "user", "content": "Name three prime numbers."}],
        max_tokens=c.tokens(64),
        stream=True,
        stream_options={"include_usage": True},
        extra_body=CHAT_MODE,
    )
    chunks = list(stream)
    raw = bytes(c.tee.bodies[-1]).decode(errors="replace")
    fins = [ch.choices[0].finish_reason for ch in chunks if ch.choices and ch.choices[0].finish_reason]
    last = chunks[-1] if chunks else None
    data = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
    ok = (
        len(fins) == 1
        and last is not None
        and last.choices == []
        and last.usage is not None
        and data[-1:] == ["[DONE]"]
        and json.loads(data[-2]).get("choices") == []
    )
    c.report.check("chat-stream", ok, f"{len(chunks)} chunks, finish {fins}, last data {data[-2:]!r}"[:400])


def check_responses(c: Ctx) -> None:
    raw = c.client.responses.with_raw_response.create(
        model=c.model, input="Name three prime numbers.", reasoning={"effort": "none"}, max_output_tokens=c.tokens(64)
    )
    body = raw.http_response.json()
    r = raw.parse()
    missing = [k for k in RESPONSE_KEYS if k not in body]
    ok = not missing and body["object"] == "response" and r.status in ("completed", "incomplete")
    c.report.check("responses", ok, f"status {r.status}, missing keys {missing}, usage {body.get('usage')}")


def check_responses_stream(c: Ctx) -> None:
    events = list(
        c.client.responses.create(
            model=c.model,
            input="Name three prime numbers.",
            reasoning={"effort": "none"},
            max_output_tokens=c.tokens(64),
            stream=True,
        )
    )
    seq = [e.sequence_number for e in events]
    ok = (
        bool(events)
        and all(a < b for a, b in zip(seq, seq[1:], strict=False))
        and events[-1].type in ("response.completed",)
    )
    if c.fake and events and events[-1].type == "response.incomplete":
        ok = all(a < b for a, b in zip(seq, seq[1:], strict=False))  # 48 random bytes may hit the token limit
    c.report.check("responses-stream", ok, f"{len(events)} events, seq {seq[:3]}…{seq[-2:]}, last {events[-1].type}")


# -- tools -------------------------------------------------------------------------------------------------------
def check_chat_tools(c: Ctx) -> None:
    tools = [{"type": "function", "function": WEATHER_FN}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": WEATHER_PROMPT}]
    r = c.client.chat.completions.create(
        model=c.model, messages=messages, tools=tools, max_tokens=c.tokens(256), extra_body=CHAT_MODE
    )
    choice = r.choices[0]
    calls = choice.message.tool_calls or []
    args: dict[str, Any] = {}
    if calls:
        try:
            args = json.loads(calls[0].function.arguments)
        except ValueError:
            args = {}
    c.content(
        "chat-tool-call",
        choice.finish_reason == "tool_calls" and bool(calls) and "city" in args,
        f"finish {choice.finish_reason}, calls {[k.model_dump() for k in calls]}",
    )
    if calls:
        call = calls[0].model_dump(exclude_none=True)
    else:
        call = {
            "id": "call_fake0000000000000000000",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    messages += [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": WEATHER_RESULT},
    ]
    r2 = c.client.chat.completions.create(
        model=c.model, messages=messages, tools=tools, max_tokens=c.tokens(128), extra_body=CHAT_MODE
    )
    text = r2.choices[0].message.content or ""
    if c.fake:
        c.report.check("chat-tool-result", True, "200")
    else:
        c.report.check("chat-tool-result", bool(text.strip()), f"200, text {text[:120]!r}")


def check_responses_tools(c: Ctx) -> None:
    tools = [{"type": "function", **WEATHER_FN}]
    raw = c.client.responses.with_raw_response.create(
        model=c.model, input=WEATHER_PROMPT, tools=tools, reasoning={"effort": "none"}, max_output_tokens=c.tokens(256)
    )
    body = raw.http_response.json()
    calls = [i for i in body["output"] if i["type"] == "function_call"]
    args: dict[str, Any] = {}
    if calls:
        try:
            args = json.loads(calls[0]["arguments"])
        except ValueError:
            args = {}
    c.content("responses-tool-call", bool(calls) and "city" in args, f"output {json.dumps(body['output'])[:300]}")
    if calls:
        items = [i for i in body["output"] if i["type"] in ("function_call", "message", "reasoning")]
        call_id = calls[0]["call_id"]
    else:
        call_id = "call_fake0000000000000000000"
        items = [{"type": "function_call", "call_id": call_id, "name": "get_weather", "arguments": '{"city": "Paris"}'}]
    follow = [
        {"role": "user", "content": WEATHER_PROMPT},
        *items,
        {"type": "function_call_output", "call_id": call_id, "output": WEATHER_RESULT},
    ]
    r2 = c.client.responses.create(
        model=c.model, input=follow, tools=tools, reasoning={"effort": "none"}, max_output_tokens=c.tokens(128)
    )
    if c.fake:
        c.report.check("responses-tool-result", True, f"200, status {r2.status}")
    else:
        c.report.check("responses-tool-result", bool(r2.output_text.strip()), f"200, text {r2.output_text[:120]!r}")


# -- reasoning ---------------------------------------------------------------------------------------------------
REASON_PROMPT = "What is 17 * 23? Answer with the number."


def check_chat_reasoning(c: Ctx) -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": REASON_PROMPT}]
    r = c.client.chat.completions.create(
        model=c.model, messages=messages, reasoning_effort="low", max_tokens=c.tokens(2048)
    )
    msg = r.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or (msg.model_extra or {}).get("reasoning_content") or ""
    c.content(
        "chat-reasoning",
        bool(reasoning.strip()),
        f"finish {r.choices[0].finish_reason}, reasoning {len(reasoning)} chars, content {msg.content!r}"[:300],
    )
    messages += [
        {"role": "assistant", "content": msg.content or "", "reasoning_content": reasoning},
        {"role": "user", "content": "And 18 * 23?"},
    ]
    r2 = c.client.chat.completions.create(
        model=c.model, messages=messages, reasoning_effort="low", max_tokens=c.tokens(256)
    )
    c.report.check("chat-reasoning-history", bool(r2.choices), f"200, finish {r2.choices[0].finish_reason}")


def check_responses_reasoning(c: Ctx) -> None:
    raw = c.client.responses.with_raw_response.create(
        model=c.model,
        input=REASON_PROMPT,
        reasoning={"effort": "low"},
        include=["reasoning.encrypted_content"],
        max_output_tokens=c.tokens(2048),
    )
    body = raw.http_response.json()
    items = [i for i in body["output"] if i["type"] == "reasoning"]
    detail = "no reasoning item"
    decoded_ok = False
    text = ""
    if items:
        item = items[0]
        text = "".join(p.get("text", "") for p in item.get("content", []))
        try:
            blob = base64.b64decode(item.get("encrypted_content", ""), validate=True)
            decoded_ok = blob[:1] == b"\0" and blob[1:].decode() == text
            detail = f"tag {blob[:1]!r}, {len(text)} chars of reasoning_text, decoded equal: {decoded_ok}"
        except ValueError as e:
            detail = f"encrypted_content does not decode: {e}"
    c.content("responses-reasoning", decoded_ok and bool(text.strip()), detail)
    if c.fake and items:
        c.report.check("responses-encrypted-content", decoded_ok, detail)
    follow = [{"role": "user", "content": REASON_PROMPT}, *body["output"], {"role": "user", "content": "And 18 * 23?"}]
    r2 = c.client.responses.create(
        model=c.model,
        input=follow,
        reasoning={"effort": "low"},
        include=["reasoning.encrypted_content"],
        max_output_tokens=c.tokens(256),
    )
    c.report.check("responses-reasoning-history", True, f"200, status {r2.status}")


# -- errors ------------------------------------------------------------------------------------------------------
def _context_case(c: Ctx, name: str, call: Callable[[str], Any]) -> None:
    words = 140_000
    for _ in range(3):
        prompt = " hello" * words
        try:
            call(prompt)
        except openai.BadRequestError as e:
            body = e.body if isinstance(e.body, dict) else {}
            m = CONTEXT_MESSAGE.match(body.get("message", ""))
            n = int(m.group(1)) if m else 0
            if m and n <= CONTEXT:
                words *= 2
                continue
            c.report.check(
                name,
                body.get("code") == "context_length_exceeded" and n > CONTEXT,
                f"400 {body.get('code')}, param {body.get('param')}, N {n}: {body.get('message', '')[:160]}",
            )
            return
        c.report.check(name, False, f"{len(prompt)} bytes were accepted")
        return
    c.report.check(name, False, "N stayed at or below the context")


def check_chat_context(c: Ctx) -> None:
    _context_case(
        c,
        "chat-context-length",
        lambda p: c.client.chat.completions.create(
            model=c.model, messages=[{"role": "user", "content": p}], max_tokens=1, extra_body=CHAT_MODE
        ),
    )


def check_responses_context(c: Ctx) -> None:
    _context_case(
        c,
        "responses-context-length",
        lambda p: c.client.responses.create(model=c.model, input=p, max_output_tokens=16, reasoning={"effort": "none"}),
    )


def check_model_not_found(c: Ctx) -> None:
    calls = {
        "chat": lambda: c.client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "Hi"}]),
        "responses": lambda: c.client.responses.create(model="gpt-4o", input="Hi"),
    }
    for api, call in calls.items():
        try:
            call()
            c.report.check(f"model-not-found-{api}", False, "200")
        except openai.NotFoundError as e:
            body = e.body if isinstance(e.body, dict) else {}
            c.report.check(
                f"model-not-found-{api}",
                body.get("code") == "model_not_found" and body.get("param") == "model",
                f"404 {body}",
            )


def check_429(c: Ctx) -> None:
    def open_stream() -> Any:
        return c.client.chat.completions.create(
            model=c.model,
            messages=[{"role": "user", "content": "Count from 1 to 1000, one number per line."}],
            max_tokens=4000 if c.fake else 1024,
            stream=True,
            extra_body=CHAT_MODE,
        )

    first = open_stream()
    second: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: second.update(stream=open_stream()), daemon=True)
    try:
        running = wait_for(lambda: c.health().get("running") == 1, 120)
        thread.start()
        queued = wait_for(lambda: c.health().get("queued") == 1, 60)
        c.report.check("429-two-open", running and queued, f"/health {c.health()}")
        once = c.client.with_options(max_retries=0)
        try:
            once.chat.completions.create(
                model=c.model, messages=[{"role": "user", "content": "Hi"}], max_tokens=8, extra_body=CHAT_MODE
            )
            c.report.check("429", False, "the third Request was not refused")
        except openai.RateLimitError as e:
            ra = e.response.headers.get("retry-after")
            body = e.body if isinstance(e.body, dict) else {}
            c.report.check(
                "429",
                ra is not None and body.get("code") == "rate_limit_exceeded",
                f"429 Retry-After {ra}, {body.get('code')}",
            )
    finally:
        first.close()
        thread.join(120)
        if "stream" in second:
            second["stream"].close()
    t0 = time.monotonic()
    idle = wait_for(lambda: (h := c.health()).get("running") == 0 and h.get("queued") == 0, 10)
    c.report.check("429-drained", idle, f"/health {c.health()} {time.monotonic() - t0:.1f} s after both closed")


# -- curl --------------------------------------------------------------------------------------------------------
def curl_examples() -> list[tuple[str, tuple[str, str] | None]]:
    """(command, (language, expected output) or None) of each docs/SERVER.md § curl example."""
    blocks = serverrun.code_blocks(serverrun.doc_section("### curl"))
    out: list[tuple[str, tuple[str, str] | None]] = []
    for i, (lang, body) in enumerate(blocks):
        if lang == "sh":
            nxt = blocks[i + 1] if i + 1 < len(blocks) and blocks[i + 1][0] != "sh" else None
            out.append((body.strip(), nxt))
    return out


def shape_diff(exp: Any, act: Any, path: str = "$", free: frozenset[str] = frozenset({"delta"})) -> list[str]:
    """Same keys and types; string values are free but for `object` and `type`; keys in `free` hold any object."""
    if isinstance(exp, dict):
        if not isinstance(act, dict):
            return [f"{path}: object expected, got {type(act).__name__}"]
        if path.rsplit(".", 1)[-1] in free:
            return []
        out = [f"{path}: missing {k}" for k in exp if k not in act]
        out += [f"{path}: extra {k}" for k in act if k not in exp]
        for k in exp:
            if k in act:
                out += shape_diff(exp[k], act[k], f"{path}.{k}", free)
                if k in ("object", "type") and isinstance(exp[k], str) and exp[k] != act[k]:
                    out.append(f"{path}.{k}: {exp[k]!r} expected, got {act[k]!r}")
        return out
    if isinstance(exp, list):
        if not isinstance(act, list):
            return [f"{path}: array expected"]
        if not exp:
            return [] if not act else [f"{path}: empty array expected"]
        return [d for i, a in enumerate(act) for d in shape_diff(exp[0], a, f"{path}[{i}]", free)]
    if exp is None:
        return [] if act is None else [f"{path}: null expected, got {act!r}"]
    if isinstance(exp, bool) or isinstance(act, bool):
        return [] if type(exp) is type(act) else [f"{path}: {type(exp).__name__} expected"]
    if isinstance(exp, (int, float)):
        return [] if isinstance(act, (int, float)) else [f"{path}: number expected, got {act!r}"]
    return [] if isinstance(act, str) else [f"{path}: string expected, got {act!r}"]


def sse_blocks(text: str) -> list[dict[str, str]]:
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        ev: dict[str, str] = {}
        for line in block.splitlines():
            if line.startswith("event: "):
                ev["event"] = line[7:]
            elif line.startswith("data: "):
                ev["data"] = line[6:]
            elif line.strip() == "…":
                ev.setdefault("wild", "1")
        if ev:
            out.append(ev)
    return out


def sse_diff(expected: str, actual: str) -> list[str]:
    exp, act = sse_blocks(expected), [b for b in sse_blocks(actual) if "data" in b or "event" in b]
    out, j = [], 0
    for i, e in enumerate(exp):
        if "event" not in e and "data" not in e:
            continue
        try:
            want = json.loads(e["data"]) if "data" in e else None
        except ValueError:
            want = None
        while j < len(act):
            a = act[j]
            j += 1
            if "event" in e and a.get("event") != e["event"]:
                continue
            if want is None or (e.get("data") == a.get("data")):
                break
            try:
                got = json.loads(a.get("data", ""))
            except ValueError:
                continue
            if not shape_diff(want, got):
                break
        else:
            out.append(f"expected block {i} ({e.get('event') or e.get('data', '')[:60]}) not found in order")
            break
    if exp and act and exp[-1].get("data") == "[DONE]" and act[-1].get("data") != "[DONE]":
        out.append("the stream does not end with [DONE]")
    return out


def check_curl(c: Ctx) -> None:
    run = c.run
    assert run is not None
    version = subprocess.run(["curl", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    run.say(f"curl: {version}")
    env = dict(os.environ, TTIOM_API_KEY=run.api_key)
    for n, (cmd, result) in enumerate(curl_examples(), 1):
        expected = int(re.search(r"#\s*(\d{3})", cmd).group(1))
        before = len(run.access_lines())
        p = subprocess.run(["bash", "-c", cmd], cwd=run.dir, env=env, capture_output=True, text=True, timeout=600)
        (run.dir / f"curl-{n}.out").write_text(p.stdout)
        wait_for(lambda b=before: len(run.access_lines()) > b, 5)
        new = run.access_lines()[before:]
        statuses = [a["status"] for a in new]
        diffs: list[str] = []
        if result is not None:
            lang, want = result
            if lang == "json":
                try:
                    diffs = shape_diff(json.loads(want), json.loads(p.stdout))
                except ValueError as e:
                    diffs = [f"not JSON: {e}: {p.stdout[:200]!r}"]
            else:
                diffs = sse_diff(want, p.stdout)
        first = cmd.splitlines()[0][:90]
        if c.fake and diffs and "event: response.incomplete" in p.stdout:
            c.report.skip_fake(f"curl-{n}", f"{first} -> access {statuses}: 64 random bytes end incomplete")
            continue
        c.report.check(
            f"curl-{n}",
            p.returncode == 0 and statuses == [expected] and not diffs,
            f"{first} -> exit {p.returncode}, access {statuses} (doc {expected}),"
            f" {[a.get('scheme') for a in new]}, shape {diffs or 'as documented'}"[:600],
        )


CHECKS: dict[str, Callable[[Ctx], None]] = {
    "chat": check_chat,
    "chat-stream": check_chat_stream,
    "responses": check_responses,
    "responses-stream": check_responses_stream,
    "chat-tools": check_chat_tools,
    "responses-tools": check_responses_tools,
    "chat-reasoning": check_chat_reasoning,
    "responses-reasoning": check_responses_reasoning,
    "chat-context-length": check_chat_context,
    "responses-context-length": check_responses_context,
    "model-not-found": check_model_not_found,
    "429": check_429,
    "curl": check_curl,
}


def run_checks(c: Ctx, only: str | None) -> None:
    c.model = c.client.models.list().data[0].id
    c.report.say(f"sdk_check: openai {openai.__version__}, model {c.model}")
    for name, fn in CHECKS.items():
        if (only and name != only) or (name == "curl" and c.run is None):
            continue
        try:
            fn(c)
        except Exception as e:  # noqa: BLE001 - one failed check must not stop the others
            c.report.check(name, False, f"{type(e).__name__}: {e}"[:400])


def make_tls_pair(run: Run) -> None:
    cmd = next(
        body
        for lang, body in serverrun.code_blocks(serverrun.doc_section("## TLS and API keys"))
        if lang == "sh" and "openssl" in body
    )
    subprocess.run(["bash", "-c", cmd.strip()], cwd=run.dir, check=True, capture_output=True)
    run.extra.update(
        {
            "listen.https": "127.0.0.1:8443",
            "tls.cert": str(run.dir / "server.crt"),
            "tls.key": str(run.dir / "server.key"),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--only", choices=list(CHECKS))
    parser.add_argument("--base-url")
    parser.add_argument("--api-key", default=os.environ.get("TTIOM_API_KEY", "none"))
    args = parser.parse_args()
    if args.base_url:
        report = Report()
        run_checks(Ctx(args.base_url, args.api_key, args.fake, report), args.only)
        return 1 if report.failed else 0

    run = Run(
        "sdk-fake" if args.fake else "sdk",
        extra={"queue.max": 1},
        budget_s=1800,
        fake=args.fake,
        fake_keys={"step_ms": 20, "eos_after": -1},
    )
    if args.only in (None, "curl"):
        make_tls_pair(run)

    def body(run: Run, report: Report) -> None:
        run_checks(Ctx(run.base_url, run.api_key, run.fake, report, run=run), args.only)

    return serverrun.run_script(run, body)


if __name__ == "__main__":
    sys.exit(main())
