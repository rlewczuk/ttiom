# SPDX-License-Identifier: Apache-2.0
"""The log analysis of 006-CACHE/E2E (its spec § Measures): pure functions from one run's records to the per-Request
table and the criterion figures, and the `report.md` / `summary.json` writers.

A run dir (tools/server-acceptance/cache_e2e.py) holds `server.log` (log.traffic all, log.cache all), `events.jsonl`
(the driver's prompt windows, pause, restart, compact, fork), `cache-gets.jsonl` (the watcher's GET of each Request's
Entry and of `/v1/ttiom/cache` right after its `cache` line), `ssd-blocks.txt` (the SSD Tier's Block file names at the
end) and `harness.json`.

- Requests: `access` ⋈ `cache` by engine id; the body from the `traffic` exchange (agent_task.exchanges).
- Class: `main` (system prompt and tools equal the first Request's; a system-prompt-only difference with a
  `system_edited` break still counts), `side` (anything else; `/v1/responses/compact` always), `fork` (a `main` in a
  fork prompt), and the first `main` after a pause, restart or compaction: `post-pause`, `post-restart`,
  `post-compaction` (also a `main` whose break is `history_compacted` with under half its prompt cached).
- Hit ratio: Σ cached / Σ prompt over the `main`, `post-pause` and `post-restart` Requests after the first one.
- Recomputed = matched − cached; its cause: the Request's `cache_break`, else the previous Request's (same Entry)
  `render_mismatch`, else an odd cut (one token at an odd match below the previous Request's end of generation where
  the Entry lists no point: the point rule's), else a Restore Point missing from or evicted out of the Entry (the
  GETs), else `unknown`. A failed GET is no evidence: after the previous Request it makes the Request `unknown`, after
  the Request itself it rules out `point_evicted`. Each cause carries `usual_side`, a hint from the cause's name only
  (`harness`, `ttiom` or `inherent`): a harness-named break can still have a ttiom cause, which the reader attributes.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import agent_task

BLOCK_TOKENS = 512
GEN_PATHS = ("/v1/chat/completions", "/v1/responses", "/v1/responses/compact")
COUNTED = ("main", "post-pause", "post-restart")
HIT_RATIO_MIN = 0.90
PAUSE_MIN_S = 7200
COMPACTED_MAX_SHARE = 0.5
# the break causes usually in the harness's request (a setting may avoid them): the `usual_side` hint only, as a
# server fix can remove one too (006-CACHE/RESPONSES-EMPTY-REASONING's `reasoning_changed`)
HARNESS_CAUSES = {
    "tools_added",
    "tools_removed",
    "tools_reordered",
    "tools_edited",
    "system_edited",
    "reasoning_dropped",
    "reasoning_changed",
    "tool_args_reserialized",
    "tool_result_edited",
    "instruction_moved",
    "history_compacted",
    "message_inserted",
    "message_removed",
    "side_request",
}
# the break causes no setting or server fix avoids (the tokenizer's merge across a message join)
INHERENT_CAUSES = {"token_merge"}


@dataclass
class Request:
    n: int
    id: str | None
    path: str
    t: float  # arrival (the traffic `in` line)
    t_end: float | None  # the access line
    status: int | None
    entry: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    matched_tokens: int = 0
    recomputed_tokens: int = 0
    cache_tier: str | None = None
    restore_ms: float | None = None
    signature: tuple[str, str, str] = ("", "", "")
    prompt: str | None = None
    cls: str = "side"
    break_: dict[str, Any] | None = None
    cause: dict[str, Any] | None = None

    @property
    def end_position(self) -> int:
        """The end-of-generation position F: prompt + completion − 1 (the last sampled token is never fed)."""
        return self.prompt_tokens + self.completion_tokens - 1


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return agent_task.read_log(path)


def _leading_system(items: Any) -> list[Any]:
    out = []
    for m in items if isinstance(items, list) else []:
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            out.append(m)
        else:
            break
    return out


def signature(path: str, body: dict[str, Any] | None) -> tuple[str, str, str]:
    """(path kind, system prompt, tools) as canonical JSON: Chat's leading system/developer messages, Responses'
    `instructions`, else its leading system/developer items."""
    body = body or {}
    if path.startswith("/v1/responses"):
        system = body.get("instructions")
        if system is None:
            system = _leading_system(body.get("input"))
        kind = "responses"
    else:
        system = _leading_system(body.get("messages"))
        kind = "chat"
    return kind, json.dumps(system, sort_keys=True), json.dumps(body.get("tools"), sort_keys=True)


def requests(lines: list[dict[str, Any]]) -> list[Request]:
    """The generate Requests in arrival order, with their `access`, `cache` and `cache_break` data."""
    cache = {c["id"]: c for c in lines if c.get("type") == "cache" and c.get("id")}
    breaks = {c["id"]: c for c in lines if c.get("type") == "cache_break" and c.get("id")}
    out = []
    for ex in agent_task.exchanges(lines):
        if ex.method != "POST" or ex.path.split("?")[0] not in GEN_PATHS:
            continue
        acc = ex.access or {}
        rid = acc.get("id")
        c = cache.get(rid, {}) if rid else {}
        cached = acc.get("cached_tokens") or c.get("cached_tokens") or 0
        matched = c.get("matched_tokens", cached) or 0
        recomputed = c.get("recomputed_tokens", matched - cached)
        out.append(
            Request(
                n=len(out) + 1,
                id=rid,
                path=ex.path.split("?")[0],
                t=ex.t,
                t_end=acc.get("t"),
                status=acc.get("status"),
                entry=c.get("entry"),
                prompt_tokens=acc.get("prompt_tokens") or c.get("prompt_tokens") or 0,
                completion_tokens=acc.get("completion_tokens") or 0,
                cached_tokens=cached,
                matched_tokens=matched,
                recomputed_tokens=recomputed or 0,
                cache_tier=acc.get("cache_tier") or c.get("tier"),
                restore_ms=acc.get("restore_ms") if acc.get("restore_ms") is not None else c.get("restore_ms"),
                signature=signature(ex.path, ex.json_body()),
                break_=breaks.get(rid) if rid else None,
            )
        )
    return out


def windows(events: list[dict[str, Any]], start: str, end: str, key: str | None = None) -> list[tuple]:
    """[(t0, t1, label)] of the start/end event pairs (an end missing: open to the last event)."""
    out, open_ = [], {}
    for e in events:
        label = e.get(key) if key else e["event"].rsplit("_", 1)[0]
        if e["event"] == start:
            open_[label] = e["t"]
        elif e["event"] == end and label in open_:
            out.append((open_.pop(label), e["t"], label))
    last = max((e["t"] for e in events), default=0.0)
    out.extend((t0, max(last, t0) + 1e9, label) for label, t0 in open_.items())
    return sorted(out)


def assign_prompts(reqs: list[Request], events: list[dict[str, Any]]) -> None:
    """Each Request's prompt: the compaction window (forced or automatic; an automatic one lies inside a prompt's) or
    else the prompt window its arrival lies in."""
    spans = [(t0, t1, "compact") for t0, t1, _ in windows(events, "compact_start", "compact_end")]
    spans += [(t0, t1, "compact") for t0, t1, _ in windows(events, "compaction_auto_start", "compaction_auto_end")]
    spans += windows(events, "prompt_start", "prompt_end", "prompt")
    for r in reqs:
        for t0, t1, label in spans:
            if t0 <= r.t <= t1:
                r.prompt = label
                break


def is_fork_prompt(label: str | None) -> bool:
    return bool(label) and re.fullmatch(r"f\d+", label) is not None


def classify(reqs: list[Request], events: list[dict[str, Any]]) -> None:
    ref = next((r for r in reqs if not r.path.endswith("/compact")), None)
    for r in reqs:
        if ref is None or r.path.endswith("/compact"):
            r.cls = "side"
        elif r.signature == ref.signature:
            r.cls = "main"
        elif (
            r.signature[0] == ref.signature[0]
            and r.signature[2] == ref.signature[2]
            and (r.break_ or {}).get("cause") == "system_edited"
        ):
            r.cls = "main"
        else:
            r.cls = "side"
        if r.cls == "main" and is_fork_prompt(r.prompt):
            r.cls = "fork"
    marks = []
    for e in events:
        if e["event"] == "pause_end":
            marks.append((e["t"], "post-pause"))
        elif e["event"] == "restart_end":
            marks.append((e["t"], "post-restart"))
        elif e["event"] in ("compact_end", "compaction_auto_end"):
            marks.append((e["t"], "post-compaction"))
    for t, cls in sorted(marks):
        first = next((r for r in reqs if r.t >= t and r.cls in ("main", "fork")), None)
        if first is not None:
            first.cls = cls
    for r in reqs:  # a compaction no event marks (opencode's): most of the history gone
        if (
            r.cls == "main"
            and (r.break_ or {}).get("cause") == "history_compacted"
            and r.cached_tokens < COMPACTED_MAX_SHARE * r.prompt_tokens
        ):
            r.cls = "post-compaction"


def counted(reqs: list[Request]) -> list[Request]:
    first = next((r for r in reqs if r.cls in COUNTED), None)
    return [r for r in reqs if r.cls in COUNTED and r is not first]


def ratio(reqs: list[Request]) -> dict[str, Any]:
    prompt = sum(r.prompt_tokens for r in reqs)
    cached = sum(r.cached_tokens for r in reqs)
    return {"requests": len(reqs), "prompt": prompt, "cached": cached, "ratio": cached / prompt if prompt else None}


def _points(get: dict[str, Any] | None) -> set[int]:
    return {p["position"] for p in (get or {}).get("points") or [] if "position" in p}


def usual_side(cause: str | None) -> str:
    """The `usual_side` hint of a `cache_break` cause (docs/SERVER.md § Logs, `cache_break`)."""
    if cause in HARNESS_CAUSES:
        return "harness"
    return "inherent" if cause in INHERENT_CAUSES else "ttiom"


def _failed(get: dict[str, Any] | None) -> bool:
    """A Watcher GET that saw nothing: a connection error (None) or an HTTP error."""
    return get is None or "http_status" in get


def find_causes(reqs: list[Request], lines: list[dict[str, Any]], gets: list[dict[str, Any]]) -> None:
    """The cause of each Request with recomputed > 0, in spec order (§ Measures)."""
    mismatch = {m["id"]: m for m in lines if m.get("type") == "render_mismatch" and m.get("id")}
    entry_after = {}
    for g in gets:
        if g.get("id") and g.get("entry"):
            entry_after[g["id"]] = (g.get("entries") or {}).get(g["entry"])
    prev_by_entry: dict[str, Request] = {}
    for r in reqs:
        prev = prev_by_entry.get(r.entry) if r.entry else None
        if r.entry:
            prev_by_entry[r.entry] = r
        if r.recomputed_tokens <= 0:
            continue
        b = r.break_
        if b:
            r.cause = {
                "rank": 1,
                "cause": f"break:{b.get('kind')}:{b.get('cause')}",
                "point": b.get("point"),
                "usual_side": usual_side(b.get("cause")),
            }
            continue
        if prev is not None and prev.id in mismatch:
            m = mismatch[prev.id]
            r.cause = {
                "rank": 2,
                "cause": f"render_mismatch:{m.get('cause')}",
                "position": m.get("position"),
                "usual_side": "ttiom",
            }
            continue
        if prev is not None and prev.id in entry_after and _failed(entry_after[prev.id]):
            # a failed GET is no evidence of the Entry's points: neither the odd cut nor the point checks
            r.cause = {"rank": 4, "cause": "unknown", "usual_side": "ttiom"}
            continue
        before = _points(entry_after.get(prev.id)) if prev is not None and prev.id in entry_after else None
        if (
            prev is not None
            and r.matched_tokens % 2 == 1
            and r.cached_tokens == r.matched_tokens - 1
            and r.matched_tokens < prev.end_position
            and r.matched_tokens not in (before or set())
        ):
            # a cut at an odd position restores from the even one below it (an odd point is read only at the
            # Session's own position): one token, by the point rule. Not at the end of generation, a point at any
            # parity, and not at a point the Entry lists.
            r.cause = {"rank": 3, "cause": "odd_cut", "position": r.cached_tokens, "usual_side": "inherent"}
            continue
        if before is not None:
            after = _points(entry_after.get(r.id)) if r.id in entry_after else before
            wanted = [p for p in before if r.cached_tokens < p <= r.matched_tokens]
            if r.matched_tokens >= prev.end_position and prev.end_position not in before:
                r.cause = {"rank": 3, "cause": "point_missing", "position": prev.end_position, "usual_side": "ttiom"}
                continue
            gone = [] if r.id in entry_after and _failed(entry_after[r.id]) else [p for p in wanted if p not in after]
            if gone:
                r.cause = {"rank": 3, "cause": "point_evicted", "position": max(gone), "usual_side": "ttiom"}
                continue
        r.cause = {"rank": 4, "cause": "unknown", "usual_side": "ttiom"}


def point_at(d: int, h: int, f: int, points: set[int]) -> int:
    """The position a `render_mismatch` at D is served from (docs/ENGINE-JSONL.md, `cache.check_render`): H for
    D = H, the end of generation F for D ≥ F, else D, made even (D − 1) when odd and not a point the Entry lists."""
    if d == h:
        return h
    if d >= f:
        return f
    return d - 1 if d % 2 and d not in points else d


def fork_expectation(
    reqs: list[Request], parent_prompt: str, lines: list[dict[str, Any]], gets: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """P: the end-of-generation position of the parent prompt's last `main` Request; with a `render_mismatch` for it,
    the position its D is served from (`point_at`, with the points of the GET after the parent)."""
    parent = None
    for r in reqs:
        if r.prompt == parent_prompt and r.cls in COUNTED + ("post-compaction",):
            parent = r
    if parent is None:
        return {"parent": None, "P": None}
    out = {"parent": parent.n, "parent_id": parent.id, "P": parent.end_position, "from": "end_of_generation"}
    for m in lines:
        if m.get("type") == "render_mismatch" and m.get("id") == parent.id and m.get("position") is not None:
            d = m["position"]
            get = next((g for g in gets or [] if g.get("id") == parent.id and g.get("entry")), None)
            points = _points(((get or {}).get("entries") or {}).get(get["entry"])) if get else set()
            p = point_at(d, parent.prompt_tokens, parent.end_position, points)
            out.update({"P": p, "from": "render_mismatch", "D": d})
    return out


def block_size(names: list[str]) -> int | None:
    """The Cache Block's payload bytes from the SSD Tier's `<key>-<position>-<payload_bytes>.blk` names; None when
    none or when they differ."""
    sizes = {int(m.group(1)) for n in names if (m := re.search(r"-(\d+)\.blk$", n))}
    return sizes.pop() if len(sizes) == 1 else None


def store_total(stats: dict[str, Any] | None) -> int | None:
    tiers = (stats or {}).get("tiers")
    if not tiers:
        return None
    return sum((tiers.get(t) or {}).get("used_bytes", 0) for t in ("host", "ssd"))


def fork_checks(
    fork_first: Request | None,
    P: int | None,
    before_stats: dict[str, Any] | None,
    after: dict[str, Any] | None,
    bsize: int | None,
) -> dict[str, Any]:
    """The three fork criteria. `after`: the watcher's record at the fork's first Request (stats and its Entry)."""
    out: dict[str, Any] = {"P": P, "block_bytes": bsize}
    if fork_first is None or P is None:
        out["error"] = "no fork Request or no P"
        return out
    out["cached_tokens"] = fork_first.cached_tokens
    out["cached_ok"] = fork_first.cached_tokens >= P
    entry = ((after or {}).get("entries") or {}).get(fork_first.entry) if fork_first.entry else None
    if entry is None or bsize is None:
        out["error"] = "no fork Entry GET" if entry is None else "no single Cache Block size"
        return out
    shared, exclusive = entry["bytes"]["shared"], entry["bytes"]["exclusive"]
    want = (P // BLOCK_TOKENS) * bsize
    out.update({"shared_bytes": shared, "exclusive_bytes": exclusive, "shared_min": want, "shared_ok": shared >= want})
    t0, t1 = store_total(before_stats), store_total((after or {}).get("stats"))
    if t0 is None or t1 is None:
        out["error"] = "no store stats before or after"
        return out
    growth = t1 - t0
    out.update(
        {
            "total_before": t0,
            "total_after": t1,
            "growth": growth,
            "growth_max": exclusive + bsize,
            "growth_ok": growth <= exclusive + bsize,
        }
    )
    return out


def gap_check(reqs: list[Request], events: list[dict[str, Any]], start: str, cls: str) -> dict[str, Any] | None:
    """Pause or restart: the last `main`-like Request before the event and the first after (`cls`), its cached tokens
    against 0.90 × (prev prompt + completion), and the gap from prev's end to its arrival."""
    t = next((e["t"] for e in events if e["event"] == start), None)
    if t is None:
        return None
    prev = None
    for r in reqs:
        if r.t < t and r.cls in COUNTED + ("post-compaction",):
            prev = r
    post = next((r for r in reqs if r.cls == cls), None)
    out: dict[str, Any] = {"prev": prev and prev.n, "post": post and post.n}
    if prev is None or post is None:
        out["error"] = "no Request before or after"
        return out
    need = HIT_RATIO_MIN * (prev.prompt_tokens + prev.completion_tokens)
    out.update(
        {
            "cached_tokens": post.cached_tokens,
            "cached_min": need,
            "cached_ok": post.cached_tokens >= need,
            "gap_s": post.t - (prev.t_end or prev.t),
            "tier": post.cache_tier,
            "restore_ms": post.restore_ms,
        }
    )
    return out


def analyze(
    lines: list[dict[str, Any]],
    events: list[dict[str, Any]],
    gets: list[dict[str, Any]],
    block_names: list[str],
) -> dict[str, Any]:
    reqs = requests(lines)
    assign_prompts(reqs, events)
    classify(reqs, events)
    find_causes(reqs, lines, gets)
    hit = ratio(counted(reqs))
    out: dict[str, Any] = {
        "requests": [asdict(r) | {"break": r.break_} for r in reqs],
        "hit_ratio": hit | {"ok": hit["ratio"] is not None and hit["ratio"] >= HIT_RATIO_MIN},
        "ratios": {c: ratio([r for r in reqs if r.cls == c]) for c in ("post-compaction", "side", "fork")},
        "recomputed": {
            "sum": sum(r.recomputed_tokens for r in reqs),
            "requests": [
                {"n": r.n, "id": r.id, "recomputed": r.recomputed_tokens, "cause": r.cause}
                for r in reqs
                if r.recomputed_tokens > 0
            ],
        },
        "block_bytes": block_size(block_names),
    }
    pause = gap_check(reqs, events, "pause_start", "post-pause")
    if pause is not None:
        pause["gap_ok"] = pause.get("gap_s", 0) >= PAUSE_MIN_S
        out["pause"] = pause
    restart = gap_check(reqs, events, "restart_start", "post-restart")
    if restart is not None:
        out["restart"] = restart
    fork = next((e for e in events if e["event"] == "fork"), None)
    if fork is not None:
        expect = fork_expectation(reqs, fork["parent_prompt"], lines, gets)
        first = next((r for r in reqs if r.cls == "fork" or (is_fork_prompt(r.prompt) and r.cls != "side")), None)
        before = next((e.get("stats") for e in events if e["event"] == "fork_before"), None)
        after = next((g for g in gets if first is not None and g.get("id") == first.id), None)
        out["fork"] = expect | {"first": first and first.n, "entry": first and first.entry}
        out["fork"] |= fork_checks(first, expect["P"], before, after, out["block_bytes"])
    out["compaction"] = [
        {k: r_[k] for k in ("n", "id", "path", "prompt", "cls", "prompt_tokens", "cached_tokens", "break")}
        for r_ in out["requests"]
        if r_["cls"] == "post-compaction" or r_["prompt"] == "compact" or r_["path"].endswith("/compact")
    ]
    out["compaction_events"] = [e for e in events if "compact" in e["event"]]
    return out


# -- the writers ---------------------------------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.4f}" if v < 10 else f"{v:.0f}"
    return str(v)


def _verdict(ok: Any) -> str:
    return "PASS" if ok is True else "FAIL" if ok is False else "n/a"


def render_report(result: dict[str, Any], meta: dict[str, Any]) -> str:
    out = [f"# Cache E2E report: {meta.get('name')}", ""]
    for k in (
        "run_dir",
        "fake",
        "commit",
        "tt_metal",
        "harness_version",
        "budget_s",
        "budget_used_s",
        "engine_write_bytes",
        "parts",
    ):
        if k in meta:
            out.append(f"- {k}: {_fmt(meta[k]) if not isinstance(meta[k], (list, dict)) else json.dumps(meta[k])}")
    h = result["hit_ratio"]
    out += ["", "## Criteria", ""]
    out.append(
        f"- **Hit ratio** {_fmt(h['ratio'])} ({h['cached']} / {h['prompt']} over {h['requests']} counted "
        f"Requests): {_verdict(h['ok'])}"
    )
    for c, r in result["ratios"].items():
        out.append(f"- {c}: {_fmt(r['ratio'])} ({r['cached']} / {r['prompt']}, {r['requests']} Requests)")
    rc = result["recomputed"]
    out.append(f"- **Recomputed** Σ {rc['sum']} tokens over {len(rc['requests'])} Requests")
    for x in rc["requests"]:
        out.append(f"  - #{x['n']} `{x['id']}`: {x['recomputed']}, cause {json.dumps(x['cause'])}")
    for key, name in (("pause", "2-hour pause"), ("restart", "Engine restart")):
        if key in result:
            p = result[key]
            ok = p.get("cached_ok") and p.get("gap_ok", True)
            out.append(f"- **{name}**: {_verdict(ok if 'error' not in p else False)} {json.dumps(p)}")
    if "fork" in result:
        f = result["fork"]
        oks = [f.get(k) for k in ("cached_ok", "shared_ok", "growth_ok")]
        ok = all(o is True for o in oks) if "error" not in f else False
        out.append(f"- **Fork**: {_verdict(ok)} {json.dumps(f)}")
    out.append(
        f"- **Compaction**: {len(result['compaction'])} Requests, events "
        f"{json.dumps([e['event'] for e in result['compaction_events']])}"
    )
    for c in result["compaction"]:
        b = c.get("break") or {}
        out.append(
            f"  - #{c['n']} {c['cls']} {c['path']} prompt {c['prompt_tokens']} cached {c['cached_tokens']} "
            f"break {b.get('kind')}:{b.get('cause')}"
        )
    out += ["", "## Requests", ""]
    cols = [
        "n",
        "t",
        "prompt",
        "cls",
        "path",
        "id",
        "entry",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "matched_tokens",
        "recomputed_tokens",
        "cache_tier",
        "restore_ms",
        "break",
        "cause",
    ]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join([":--"] * len(cols)) + "|")
    t0 = result["requests"][0]["t"] if result["requests"] else 0
    for r in result["requests"]:
        row = dict(r)
        row["t"] = f"{r['t'] - t0:.1f}"
        row["break"] = f"{r['break'].get('kind')}:{r['break'].get('cause')}" if r["break"] else ""
        row["cause"] = (r["cause"] or {}).get("cause", "")
        row["path"] = r["path"].removeprefix("/v1/")
        out.append("| " + " | ".join(_fmt(row.get(c)) for c in cols) + " |")
    return "\n".join(out) + "\n"


def report(run_dir: Path) -> dict[str, Any]:
    """Read a run dir and write `report.md`, and the result as the `cache` key of its `summary.json` (serverrun's
    summary of the run; the rest of it is kept, so `report` can be re-run)."""
    lines = read_jsonl(run_dir / "server.log")
    events = read_jsonl(run_dir / "events.jsonl")
    gets = read_jsonl(run_dir / "cache-gets.jsonl")
    blocks_file = run_dir / "ssd-blocks.txt"
    names = blocks_file.read_text().split() if blocks_file.exists() else []
    result = analyze(lines, events, gets, names)
    meta: dict[str, Any] = {"name": run_dir.name, "run_dir": str(run_dir)}
    run_summary = run_dir / "summary.json"
    s: dict[str, Any] = {}
    if run_summary.exists():
        s = json.loads(run_summary.read_text())
        meta |= {k: s.get(k) for k in ("fake", "budget_s", "budget_used_s", "engine_write_bytes")}
        meta["commit"] = ((s.get("state") or {}).get("git") or {}).get("commit")
    harness = run_dir / "harness.json"
    if harness.exists():
        h = json.loads(harness.read_text())
        meta["harness_version"] = (h.get("version") or {}).get("stdout")
        meta["parts"] = h.get("parts_run")
        meta["tt_metal"] = h.get("tt_metal")
    result["meta"] = meta
    (run_dir / "report.md").write_text(render_report(result, meta))
    s["cache"] = result
    run_summary.write_text(json.dumps(s, indent=2, default=str) + "\n")
    return result
