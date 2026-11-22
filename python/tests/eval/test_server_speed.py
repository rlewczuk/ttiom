# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval server-speed: the figures and the criterion on hand-made timestamps, then one --fake run against
build/ttiom-server and build/ttiom --fake-backend."""

import json

import pytest

from ttiom.client import Token
from ttiom.eval import cli
from ttiom.eval.server_speed import criterion, d_figures, s_figures, sse_events

from .conftest import ENGINE, ROOT

SERVER = ROOT / "build" / "ttiom-server"


def _chunk(content=None, finish=None, usage=None, choices=True) -> dict:
    """A chat.completion.chunk: one choice with this content delta and finish_reason, or none (choices False)."""
    chunk = {"object": "chat.completion.chunk", "usage": usage}
    if choices:
        delta = {} if content is None else {"content": content}
        chunk["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
    else:
        chunk["choices"] = []
    return chunk


def _usage(prompt, completion) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def _s_stream(t_first: float, t_end: float, completion: int = 257, finish: str = "length", prompt: int = 990):
    """A stream sent at 10.0: two keep-alive usage chunks, an empty first delta, content from t_first, the
    finish_reason chunk at t_end, the usage chunk and [DONE] after it."""
    keep = _usage(prompt, 0)
    events = [(10.5, _chunk(usage=keep, choices=False)), (11.0, _chunk(usage=keep, choices=False))]
    events.append((t_first - 0.01, _chunk(content="")))
    step = (t_end - t_first) / completion
    events += [(t_first + i * step, _chunk(content="x")) for i in range(completion - 1)]
    events.append((t_end, _chunk(finish=finish)))
    events.append((t_end + 0.001, _chunk(usage=_usage(prompt, completion), choices=False)))
    events.append((t_end + 0.002, "[DONE]"))
    return events


def test_sse_events_parses_data_lines_only():
    lines = [
        (1.0, b": keep-alive\n"),
        (1.0, b"\n"),
        (2.0, b'data: {"a": 1}\n'),
        (2.0, b"\n"),
        (3.0, b"data: [DONE]\n"),
    ]
    assert list(sse_events(lines)) == [(2.0, {"a": 1}), (3.0, "[DONE]")]


def test_s_figures_ttft_from_first_content_and_decode_rate():
    # 257 completion tokens; content from 12.5 to 22.5: 256 tokens in 10 s after the first.
    f = s_figures(10.0, _s_stream(12.5, 22.5))
    assert f["ttft_ms"] == pytest.approx(2500.0)
    assert f["decode_tok_s"] == pytest.approx(25.6)
    assert (f["prompt_tokens"], f["completion_tokens"], f["finish_reason"], f["counted"]) == (990, 257, "length", True)


def test_s_figures_runs_that_do_not_count():
    stopped = s_figures(10.0, _s_stream(12.5, 22.5, finish="stop", completion=256))
    assert stopped["counted"] is False and stopped["completion_tokens"] == 256
    short = s_figures(10.0, _s_stream(12.5, 22.5, completion=200))
    assert short["counted"] is False and short["finish_reason"] == "length"


def test_d_figures_skip_special_and_empty_first_tokens():
    # sent at 5.0: an empty token at 5.5, a special one at 5.6, then 255 plain tokens from 6.0 on, the final at 11.0.
    tokens = [(5.5, Token(1, "", 1.0)), (5.6, Token(2, "<x>", 1.0, True))]
    tokens += [(6.0 + i * 0.02, Token(3, "a", 1.0)) for i in range(255)]
    final = {"finish_reason": "length", "prompt_tokens": 990, "completion_tokens": 257, "timings": {"prefill_ms": 1.0}}
    f = d_figures(5.0, tokens, 11.0, final)
    assert f["ttft_ms"] == pytest.approx(1000.0)
    assert f["decode_tok_s"] == pytest.approx(256 / 5.0)
    assert f["counted"] is True and f["timings"] == {"prefill_ms": 1.0}


def _runs(values: list[tuple[float, float]], counted: bool = True) -> list[dict]:
    return [{"ttft_ms": t, "decode_tok_s": d, "counted": counted} for t, d in values]


def test_criterion_pooled_medians_and_boundaries():
    # Pooled over two phases each: S decode median 98 (= 0.98 x 100), TTFT median 500 vs 300 with count median 100.
    s = [_runs([(400, 97), (500, 98)]), _runs([(500, 98), (900, 99)])]
    d = [_runs([(300, 100), (300, 100)]), _runs([(200, 101), (400, 99)])]
    c = criterion([*s[0], *s[1]], [*d[0], *d[1]], [90, 100, 100, 110])
    assert c["decode"]["server"] == 98 and c["decode"]["direct"] == 100 and c["decode"]["pass"] is True
    assert c["ttft"]["server"] == 500 and c["ttft"]["direct"] == 300 and c["ttft"]["limit"] == 200
    assert c["ttft"]["overhead"] == 200 and c["ttft"]["pass"] is True
    assert [line.split(": ")[0] for line in c["lines"]] == ["- (f) decode", "- (f) TTFT"]
    assert all(line.endswith("PASS (4/4 and 4/4 counted)") for line in c["lines"])
    # Just over each bound.
    c = criterion(_runs([(501, 97.9)] * 4), _runs([(300, 100)] * 4), [100] * 4)
    assert c["decode"]["pass"] is False and c["ttft"]["pass"] is False
    assert all("FAIL" in line for line in c["lines"])


def test_criterion_needs_every_run_counted():
    s = _runs([(100, 100)] * 3) + _runs([(9999, 1)], counted=False)
    c = criterion(s, _runs([(100, 100)] * 4), [10] * 4)
    # The medians are over the counted runs, but a run not counted fails both lines.
    assert c["decode"]["server"] == 100 and c["decode"]["pass"] is False and c["ttft"]["pass"] is False
    assert all("FAIL (3/4 and 4/4 counted)" in line for line in c["lines"])


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    for path in (SERVER, ENGINE):
        if not path.is_file():
            pytest.skip(f"{path.relative_to(ROOT)} is missing: cmake --build build --target ttiom ttiom-server")
    tmp = tmp_path_factory.mktemp("server-speed")
    out = tmp / "out"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        code = cli.main(["server-speed", "--fake", "--runs", "2", "--out", str(out)])
    assert code == 0
    return out, json.loads((out / "summary.json").read_text())


def test_fake_run_phases_and_counted_runs(fake_run):
    out, summary = fake_run
    assert summary["kind"] == "server-speed"
    assert [c["name"] for c in summary["configs"]] == ["S1", "D1", "D2", "S2"]
    for c in summary["configs"]:
        assert c["config"]["fake.eos_after"] == -1 and c["config"]["placement.profile.shipped_only"] is True
        results = c["results"]
        assert len(results["runs"]) == 2
        for r in [results["warmup"], *results["runs"]]:
            assert (r["finish_reason"], r["completion_tokens"], r["counted"]) == ("length", 257, True)
            assert r["ttft_ms"] > 0 and r["decode_tok_s"] > 0
        if c["name"].startswith("S"):
            assert results["server_exit"] == 0 and results["stop_s"] >= 0
            assert results["runs"][0]["engine"]["status"] == 200
        else:
            assert len(results["counts"]) == 2 and all(x["ms"] > 0 for x in results["counts"])
        assert (out / c["name"] / "runs.jsonl").is_file()
    assert summary["prompt_tokens_agree"] is True
    assert summary["criterion"]["counted"] == {"server": [4, 4], "direct": [4, 4]}
    assert set(summary["criterion"]["decode"]) == {"server", "direct", "ratio", "pass"}
    line = json.loads((out / "capture" / "generate-line.json").read_text())
    assert line["type"] == "generate" and "id" not in line and line["max_tokens"] == 257 and line["seed"] == 1


def test_fake_run_summary_md(fake_run):
    out, _ = fake_run
    md = (out / "summary.md").read_text()
    assert md.startswith("# ttiom-eval server-speed")
    assert "- (f) decode: " in md and "- (f) TTFT: " in md and "prompt_tokens: " in md and ": agree" in md
    assert "- machine: start load1 " in md and "| S2 | 2 |" in md and "| D1 | " in md
