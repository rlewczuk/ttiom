# SPDX-License-Identifier: Apache-2.0
import copy
import gzip
import hashlib
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tokenizers
from tokenizers import decoders, models, pre_tokenizers

from ttiom.ref import calibration, cli, prompts, tokenizer
from ttiom.ref.calibration import adapters, render, sample, sources

REV = "0123456789abcdef0123456789abcdef01234567"


def _file_entry(tmp_path, repo, path, data: bytes, **extra):
    served = tmp_path / "served" / repo / path
    served.parent.mkdir(parents=True, exist_ok=True)
    served.write_bytes(data)
    return {
        "path": path,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "url": served.as_uri(),
        **extra,
    }


def _sources_doc(datasets, seed="s1", categories=None):
    return {
        "name": "test-calibration",
        "seed": seed,
        "limits": {
            "max_tokens": 8192,
            "long_tokens": [8193, 24576],
            "total_tokens": [1, 10**9],
            "share_tolerance": 1.0,
            "language_share": [0.0, 1.0],
            "min_languages": 0,
            "required_languages": [],
        },
        "categories": categories
        or {c: sum(d["target"] for d in datasets if d["category"] == c) for c in sources.CATEGORIES},
        "datasets": datasets,
    }


def _dataset(key, category, files, target, **extra):
    return {
        "key": key,
        "category": category,
        "repo": f"org/{key}",
        "revision": REV,
        "license": ["Apache-2.0"],
        "url": f"https://huggingface.co/datasets/org/{key}",
        "provenance": "test rows",
        "filters": {},
        "target": target,
        "stop_gap": 1,
        "files": files,
        **extra,
    }


def _write(tmp_path, doc, name="sources.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return path


@pytest.fixture
def one_file(tmp_path):
    entry = _file_entry(tmp_path, "org/code", "data/a.jsonl", b'{"code": "x"}\n')
    doc = _sources_doc([_dataset("code", "code", [entry], 10)])
    return doc, entry


# sources


def test_sources_load_gives_the_datasets_and_files(tmp_path, one_file):
    doc, entry = one_file
    src = sources.load(_write(tmp_path, doc))
    assert src.name == "test-calibration" and src.seed == "s1"
    (ds,) = src.datasets
    assert ds.key == "code" and ds.revision == REV and ds.license == ("Apache-2.0",)
    assert ds.files[0].path == "data/a.jsonl" and ds.files[0].sha256 == entry["sha256"]
    assert src.sha256 == hashlib.sha256((tmp_path / "sources.json").read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["datasets"][0].update(revision="main"), "revision"),
        (lambda d: d["datasets"][0].update(license=["CC-BY-NC"]), "CC-BY-NC"),
        (lambda d: d["datasets"][0].update(url="https://example.com/org/code"), "url"),
        (lambda d: d["datasets"][0]["files"][0].update(url="https://huggingface.co/datasets/org/code/a"), "url"),
        (lambda d: d["datasets"][0]["files"][0].update(sha256="abc"), "sha256"),
        (lambda d: d["datasets"][0].update(category="poetry"), "poetry"),
        (lambda d: d["categories"].update(code=11), "target"),
    ],
)
def test_sources_load_refuses_a_bad_field(tmp_path, one_file, change, message):
    doc = copy.deepcopy(one_file[0])
    change(doc)
    with pytest.raises(ValueError, match=message):
        sources.load(_write(tmp_path, doc))


def test_sources_accept_the_hub_url_form(tmp_path, one_file):
    doc = copy.deepcopy(one_file[0])
    doc["datasets"][0]["files"][0]["url"] = f"https://huggingface.co/datasets/org/code/resolve/{REV}/data/a.jsonl"
    assert sources.load(_write(tmp_path, doc)).datasets[0].files[0].url.startswith("https://huggingface.co/")


def test_sources_fetch_file_downloads_and_checks(tmp_path, one_file):
    doc, _ = one_file
    entry = sources.load(_write(tmp_path, doc)).datasets[0].files[0]
    path, downloaded = sources.fetch_file(entry, tmp_path / "cache")
    assert path == tmp_path / "cache" / "org/code" / "data/a.jsonl"
    assert path.read_bytes() == b'{"code": "x"}\n' and downloaded == entry.size
    assert sources.fetch_file(entry, tmp_path / "cache") == (path, 0)  # cached and checked


def test_sources_fetch_file_refuses_one_changed_byte(tmp_path, one_file):
    doc, _ = one_file
    entry = sources.load(_write(tmp_path, doc)).datasets[0].files[0]
    (tmp_path / "served/org/code/data/a.jsonl").write_bytes(b'{"code": "y"}\n')
    with pytest.raises(ValueError, match="data/a.jsonl"):
        sources.fetch_file(entry, tmp_path / "cache")
    assert not any((tmp_path / "cache").rglob("*.jsonl*"))


def test_sources_a_corrupted_cached_file_is_fetched_again(tmp_path, one_file):
    doc, _ = one_file
    entry = sources.load(_write(tmp_path, doc)).datasets[0].files[0]
    path, _ = sources.fetch_file(entry, tmp_path / "cache")
    path.write_bytes(b'{"code": "z"}\n')
    assert sources.fetch_file(entry, tmp_path / "cache") == (path, entry.size)
    assert path.read_bytes() == b'{"code": "x"}\n'


# adapters

ERROR = r"(?i)^\s*(error|failed)\b"


TOUCAN = {"error_pattern": ERROR, "generator_models": ["oss120b"], "judge_steps": ["3.2"]}


def _toucan_row(messages, tools=None, models=(("1.2", "oss120b"), ("3.2", "kimik2w4a16"))):
    tools = tools or [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    configs = [{"model": m, "generation_params": {"step": step}} for step, m in models]
    metadata = {"synthetic_data_gen_configs": configs}
    return {"messages": json.dumps(messages), "available_tools": json.dumps(tools), "metadata": json.dumps(metadata)}


def _call(name, args, call_id):
    return {"role": "assistant", "content": "", "function_call": {"name": name, "arguments": args, "call_id": call_id}}


def test_adapter_toucan_merges_assistant_messages_into_turns():
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    row = _toucan_row(
        [
            {"role": "system", "content": "# Tools\n<tools>...</tools>"},
            {"role": "user", "content": "Find cats."},
            {"role": "assistant", "content": "", "reasoning_content": "Search."},
            _call("search", '{"q": "cats"}', "c1"),
            _call("search", '{"q": "kittens"}', "c2"),
            {"role": "function", "content": "3 cats", "name": "search"},
            {"role": "function", "content": "Error: rate limit", "name": "search"},
            {"role": "assistant", "content": "", "reasoning_content": "Summarize."},
            {"role": "assistant", "content": "Three cats."},
            {"role": "user", "content": "Thanks"},
        ],
        tools,
    )
    assert adapters.toucan(row, TOUCAN) == adapters.Sample(
        messages=[
            {"role": "system", "content": "", "tools": tools},
            {"role": "user", "content": "Find cats."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Search.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q": "cats"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "search", "arguments": '{"q": "kittens"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "3 cats"},
            {"role": "tool", "tool_call_id": "c2", "content": "Error: rate limit"},
            {"role": "assistant", "content": "Three cats.", "reasoning_content": "Summarize."},
        ]
    )


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],  # no tool result
        [
            {"role": "user", "content": "Find cats."},
            _call("search", "{}", "c1"),
            {"role": "function", "content": '{"type":"text","text":"Error: no route"}', "name": "search"},
            _call("search", "{}", "c2"),
            {"role": "function", "content": "failed to connect", "name": "search"},
            {"role": "assistant", "content": "Sorry."},
        ],  # every tool result is an error
    ],
)
def test_adapter_toucan_filters_sessions_without_a_good_tool_result(messages):
    assert adapters.toucan(_toucan_row(messages), TOUCAN) == adapters.FILTER


def test_adapter_toucan_filters_text_from_a_model_outside_the_generators():
    messages = [
        {"role": "user", "content": "Find cats."},
        _call("search", "{}", "c1"),
        {"role": "function", "content": "3 cats", "name": "search"},
        {"role": "assistant", "content": "Three."},
    ]
    assert adapters.toucan(_toucan_row(messages), TOUCAN) != adapters.FILTER  # a judge step may use any model
    assert adapters.toucan(_toucan_row(messages, models=[("1.2", "kimik2w4a16")]), TOUCAN) == adapters.FILTER


def test_adapter_github_code_keeps_the_listed_licences():
    f = {"licenses": ["mit", "apache-2.0"]}
    assert adapters.github_code({"code": "int x;\n", "license": "mit"}, f) == adapters.Sample(text="int x;\n")
    assert adapters.github_code({"code": "int x;\n", "license": "gpl-3.0"}, f) == adapters.FILTER


def _node(text, role, rank=None, mid="m", replies=()):
    return {"text": text, "role": role, "rank": rank, "message_id": mid, "replies": list(replies)}


def test_adapter_oasst2_walks_the_best_ranked_path():
    tree = {
        "prompt": _node(
            "Q1",
            "prompter",
            mid="p",
            replies=[
                _node("unranked", "assistant", None, "a0"),
                _node("second", "assistant", 1, "a1"),
                _node("tie-later", "assistant", 0, "b9", [_node("Q2", "prompter", 0, "x")]),
                _node("best", "assistant", 0, "b1", [_node("Q2 best", "prompter", 0, "c", [])]),
            ],
        )
    }
    assert adapters.oasst2(tree, {}) == adapters.Sample(
        messages=[{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "best"}]
    )  # the trailing user turn is dropped
    assert adapters.oasst2({"prompt": _node("Q", "prompter")}, {}) == adapters.FILTER


def test_adapter_openr1_math_splits_the_first_verified_complete_generation():
    row = {
        "problem": "1+1?",
        "generations": ["<think>\nguess\n</think>\n3", "<think>\ncut", "<think>\nadd\n</think>\n\n**2**"],
        "correctness_math_verify": [False, True, True],
        "is_reasoning_complete": [True, False, True],
    }
    assert adapters.openr1_math(row, {}) == adapters.Sample(
        messages=[
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": "**2**", "reasoning_content": "add"},
        ]
    )
    row["correctness_math_verify"] = [False, True, False]
    assert adapters.openr1_math(row, {}) == adapters.FILTER


def test_adapter_wikipedia_joins_title_and_text():
    assert adapters.wikipedia({"title": "Paris", "text": "Capital."}, {}) == adapters.Sample(text="Paris\n\nCapital.")


def test_adapter_arxiv_keeps_the_listed_licences():
    f = {"licenses": ["CC BY 4.0"]}
    assert adapters.arxiv({"text": "Paper", "metadata": {"license": "CC BY 4.0"}}, f) == adapters.Sample(text="Paper")
    assert adapters.arxiv({"text": "Paper", "metadata": {"license": "Public Domain"}}, f) == adapters.FILTER


def test_adapter_registry_covers_the_six_keys():
    assert set(adapters.ADAPTERS) == {"toucan", "github-code-clean", "oasst2", "openr1-math", "wikipedia", "arxiv"}


# render

BOS, EOS, USER, ASSISTANT, SYSTEM = (
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
)
CONTROLS = [BOS, EOS, USER, ASSISTANT, SYSTEM, "<think>", "</think>", "｜DSML｜"]


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    """Byte-level, no merges: one id per byte, BOS 0 and EOS 1, and the control strings as added tokens."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate([BOS, EOS, *alphabet])}
    backend = tokenizers.Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(CONTROLS)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    backend.save(str(path))
    return tokenizer.load(path)


def stand_in_encode(messages, thinking_mode):
    """The shape of encode_messages: headers after user and tool turns, reasoning then </think> in thinking mode."""
    out = BOS
    for i, m in enumerate(messages):
        if m["role"] == "system":
            out += SYSTEM + m["content"] + "".join(json.dumps(t) for t in m.get("tools", []))
        elif m["role"] == "user":
            out += USER + m["content"]
        elif m["role"] == "tool":
            out += USER + "<tool_result>" + m["content"] + "</tool_result>"
        else:
            think = m.get("reasoning_content", "") + "</think>" if thinking_mode == "thinking" else ""
            calls = "".join(f"<｜DSML｜{c['function']['name']}>" for c in m.get("tool_calls", []))
            out += think + m["content"] + calls + EOS
        if m["role"] != "assistant" and i + 1 < len(messages) and messages[i + 1]["role"] == "assistant":
            out += ASSISTANT + ("<think>" if thinking_mode == "thinking" else "</think>")
    return out


@pytest.fixture(scope="module")
def renderer(tok):
    return render.Renderer(tok, stand_in_encode)


def _ids(tok, *texts):
    return [i for t in texts for i in tok.encode(t)]


def _chat(*pairs):
    return adapters.Sample(
        messages=[{"role": r, "content": c} for q, a in pairs for r, c in (("user", q), ("assistant", a))]
    )


def test_render_finds_one_span_per_assistant_turn(tok, renderer):
    out = renderer.render(_chat(("Hi", "Yo"), ("Again", "No\n")), "chat")
    assert out.ids.dtype == np.uint32
    head = f"{BOS}{USER}Hi{ASSISTANT}</think>"
    assert out.ids.tolist() == _ids(tok, head, f"Yo{EOS}{USER}Again{ASSISTANT}</think>No\n{EOS}")
    # BOS User H i Assistant </think>: ids 0-5, "Yo" 6-7, EOS 8, User A g a i n Assistant </think> 9-16, "No\\n" 17-19
    assert out.spans == [(6, 8), (17, 20)]
    assert [tok.decode(out.ids[s:e].tolist()) for s, e in out.spans] == ["Yo", "No\n"]


def test_render_thinking_spans_cover_the_reasoning(tok, renderer):
    sample = adapters.Sample(
        messages=[{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning_content": "r"}]
    )
    out = renderer.render(sample, "thinking")
    assert [tok.decode(out.ids[s:e].tolist()) for s, e in out.spans] == ["r</think>A"]
    assert out.ids[out.spans[0][0] - 1] == tok.encode("<think>")[0]


def test_render_raw_text_is_bos_then_its_ids(tok, renderer):
    out = renderer.render(adapters.Sample(text="ab\n"), None)
    assert out.ids.tolist() == [0, *tok.encode("ab\n")] and out.spans == []


def test_render_cuts_after_the_last_newline_within_max_tokens(tok, renderer):
    out = renderer.render(adapters.Sample(text="ab\ncd\nef"), None, max_tokens=6)
    assert out.ids.tolist() == [0, *tok.encode("ab\n")]  # "ab\ncd\n" would be 7 ids
    assert renderer.render(adapters.Sample(text="abcdef"), None, max_tokens=5) == render.NO_LINE


def test_render_a_span_crossing_the_cut_ends_at_the_cut(tok, renderer):
    out = renderer.render(_chat(("Hi", "one\ntwo\nthree"), ("Q", "A")), "chat", max_tokens=14)
    # the span opens at 6; "one\n" ends at 9, "one\ntwo\n" at 13: the cut keeps ids 0..13
    assert len(out.ids) == 14 and out.spans == [(6, 14)]


def test_render_a_cut_before_every_span_leaves_a_conversation_without_spans(renderer):
    out = renderer.render(_chat(("line\n" * 4, "A")), "chat", max_tokens=12)
    assert out.spans == [] and renderer.violations("chat", out.ids, out.spans)


def test_render_drops_a_source_holding_an_added_token_string(renderer):
    assert renderer.render(adapters.Sample(text="see <think> here"), None) == render.SPECIAL
    assert renderer.render(_chat(("Hi", f"Yo{EOS}")), "chat") == render.SPECIAL
    tool_call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"x": "<｜User｜>"}'}}
    calls = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": [tool_call]}]
    assert renderer.render(adapters.Sample(messages=calls), "chat") == render.SPECIAL


def _agent(result="ok"):
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    return adapters.Sample(
        messages=[
            {"role": "system", "content": "", "tools": []},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": result},
            {"role": "assistant", "content": "done"},
        ]
    )


def test_render_violations_of_the_category_span_rules(renderer):
    agent = renderer.render(_agent(), "thinking")
    assert len(agent.spans) == 2 and renderer.violations("agent", agent.ids, agent.spans) == []
    chat = renderer.render(_chat(("Hi", "Yo")), "chat")
    assert renderer.violations("chat", chat.ids, chat.spans) == []
    assert renderer.violations("agent", chat.ids, chat.spans)  # no DSML in a span, no <tool_result>
    assert renderer.violations("code", chat.ids, chat.spans)  # raw-text categories have no spans
    text = renderer.render(adapters.Sample(text="x"), None)
    assert renderer.violations("code", text.ids, text.spans) == []
    assert renderer.violations("math", text.ids, text.spans)


# fetch

TEACHER = "The quick brown fox jumps over the lazy dog near the riverbank.\n"
PLANTED = "x = 'quick brown fox jumps'\n"  # 13+ bytes of the Teacher text, so 13+ shared ids


def _parquet(rows):
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


def _jsonl_gz(rows):
    return gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode(), mtime=0)


def _synthetic_rows():
    code = [{"code": f"def f{i}():\n    return {i}\n", "license": "mit" if i % 4 else "gpl-3.0"} for i in range(40)]
    code[5] = {"code": PLANTED, "license": "mit"}
    code[6] = code[7] = {"code": "dup = 1\n", "license": "apache-2.0"}
    chat = [
        {"prompt": _node(f"Question {i}?", "prompter", mid=f"p{i}", replies=[_node(f"Answer {i}.", "assistant", 0)])}
        for i in range(30)
    ]
    agent = []
    for i in range(20):
        result = "Error: down" if i % 5 == 0 else f"result {i}"
        messages = [
            {"role": "user", "content": f"Look up {i}."},
            {"role": "assistant", "content": "", "reasoning_content": "Use the tool."},
            _call("search", json.dumps({"q": str(i)}), f"c{i}"),
            {"role": "function", "content": result, "name": "search"},
            {"role": "assistant", "content": f"Found {i}."},
        ]
        agent.append(_toucan_row(messages))
    math = [
        {
            "problem": f"{i}+1?",
            "generations": [f"<think>\n{i} plus one\n</think>\n{i + 1}"],
            "correctness_math_verify": [True],
            "is_reasoning_complete": [True],
        }
        for i in range(20)
    ]
    wiki = {lang: [{"title": f"{lang} {i}", "text": f"Article {i} in {lang}.\n"} for i in range(20)] for lang in "ab"}
    paper = "".join(f"Line {k} of the paper body.\n" for k in range(3))
    arxiv = [{"text": f"Paper {i}\n" + paper * (1 + i % 3), "metadata": {"license": "CC BY"}} for i in range(15)]
    return code, chat, agent, math, wiki, arxiv


@pytest.fixture
def synthetic(tmp_path):
    """A sources file of the six adapters over small synthetic files, and a Teacher directory; returns
    write(seed=..., **limits) -> the sources path."""
    code, chat, agent, math, wiki, arxiv = _synthetic_rows()
    files = {
        "code": [_file_entry(tmp_path, "org/code", "data/code.parquet", _parquet(code))],
        "chat": [_file_entry(tmp_path, "org/chat", "trees.jsonl.gz", _jsonl_gz(chat))],
        "agent": [_file_entry(tmp_path, "org/agent", "OSS/t.parquet", _parquet(agent))],
        "math": [_file_entry(tmp_path, "org/math", "data/m.parquet", _parquet(math))],
        "wiki": [
            _file_entry(
                tmp_path, "org/wiki", f"{lang}/w.parquet", _parquet(rows), target=150, stop_gap=5, language=lang
            )
            for lang, rows in wiki.items()
        ],
        "arxiv": [_file_entry(tmp_path, "org/arxiv", "arxiv.json.gz", _jsonl_gz(arxiv))],
    }
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "english.txt").write_text(TEACHER)

    def write(seed="s1", **limits):
        datasets = [
            _dataset("github-code-clean", "code", files["code"], 10_000, filters={"licenses": ["mit", "apache-2.0"]}),
            _dataset("oasst2", "chat", files["chat"], 10_000, thinking_mode="chat"),
            _dataset("toucan", "agent", files["agent"], 10_000, thinking_mode="thinking", filters=TOUCAN),
            _dataset("wikipedia", "multilingual", files["wiki"], 300),
            _dataset("openr1-math", "math", files["math"], 10_000, thinking_mode="thinking"),
            _dataset("arxiv", "long", files["arxiv"], 10_000, filters={"licenses": ["CC BY"]}),
        ]
        doc = _sources_doc(datasets, seed=seed)
        doc["limits"] |= {"max_tokens": 400, "long_tokens": [60, 200]} | limits
        return _write(tmp_path, doc, f"sources-{seed}.json")

    return write, teacher


def test_fetch_twice_gives_byte_identical_files_and_another_seed_other_ids(tmp_path, synthetic, renderer):
    write, teacher = synthetic
    a = sample.fetch(write(), tmp_path / "a", renderer, teacher)
    b = sample.fetch(write(), tmp_path / "b", renderer, teacher)
    for name in ("ids.u32", "documents.jsonl", "calibration.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    assert a.downloaded > 0 and b.downloaded > 0
    assert sample.fetch(write(), tmp_path / "a", renderer, teacher).downloaded == 0  # the cache is reused
    sample.fetch(write("s2"), tmp_path / "c", renderer, teacher)
    assert (tmp_path / "a/ids.u32").read_bytes() != (tmp_path / "c/ids.u32").read_bytes()
    assert sorted((tmp_path / "a").iterdir()) == [
        tmp_path / "a" / n for n in ("calibration.json", "documents.jsonl", "ids.u32", "sources")
    ]


def test_fetch_drops_and_counts_a_teacher_13_gram_and_a_duplicate(tmp_path, synthetic, renderer):
    write, teacher = synthetic
    cal = sample.fetch(write(), tmp_path / "a", renderer, teacher).calibration
    code = cal["datasets"]["github-code-clean"]
    assert code["drops"] == {"filter": 10, "special token": 0, "no line boundary": 0, "duplicate": 1, "overlap": 1}
    assert code["documents"] == 28  # 40 rows, 10 gpl-3.0, one Teacher overlap, one duplicate
    assert cal["overlap"]["dropped"] == 1
    assert cal["datasets"]["toucan"]["drops"]["filter"] == 4  # every tool result an error
    docs = [json.loads(line) for line in (tmp_path / "a/documents.jsonl").read_text().splitlines()]
    assert not [d for d in docs if d["dataset"] == "github-code-clean" and d["row"] == "data/code.parquet:5"]


def test_fetch_writes_documents_in_category_order_with_their_spans(tmp_path, synthetic, renderer, tok):
    write, teacher = synthetic
    cal = sample.fetch(write(), tmp_path / "a", renderer, teacher).calibration
    docs = [json.loads(line) for line in (tmp_path / "a/documents.jsonl").read_text().splitlines()]
    ids = np.fromfile(tmp_path / "a/ids.u32", dtype="<u4")
    order = [d["category"] for d in docs]
    assert order == sorted(order, key=sources.CATEGORIES.index)
    assert [d["index"] for d in docs] == list(range(len(docs)))
    assert sum(d["tokens"] for d in docs) == len(ids) == cal["tokens"]
    for d in (d for d in docs if d["dataset"] == "openr1-math"):
        n = int(d["row"].rsplit(":", 1)[1])
        (s, e), doc = d["decode"][0], ids[d["offset"] : d["offset"] + d["tokens"]]
        assert d["decode"] == [[s, e]] and tok.decode(doc[s:e].tolist()) == f"{n} plus one</think>{n + 1}"
        assert doc[0] == 0 and doc[e] == 1 and e == len(doc) - 1


def test_fetch_takes_within_each_bucket_and_records_the_languages(tmp_path, synthetic, renderer):
    write, teacher = synthetic
    cal = sample.fetch(write(), tmp_path / "a", renderer, teacher).calibration
    assert set(cal["languages"]) == {"a", "b"}
    assert all(150 - 25 < t <= 150 for t in cal["languages"].values())  # an article is 21-23 ids
    arxiv = cal["datasets"]["arxiv"]
    assert arxiv["documents"] == 10 and arxiv["drops"]["filter"] == 5  # the three-body papers are over 200 ids


def test_fetch_refuses_a_set_outside_the_share_tolerance(tmp_path, synthetic, renderer):
    write, teacher = synthetic
    with pytest.raises(ValueError, match="category code"):
        sample.fetch(write(share_tolerance=0.001), tmp_path / "a", renderer, teacher)
    assert not (tmp_path / "a/calibration.json").exists()


# load and check


@pytest.fixture
def fetched(tmp_path, synthetic, renderer):
    """The synthetic set in tmp_path/set, and its Teacher directory."""
    write, teacher = synthetic
    sample.fetch(write(), tmp_path / "set", renderer, teacher)
    return tmp_path / "set", teacher


def _rewrite(path, change):
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    change(lines)
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_load_returns_every_document_with_its_ids(fetched):
    root, _ = fetched
    docs = calibration.load(root)
    lines = (root / "documents.jsonl").read_text().splitlines()
    ids = np.fromfile(root / "ids.u32", dtype="<u4")
    assert len(docs) == len(lines) and sum(d.tokens for d in docs) == len(ids)
    first = json.loads(lines[0])
    assert (docs[0].dataset, docs[0].row, docs[0].offset) == (first["dataset"], first["row"], 0)
    chat = next(d for d in docs if d.category == "chat")
    assert isinstance(chat.decode[0], tuple) and chat.ids.dtype == np.uint32 and chat.ids[0] == 0
    assert chat.ids.tolist() == ids[chat.offset : chat.offset + chat.tokens].tolist()


def test_load_refuses_documents_that_do_not_tile_the_ids(fetched):
    root, _ = fetched
    _rewrite(root / "documents.jsonl", lambda docs: docs[3].update(offset=docs[3]["offset"] + 1))
    with pytest.raises(ValueError, match="document 3"):
        calibration.load(root)


def test_check_passes_the_fetched_set(fetched, tok):
    root, teacher = fetched
    assert calibration.check(root, teacher, tok) == calibration.verify.Findings([], 0, 1)


def test_check_finds_a_planted_teacher_13_gram(fetched, tok):
    root, teacher = fetched
    docs = calibration.load(root)
    code = next(d for d in docs if d.category == "code" and d.tokens > 14)
    ids = np.fromfile(root / "ids.u32", dtype="<u4")
    ids[code.offset + 1 : code.offset + 14] = tok.encode(TEACHER)[:13]
    ids.tofile(root / "ids.u32")
    cal = json.loads((root / "calibration.json").read_text())
    cal["ids_sha256"] = hashlib.sha256(ids.tobytes()).hexdigest()  # so that only the overlap fails
    (root / "calibration.json").write_text(json.dumps(cal))
    found = calibration.check(root, teacher, tok)
    assert found.shared == 1 and found.problems == ["1 token 13-grams shared with the Teacher texts"]


def test_check_finds_a_broken_tiling_and_a_span_outside_its_document(fetched, tok):
    root, teacher = fetched
    path = root / "documents.jsonl"
    original = path.read_text()
    _rewrite(path, lambda docs: docs[0].update(tokens=docs[0]["tokens"] + 1))
    assert any("tile" in p for p in calibration.check(root, teacher, tok).problems)

    def outside(docs):
        chat = next(d for d in docs if d["category"] == "chat")
        chat["decode"] = [[chat["decode"][0][0], chat["tokens"] + 5]]

    path.write_text(original)
    _rewrite(path, outside)
    assert any("out of range" in p for p in calibration.check(root, teacher, tok).problems)


# cli


def test_cli_profile_help_lists_fetch_and_check(capsys):
    assert set(cli.PROFILE_COMMANDS) == {"fetch", "check"}
    assert cli.main(["profile", "--help"]) == 0
    out = capsys.readouterr().out
    assert "fetch" in out and "check" in out


def test_cli_profile_check_exits_0_on_the_set_and_1_on_a_violation(fetched, tok, monkeypatch, capsys):
    root, teacher = fetched
    monkeypatch.setattr(prompts, "_tokenizer", lambda: tok)  # the set's tokenizer stands in for the checkpoint's
    argv = ["profile", "check", "--dir", str(root), "--teacher-texts", str(teacher)]
    assert cli.main(argv) == 0
    assert "0 token 13-grams shared with the Teacher texts; 1 dropped by fetch" in capsys.readouterr().out
    _rewrite(root / "documents.jsonl", lambda docs: docs[0].update(category="chat"))
    assert cli.main(argv) == 1
    assert "FAIL" in capsys.readouterr().out


# the real sources and the real Renderer


def test_real_sources_file_pins_the_six_datasets():
    src = sources.load()
    assert src.name == "ttiom-calibration-1"
    assert [d.key for d in src.datasets] == [
        "github-code-clean",
        "oasst2",
        "toucan",
        "wikipedia",
        "openr1-math",
        "arxiv",
    ]
    assert src.categories == {
        "code": 450_000, "chat": 450_000, "agent": 270_000, "multilingual": 270_000, "math": 180_000, "long": 180_000
    }  # fmt: skip
    for d in src.datasets:
        assert set(d.license) <= {"CC0", "CC-BY", "CC-BY-SA", "ODC-BY", "MIT", "Apache-2.0"}
        assert all(f.url == f"https://huggingface.co/datasets/{d.repo}/resolve/{d.revision}/{f.path}" for f in d.files)
    wiki = next(d for d in src.datasets if d.key == "wikipedia")
    assert {f.language for f in wiki.files} >= {"zh"} and len(wiki.files) >= 8
    assert all(f.target == 27_000 for f in wiki.files)


DSML_CALL = (
    '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="search">\n'
    '<｜DSML｜ parameter name="q" string="true">cats</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
)


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
@pytest.mark.parametrize(
    ("category", "messages", "spans"),
    [
        (
            "agent",
            adapters.toucan(
                _toucan_row(
                    [
                        {"role": "user", "content": "Find cats."},
                        {"role": "assistant", "content": "", "reasoning_content": "Search."},
                        _call("search", '{"q": "cats"}', "c1"),
                        {"role": "function", "content": "3 cats", "name": "search"},
                        {"role": "assistant", "content": "", "reasoning_content": "Summarize."},
                        {"role": "assistant", "content": "Three cats."},
                    ]
                ),
                TOUCAN,
            ).messages,
            ["Search.</think>" + DSML_CALL, "Summarize.</think>Three cats."],
        ),
        (
            "math",
            adapters.openr1_math(
                {
                    "problem": "What is 1+1?",
                    "generations": ["<think>\nOne plus one.\n</think>\n\nThe answer is $\\boxed{2}$."],
                    "correctness_math_verify": [True],
                    "is_reasoning_complete": [True],
                },
                {},
            ).messages,
            ["One plus one.</think>The answer is $\\boxed{2}$."],
        ),
    ],
)
def test_real_renderer_spans_are_the_assistant_turns(category, messages, spans):
    real = render.production()
    out = real.render(adapters.Sample(messages=messages), "thinking", max_tokens=8192)
    assert real.violations(category, out.ids, out.spans) == []
    assert out.ids[0] == 0
    for s, e in out.spans:
        assert out.ids[s - 2] == 128804 and out.ids[s - 1] in (128821, 128822) and out.ids[e] == 1
    assert [prompts.decode(out.ids[s:e].tolist()) for s, e in out.spans] == spans
