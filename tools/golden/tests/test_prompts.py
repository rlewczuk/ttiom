# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest
import tokenizers

from ttiom_golden import REPO, cli, prompts, store

from ttiom.ref import prompts as ref_prompts  # isort: skip  (python/src: ttiom_golden puts it on sys.path)
from ttiom.ref import upstream  # isort: skip

CHECKPOINT = os.environ.get("TTIOM_CHECKPOINT_DIR")
pytestmark = pytest.mark.skipif(not CHECKPOINT, reason="needs TTIOM_CHECKPOINT_DIR")
needs_deepgemm = pytest.mark.skipif(not prompts.DEEPGEMM.is_dir(), reason=f"needs {prompts.DEEPGEMM}")
needs_strata = pytest.mark.skipif(not prompts.STRATA.is_dir(), reason=f"needs {prompts.STRATA}")
TEACHER = ["teacher-code", "teacher-docs", "teacher-english", "teacher-multilingual", "teacher-agent"]


def _hf_ids(text: str) -> list[int]:
    """TEACHER's recipe, called directly: HF tokenizers on the checkpoint's tokenizer.json, no special tokens."""
    tok = tokenizers.Tokenizer.from_file(str(Path(CHECKPOINT) / "tokenizer.json"))
    return tok.encode(text, add_special_tokens=False).ids


def _source_path(key: str) -> Path:
    if key.startswith("$TTIOM_CHECKPOINT_DIR/"):
        return Path(CHECKPOINT) / key.removeprefix("$TTIOM_CHECKPOINT_DIR/")
    for root, commit in ((prompts.DEEPGEMM, prompts.DEEPGEMM_COMMIT), (prompts.STRATA, prompts.STRATA_COMMIT)):
        prefix = f"{root.name}@{commit}/"
        if key.startswith(prefix):
            return root / key.removeprefix(prefix)
    return REPO / key


def _check_sources(entry: dict):
    assert entry["source_files"]
    for key, digest in entry["source_files"].items():
        assert hashlib.sha256(_source_path(key).read_bytes()).hexdigest() == digest, key


def test_names_list_the_epic_prompts_then_the_teacher_segments():
    assert prompts.NAMES == ("s1", "s2", "m1", "l1", "c1", "c2", "cs1", "cs2", *TEACHER)


@pytest.mark.parametrize("name", ["s1", "s2", "m1", "l1"])
def test_parity_prompts_are_refs_own(name):
    entry = prompts.build(name)

    assert entry["ids"] == ref_prompts.ids(name)
    assert entry["n_tokens"] == len(entry["ids"])
    assert entry["logits_only"] is False
    assert "$TTIOM_CHECKPOINT_DIR/tokenizer.json" in entry["source_files"]
    _check_sources(entry)


def test_parity_prompts_have_the_fixture_lengths():
    assert [prompts.build(n)["n_tokens"] for n in ("s2", "m1", "l1")] == [200, 1200, 17000]


def test_c1_is_bos_and_the_first_1999_tokens_of_kernel_py():
    entry = prompts.build("c1")

    text = (Path(CHECKPOINT) / "inference" / "kernel.py").read_text(encoding="utf-8")
    assert entry["ids"] == [0, *_hf_ids(text)[:1999]]
    assert entry["n_tokens"] == 2000 and entry["logits_only"] is False
    assert set(entry["source_files"]) == {
        "$TTIOM_CHECKPOINT_DIR/inference/kernel.py",
        "$TTIOM_CHECKPOINT_DIR/tokenizer.json",
    }
    _check_sources(entry)


def test_c1_refuses_a_kernel_py_off_its_upstream_pin(monkeypatch):
    monkeypatch.setitem(upstream.PINS, "inference/kernel.py", "0" * 64)

    with pytest.raises(upstream.UpstreamMismatch, match="kernel.py"):
        prompts.build("c1")


@needs_deepgemm
def test_c2_is_bos_and_the_first_1999_tokens_of_gemm_hpp_at_the_pinned_commit():
    entry = prompts.build("c2")

    text = (prompts.DEEPGEMM / "csrc" / "apis" / "gemm.hpp").read_text(encoding="utf-8")
    assert entry["ids"] == [0, *_hf_ids(text)[:1999]]
    assert entry["n_tokens"] == 2000 and entry["logits_only"] is False
    assert f"DeepGEMM@{prompts.DEEPGEMM_COMMIT}/csrc/apis/gemm.hpp" in entry["source_files"]
    assert prompts.DEEPGEMM_COMMIT == "5081f8513af57e61696de4f4f04b0e707ffb503e"
    _check_sources(entry)


@needs_deepgemm
def test_a_checkout_off_its_pinned_commit_is_refused(monkeypatch):
    monkeypatch.setattr(prompts, "DEEPGEMM_COMMIT", "0" * 40)

    with pytest.raises(ValueError, match="0{40}"):
        prompts.build("c2")


@needs_strata
@pytest.mark.parametrize("name", TEACHER)
def test_teacher_segments_are_the_first_1000_ids_of_strata_v1_without_bos(name):
    entry = prompts.build(name)

    segment = name.removeprefix("teacher-")
    text = (prompts.STRATA / "data" / "quant_quality" / "v1" / f"{segment}.txt").read_text(encoding="utf-8")
    assert entry["ids"] == _hf_ids(text)[:1000]
    assert entry["n_tokens"] == 1000 and entry["ids"][0] != 0
    assert entry["logits_only"] is True
    assert f"Strata@{prompts.STRATA_COMMIT}/data/quant_quality/v1/{segment}.txt" in entry["source_files"]
    assert prompts.STRATA_COMMIT == "46c152a1310f77cd2f0ce2c7cd213962df14fe83"
    _check_sources(entry)


TRANSCRIPTS = {"cs1": (3600, 4400), "cs2": (14400, 17600)}  # spec: within 10 % of 4,000 and 16,000


def _case(name: str) -> dict:
    return json.loads((REPO / "tools" / "golden" / "prompts" / f"{name}.json").read_text())


@pytest.mark.parametrize("name", TRANSCRIPTS)
def test_transcripts_are_encoded_in_thinking_mode_with_tools_and_end_where_the_assistant_continues(name):
    entry = prompts.build(name)

    lo, hi = TRANSCRIPTS[name]
    assert lo <= entry["n_tokens"] == len(entry["ids"]) <= hi
    assert entry["ids"][0] == 0 and entry["logits_only"] is False
    text = ref_prompts.decode(entry["ids"])
    assert "## Tools" in text and all(f'"name": "{t}"' in text for t in ("read_file", "run_command", "apply_patch"))
    assert text.endswith("<｜Assistant｜><think>")
    assert set(entry["source_files"]) == {
        f"tools/golden/prompts/{name}.json",
        "$TTIOM_CHECKPOINT_DIR/encoding/encoding.py",
        "$TTIOM_CHECKPOINT_DIR/tokenizer.json",
    }
    _check_sources(entry)


@pytest.mark.parametrize("name", TRANSCRIPTS)
def test_transcripts_are_encoded_as_encoding_py_loads_its_own_cases(name):
    encoding = ref_prompts._encoding()
    case = encoding.load_cases(str(REPO / "tools" / "golden" / "prompts" / f"{name}.json"))[0]

    expected = ref_prompts.tokenize(encoding.encode_messages(case["messages"], thinking_mode="thinking"))
    assert prompts.build(name)["ids"] == expected


@pytest.mark.parametrize("name", TRANSCRIPTS)
def test_transcripts_are_agent_sessions_with_tool_round_trips(name):
    case = _case(name)
    messages = case["messages"]

    assert case["thinking_mode"] == "thinking"
    assert {t["function"]["name"] for t in case["tools"]} == {"read_file", "run_command", "apply_patch"}
    assert messages[0]["role"] == "system" and messages[-1]["role"] == "tool"
    assistant = [m for m in messages if m["role"] == "assistant"]
    assert all(m["reasoning_content"] for m in assistant)
    calls = {c["id"]: c["function"] for m in assistant for c in m.get("tool_calls", [])}
    tool_results = [m for m in messages if m["role"] == "tool"]
    assert len(tool_results) >= 2 and [m["tool_call_id"] for m in tool_results] == list(calls)


@pytest.mark.parametrize("name", TRANSCRIPTS)
def test_read_file_results_are_the_files_at_the_recorded_commit(name):
    case = _case(name)
    source = case["source"]
    calls = {c["id"]: c["function"] for m in case["messages"] for c in m.get("tool_calls", [])}

    reads = 0
    for m in case["messages"]:
        call = calls.get(m.get("tool_call_id"))
        if call is None or call["name"] != "read_file":
            continue
        path = json.loads(call["arguments"])["path"]
        git = ["git", "-C", str(REPO), "show", f"{source['commit']}:{path}"]
        at_commit = subprocess.run(git, check=True, capture_output=True, text=True).stdout
        if path in source["modified"]:  # the scenario's own edit, such as the bug cs1 fixes
            assert m["content"] != at_commit, path
        else:
            assert m["content"] == at_commit, path
        reads += 1
    assert reads >= (1 if name == "cs1" else 4)


def test_cs1_is_one_task_with_two_round_trips():
    messages = _case("cs1")["messages"]

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant", "tool"]


def test_cs2_has_three_user_turns_a_patch_and_final_answers():
    messages = _case("cs2")["messages"]

    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    assert len(users) == 3
    for u in users[1:]:  # each earlier turn ends with the assistant's answer
        assert messages[u - 1]["role"] == "assistant" and messages[u - 1]["content"]
        assert not messages[u - 1].get("tool_calls")
    patches = [
        json.loads(c["function"]["arguments"])["patch"]
        for m in messages
        for c in m.get("tool_calls", [])
        if c["function"]["name"] == "apply_patch"
    ]
    assert len(patches) == 1 and "\n--- a/" in "\n" + patches[0] and "\n+++ b/" in patches[0] and "\n@@ " in patches[0]


def test_an_unknown_name_is_refused():
    with pytest.raises(ValueError, match="x1"):
        prompts.build("x1")


# --- the file: prompts.json through store, and the command


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(store, "golden_tree_dirty", lambda: False)
    return tmp_path / "refdata"


@needs_deepgemm
@needs_strata
def test_the_command_writes_every_prompt_read_only_and_load_reads_it(root, capsys):
    assert cli.main(["prompts"]) == 0

    path = root / "model" / "prompts.json"
    data = json.loads(path.read_text())
    assert list(data) == list(prompts.NAMES)
    assert all(set(e) == {"ids", "source_files", "n_tokens", "logits_only"} for e in data.values())
    assert stat.S_IMODE(path.stat().st_mode) == 0o444
    loaded = prompts.load()
    assert list(loaded) == list(prompts.NAMES)
    assert all(loaded[n] == ref_prompts.ids(n) for n in ("s1", "s2", "m1", "l1"))
    assert prompts.logits_only() == TEACHER
    assert (root / "README.md").read_text() == (REPO / "docs" / "REFDATA.md").read_text()
    store.verify()


@needs_deepgemm
@needs_strata
def test_a_rerun_refuses_without_force_and_rewrites_the_same_bytes_with_it(root, capsys):
    assert cli.main(["prompts"]) == 0
    path = root / "model" / "prompts.json"
    first = path.read_bytes()

    assert cli.main(["prompts"]) == 1
    assert "model/prompts.json: exists; --force replaces it" in capsys.readouterr().out
    assert cli.main(["prompts", "--force"]) == 0
    assert path.read_bytes() == first
    store.verify()


def test_the_command_refuses_uncommitted_changes_in_tools_golden(root, monkeypatch, capsys):
    monkeypatch.setattr(store, "golden_tree_dirty", lambda: True)

    assert cli.main(["prompts"]) == 1
    assert "uncommitted" in capsys.readouterr().err
    assert not (root / "model" / "prompts.json").exists()


def test_load_refuses_a_changed_file(root):
    store.write_file(prompts.REL, b'{"s1": {"ids": [0, 1], "source_files": {}, "n_tokens": 2, "logits_only": false}}')
    path = root / prompts.REL
    os.chmod(path, 0o644)
    path.write_bytes(path.read_bytes().replace(b"[0, 1]", b"[0, 2]"))

    with pytest.raises(store.IntegrityError, match="prompts.json"):
        prompts.load()


@pytest.mark.skipif(
    not (Path(os.environ.get("TTIOM_DATA_DIR", "/nonexistent")) / "refdata" / prompts.REL).is_file(),
    reason="refdata/model/prompts.json is not written",
)
def test_the_written_file_has_refs_parity_prompts():
    loaded = prompts.load()

    assert list(loaded) == list(prompts.NAMES)
    for name in ("s1", "s2", "m1", "l1"):
        assert loaded[name] == ref_prompts.ids(name), name
    assert prompts.logits_only() == TEACHER
