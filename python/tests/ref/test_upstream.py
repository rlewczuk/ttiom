# SPDX-License-Identifier: Apache-2.0
import ast
import hashlib
import sys
from pathlib import Path

import pytest

from ttiom import paths
from ttiom.ref import prompts, testing, upstream

from . import deepseek_src
from .conftest import CONFIG

needs_checkpoint = pytest.mark.needs("TTIOM_CHECKPOINT_DIR")


@needs_checkpoint
def test_every_pinned_file_of_the_real_checkpoint_matches():
    upstream.verify(*upstream.PINS)


def _scratch_checkpoint(tmp_path, monkeypatch, changed: str, old: bytes, new: bytes):
    """A checkpoint dir whose entries link to the real checkpoint's, except `changed`: a copy with `old` → `new`."""
    real = paths.checkpoint_dir()
    for entry in ("inference", "encoding", "tokenizer.json"):
        if entry == changed.split("/")[0]:
            continue
        (tmp_path / entry).symlink_to(real / entry)
    target = tmp_path / changed
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (real / changed).read_bytes()
    assert len(old) == len(new) and old in data
    target.write_bytes(data.replace(old, new, 1))
    if "/" in changed:  # the changed file's siblings
        for sibling in (real / changed).parent.iterdir():
            if sibling.name != target.name:
                (target.parent / sibling.name).symlink_to(sibling)
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(tmp_path))
    return real / changed, target


@needs_checkpoint
def test_a_changed_file_raises_naming_the_path_and_both_hashes(tmp_path, monkeypatch):
    _, target = _scratch_checkpoint(tmp_path, monkeypatch, "inference/kernel.py", b"import", b"imporT")
    with pytest.raises(upstream.UpstreamMismatch) as e:
        upstream.verify("inference/model.py", "inference/kernel.py")
    msg = str(e.value)
    assert "inference/kernel.py" in msg and upstream.PINS["inference/kernel.py"] in msg
    assert hashlib.sha256(target.read_bytes()).hexdigest() in msg
    assert isinstance(e.value, ValueError)


@needs_checkpoint
def test_an_unpinned_path_raises_value_error():
    with pytest.raises(ValueError, match="inference/README.md"):
        upstream.verify("inference/README.md")


@needs_checkpoint
def test_chat_verifies_encoding_py_before_importing_it(tmp_path, monkeypatch):
    # "(" → ")" in the code makes the copy a SyntaxError if imported
    _scratch_checkpoint(tmp_path, monkeypatch, "encoding/encoding.py", b"def encode_messages(", b"def encode_messages)")
    with pytest.raises(upstream.UpstreamMismatch, match="encoding/encoding.py"):
        prompts.chat("x")


@needs_checkpoint
def test_ids_verifies_the_tokenizer(tmp_path, monkeypatch):
    _scratch_checkpoint(tmp_path, monkeypatch, "tokenizer.json", b'"model"', b'"modeL"')
    with pytest.raises(upstream.UpstreamMismatch, match="tokenizer.json"):
        prompts.ids("s2")


@needs_checkpoint
def test_the_reference_verifies_model_py_before_importing_anything(config_checkpoint, tmp_path, monkeypatch):
    _scratch_checkpoint(tmp_path, monkeypatch, "inference/model.py", b"import math", b"import matH")
    monkeypatch.setattr(testing, "_MODEL_PY", None)
    for name in ("model", "engram"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.raises(upstream.UpstreamMismatch, match="inference/model.py"):
        testing.DeepSeekReference(config_checkpoint, CONFIG)
    assert "model" not in sys.modules


@needs_checkpoint
def test_the_deepseek_src_readers_verify_what_they_parse(tmp_path, monkeypatch):
    _scratch_checkpoint(tmp_path, monkeypatch, "inference/convert.py", b"FP4_TABLE", b"FP4_TABLf")
    with pytest.raises(upstream.UpstreamMismatch, match="inference/convert.py"):
        deepseek_src.fp4_table()


def test_the_golden_tools_pins_agree_with_refs():
    source = Path(__file__).resolve().parents[3] / "tools/golden/src/ttiom_golden/upstream.py"
    golden = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PINS" for t in node.targets)
    )
    shared = golden.keys() & upstream.PINS.keys()
    assert shared
    assert {k: golden[k] for k in shared} == {k: upstream.PINS[k] for k in shared}
