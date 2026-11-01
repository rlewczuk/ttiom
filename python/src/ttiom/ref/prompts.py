# SPDX-License-Identifier: Apache-2.0
"""REF's fixed prompts s1, s2, m1 and l1 (Epic § Fixtures), built from the checkpoint's own files.

GOLDEN-MODEL builds the same ids on the GPU side from this recipe, so it must not change."""

import importlib.util
from types import ModuleType

from ttiom import paths
from ttiom.ref import tokenizer, upstream

NAMES = ("s1", "s2", "m1", "l1")

_S1 = "What is the capital of France? Answer in one word."
# name -> (source files relative to the checkpoint, joined in this order; length with BOS)
_TEXT = {
    "s2": (("inference/README.md",), 200),
    "m1": (("inference/model.py",), 1200),
    "l1": (("inference/model.py", "inference/kernel.py", "encoding/encoding.py"), 17000),
}

_encodings: dict[str, ModuleType] = {}
_tokenizers: dict[str, tokenizer.Tokenizer] = {}


def _encoding() -> ModuleType:
    """DeepSeek's encoding/encoding.py (stdlib only), imported by path once verified; kept out of sys.modules."""
    upstream.verify("encoding/encoding.py")
    path = paths.checkpoint_dir() / "encoding" / "encoding.py"
    if str(path) not in _encodings:
        spec = importlib.util.spec_from_file_location("_ttiom_ref_deepseek_encoding", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _encodings[str(path)] = module
    return _encodings[str(path)]


def _tokenizer() -> tokenizer.Tokenizer:
    upstream.verify("tokenizer.json")
    path = paths.checkpoint_dir() / "tokenizer.json"
    if str(path) not in _tokenizers:
        _tokenizers[str(path)] = tokenizer.load(path)
    return _tokenizers[str(path)]


def tokenize(text: str) -> list[int]:
    """The checkpoint tokenizer's ids of text, with no special tokens added (no BOS)."""
    return _tokenizer().encode(text)


def decode(ids: list[int]) -> str:
    """The text of ids, special tokens kept."""
    return _tokenizer().decode(ids)


def chat(text: str) -> list[int]:
    """One user turn in chat mode, as inference/generate.py L156 builds it; the BOS comes from encode_messages."""
    upstream.verify("encoding/encoding.py", "tokenizer.json")
    prompt = _encoding().encode_messages([{"role": "user", "content": text}], thinking_mode="chat")
    return tokenize(prompt)


def ids(name: str) -> list[int]:
    """The ids of prompt `name`, starting with BOS (id 0)."""
    if name == "s1":
        return chat(_S1)
    if name not in _TEXT:
        raise ValueError(f"unknown prompt {name!r}; known: {', '.join(NAMES)}")
    files, n = _TEXT[name]
    upstream.verify(*(f for f in files if f in upstream.PINS), "tokenizer.json")
    root = paths.checkpoint_dir()
    src = tokenize("".join((root / f).read_text(encoding="utf-8") for f in files))
    if len(src) < n - 1:
        raise ValueError(f"prompt {name}: {' + '.join(files)} give {len(src)} tokens, fewer than {n - 1}")
    return [0, *src[: n - 1]]
