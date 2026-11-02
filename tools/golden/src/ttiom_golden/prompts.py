# SPDX-License-Identifier: Apache-2.0
"""The golden prompts' ids, written to refdata/model/prompts.json (docs/REFDATA.md § Prompts). CPU only.

The parity prompts s1, s2, m1 and l1 are REF's own (ttiom.ref.prompts), so REF's fixtures and the golden captures
start from the same ids. The file holds no time or run commit: a rerun writes the same bytes.
"""

import hashlib
import json
import subprocess
from pathlib import Path

from ttiom import paths
from ttiom.ref import prompts as ref_prompts
from ttiom.ref import upstream

from ttiom_golden import REPO, store

PARITY = ("s1", "s2", "m1", "l1")
SEGMENTS = ("code", "docs", "english", "multilingual", "agent")  # TEACHER § Texts and ids, in its order
NAMES = (*PARITY, "c1", "c2", "cs1", "cs2", *(f"teacher-{s}" for s in SEGMENTS))
REL = "model/prompts.json"

DEEPGEMM = Path("/home/rlew/tt/src/ttiom.ref/DeepGEMM")
DEEPGEMM_COMMIT = "5081f8513af57e61696de4f4f04b0e707ffb503e"
GEMM_HPP = ("csrc/apis/gemm.hpp", "7cfdbdcf9fcc524bc715bc744f49f74b8fbab4b91e590cf7eeb3c0946d35770d")

STRATA = Path("/home/rlew/tt/src/ttiom.ref/Strata")
STRATA_COMMIT = "46c152a1310f77cd2f0ce2c7cd213962df14fe83"
STRATA_TEXTS = {
    "code": "771c273db1143780056f5fe02083114d305380578407095acf9ee08cacf3a10c",
    "docs": "ccc3b5154a1e42d5f7b0722cf115cc517ff00d5694c093795f9f63e9119a47e1",
    "english": "4672c132cf32da85dcfccf366517b56e8b1383884650e35da3a336a2a10419ef",
    "multilingual": "36d84363d86cebed04412309d94b696d6cffb1c56af1b25411e7fb6d7dbb0e69",
    "agent": "6fca56b41ecf5ef3b2ddec29b3d19633e2b9df18f1a21795911a00b8c7fa0206",
}

COMPLETION_LEN = 2000  # c1, c2: BOS plus 1,999 tokens
SEGMENT_LEN = 1000  # Teacher segments, no BOS
_CK = "$TTIOM_CHECKPOINT_DIR"


def _bytes(path: Path) -> tuple[bytes, str]:
    """The bytes of path and their sha256, from one read, so the recorded hash describes the bytes tokenized."""
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _checkpoint_files(*rels: str) -> dict[str, str]:
    root = paths.checkpoint_dir()
    return {f"{_CK}/{rel}": store._sha256(root / rel) for rel in rels}


def _pinned_file(checkout: Path, commit: str, rel: str, sha256: str) -> tuple[str, dict[str, str]]:
    """The text of checkout/rel, after checking the checkout's HEAD and the file's sha256 against the pins."""
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if head != commit:
        raise ValueError(f"{checkout}: HEAD is {head}, pinned {commit}")
    path = checkout / rel
    data, actual = _bytes(path)
    if actual != sha256:
        raise ValueError(f"{path}: sha256 {actual}, pinned {sha256}")
    return data.decode("utf-8"), {f"{checkout.name}@{commit}/{rel}": actual}


def _first(ids: list[int], n: int, what: str) -> list[int]:
    if len(ids) < n:
        raise ValueError(f"{what} gives {len(ids)} tokens, fewer than {n}")
    return ids[:n]


def _entry(ids: list[int], source_files: dict[str, str], logits_only: bool = False) -> dict:
    return {"ids": ids, "source_files": source_files, "n_tokens": len(ids), "logits_only": logits_only}


def build(name: str) -> dict:
    """The entry of prompt `name`: {ids, source_files: {key: sha256}, n_tokens, logits_only}."""
    if name in PARITY:
        files = ("encoding/encoding.py",) if name == "s1" else ref_prompts._TEXT[name][0]
        return _entry(ref_prompts.ids(name), _checkpoint_files(*files, "tokenizer.json"))
    if name == "c1":
        rel = "inference/kernel.py"
        path = paths.checkpoint_dir() / rel
        data, digest = _bytes(path)
        if digest != upstream.PINS[rel]:  # upstream.verify's check, on the bytes tokenized here
            raise upstream.UpstreamMismatch(f"{path}: {rel} has sha256 {digest}, expected {upstream.PINS[rel]}")
        ids = [0, *_first(ref_prompts.tokenize(data.decode("utf-8")), COMPLETION_LEN - 1, rel)]
        return _entry(ids, {f"{_CK}/{rel}": digest} | _checkpoint_files("tokenizer.json"))
    if name == "c2":
        text, files = _pinned_file(DEEPGEMM, DEEPGEMM_COMMIT, *GEMM_HPP)
        ids = [0, *_first(ref_prompts.tokenize(text), COMPLETION_LEN - 1, GEMM_HPP[0])]
        return _entry(ids, files | _checkpoint_files("tokenizer.json"))
    if name in ("cs1", "cs2"):
        rel = f"tools/golden/prompts/{name}.json"
        data, digest = _bytes(REPO / rel)
        case = json.loads(data)
        messages = [{**case["messages"][0], "tools": case["tools"]}, *case["messages"][1:]]  # as load_cases does
        text = ref_prompts._encoding().encode_messages(messages, thinking_mode="thinking")
        return _entry(
            ref_prompts.tokenize(text), {rel: digest} | _checkpoint_files("encoding/encoding.py", "tokenizer.json")
        )
    if name.startswith("teacher-") and name.removeprefix("teacher-") in STRATA_TEXTS:
        segment = name.removeprefix("teacher-")
        rel = f"data/quant_quality/v1/{segment}.txt"
        text, files = _pinned_file(STRATA, STRATA_COMMIT, rel, STRATA_TEXTS[segment])
        ids = _first(ref_prompts.tokenize(text), SEGMENT_LEN, rel)
        return _entry(ids, files | _checkpoint_files("tokenizer.json"), logits_only=True)
    raise ValueError(f"unknown prompt {name!r}; known: {', '.join(NAMES)}")


def build_all() -> dict[str, dict]:
    return {name: build(name) for name in NAMES}


def dumps(entries: dict[str, dict]) -> bytes:
    return (json.dumps(entries, indent=2) + "\n").encode()


def write(*, force: bool = False):
    """Build every prompt and write refdata/model/prompts.json; FileExistsError if it exists, unless force."""
    store.write_file(REL, dumps(build_all()), force=force)


def _read() -> dict[str, dict]:
    return json.loads(store.read_file(REL))


def load() -> dict[str, list[int]]:
    """The ids of every prompt in prompts.json, in its order, after checking its sha256 against SHA256SUMS."""
    return {name: entry["ids"] for name, entry in _read().items()}


def logits_only() -> list[str]:
    """The prompts whose golden capture keeps only the prefill logits (the Teacher segments)."""
    return [name for name, entry in _read().items() if entry["logits_only"]]
