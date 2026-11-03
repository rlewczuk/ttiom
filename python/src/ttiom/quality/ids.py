# SPDX-License-Identifier: Apache-2.0
"""The Teacher's texts and their ids file, set.ids.json: Strata's format (tools/quant_quality.py cmd_ids) plus the
sha256 of the tokenizer.json that made it."""

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

SEGMENTS = ("code", "docs", "english", "multilingual", "agent")
# the editable install keeps the package inside the checkout: python/src/ttiom/quality/ids.py
TEXTS_DIR = Path(__file__).resolve().parents[4] / "data" / "teacher"
SEG_TOKENS = 1000


def make_ids(tokenizer: Path, set_dir: Path = TEXTS_DIR, seg_tokens: int = SEG_TOKENS) -> dict:
    """The first seg_tokens ids of each text, without BOS; added tokens in the text (agent's <think>) are matched.
    A text with fewer ids raises ValueError."""
    raw = tokenizer.read_bytes()  # an OSError when missing; tokenizers raises a bare Exception
    tok = Tokenizer.from_str(raw.decode())
    segments = []
    for name in SEGMENTS:
        ids = tok.encode((set_dir / f"{name}.txt").read_text(encoding="utf-8"), add_special_tokens=False).ids
        if len(ids) < seg_tokens:
            raise ValueError(f"{name}: only {len(ids)} tokens (< {seg_tokens})")
        segments.append({"name": name, "ids": ids[:seg_tokens]})
    sha = hashlib.sha256(raw).hexdigest()
    return {"version": "v1", "seg_tokens": seg_tokens, "tokenizer": sha, "segments": segments}


def write_ids(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data) + "\n")


def read_ids(path: Path) -> dict[str, list[int]]:
    """An ids file -> {segment: ids}, in its order."""
    return {s["name"]: s["ids"] for s in json.loads(path.read_text())["segments"]}
