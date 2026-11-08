# SPDX-License-Identifier: Apache-2.0
"""The speed prompt (EVAL spec § speed): data/speed-prompt.txt, its ids file data/speed-prompt.ids.json, and the
check that its text shares no 32-id window with the Teacher's set.ids.json or the Calibration Set."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ttiom.eval.runs import RunError
from ttiom.quality import ids
from ttiom.ref.calibration.overlap import Grams

DATA = Path(__file__).resolve().parent / "data"
TEXT = DATA / "speed-prompt.txt"
IDS = DATA / "speed-prompt.ids.json"
GRAM = 32  # the Epic's rule: no shared 32-id window
TOKENS = 8192
BOS = 0


def read_prompt(path: Path = IDS) -> list[int]:
    return json.loads(Path(path).read_text())["ids"]


def overlaps(text_ids, sets: dict[str, np.ndarray]) -> list[tuple[str, int, int]]:
    """(set name, position in the set, position in text_ids) of the first shared GRAM-id window per set."""
    text = np.asarray(text_ids, np.uint32)
    grams = Grams([text], gram=GRAM)
    at = {}  # window -> its first position in text
    for i in range(len(text) - GRAM + 1):
        at.setdefault(text[i : i + GRAM].tobytes(), i)
    found = []
    for name, s in sets.items():
        s = np.asarray(s, np.uint32)
        if hits := grams.positions(s):
            found.append((name, hits[0], at[s[hits[0] : hits[0] + GRAM].tobytes()]))
    return found


def teacher_sets(path: Path = ids.TEXTS_DIR / "set.ids.json") -> dict[str, np.ndarray]:
    return {f"teacher:{name}": np.asarray(s, np.uint32) for name, s in ids.read_ids(path).items()}


def calibration(data_dir: Path) -> tuple[np.ndarray, str]:
    """PROFILE's Calibration Set ids (<data_dir>/calibration/ids.u32) and calibration.json's ids_sha256, checked
    against the file: a mismatch is a ValueError."""
    raw = (Path(data_dir) / "calibration" / "ids.u32").read_bytes()
    want = json.loads((Path(data_dir) / "calibration" / "calibration.json").read_text())["ids_sha256"]
    if (got := hashlib.sha256(raw).hexdigest()) != want:
        raise ValueError(f"{data_dir}/calibration/ids.u32: sha256 {got}, calibration.json says {want}")
    return np.frombuffer(raw, "<u4"), want


def make_ids(tokenizer: Path, text: Path, data_dir: Path) -> dict:
    """The ids file's content: BOS, then the text's ids (add_special_tokens=False), cut to TOKENS. Fewer than
    TOKENS - 1 text ids is a ValueError; a window shared with the Teacher's set or the Calibration Set is a RunError
    naming the set and position."""
    raw_tok = Path(tokenizer).read_bytes()  # an OSError when missing; tokenizers raises a bare Exception
    raw_text = Path(text).read_bytes()
    text_ids = Tokenizer.from_str(raw_tok.decode()).encode(raw_text.decode(), add_special_tokens=False).ids
    if len(text_ids) < TOKENS - 1:
        raise ValueError(f"{text}: only {len(text_ids)} ids (< {TOKENS - 1})")
    text_ids = text_ids[: TOKENS - 1]
    cal, cal_sha = calibration(data_dir)
    if found := overlaps(text_ids, {**teacher_sets(), "calibration": cal}):
        raise RunError(
            "the prompt shares a 32-id window with "
            + "; ".join(f"{name} at {pos} (prompt text id {at})" for name, pos, at in found)
        )
    return {
        "version": "v1",
        "tokens": TOKENS,
        "tokenizer": hashlib.sha256(raw_tok).hexdigest(),
        "text_sha256": hashlib.sha256(raw_text).hexdigest(),
        "calibration_ids_sha256": cal_sha,
        "ids": [BOS, *text_ids],
    }
