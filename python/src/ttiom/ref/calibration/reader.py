# SPDX-License-Identifier: Apache-2.0
"""load: the documents of a Calibration Set, with their ids and decode spans."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from ttiom import paths


@dataclasses.dataclass(frozen=True)
class Document:
    index: int
    category: str
    dataset: str
    row: str  # "<path>:<n>": the source file's path in the sources file, the 0-based row in it
    offset: int  # the first token in ids.u32
    tokens: int
    decode: tuple[tuple[int, int], ...]  # decode spans [start, end), relative to the document's first token
    ids: np.ndarray  # u32, a view of ids.u32


def default_dir() -> Path:
    return paths.data_dir() / "calibration"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(dir: Path | str | None = None) -> list[Document]:
    """The documents of dir (default $TTIOM_DATA_DIR/calibration); ValueError unless their offsets tile ids.u32."""
    dir = Path(dir) if dir is not None else default_dir()
    ids = np.fromfile(dir / "ids.u32", dtype="<u4")
    docs, offset = [], 0
    for line in (dir / "documents.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["index"] != len(docs) or d["offset"] != offset or d["tokens"] <= 0:
            raise ValueError(f"{dir}: document {d['index']} at offset {d['offset']} does not tile ids.u32 at {offset}")
        offset += d["tokens"]
        decode = tuple((s, e) for s, e in d["decode"])
        view = ids[d["offset"] : offset]
        docs.append(Document(d["index"], d["category"], d["dataset"], d["row"], d["offset"], d["tokens"], decode, view))
    if offset != len(ids):
        raise ValueError(f"{dir}: the documents cover {offset} ids of ids.u32's {len(ids)}")
    return docs
