# SPDX-License-Identifier: Apache-2.0
"""teacher.from_golden on a fake refdata of two tiny teacher-* sets: the default test of test_teacher_golden.py's
crucial aspect (rows from the golden logits, the ids and argmax refusals, the sha256 from SHA256SUMS)."""

import hashlib
import json

import pytest
import torch

from ttiom.quality import teacher
from ttiom.quality.rows import rows_from_logits
from ttiom.ref import dump

N_IDS, V = 6, 80  # V > TOPK = 64


def _manifest(name: str) -> dict:
    """A logits-only manifest, as the teacher-* sets have."""
    return {
        "prompt": {"name": name, "n_tokens": N_IDS, "n_decode": 0, "logits_only": True, "cut": None},
        "points": ["logits"],
        "layers": [],
        "last_n": None,
        "logits_rows": None,
        "absent": {},
        "calls": None,
    }


def _write_set(refdata, name: str, seed: int, decode: int | None = None) -> tuple[list[int], torch.Tensor]:
    """teacher-<name> with random ids and logits; decode[0] is the last row's argmax unless given."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (N_IDS,), generator=g).tolist()
    logits = torch.randn(N_IDS, V, generator=g)
    d = refdata / "model" / "real" / f"teacher-{name}"
    dump.write(d / "prefill" / "top.safetensors", {"logits": logits}, {})
    last = int(logits[-1].argmax())
    (d / "ids.json").write_text(json.dumps({"prompt": ids, "decode": [last if decode is None else decode]}))
    (d / "manifest.json").write_text(json.dumps(_manifest(f"teacher-{name}")))
    return ids, logits


@pytest.fixture
def refdata(tmp_path, monkeypatch):
    """(refdata dir, {segment: (ids, logits)}) with SHA256SUMS, as TTIOM_DATA_DIR."""
    root = tmp_path / "refdata"
    sets = {name: _write_set(root, name, seed) for seed, name in enumerate(("code", "docs"))}
    sums = []
    for name in sets:
        rel = f"model/real/teacher-{name}/prefill/top.safetensors"
        sums.append(f"{hashlib.sha256((root / rel).read_bytes()).hexdigest()}  {rel}")
    (root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    return root, sets


def test_rows_are_the_rows_of_each_sets_logits_and_the_sha256_from_sha256sums(refdata):
    root, sets = refdata

    rows, extra = teacher.from_golden({name: ids for name, (ids, _) in sets.items()})

    assert list(rows) == ["code", "docs"]
    for name, (ids, logits) in sets.items():
        assert rows[name] == rows_from_logits(ids, logits), name
        assert [r.target for r in rows[name]] == ids[1:], name
    sums = dict(reversed(line.split("  ")) for line in (root / "SHA256SUMS").read_text().splitlines())
    assert extra == {
        "logits_sha256": {name: sums[f"model/real/teacher-{name}/prefill/top.safetensors"] for name in sets}
    }


def test_changed_ids_are_refused_naming_the_segment(refdata):
    _, sets = refdata
    segments = {name: ids for name, (ids, _) in sets.items()}
    segments["docs"] = [*segments["docs"][:-1], (segments["docs"][-1] + 1) % V]

    with pytest.raises(ValueError, match="^docs: the ids differ"):
        teacher.from_golden(segments)


def test_a_decode_that_is_not_the_last_rows_argmax_is_refused(refdata):
    root, sets = refdata
    _, logits = sets["code"]
    wrong = (int(logits[-1].argmax()) + 1) % V
    ids, _ = _write_set(root, "code", 0, decode=wrong)

    with pytest.raises(ValueError, match=f"^teacher-code: decode \\[{wrong}\\] is not the last position's argmax"):
        teacher.from_golden({"code": ids})
