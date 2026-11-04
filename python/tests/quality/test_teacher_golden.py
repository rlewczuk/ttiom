# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality teacher from the golden teacher-* logits, run twice into tmp, checked against refdata (DeepSeek's own
run on the RTX 5090) and, through compare, against the vendored oracle.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: quality/test_teacher.py, test_rows.py,
test_compare.py."""

import json
import math
import time

import numpy as np
import pytest
import torch

from ttiom.quality import SEGMENTS, TEXTS_DIR, cli, compare
from ttiom.quality.ids import read_ids
from ttiom.quality.rows import Row, read_rows, write_rows
from ttiom.ref import golden, resources

from .conftest import assert_matches_oracle, check_rows

pytestmark = [pytest.mark.long, pytest.mark.needs("TTIOM_DATA_DIR")]

IDS = TEXTS_DIR / "set.ids.json"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two runs of the command: (first out dir, second out dir, wall s of the first, its Usage)."""
    a, b = tmp_path_factory.mktemp("teacher-a"), tmp_path_factory.mktemp("teacher-b")
    start = time.monotonic()
    with resources.sample(0.2) as usage:
        assert cli.main(["teacher", "--out", str(a)]) == 0
    wall = time.monotonic() - start
    assert cli.main(["teacher", "--out", str(b)]) == 0
    return a, b, wall, usage


@pytest.fixture(scope="module")
def rows(runs):
    return read_rows(runs[0] / "teacher.tsv")


def test_lines_and_segments(runs):
    assert len((runs[0] / "teacher.tsv").read_text().splitlines()) == 4995
    segs = json.loads((runs[0] / "teacher.tsv.seg.json").read_text())["segments"]
    assert [(s["name"], s["first_line"], s["end_line"], s["n"]) for s in segs] == [
        (name, 999 * i, 999 * (i + 1), 999) for i, name in enumerate(SEGMENTS)
    ]


def test_row_checks(runs):
    check_rows(runs[0] / "teacher.tsv", read_ids(IDS))


def test_argmax_is_the_golden_logits_argmax(rows):
    for name in SEGMENTS:
        logits = golden.load(f"teacher-{name}", "prefill", "top")["logits"]
        argmax = logits.argmax(-1).tolist()  # the first maximum: ties to the lower id
        assert [rows[name][p].argmax for p in range(999)] == argmax[:999], name
        assert golden.golden_prompt(f"teacher-{name}")["decode"][0] == argmax[999], name


def test_perplexity(rows):
    nll = [-r.logp_target for seg in rows.values() for r in seg.values()]
    assert math.exp(sum(nll) / len(nll)) <= 8


def test_time_and_memory(runs):
    assert runs[2] <= 120
    assert runs[3].peak_rss_anon < 16e9


def test_rerun_is_byte_identical(runs):
    a, b = runs[:2]
    for f in ("teacher.tsv", "teacher.tsv.seg.json"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_manifest(runs):
    m = json.loads((runs[0] / "manifest.json").read_text())
    assert m["source"] == "golden" and m["torch"] == torch.__version__
    assert len(m["set_ids_sha256"]) == 64 and m["commit"]
    sums = dict(
        reversed(line.split(None, 1)) for line in (golden.refdata_dir() / "SHA256SUMS").read_text().splitlines()
    )
    assert m["logits_sha256"] == {n: sums[f"model/real/teacher-{n}/prefill/top.safetensors"] for n in SEGMENTS}


def test_self_compare(rows):
    for seg, v in compare(rows, rows).items():
        assert v["kl"] == 0 and v["top1"] == 1.0 and v["ppl"] == v["ppl_ref"], seg


def _noisy(rows: dict[str, dict[int, Row]], seed: int = 3) -> dict[str, list[Row]]:
    """σ = 0.1 Gaussian noise on every logp, each top-64 entry replaced with probability 0.1 by an id the Teacher's list
    lacks, the
    list re-sorted and argmax its first entry."""
    g = np.random.default_rng(seed)
    out = {}
    for name, seg in rows.items():
        noisy = []
        for r in seg.values():
            ids = [i for i, _ in r.top64]
            lps = (np.array([lp for _, lp in r.top64]) + g.normal(0, 0.1, 64)).tolist()
            for j in np.flatnonzero(g.random(64) < 0.1):
                ids[j] = 200_000 + 64 * r.pos + int(j)  # outside the vocabulary: never a Teacher token
            top = tuple(sorted(zip(ids, lps, strict=True), key=lambda t: (-t[1], t[0])))
            lt = r.logp_target + float(g.normal(0, 0.1))
            noisy.append(Row(r.pos, r.target, lt, top[0][0], top[0][1], r.logp_eos, top))
        out[name] = noisy
    return out


def test_noise_derived_run_matches_the_oracle(runs, rows, tmp_path, oracle):
    write_rows(tmp_path / "run.tsv", _noisy(rows))
    teacher = str(runs[0] / "teacher.tsv")
    theirs = oracle.compare(oracle.read_run(teacher), oracle.read_run(str(tmp_path / "run.tsv")))
    assert 0 < theirs["all"]["kl"] and theirs["all"]["top1"] < 1
    assert_matches_oracle(compare(rows, read_rows(tmp_path / "run.tsv")), theirs)


def test_ids_differing_from_the_golden_ones_exit_1(tmp_path, capsys):
    data = json.loads(IDS.read_text())
    data["segments"][1]["ids"][500] += 1
    (tmp_path / "ids.json").write_text(json.dumps(data))
    argv = ["teacher", "--ids", str(tmp_path / "ids.json"), "--out", str(tmp_path / "out")]
    assert cli.main(argv) == 1
    assert "docs: the ids differ from the golden teacher-docs ids" in capsys.readouterr().err
    assert not (tmp_path / "out" / "teacher.tsv").exists()
