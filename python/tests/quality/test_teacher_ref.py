# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality teacher --source ref on the small golden config's checkpoint, with the five segments cut to 33 ids:
the rows are in the Teacher's format, and the manifest records the REF run.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: quality/test_rows.py (rows_from_logits),
ref/test_dump.py (Model on the config checkpoint)."""

import json

import pytest

from ttiom.quality import SEGMENTS, TEXTS_DIR, cli
from ttiom.quality.ids import read_ids
from ttiom.ref import golden

from .conftest import check_rows

pytestmark = [pytest.mark.long, pytest.mark.needs("TTIOM_DATA_DIR")]

N_IDS = 33


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("ref-teacher")
    data = json.loads((TEXTS_DIR / "set.ids.json").read_text())
    data["seg_tokens"] = N_IDS
    for s in data["segments"]:
        s["ids"] = s["ids"][:N_IDS]
    (d / "ids.json").write_text(json.dumps(data))
    checkpoint = golden.refdata_dir() / "model" / "small" / "noengram" / "checkpoint"
    argv = ["teacher", "--source", "ref", "--ids", str(d / "ids.json"), "--out", str(d / "out")]
    assert cli.main([*argv, "--checkpoint", str(checkpoint)]) == 0
    return d


def test_rows_pass_the_row_checks(run):
    ids = read_ids(run / "ids.json")
    assert list(ids) == list(SEGMENTS)
    check_rows(run / "out" / "teacher.tsv", ids)
    segs = json.loads((run / "out" / "teacher.tsv.seg.json").read_text())["segments"]
    assert [(s["first_line"], s["end_line"], s["n"]) for s in segs] == [(32 * i, 32 * (i + 1), 32) for i in range(5)]


def test_manifest_records_the_ref_run(run):
    m = json.loads((run / "out" / "manifest.json").read_text())
    assert m["source"] == "ref" and m["rounding"] == "official"
    assert {"commit", "set_ids_sha256", "torch", "checkpoint_config_sha256", "peak_rss_anon", "wall_seconds"} <= set(m)
    assert "logits_sha256" not in m
    assert m["peak_rss_anon"] > 0 and m["wall_seconds"] >= 0


def test_segments_of_unequal_length_exit_1(tmp_path, capsys):
    data = json.loads((TEXTS_DIR / "set.ids.json").read_text())
    data["segments"][0]["ids"] = data["segments"][0]["ids"][:5]
    (tmp_path / "ids.json").write_text(json.dumps(data))
    argv = ["teacher", "--source", "ref", "--ids", str(tmp_path / "ids.json"), "--checkpoint", str(tmp_path)]
    assert cli.main([*argv, "--out", str(tmp_path / "out")]) == 1
    assert "one length" in capsys.readouterr().err
