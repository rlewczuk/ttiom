# SPDX-License-Identifier: Apache-2.0
"""A fake score run's rows file against the raw score events (Epic spec § Strata rows)."""

import json
import math

import pytest

from ttiom.client import Engine
from ttiom.eval.runs import fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows, write_rows

from .conftest import T

EOS = 1


@pytest.fixture(scope="module")
def scored(engine_bin, tmp_path_factory):
    ids = fake_ids(range(1000))
    with Engine(engine=engine_bin, fake=True) as engine:
        engine.wait_ready(T)
        rows = score_segments(engine, {"code": ids}, timeout=T)
        events = engine.score(ids, timeout=T).events  # the same request again: the fake is deterministic
    path = tmp_path_factory.mktemp("rows") / "run.tsv"
    write_rows(path, rows, eos=EOS)
    return ids, events, path


def test_fake_ids():
    assert fake_ids([0, 1, 255, 256, 129279]) == [3, 4, 258, 3, 3 + 129279 % 256]


def test_every_field_is_the_event_rounded(scored):
    ids, events, path = scored
    lines = path.read_text().splitlines()
    assert len(lines) == 999 == len(events)
    for line, e in zip(lines, events, strict=True):
        f = line.split("\t")
        assert len(f) == 72
        assert f[0] == str(e["pos"]) and f[1] == str(e["target"]) == str(ids[e["pos"] + 1])
        assert f[2] == f"{e['logp']:.6f}"
        assert f[3] == str(e["argmax"]) and f[4] == f"{e['logp_argmax']:.6f}"
        assert f[5] == str(int(e["argmax"] == e["target"]))
        assert f[6] == f"{e['logp_eos']:.6f}"
        assert f[8:] == [f"{i}:{lp:.6f}" for i, lp in e["top"]]
        # Epic spec § Strata rows
        lp, le = e["logp"], e["logp_eos"]
        noeos = lp if e["target"] == EOS else math.log(max(1e-300, math.exp(lp) / max(1e-300, 1 - math.exp(le))))
        assert abs(float(f[7]) - noeos) <= 1e-6


def test_seg_json(scored):
    _, events, path = scored
    (seg,) = json.loads(path.with_name("run.tsv.seg.json").read_text())["segments"]
    n = len(events)
    assert (seg["name"], seg["first_line"], seg["end_line"], seg["n"]) == ("code", 0, 999, 999)
    assert abs(seg["ppl"] - math.exp(-sum(e["logp"] for e in events) / n)) <= 1e-6
    assert abs(seg["top1"] - sum(e["argmax"] == e["target"] for e in events) / n) <= 1e-6


def test_compare_with_itself(scored):
    rows = read_rows(scored[2])
    res = compare(rows, rows)["all"]
    assert res["positions"] == 999 and res["kl"] <= 1e-9 and res["top1"] == 1.0
