# SPDX-License-Identifier: Apache-2.0
"""ttiom.quality.compare against Strata's compare (the vendored oracle), both reading the same files."""

import math

import pytest

from ttiom.quality import compare
from ttiom.quality.metrics import TargetMismatch
from ttiom.quality.rows import Row, read_rows, write_rows

from .conftest import SEGS, N, assert_matches_oracle, synthetic


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    teacher, run = synthetic()
    write_rows(d / "teacher.tsv", teacher)
    write_rows(d / "run.tsv", run)
    return d / "teacher.tsv", d / "run.tsv"


def test_synthetic_matches_the_oracle(files, oracle):
    teacher, run = files
    theirs = oracle.compare(oracle.read_run(str(teacher)), oracle.read_run(str(run)))
    assert theirs["all"]["positions"] == 3 * N - 3 and 0 < theirs["all"]["kl"]
    assert_matches_oracle(compare(read_rows(teacher), read_rows(run)), theirs)


def test_self_compare(files, oracle):
    rows = read_rows(files[0])
    ours = compare(rows, rows)
    assert_matches_oracle(ours, oracle.compare(oracle.read_run(str(files[0])), oracle.read_run(str(files[0]))))
    for seg, v in ours.items():
        assert v["kl"] == 0 and v["top1"] == 1.0 and v["ppl"] == v["ppl_ref"], seg
    assert ours["all"]["kl_p99"] == 0


def test_kl_p99_only_in_all(files):
    ours = compare(read_rows(files[0]), read_rows(files[1]))
    assert [k for k in ours if "kl_p99" in ours[k]] == ["all"]


def test_segments_in_the_teacher_s_order(files):
    teacher, run = read_rows(files[0]), read_rows(files[1])
    ours = compare(teacher, dict(reversed(run.items())))
    assert list(ours) == [*SEGS, "all"]


def test_a_target_mismatch_names_segment_and_position(files):
    teacher, run = read_rows(files[0]), read_rows(files[1])
    r = run["docs"][17]
    run["docs"][17] = Row(r.pos, r.target + 1, r.logp_target, r.argmax, r.logp_argmax, r.logp_eos, r.top64)
    with pytest.raises(TargetMismatch, match=r"^docs pos 17: target"):
        compare(teacher, run)


def test_no_shared_positions():
    ours = compare({"code": {}}, {"code": {}})
    assert list(ours) == ["all"] and ours["all"]["positions"] == 0 and math.isnan(ours["all"]["kl_p99"])
