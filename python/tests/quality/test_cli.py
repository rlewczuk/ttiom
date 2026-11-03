# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality's argument handling, exit codes, messages and files, run in-process through cli.main."""

import json

import pytest

from ttiom.quality import cli
from ttiom.quality.rows import Row, read_rows, write_rows

from .conftest import assert_matches_oracle, synthetic

HEADER = f"{'run':40s} {'segment':13s} {'pos':>5s} {'top1':>7s} {'KL':>8s} {'KL p99':>8s} {'PPL':>7s} {'PPL ref':>7s}"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli")
    teacher, run = synthetic()
    write_rows(d / "teacher.tsv", teacher)
    write_rows(d / "run.tsv", run)
    write_rows(d / "same.tsv", teacher)
    return d


def test_compare_prints_strata_s_table(files, capsys):
    assert cli.main(["compare", str(files / "teacher.tsv"), str(files / "run.tsv"), str(files / "same.tsv")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [f"reference: {files / 'teacher.tsv'}", HEADER]
    assert [line.split()[:2] for line in lines[2:]] == [["run.tsv", "all"], ["same.tsv", "all"]]
    assert lines[3].split()[2:6] == ["600", "100.00%", "0.00000", "0.0000"]


def test_compare_segments_and_json(files, capsys, oracle):
    out = files / "out" / "r.json"
    argv = ["compare", str(files / "teacher.tsv"), str(files / "run.tsv"), "--segments", "--json", str(out)]
    assert cli.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines[2:]] == ["code", "docs", "english", "all"]
    assert lines[2].split()[5] == "nan"  # no kl_p99 per segment
    result = json.loads(out.read_text())
    assert list(result) == [str(files / "run.tsv")]
    want = oracle.compare(oracle.read_run(str(files / "teacher.tsv")), oracle.read_run(str(files / "run.tsv")))
    assert_matches_oracle(result[str(files / "run.tsv")], want)


def test_target_mismatch_exits_1_naming_segment_and_position(files, tmp_path, capsys):
    run = read_rows(files / "run.tsv")
    r = run["english"][42]
    run["english"][42] = Row(r.pos, r.target + 1, r.logp_target, r.argmax, r.logp_argmax, r.logp_eos, r.top64)
    write_rows(tmp_path / "bad.tsv", {k: list(v.values()) for k, v in run.items()})
    assert cli.main(["compare", str(files / "teacher.tsv"), str(tmp_path / "bad.tsv")]) == 1
    assert "ttiom-quality: error: english pos 42: target" in capsys.readouterr().err


def test_missing_file_exits_1(files, tmp_path, capsys):
    assert cli.main(["compare", str(files / "teacher.tsv"), str(tmp_path / "none.tsv")]) == 1
    assert "ttiom-quality: error:" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["compare"], ["compare", "t.tsv"], ["nonsense"]])
def test_usage_errors_exit_2(argv, capsys):
    assert cli.main(argv) == 2
