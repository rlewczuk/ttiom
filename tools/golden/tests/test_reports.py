# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden reports and readme, on a tmp refdata: no GPU."""

import json
import stat
import subprocess

import pytest

from ttiom_golden import REPO, cli, store

HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data" / "refdata"


BOUND = {"rel_l2": 5e-3, "rel_l2_at": [], "equal": True, "sets": True, "mean_kl": None, "top1": None}


def _report(prompt, mode, commit=HEAD, failures=(), bound=BOUND, **extra):
    return {
        "run": {"prompt": prompt, "set": "real", "mode": mode},
        "commit": commit,
        "torch": "2.11.0+cpu",
        "wall_s": 12.5,
        "peak_rss_anon": 3 * 10**9,
        "bound": bound,
        "failures": list(failures),
    } | extra


def _write(d, reports):
    d.mkdir(parents=True, exist_ok=True)
    for name, r in reports.items():
        (d / name).write_text(json.dumps(r))
    return d


def test_reports_publishes_a_read_only_set_with_a_manifest_and_the_readme(tmp_path, root):
    runs = _write(
        tmp_path / "runs",
        {
            "forced-s1.json": _report("s1", "forced"),
            "chain-s2.json": _report("s2", "chain", failures=[{"m": 1}]),
            "free-s2.json": _report("s2", "free", bound=None),
        },
    )

    assert cli.main(["reports", str(runs)]) == 0

    d = root / "reports" / f"ref-{HEAD}"
    manifest = json.loads((d / "manifest.json").read_text())
    tree = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{HEAD}:python/src/ttiom/ref"], capture_output=True)
    assert manifest["commit"] == HEAD and manifest["torch"] == "2.11.0+cpu"
    assert manifest["ref_tree"] == manifest["bounds_tree"] == tree.stdout.decode().strip()
    common = {"wall_s": 12.5, "peak_rss_anon": 3 * 10**9}
    assert manifest["runs"] == [
        {"file": "chain-s2.json", "prompt": "s2", "mode": "chain"}
        | common
        | {"bound": BOUND, "pass": False}
        | {"failures": 1},
        {"file": "forced-s1.json", "prompt": "s1", "mode": "forced"}
        | common
        | {"bound": BOUND, "pass": True}
        | {"failures": 0},
        {"file": "free-s2.json", "prompt": "s2", "mode": "free"}
        | common
        | {"bound": None, "pass": None}
        | {"failures": 0},
    ]
    assert json.loads((d / "forced-s1.json").read_text()) == _report("s1", "forced")
    assert stat.S_IMODE((d / "forced-s1.json").stat().st_mode) == 0o444 and stat.S_IMODE(d.stat().st_mode) == 0o555
    assert (root / "README.md").read_text() == (REPO / "docs" / "REFDATA.md").read_text()
    assert store.verify(root) == 5  # the three reports, the manifest and README.md


def test_reports_re_evaluated_later_name_the_tree_of_their_bounds(tmp_path, root):
    later = "0" * 40
    runs = _write(tmp_path / "runs", {"a.json": _report("s1", "forced", bounds_tree=later)})

    assert cli.main(["reports", str(runs)]) == 0

    manifest = json.loads((root / "reports" / f"ref-{HEAD}" / "manifest.json").read_text())
    assert manifest["bounds_tree"] == later and manifest["ref_tree"] != later


def test_reports_refuse_mixed_bounds_trees(tmp_path, root, capsys):
    runs = _write(
        tmp_path / "runs", {"a.json": _report("s1", "forced", bounds_tree="0" * 40), "b.json": _report("s2", "forced")}
    )

    assert cli.main(["reports", str(runs)]) == 1
    assert "bounds" in capsys.readouterr().err


@pytest.mark.parametrize(
    "reports",
    [
        {"a.json": _report("s1", "forced"), "b.json": _report("s2", "forced", commit="0" * 40)},
        {"a.json": _report("s1", "forced", commit=HEAD + "-dirty")},
        {"a.json": _report("s1", "forced", commit="unknown")},
    ],
    ids=["mixed", "dirty", "unknown"],
)
def test_reports_refuses_runs_not_from_one_commit(tmp_path, root, reports, capsys):
    assert cli.main(["reports", str(_write(tmp_path / "runs", reports))]) == 1
    assert "commit" in capsys.readouterr().err
    assert not (root / "reports").exists()


def test_reports_refuses_an_existing_set_and_an_empty_dir(tmp_path, root):
    runs = _write(tmp_path / "runs", {"a.json": _report("s1", "forced")})
    assert cli.main(["reports", str(runs)]) == 0
    assert cli.main(["reports", str(runs)]) == 1
    assert cli.main(["reports", str(_write(tmp_path / "empty", {}))]) == 1


def test_readme_refreshes_refdata_readme(root):
    root.mkdir(parents=True)
    (root / "README.md").write_text("old")

    assert cli.main(["readme"]) == 0

    assert (root / "README.md").read_text() == (REPO / "docs" / "REFDATA.md").read_text()
    assert store.verify(root) == 1
