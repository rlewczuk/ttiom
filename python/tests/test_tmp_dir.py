# SPDX-License-Identifier: Apache-2.0
"""Where plain pytest puts tmp_path: a pytest subprocess with the shipped pytest.ini and conftest.py.

A real subprocess, not pytester: runpytest_subprocess forces --basetemp, and an in-process session would
leave tempfile.tempdir set in this one.
"""

import getpass
import os
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).parent
ROOT = TESTS.parent.parent

PRINT_TMP_PATH = """
def test_prints_tmp_path(tmp_path):
    print(f"TMP_PATH={tmp_path}")
"""


def inner_tmp_path(session_dir, **env_values):
    """tmp_path of a test in a pytest session in session_dir, with env_values over a clean environment."""
    session_dir.mkdir()
    (session_dir / "pytest.ini").write_text((ROOT / "pytest.ini").read_text())
    (session_dir / "conftest.py").write_text((TESTS / "conftest.py").read_text())
    (session_dir / "test_inner.py").write_text(PRINT_TMP_PATH)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TTIOM_") and k not in ("TMPDIR", "PYTEST_DEBUG_TEMPROOT", "PYTEST_ADDOPTS")
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-s", "-p", "no:cacheprovider", "test_inner.py"],
        cwd=session_dir,
        env=env | env_values,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    [line] = [line for line in result.stdout.splitlines() if "TMP_PATH=" in line]
    return Path(line.split("TMP_PATH=", 1)[1])


def assert_numbered_under(path, root):
    # pytest's default base temp: <root>/pytest-of-<user>/pytest-<n>/<test dir>
    relative = path.relative_to(root / f"pytest-of-{getpass.getuser()}")
    assert relative.parts[0].startswith("pytest-") and relative.parts[0][len("pytest-") :].isdigit(), path


def test_tmp_dir_of_the_checkout_holds_tmp_path_over_an_inherited_tmpdir(tmp_path):
    # The checkout is ttiom.paths' own (this one's), not the session directory's.
    tmp_dir = tmp_path / "big" / "tmp"
    inherited = tmp_path / "inherited"
    inherited.mkdir()
    path = inner_tmp_path(tmp_path / "session", TTIOM_TMP_DIR=str(tmp_dir), TMPDIR=str(inherited))
    assert_numbered_under(path, tmp_dir / ROOT.name)


def test_tmp_dir_of_the_checkout_stays_for_a_session_under_the_scripts(tmp_path):
    tmp_dir = tmp_path / "big"
    path = inner_tmp_path(tmp_path / "session", TTIOM_TMP_DIR=str(tmp_dir), TMPDIR=str(tmp_dir / ROOT.name))
    assert_numbered_under(path, tmp_dir / ROOT.name)


def test_tmp_dir_unset_leaves_tmp_path_under_tmpdir(tmp_path):
    inherited = tmp_path / "inherited"
    inherited.mkdir()
    path = inner_tmp_path(tmp_path / "session", TMPDIR=str(inherited))
    assert_numbered_under(path, inherited)
