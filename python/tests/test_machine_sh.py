# SPDX-License-Identifier: Apache-2.0
"""scripts/lib/machine.sh's TTIOM_TMP_DIR, sourced by bash in a clean environment with a scratch env file."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def source(tmp_path, env_line, tmpdir=None):
    env_file = tmp_path / "machine.env"
    env_file.write_text(env_line)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TTIOM_") and k != "TMPDIR"}
    env["TTIOM_ENV"] = str(env_file)
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)
    return subprocess.run(
        ["bash", "-c", '. scripts/lib/machine.sh; printf %s "${TMPDIR-unset}"'],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("inherited", [None, "/inherited/tmp"])
def test_tmp_dir_is_created_and_exported_as_tmpdir_over_an_inherited_one(tmp_path, inherited):
    tmp_dir = tmp_path / "big" / "tmp"
    result = source(tmp_path, f"TTIOM_TMP_DIR={tmp_dir}\n", inherited)
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(tmp_dir)
    assert tmp_dir.is_dir()


@pytest.mark.parametrize("inherited", [None, "/inherited/tmp"])
def test_tmp_dir_unset_leaves_tmpdir_as_it_is(tmp_path, inherited):
    result = source(tmp_path, "", inherited)
    assert result.returncode == 0, result.stderr
    assert result.stdout == (inherited or "unset")


def test_tmp_dir_that_cannot_be_made_exits_64(tmp_path):
    (tmp_path / "file").write_text("")
    result = source(tmp_path, f"TTIOM_TMP_DIR={tmp_path / 'file' / 'x'}\n")
    assert result.returncode == 64
    assert "TTIOM_TMP_DIR" in result.stderr
