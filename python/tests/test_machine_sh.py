# SPDX-License-Identifier: Apache-2.0
"""scripts/lib/machine.sh's TTIOM_TMP_DIR and load1, sourced by bash in a clean environment with a scratch env file.

TMPDIR is the checkout's own directory, $TTIOM_TMP_DIR/<checkout dir name>, which scripts/clean-tmp removes.
load1 is the 1-minute load scripts/quickcheck prints, read from TTIOM_LOADAVG (default /proc/loadavg)."""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def source(tmp_path, env_line, tmpdir=None, then='printf %s "${TMPDIR-unset}"', extra_env=None):
    env_file = tmp_path / "machine.env"
    env_file.write_text(env_line)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TTIOM_") and k not in ("TMPDIR", "OMPI_MCA_btl_sm_backing_directory")
    }
    env["TTIOM_ENV"] = str(env_file)
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)
    env.update(extra_env or {})
    return subprocess.run(
        ["bash", "-c", f". scripts/lib/machine.sh; {then}"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("inherited", [None, "/inherited/tmp"])
def test_tmp_dir_of_the_checkout_is_created_and_exported_as_tmpdir_over_an_inherited_one(tmp_path, inherited):
    tmp_dir = tmp_path / "big" / "tmp"
    result = source(tmp_path, f"TTIOM_TMP_DIR={tmp_dir}\n", inherited)
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(tmp_dir / ROOT.name)
    assert (tmp_dir / ROOT.name).is_dir()


def test_tmp_dir_of_the_checkout_holds_openmpis_shared_memory_segments(tmp_path):
    tmp_dir = tmp_path / "big"
    result = source(tmp_path, f"TTIOM_TMP_DIR={tmp_dir}\n", then='printf %s "$OMPI_MCA_btl_sm_backing_directory"')
    assert result.stdout == str(tmp_dir / ROOT.name)


def test_device_run_under_machine_sh_keeps_the_checkouts_tmpdir(tmp_path):
    tmp_dir = tmp_path / "big"
    result = source(tmp_path, f"TTIOM_TMP_DIR={tmp_dir}\n", then="scripts/device-run -- sh -c 'printf %s \"$TMPDIR\"'")
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(tmp_dir / ROOT.name)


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


def test_load1_prints_the_first_field_of_the_loadavg_file(tmp_path):
    loadavg = tmp_path / "loadavg"
    loadavg.write_text("2.52 4.39 3.56 2/887 1818679\n")
    result = source(tmp_path, "", then="load1", extra_env={"TTIOM_LOADAVG": str(loadavg)})
    assert (result.returncode, result.stdout, result.stderr) == (0, "2.52\n", "")


@pytest.mark.parametrize("content", [None, "", "\n", "x 1 2\n"], ids=["missing", "empty", "blank", "not-a-number"])
def test_load1_without_a_readable_load_prints_a_question_mark_and_succeeds(tmp_path, content):
    loadavg = tmp_path / "loadavg"
    if content is not None:
        loadavg.write_text(content)
    result = source(tmp_path, "", then="load1", extra_env={"TTIOM_LOADAVG": str(loadavg)})
    assert (result.returncode, result.stdout, result.stderr) == (0, "?\n", "")


def test_load1_reads_proc_loadavg_by_default(tmp_path):
    result = source(tmp_path, "", then="load1")
    assert result.returncode == 0, result.stderr
    assert re.fullmatch(r"[0-9]+\.[0-9]+\n", result.stdout)
