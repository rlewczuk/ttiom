# SPDX-License-Identifier: Apache-2.0
"""scripts/lib/machine.sh's TTIOM_TMP_DIR, load1 and io_full60, sourced by bash in a clean env with a scratch env file.

TMPDIR is the checkout's own directory, $TTIOM_TMP_DIR/<checkout dir name>, which scripts/clean-tmp removes.
load1 is the 1-minute load scripts/quickcheck prints, read from TTIOM_LOADAVG (default /proc/loadavg).
io_full60 is the I/O pressure it prints, the `full` line's avg60 of TTIOM_PRESSURE_IO (default /proc/pressure/io)."""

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
        if not k.startswith(("TTIOM_", "CCACHE_")) and k not in ("TMPDIR", "OMPI_MCA_btl_sm_backing_directory")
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
        timeout=45,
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


# The real two-line format, `some` first, with a `full` avg60 that differs from `some`'s.
PRESSURE_IO = """\
some avg10=3.10 avg60=7.25 avg300=4.00 total=123456789
full avg10=1.50 avg60=2.43 avg300=1.20 total=98765432
"""


def test_io_full60_prints_the_avg60_of_the_full_line_of_the_pressure_file(tmp_path):
    pressure = tmp_path / "io"
    pressure.write_text(PRESSURE_IO)
    result = source(tmp_path, "", then="io_full60", extra_env={"TTIOM_PRESSURE_IO": str(pressure)})
    assert (result.returncode, result.stdout, result.stderr) == (0, "2.43\n", "")


@pytest.mark.parametrize(
    "content",
    [None, "", "\n", "full avg10=1.50 avg60=x avg300=1.20 total=1\n", PRESSURE_IO.splitlines(keepends=True)[0]],
    ids=["missing", "empty", "blank", "not-a-number", "no-full-line"],
)
def test_io_full60_without_a_readable_pressure_prints_a_question_mark_and_succeeds(tmp_path, content):
    pressure = tmp_path / "io"
    if content is not None:
        pressure.write_text(content)
    result = source(tmp_path, "", then="io_full60", extra_env={"TTIOM_PRESSURE_IO": str(pressure)})
    assert (result.returncode, result.stdout, result.stderr) == (0, "?\n", "")


@pytest.mark.skipif(not os.path.exists("/proc/pressure/io"), reason="kernel without PSI")
def test_io_full60_reads_proc_pressure_io_by_default(tmp_path):
    result = source(tmp_path, "", then="io_full60")
    assert result.returncode == 0, result.stderr
    assert re.fullmatch(r"[0-9]+\.[0-9]+\n", result.stdout)


# configure_build's ccache launcher carries ccache's settings, so a plain `cmake --build build` compiles as the
# scripts do: one __FILE__ form per build dir, which doctest's file order relies on (0_blocks.cpp in dense_blocks).
MAIN = Path(
    subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
).parent
LAUNCHER = f"-DCMAKE_CXX_COMPILER_LAUNCHER=ccache;base_dir={MAIN};hash_dir=false"


def configure(tmp_path, cache=None):
    """Runs configure_build with a fake cmake and ccache first on PATH; returns (result, cmake's argument lines)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "cmake-calls"
    (bin_dir / "cmake").write_text(f'#!/bin/sh\nprintf "%s|" "$@" >> {calls}\necho >> {calls}\n')
    (bin_dir / "ccache").write_text("#!/bin/sh\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    build = tmp_path / "build"
    if cache is not None:
        build.mkdir()
        (build / "CMakeCache.txt").write_text(cache)
    result = source(
        tmp_path,
        "",
        then=f"configure_build {build} {tmp_path / 'log'} -DX=1",
        extra_env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
    )
    lines = calls.read_text().splitlines() if calls.exists() else []
    return result, [line.rstrip("|").split("|") for line in lines], build


def test_configure_build_of_a_fresh_dir_sets_the_launcher_with_ccaches_settings(tmp_path):
    result, calls, build = configure(tmp_path)
    assert result.returncode == 0, result.stderr
    assert calls == [
        ["-S", str(ROOT), "--preset", "default", "-B", str(build), LAUNCHER, "-DX=1"],
        ["--build", str(build), "--parallel"],
    ]


def test_configure_build_reconfigures_a_bare_ccache_launcher_once(tmp_path):
    result, calls, build = configure(tmp_path, "FOO:BOOL=ON\nCMAKE_CXX_COMPILER_LAUNCHER:UNINITIALIZED=ccache\n")
    assert result.returncode == 0, result.stderr
    assert calls == [["-S", str(ROOT), "-B", str(build), LAUNCHER], ["--build", str(build), "--parallel"]]
    assert "reconfigure" in (tmp_path / "log").read_text()


@pytest.mark.parametrize(
    "cache",
    [f"CMAKE_CXX_COMPILER_LAUNCHER:UNINITIALIZED={LAUNCHER.split('=', 1)[1]}\n", "FOO:BOOL=ON\n"],
    ids=["wanted-launcher", "no-launcher"],
)
def test_configure_build_with_the_wanted_or_no_launcher_only_builds(tmp_path, cache):
    result, calls, build = configure(tmp_path, cache)
    assert result.returncode == 0, result.stderr
    assert calls == [["--build", str(build), "--parallel"]]


def test_machine_sh_does_not_export_ccaches_settings(tmp_path):
    result = source(tmp_path, "", then='printf %s "${CCACHE_BASEDIR-unset} ${CCACHE_NOHASHDIR-unset}"')
    assert result.stdout == "unset unset"
