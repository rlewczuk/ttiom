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
# It links with mold when TTIOM_MOLD (default: `command -v mold`) names one, and the launcher carries max_size when
# the machine value TTIOM_CCACHE_SIZE is set.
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
SIZED_LAUNCHER = f"{LAUNCHER};max_size=30G"
MOLD = "-DCMAKE_LINKER_TYPE=MOLD"


def cached(launcher_arg):
    """The CMakeCache.txt line of a launcher given as its -D argument."""
    return f"CMAKE_CXX_COMPILER_LAUNCHER:UNINITIALIZED={launcher_arg.split('=', 1)[1]}\n"


LINKER_MOLD = "CMAKE_LINKER_TYPE:UNINITIALIZED=MOLD\n"


def configure(tmp_path, cache=None, mold="/usr/bin/mold", env_line=""):
    """Runs configure_build with a fake cmake and ccache first on PATH and TTIOM_MOLD=mold ("" for no mold);
    returns (result, cmake's argument lines, the build dir)."""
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
        env_line,
        then=f"configure_build {build} {tmp_path / 'log'} -DX=1",
        extra_env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "TTIOM_MOLD": mold},
    )
    lines = calls.read_text().splitlines() if calls.exists() else []
    return result, [line.rstrip("|").split("|") for line in lines], build


def test_configure_build_of_a_fresh_dir_sets_the_launcher_with_ccaches_settings_and_mold(tmp_path):
    result, calls, build = configure(tmp_path)
    assert result.returncode == 0, result.stderr
    assert calls == [
        ["-S", str(ROOT), "--preset", "default", "-B", str(build), LAUNCHER, MOLD, "-DX=1"],
        ["--build", str(build), "--parallel"],
    ]


def test_configure_build_of_a_fresh_dir_without_mold_keeps_the_default_linker(tmp_path):
    result, calls, build = configure(tmp_path, mold="")
    assert result.returncode == 0, result.stderr
    assert calls == [
        ["-S", str(ROOT), "--preset", "default", "-B", str(build), LAUNCHER, "-DX=1"],
        ["--build", str(build), "--parallel"],
    ]


def test_configure_build_of_a_fresh_dir_puts_the_machines_ccache_size_in_the_launcher(tmp_path):
    result, calls, build = configure(tmp_path, env_line="TTIOM_CCACHE_SIZE=30G\n")
    assert result.returncode == 0, result.stderr
    assert calls[0] == ["-S", str(ROOT), "--preset", "default", "-B", str(build), SIZED_LAUNCHER, MOLD, "-DX=1"]


@pytest.mark.parametrize(
    "cache, mold, env_line, args",
    [
        (
            "FOO:BOOL=ON\nCMAKE_CXX_COMPILER_LAUNCHER:UNINITIALIZED=ccache\n" + LINKER_MOLD,
            "/usr/bin/mold",
            "",
            [LAUNCHER],
        ),
        ("CMAKE_CXX_COMPILER_LAUNCHER:UNINITIALIZED=ccache\n", "", "", [LAUNCHER]),
        (cached(LAUNCHER), "/usr/bin/mold", "", [MOLD]),
        ("CMAKE_CXX_COMPILER_LAUNCHER:UNINITIALIZED=ccache\n", "/usr/bin/mold", "", [LAUNCHER, MOLD]),
        (cached(LAUNCHER) + LINKER_MOLD, "/usr/bin/mold", "TTIOM_CCACHE_SIZE=30G\n", [SIZED_LAUNCHER]),
        (cached(SIZED_LAUNCHER) + LINKER_MOLD, "/usr/bin/mold", "", [LAUNCHER]),
    ],
    ids=["bare-launcher", "bare-launcher-no-mold", "no-linker-type", "both-in-one-call", "size-added", "size-removed"],
)
def test_configure_build_reconfigures_an_older_launcher_or_a_missing_linker_type_once(
    tmp_path, cache, mold, env_line, args
):
    result, calls, build = configure(tmp_path, cache, mold=mold, env_line=env_line)
    assert result.returncode == 0, result.stderr
    assert calls == [["-S", str(ROOT), "-B", str(build), *args], ["--build", str(build), "--parallel"]]
    assert "reconfigure" in (tmp_path / "log").read_text()


@pytest.mark.parametrize(
    "cache, mold, env_line",
    [
        (cached(LAUNCHER) + LINKER_MOLD, "/usr/bin/mold", ""),
        (cached(SIZED_LAUNCHER) + LINKER_MOLD, "/usr/bin/mold", "TTIOM_CCACHE_SIZE=30G\n"),
        ("FOO:BOOL=ON\n" + LINKER_MOLD, "/usr/bin/mold", ""),
        (cached(LAUNCHER), "", ""),
        ("FOO:BOOL=ON\n", "", ""),
        (cached(LAUNCHER) + "CMAKE_LINKER_TYPE:STRING=BFD\n", "/usr/bin/mold", ""),
    ],
    ids=["wanted", "wanted-sized", "no-launcher", "no-mold", "no-launcher-no-mold", "other-linker-type"],
)
def test_configure_build_with_the_wanted_settings_or_ones_it_does_not_own_only_builds(tmp_path, cache, mold, env_line):
    result, calls, build = configure(tmp_path, cache, mold=mold, env_line=env_line)
    assert result.returncode == 0, result.stderr
    assert calls == [["--build", str(build), "--parallel"]]


def test_machine_sh_does_not_export_ccaches_settings(tmp_path):
    result = source(tmp_path, "", then='printf %s "${CCACHE_BASEDIR-unset} ${CCACHE_NOHASHDIR-unset}"')
    assert result.stdout == "unset unset"
