# SPDX-License-Identifier: Apache-2.0
# The path options, ttiom_add_test() and its guard, through scratch CMake projects that include the real
# cmake/ files and run under real cmake and ctest. They need no tt-metal, and most need no compiler.
import fcntl
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
ROOT = TESTS.parent.parent
# ctest's line for a finished test, e.g. "1/3 Test #1: needs_model ......***Skipped   0.00 sec".
RESULT = re.compile(r"^\d+/\d+ Test +#\d+: (\S+) \.+ *(?:\*\*\*)?(\w+)", re.MULTILINE)


def clean_env(**variables):
    # No inherited TTIOM_* variable (machine.env, an outer device-run) reaches cmake, ctest or the tests.
    env = {name: value for name, value in os.environ.items() if not name.startswith("TTIOM_")}
    env.update(variables)
    return env


class Scratch:
    """A CMake project in a temporary directory, its build directory, and ctest's view of it."""

    def __init__(self, path):
        self.source = path / "src"
        self.build = path / "build"

    def configure(self, body, *args, languages="NONE", check=True):
        self.source.mkdir(parents=True, exist_ok=True)
        (self.source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.22)\n"
            f"project(scratch LANGUAGES {languages})\n"
            f'include("{ROOT}/cmake/TtiomTest.cmake")\n'
            "enable_testing()\n" + body
        )
        result = subprocess.run(
            ["cmake", "-S", self.source, "-B", self.build, "-G", "Ninja", *args],
            env=clean_env(),
            capture_output=True,
            text=True,
        )
        if check and result.returncode != 0:
            pytest.fail(f"configure failed:\n{result.stdout}\n{result.stderr}")
        return result

    def run(self, *args, **variables):
        """Runs ctest -V with these arguments, and these variables added to the clean environment:
        ({test: status}, output)."""
        result = subprocess.run(
            ["ctest", "--test-dir", self.build, "-V", *args],
            env=clean_env(**variables),
            capture_output=True,
            text=True,
        )
        return dict(RESULT.findall(result.stdout)), result.stdout

    def registered(self):
        """{test: {property: value}}, as ctest --show-only=json-v1 lists them."""
        result = subprocess.run(
            ["ctest", "--test-dir", self.build, "--show-only=json-v1"],
            env=clean_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        tests = json.loads(result.stdout)["tests"]
        return {test["name"]: {p["name"]: p["value"] for p in test.get("properties", [])} for test in tests}


@pytest.fixture
def scratch(tmp_path):
    return Scratch(tmp_path)


@pytest.mark.parametrize("factor", ["0", "abc"])
def test_a_timeout_factor_that_is_not_a_positive_integer_fails_the_configure(scratch, factor):
    result = scratch.configure("", f"-DTTIOM_TEST_TIMEOUT_FACTOR={factor}", check=False)
    assert result.returncode != 0
    assert "TTIOM_TEST_TIMEOUT_FACTOR must be a positive integer" in result.stderr


@pytest.mark.parametrize(
    ("args", "timeouts"),
    [
        (
            [],
            {"on_host": 120, "on_device": 120, "on_model": 7200, "on_long": 3600, "own": 300, "own_ram": 300},
        ),
        (
            ["-DTTIOM_TEST_TIMEOUT_FACTOR=20"],
            {"on_host": 2400, "on_device": 2400, "on_model": 144000, "on_long": 72000, "own": 6000, "own_ram": 6000},
        ),
        (
            ["-DTTIOM_TEST_TAKE_LOCKS=ON"],
            {"on_host": 120, "on_device": 1080, "on_model": 7200, "on_long": 3600, "own": 300, "own_ram": 1260},
        ),
        (
            ["-DTTIOM_TEST_TAKE_LOCKS=ON", "-DTTIOM_TEST_TIMEOUT_FACTOR=20"],
            {"on_host": 2400, "on_device": 3360, "on_model": 144000, "on_long": 72000, "own": 6000, "own_ram": 6960},
        ),
    ],
    ids=["default", "factor 20", "take locks", "take locks, factor 20"],
)
def test_the_timeout_is_the_label_default_or_its_own_times_the_factor_plus_a_lock_margin_when_taking_locks(
    scratch, args, timeouts
):
    # Taking locks, a test with locks gets 960 s more, so that its device-run, not ctest, stops it and resets.
    scratch.configure(
        "ttiom_add_test(NAME on_host COMMAND true LABEL host)\n"
        "ttiom_add_test(NAME on_device COMMAND true LABEL device)\n"
        "ttiom_add_test(NAME on_model COMMAND true LABEL model)\n"
        "ttiom_add_test(NAME on_long COMMAND true LABEL long)\n"
        "ttiom_add_test(NAME own COMMAND true LABEL host TIMEOUT 300)\n"
        "ttiom_add_test(NAME own_ram COMMAND true LABEL host TIMEOUT 300 LOCKS ram)\n",
        *args,
    )
    assert {name: properties["TIMEOUT"] for name, properties in scratch.registered().items()} == timeouts


def test_a_long_test_is_left_out_of_the_default_labels(scratch):
    scratch.configure(
        "ttiom_add_test(NAME on_host COMMAND true LABEL host)\n"
        "ttiom_add_test(NAME on_long COMMAND true LABEL long LOCKS device)\n"
    )
    assert {name: properties["LABELS"] for name, properties in scratch.registered().items()} == {
        "on_host": ["host"],
        "on_long": ["long"],
    }
    statuses, _ = scratch.run("-L", "host|device")
    assert statuses == {"on_host": "Passed"}


def test_the_exit_status_of_the_command_decides_pass_or_fail(scratch):
    scratch.configure(
        'ttiom_add_test(NAME exits_3 COMMAND sh -c "exit 3" LABEL host)\n'
        'ttiom_add_test(NAME exits_0 COMMAND sh -c "exit 0" LABEL host)\n'
    )
    statuses, _ = scratch.run()
    assert statuses == {"exits_3": "Failed", "exits_0": "Passed"}


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            "NAME t COMMAND true",
            "ttiom_add_test(t): LABEL is missing; use one of host, device, model, long",
            id="no LABEL",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL gpu",
            "ttiom_add_test(t): LABEL gpu is not one of host, device, model, long",
            id="LABEL gpu",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host LOCKS disk",
            "ttiom_add_test(t): LOCKS disk is not one of device, ram",
            id="LOCKS disk",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host NEEDS TTIOM_FOO",
            "ttiom_add_test(t): NEEDS TTIOM_FOO is not one of TTIOM_MODEL_DIR, TTIOM_DATA_DIR,",
            id="NEEDS TTIOM_FOO",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host TIMEOUT 1.5",
            "ttiom_add_test(t): TIMEOUT 1.5 is not a positive integer",
            id="TIMEOUT 1.5",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host TIMEOUT",
            "ttiom_add_test(t): TIMEOUT has no value",
            id="TIMEOUT without a value",
        ),
        pytest.param("COMMAND true LABEL host", "ttiom_add_test(): NAME is missing", id="no NAME"),
        pytest.param("NAME t LABEL host", "ttiom_add_test(t): COMMAND is missing", id="no COMMAND"),
        pytest.param(
            "t COMMAND true LABEL host",
            "ttiom_add_test(): unexpected arguments: t",
            id="unexpected argument",
        ),
    ],
)
def test_a_bad_argument_fails_the_configure_naming_it(scratch, call, message):
    result = scratch.configure(f"ttiom_add_test({call})\n", check=False)
    assert result.returncode != 0
    # cmake wraps long messages.
    assert message in " ".join(result.stderr.split())


SHOW_MODEL_DIR = "ttiom_add_test(NAME show COMMAND printenv TTIOM_MODEL_DIR LABEL host)\n"


def test_a_test_sees_a_path_option_from_ctest_environment_while_the_cache_is_empty(scratch):
    scratch.configure(SHOW_MODEL_DIR)
    statuses, output = scratch.run(TTIOM_MODEL_DIR="/tmp/from-env")
    assert statuses == {"show": "Passed"}
    assert "1: /tmp/from-env\n" in output


def test_the_cache_value_of_a_path_option_wins_over_ctest_environment(scratch):
    scratch.configure(SHOW_MODEL_DIR, "-DTTIOM_MODEL_DIR=/tmp/from-cache")
    statuses, output = scratch.run(TTIOM_MODEL_DIR="/tmp/from-env")
    assert statuses == {"show": "Passed"}
    assert "1: /tmp/from-cache\n" in output
    assert "1: /tmp/from-env\n" not in output


NEEDS_MODEL_DIR = "ttiom_add_test(NAME needs_model COMMAND true LABEL host NEEDS TTIOM_MODEL_DIR)\n"


@pytest.mark.parametrize("environment", [{}, {"TTIOM_MODEL_DIR": ""}], ids=["unset", "empty"])
def test_a_test_whose_needs_option_is_empty_is_skipped_naming_it(scratch, environment):
    scratch.configure(NEEDS_MODEL_DIR)
    statuses, output = scratch.run(**environment)
    assert statuses == {"needs_model": "Skipped"}
    assert "SKIP: needs_model needs TTIOM_MODEL_DIR\n" in output


def test_a_test_whose_needs_option_is_set_runs(scratch):
    scratch.configure(NEEDS_MODEL_DIR)
    statuses, _ = scratch.run(TTIOM_MODEL_DIR="/tmp/model")
    assert statuses == {"needs_model": "Passed"}


@pytest.mark.parametrize(
    ("call", "lock"),
    [
        ("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)", "ram"),
        ("ttiom_add_test(NAME t COMMAND true LABEL device)", "device"),
    ],
    ids=["LOCKS ram", "LABEL device"],
)
def test_a_test_whose_lock_is_not_held_is_skipped_naming_device_run(scratch, call, lock):
    scratch.configure(call + "\n")
    statuses, output = scratch.run()
    assert statuses == {"t": "Skipped"}
    assert f"SKIP: t needs the {lock} lock; run it through scripts/device-run --{lock}\n" in output


@pytest.mark.parametrize(
    ("call", "held"),
    [
        ("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)", "ram"),
        ("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)", " ram , device "),
        ("ttiom_add_test(NAME t COMMAND true LABEL device)", "device"),
        ("ttiom_add_test(NAME t COMMAND true LABEL device LOCKS ram device)", "device,,ram,"),
    ],
)
def test_a_test_whose_locks_are_held_runs(scratch, call, held):
    scratch.configure(call + "\n")
    statuses, _ = scratch.run(TTIOM_LOCKS_HELD=held)
    assert statuses == {"t": "Passed"}


# Configured with TTIOM_TEST_TAKE_LOCKS=ON, the guard takes a test's own locks through scripts/device-run.


class Locks:
    """A scratch machine.env for device-run: a lock directory, and a fake reset that logs to tmp/resets."""

    def __init__(self, tmp):
        tmp.mkdir()
        self.dir = tmp / "locks"
        self.resets = tmp / "resets"
        reset = tmp / "reset"
        reset.write_text(f"#!/bin/sh\necho reset >> {self.resets}\n")
        reset.chmod(0o755)
        self.env_file = tmp / "machine.env"
        self.env_file.write_text(f"TTIOM_LOCK_DIR={self.dir}\nTTIOM_DEVICE_RESET={reset}\n")

    TAKE = "-DTTIOM_TEST_TAKE_LOCKS=ON"

    def env(self, **variables):
        """ctest's variables for device-run on this machine."""
        return {"TTIOM_ENV": str(self.env_file), **variables}

    def reset_count(self):
        return len(self.resets.read_text().split()) if self.resets.exists() else 0


@pytest.fixture
def locks(tmp_path):
    return Locks(tmp_path / "machine")


SHOW_HELD = r'COMMAND sh -c "echo held=\${TTIOM_LOCKS_HELD-unset}"'


@pytest.mark.parametrize(
    ("call", "held"),
    [
        (f"NAME t {SHOW_HELD} LABEL host LOCKS ram", "ram"),
        (f"NAME t {SHOW_HELD} LABEL device", "device"),
        (f"NAME t {SHOW_HELD} LABEL model LOCKS ram device", "device,ram"),
        (f"NAME t {SHOW_HELD} LABEL host", "unset"),
    ],
    ids=["LOCKS ram", "LABEL device", "both", "no locks"],
)
def test_take_locks_runs_a_test_under_exactly_its_own_locks(scratch, locks, call, held):
    scratch.configure(f"ttiom_add_test({call})\n", Locks.TAKE)
    statuses, output = scratch.run(**locks.env())
    assert statuses == {"t": "Passed"}, output
    assert f"1: held={held}\n" in output
    assert ("device-run:" in output) == (held != "unset")


def test_take_locks_resets_the_device_after_a_failing_device_test_only(scratch, locks):
    scratch.configure(
        'ttiom_add_test(NAME device_fails COMMAND sh -c "exit 3" LABEL device)\n'
        "ttiom_add_test(NAME device_passes COMMAND true LABEL device)\n"
        'ttiom_add_test(NAME ram_fails COMMAND sh -c "exit 3" LABEL host LOCKS ram)\n',
        Locks.TAKE,
    )
    statuses, output = scratch.run(**locks.env())
    assert statuses == {"device_fails": "Failed", "device_passes": "Passed", "ram_fails": "Failed"}, output
    assert locks.reset_count() == 1


def test_take_locks_stops_a_test_at_its_own_timeout_through_device_run(scratch, locks):
    scratch.configure("ttiom_add_test(NAME t COMMAND sleep 60 LABEL host TIMEOUT 1 LOCKS ram)\n", Locks.TAKE)
    statuses, output = scratch.run(**locks.env())
    assert statuses == {"t": "Failed"}, output
    assert "device-run: timeout after 1 s; stopping the job" in output


def test_take_locks_fails_a_test_whose_lock_stays_busy_instead_of_skipping_it(scratch, locks):
    scratch.configure("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)\n", Locks.TAKE)
    locks.dir.mkdir()
    with open(locks.dir / "ram.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        statuses, output = scratch.run(**locks.env(TTIOM_TEST_LOCK_WAIT="1"))
    assert statuses == {"t": "Failed"}, output
    assert "device-run: ram.lock busy for 1 s; job not run" in output


@pytest.mark.parametrize("args", [[], ["-DTTIOM_TEST_TAKE_LOCKS=OFF"]], ids=["unset", "OFF"])
def test_without_take_locks_a_test_whose_lock_is_not_held_is_still_skipped(scratch, locks, args):
    # Set in the environment it takes no lock either: a build without the option has no TIMEOUT margin.
    scratch.configure("ttiom_add_test(NAME t COMMAND true LABEL device)\n", *args)
    statuses, output = scratch.run(**locks.env(TTIOM_TEST_TAKE_LOCKS="1"))
    assert statuses == {"t": "Skipped"}, output
    assert "device-run:" not in output


PATHS_TEST = r"""
#include <doctest/doctest.h>

#include <stdexcept>

#include "test_paths.hpp"

TEST_CASE("require_path gives the value of a set option") {
    CHECK(ttiom::test::require_path("TTIOM_DATA_DIR") == "/tmp/ttiom-data");
}

TEST_CASE("require_path throws naming an empty option") {
    CHECK_THROWS_WITH_AS(ttiom::test::require_path("TTIOM_MODEL_DIR"),
                         "TTIOM_MODEL_DIR is not set; see README \"Path options\"", std::runtime_error);
}
"""


@pytest.fixture(scope="module")
def cxx(tmp_path_factory):
    """A project configured and built once, with TTIOM_DATA_DIR set in its cache. Its tests: paths, a doctest
    executable on ttiom_test_main; then tests of its own executable target, an imported one, a script and a
    program."""
    scratch = Scratch(tmp_path_factory.mktemp("cxx"))
    scratch.source.mkdir()
    (scratch.source / "test_paths.cpp").write_text(PATHS_TEST)
    (scratch.source / "main.cpp").write_text("int main() { return 0; }\n")
    script = scratch.source / "script.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    scratch.configure(
        "set(CMAKE_CXX_STANDARD 20)\n"
        "find_package(doctest CONFIG REQUIRED)\n"
        f'add_subdirectory("{ROOT}/test/support" support)\n'
        "add_executable(test_paths test_paths.cpp)\n"
        "target_link_libraries(test_paths PRIVATE ttiom_test_main)\n"
        "ttiom_add_test(NAME paths COMMAND test_paths LABEL host)\n"
        "add_executable(prog main.cpp)\n"
        "ttiom_add_test(NAME target COMMAND prog LABEL host)\n"
        "add_executable(imported_true IMPORTED)\n"
        "set_target_properties(imported_true PROPERTIES IMPORTED_LOCATION /bin/true)\n"
        "ttiom_add_test(NAME imported COMMAND imported_true LABEL host)\n"
        "ttiom_add_test(NAME script COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/script.sh LABEL host)\n"
        "ttiom_add_test(NAME program COMMAND /bin/true LABEL host)\n",
        "-DTTIOM_DATA_DIR=/tmp/ttiom-data",
        languages="CXX",
    )
    build = subprocess.run(["cmake", "--build", scratch.build], env=clean_env(), capture_output=True, text=True)
    if build.returncode != 0:
        pytest.fail(f"build failed:\n{build.stdout}\n{build.stderr}")
    return scratch


@pytest.fixture
def recorder(tmp_path):
    """A TTIOM_TEST_WRAPPER of two words, and its log: the script records its arguments, then runs the command
    after the first one."""
    log = tmp_path / "wrapped.log"
    script = tmp_path / "record.sh"
    script.write_text(f'#!/bin/sh\necho "$*" >> {log}\nshift\nexec "$@"\n')
    script.chmod(0o755)
    return f"{script} extra-word", log


def test_only_a_test_whose_command_is_an_own_executable_target_runs_through_the_wrapper(cxx, recorder):
    wrapper, log = recorder
    statuses, _ = cxx.run("-E", "^paths$", TTIOM_TEST_WRAPPER=wrapper)
    assert statuses == {"target": "Passed", "imported": "Passed", "script": "Passed", "program": "Passed"}
    assert log.read_text().splitlines() == [f"extra-word {cxx.build / 'prog'}"]


def test_without_a_wrapper_an_executable_target_runs_directly(cxx):
    statuses, _ = cxx.run("-E", "^paths$")
    assert statuses == {"target": "Passed", "imported": "Passed", "script": "Passed", "program": "Passed"}


@pytest.mark.parametrize("environment", [{}, {"TTIOM_MODEL_DIR": ""}], ids=["unset", "empty"])
def test_require_path_gives_a_set_option_and_throws_naming_an_empty_one(cxx, environment):
    statuses, output = cxx.run("-R", "^paths$", **environment)
    assert statuses == {"paths": "Passed"}, output
    assert "test cases: 2 | 2 passed" in output


def test_a_doctest_executable_appends_each_case_and_its_seconds_to_ttiom_test_times(cxx, tmp_path):
    times = tmp_path / "times.tsv"
    statuses, output = cxx.run("-R", "^paths$", TTIOM_TEST_TIMES=str(times))
    assert statuses == {"paths": "Passed"}, output
    rows = [line.split("\t") for line in times.read_text().splitlines()]
    assert [(name, case) for _, name, case in rows] == [
        ("paths", "require_path gives the value of a set option"),
        ("paths", "require_path throws naming an empty option"),
    ]
    assert all(float(seconds) >= 0 for seconds, _, _ in rows)
