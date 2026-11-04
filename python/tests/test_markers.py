# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

TESTS = Path(__file__).parent
ROOT = TESTS.parent.parent


@pytest.fixture
def inner(pytester, monkeypatch):
    # The inner session gets the shipped pytest.ini and conftest.py, and not the outer TTIOM_LOCKS_HELD or
    # TTIOM_MODEL_DIR (an outer device-run or machine.env may set them), nor the outer per-case times file.
    pytester.makeini((ROOT / "pytest.ini").read_text())
    pytester.makeconftest((TESTS / "conftest.py").read_text())
    for name in ("TTIOM_LOCKS_HELD", "TTIOM_MODEL_DIR", "TTIOM_TEST_TIMES", "TTIOM_TEST_NAME"):
        monkeypatch.delenv(name, raising=False)
    return pytester


NEEDS_MODEL_DIR = """
import pytest

@pytest.mark.needs("TTIOM_MODEL_DIR")
def test_uses_the_model():
    pass
"""


def test_needs_skips_naming_the_option_while_it_is_unset(inner):
    inner.makepyfile(test_model=NEEDS_MODEL_DIR)
    result = inner.runpytest("-rs", "test_model.py")
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["SKIPPED * needs TTIOM_MODEL_DIR"])


def test_needs_skips_while_the_option_is_empty(inner, monkeypatch):
    monkeypatch.setenv("TTIOM_MODEL_DIR", "")
    inner.makepyfile(test_model=NEEDS_MODEL_DIR)
    result = inner.runpytest("-rs", "test_model.py")
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["SKIPPED * needs TTIOM_MODEL_DIR"])


def test_needs_runs_the_test_once_the_option_is_set(inner, monkeypatch, tmp_path):
    monkeypatch.setenv("TTIOM_MODEL_DIR", str(tmp_path))
    inner.makepyfile(test_model=NEEDS_MODEL_DIR)
    inner.runpytest("test_model.py").assert_outcomes(passed=1)


def test_needs_errors_on_a_name_that_is_not_a_path_option(inner):
    inner.makepyfile(
        test_typo="""
        import pytest

        @pytest.mark.needs("TTIOM_MODELDIR")
        def test_uses_the_model():
            pass
        """
    )
    result = inner.runpytest("test_typo.py")
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*ValueError: TTIOM_MODELDIR is not a path option*"])


LOCK_TESTS = """
import pytest

@pytest.mark.device
def test_on_the_device():
    pass

@pytest.mark.ram
def test_with_most_of_the_ram():
    pass
"""


def test_lock_markers_skip_naming_device_run_when_no_lock_is_held(inner):
    inner.makepyfile(test_locks=LOCK_TESTS)
    result = inner.runpytest("-rs", "test_locks.py")
    result.assert_outcomes(skipped=2)
    result.stdout.fnmatch_lines(
        [
            "SKIPPED * needs the device lock: run under scripts/device-run --device",
            "SKIPPED * needs the ram lock: run under scripts/device-run --ram",
        ],
        consecutive=False,
    )


@pytest.mark.parametrize(("held", "runs", "skips"), [("device", "device", "ram"), ("ram", "ram", "device")])
def test_lock_markers_run_only_the_tests_whose_lock_is_held(inner, monkeypatch, held, runs, skips):
    monkeypatch.setenv("TTIOM_LOCKS_HELD", held)
    inner.makepyfile(test_locks=LOCK_TESTS)
    result = inner.runpytest("-rs", "test_locks.py")
    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines([f"SKIPPED * needs the {skips} lock: *"])


@pytest.mark.parametrize("held", ["device,ram", " ram , device ", "device,,ram,"])
def test_lock_markers_run_when_both_locks_are_held(inner, monkeypatch, held):
    monkeypatch.setenv("TTIOM_LOCKS_HELD", held)
    inner.makepyfile(test_locks=LOCK_TESTS)
    inner.runpytest("test_locks.py").assert_outcomes(passed=2)


def test_an_unregistered_marker_fails_collection(inner):
    inner.makepyfile(
        test_bogus="""
        import pytest

        @pytest.mark.bogus
        def test_marked():
            pass
        """
    )
    result = inner.runpytest("test_bogus.py")
    assert result.ret == pytest.ExitCode.INTERRUPTED
    result.stdout.fnmatch_lines(["*'bogus' not found in `markers` configuration option*"])


MODEL_TEST = """
import pytest

@pytest.mark.model
def test_on_the_full_model():
    pass

def test_on_the_host():
    pass
"""


def test_model_marks_a_test_for_selection_only(inner):
    inner.makepyfile(test_model=MODEL_TEST)
    inner.runpytest("-m", "model", "test_model.py").assert_outcomes(passed=1, deselected=1)


def test_selecting_model_with_no_model_tests_exits_0(inner):
    inner.makepyfile(
        test_host="""
        def test_on_the_host():
            pass
        """
    )
    result = inner.runpytest("-m", "model", "test_host.py")
    result.assert_outcomes(deselected=1)
    assert result.ret == pytest.ExitCode.OK


LONG_TEST = """
import pytest

@pytest.mark.long
def test_too_long_for_the_default_run():
    pass

def test_on_the_host():
    pass
"""


def test_long_is_left_out_of_the_default_selection_and_selected_by_long(inner):
    inner.makepyfile(test_long=LONG_TEST)
    inner.runpytest("-m", "not device and not model and not long", "test_long.py").assert_outcomes(
        passed=1, deselected=1
    )
    inner.runpytest("-m", "long and not model", "test_long.py").assert_outcomes(passed=1, deselected=1)


TIMED_TESTS = """
import time

def test_quick():
    pass

def test_slow():
    time.sleep(0.2)
"""


def test_each_item_appends_its_seconds_to_ttiom_test_times(inner, monkeypatch, tmp_path):
    times = tmp_path / "times.tsv"
    monkeypatch.setenv("TTIOM_TEST_TIMES", str(times))
    monkeypatch.setenv("TTIOM_TEST_NAME", "pytest_host")
    inner.makepyfile(test_timed=TIMED_TESTS)
    inner.runpytest("test_timed.py").assert_outcomes(passed=2)
    lines = (line.split("\t") for line in times.read_text().splitlines())
    rows = {case: (float(seconds), name) for seconds, name, case in lines}
    assert set(rows) == {"test_timed.py::test_quick", "test_timed.py::test_slow"}
    assert {name for _, name in rows.values()} == {"pytest_host"}
    assert rows["test_timed.py::test_slow"][0] >= 0.2 > rows["test_timed.py::test_quick"][0]
