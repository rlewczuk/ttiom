# SPDX-License-Identifier: Apache-2.0
import os

import pytest

from ttiom import paths

LOCKS = ("device", "ram")

# Per-case times (docs/TESTING_MANUAL.md § Measuring), like test/support/test_times.hpp: while TTIOM_TEST_TIMES
# names a file, each item appends "<seconds>\t<ctest name>\t<node id>", its setup, call and teardown summed.
# Read once, so that a test's monkeypatch cannot redirect them.
TIMES = os.environ.get("TTIOM_TEST_TIMES", "")
TEST_NAME = os.environ.get("TTIOM_TEST_NAME", "")
_seconds = {}


def pytest_configure(config):
    # Before any tmp_path: pytest picks its base temp directory lazily, from tempfile.gettempdir().
    paths.apply_tmp_dir()
    config.addinivalue_line("markers", "device: opens the device; skipped unless the device lock is held")
    config.addinivalue_line("markers", "ram: uses most of the RAM; skipped unless the ram lock is held")
    config.addinivalue_line("markers", "model: uses the full model; for selection only")
    config.addinivalue_line(
        "markers", "long: too long for the default run (docs/TESTING_MANUAL.md); for selection only"
    )
    config.addinivalue_line("markers", "needs(*names): skip unless these path options are set (ttiom.paths.NAMES)")


def pytest_runtest_setup(item):
    names = [name for marker in item.iter_markers("needs") for name in marker.args]
    unset = [name for name in names if paths.get(name) is None]
    if unset:
        pytest.skip(f"needs {', '.join(unset)}")

    # scripts/device-run exports the locks it holds, e.g. "device,ram".
    held = {lock.strip() for lock in os.environ.get("TTIOM_LOCKS_HELD", "").split(",")} - {""}
    for lock in LOCKS:
        if item.get_closest_marker(lock) and lock not in held:
            pytest.skip(f"needs the {lock} lock: run under scripts/device-run --{lock}")


def pytest_runtest_logreport(report):
    if not TIMES:
        return
    _seconds[report.nodeid] = _seconds.get(report.nodeid, 0.0) + report.duration
    if report.when == "teardown":
        with open(TIMES, "a") as times:
            times.write(f"{_seconds.pop(report.nodeid):.3f}\t{TEST_NAME}\t{report.nodeid}\n")


def pytest_sessionfinish(session, exitstatus):
    # A selection that matches nothing, such as -m model on a tree without model tests, passes.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
        session.exitstatus = pytest.ExitCode.OK
