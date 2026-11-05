# SPDX-License-Identifier: Apache-2.0
import os
import shutil
import tempfile
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

TESTS = Path(__file__).parent
ROOT = TESTS.parent.parent


@pytest.fixture
def inner(pytester, monkeypatch):
    # The inner session gets the shipped pytest.ini and conftest.py, and not the outer TTIOM_LOCKS_HELD or
    # TTIOM_MODEL_DIR (an outer device-run or machine.env may set them), nor the outer per-case times and writes files.
    pytester.makeini((ROOT / "pytest.ini").read_text())
    pytester.makeconftest((TESTS / "conftest.py").read_text())
    for name in ("TTIOM_LOCKS_HELD", "TTIOM_MODEL_DIR", "TTIOM_TEST_TIMES", "TTIOM_TEST_WRITES", "TTIOM_TEST_NAME"):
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


def test_model_selects_the_model_tests(inner):
    inner.makepyfile(test_model=MODEL_TEST)
    inner.runpytest("-m", "model", "test_model.py").assert_outcomes(passed=1, deselected=1)


OPT_IN_TESTS = """
import pytest

@pytest.mark.model
def test_on_the_full_model():
    pass

@pytest.mark.long
def test_too_long_for_the_default_run():
    pass

def test_on_the_host():
    pass
"""


def test_a_run_without_m_leaves_out_the_model_and_long_tests_and_says_how_to_select_them(inner):
    inner.makepyfile(test_opt_in=OPT_IN_TESTS)
    result = inner.runpytest("test_opt_in.py")
    result.assert_outcomes(passed=1, deselected=2)
    result.stdout.fnmatch_lines(["2 model/long items left out: select them with -m model / -m long *"])


@pytest.mark.parametrize(
    "expression, passed, deselected",
    [("model", 1, 2), ("long", 1, 2), ("not device", 3, 0)],
)
def test_any_m_expression_decides_on_its_own(inner, expression, passed, deselected):
    inner.makepyfile(test_opt_in=OPT_IN_TESTS)
    result = inner.runpytest("-m", expression, "test_opt_in.py")
    result.assert_outcomes(passed=passed, deselected=deselected)
    result.stdout.no_fnmatch_line("*left out: select them*")


PARAMETRIZED_MODEL_TEST = """
import pytest

@pytest.mark.model
@pytest.mark.parametrize("layer", [0, 1])
def test_on_the_full_model(layer):
    pass

@pytest.mark.model
def test_on_the_full_model_again():
    pass

def test_on_the_host():
    pass
"""


@pytest.mark.parametrize(
    "node_id, passed",
    [
        ("test_opt_in.py::test_on_the_full_model[0]", 1),
        ("test_opt_in.py::test_on_the_full_model", 2),
    ],
)
def test_a_model_test_named_by_its_node_id_runs_without_m(inner, node_id, passed):
    inner.makepyfile(test_opt_in=PARAMETRIZED_MODEL_TEST)
    inner.runpytest(node_id).assert_outcomes(passed=passed)


def test_a_directory_run_leaves_out_a_module_marked_model(inner):
    sub = inner.mkpydir("sub")
    (sub / "test_marked_module.py").write_text(
        "import pytest\n\npytestmark = pytest.mark.model\n\ndef test_a():\n    pass\n"
    )
    (sub / "test_host.py").write_text("def test_b():\n    pass\n")
    inner.runpytest("sub").assert_outcomes(passed=1, deselected=1)


CLASS_MODEL_TEST = """
import pytest

@pytest.mark.model
class TestOnTheFullModel:
    def test_one(self):
        pass

    def test_two(self):
        pass
"""


def test_a_model_test_named_by_an_absolute_path_runs_without_m(inner):
    path = inner.makepyfile(test_opt_in=PARAMETRIZED_MODEL_TEST)
    inner.runpytest(f"{path}::test_on_the_full_model_again").assert_outcomes(passed=1)


def test_a_model_test_named_from_a_subdirectory_runs_without_m(inner, monkeypatch):
    sub = inner.mkpydir("sub")
    (sub / "test_opt_in.py").write_text(PARAMETRIZED_MODEL_TEST)
    monkeypatch.chdir(sub)
    inner.runpytest("test_opt_in.py::test_on_the_full_model_again").assert_outcomes(passed=1)


def test_a_model_test_method_named_by_class_runs_without_m(inner):
    inner.makepyfile(test_opt_in=CLASS_MODEL_TEST)
    inner.runpytest("test_opt_in.py::TestOnTheFullModel::test_two").assert_outcomes(passed=1)
    inner.runpytest("test_opt_in.py::TestOnTheFullModel").assert_outcomes(passed=2)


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


WRITING_TESTS = """
import pytest

@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    (tmp_path_factory.mktemp("shared") / "one.bin").write_bytes(b"x" * (1 << 20))

@pytest.fixture(scope="session")
def once(tmp_path_factory):
    (tmp_path_factory.mktemp("once") / "three.bin").write_bytes(b"x" * (3 << 20))

def test_writes_nothing():
    pass

def test_writes_2_mib(tmp_path):
    (tmp_path / "two.bin").write_bytes(b"x" * (2 << 20))

def test_sets_up_the_shared_fixture(shared):
    pass

def test_uses_the_shared_fixture_again(shared):
    pass

def test_sets_up_the_session_fixture(once):
    pass
"""


def test_each_item_appends_its_writes_to_ttiom_test_writes_a_shared_fixture_on_a_line_of_its_own(
    inner, monkeypatch, disk_tmp_path
):
    writes = disk_tmp_path / "writes.tsv"
    monkeypatch.setenv("TTIOM_TEST_WRITES", str(writes))
    monkeypatch.setenv("TTIOM_TEST_NAME", "pytest_host")
    # As in the checkout: the conftest in a directory below the rootdir (python/tests), so a session fixture's
    # request (the session's, at the rootdir) is outside the conftest's directory.
    (inner.path / "conftest.py").rename(inner.mkdir("tests") / "conftest.py")
    (inner.path / "tests" / "test_writing.py").write_text(WRITING_TESTS)
    inner.runpytest(
        f"--basetemp={disk_tmp_path / 'base'}", "-p", "no:cacheprovider", "tests/test_writing.py"
    ).assert_outcomes(passed=5)
    lines = (line.split("\t") for line in writes.read_text().splitlines())
    rows = {case.removeprefix("tests/test_writing.py::"): (int(written), name) for written, name, case in lines}
    assert {name for _, name in rows.values()} == {"pytest_host"}
    mib, slack = 1 << 20, 64 * 1024
    assert 2 * mib <= rows["test_writes_2_mib"][0] < 2 * mib + slack
    # The shared fixture is judged as a case of its own; its first user only on its own bytes.
    assert mib <= rows["shared (fixture)"][0] < mib + slack
    assert rows["test_sets_up_the_shared_fixture"][0] < slack
    assert 3 * mib <= rows["once (fixture)"][0] < 3 * mib + slack
    assert rows["test_sets_up_the_session_fixture"][0] < slack
    assert rows["test_writes_nothing"][0] < slack
    assert rows["test_uses_the_shared_fixture_again"][0] < slack


CHILD_WRITING_TESTS = r"""
import subprocess, sys
import pytest

CHILD = (
    "import sys\nfor line in sys.stdin:\n    open(line.strip(), 'wb').write(b'x' * (2 << 20))\n"
    "    print('done', flush=True)"
)

@pytest.fixture(scope="module")
def child():
    command = [sys.executable, "-B", "-c", CHILD]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        yield p
        p.stdin.close()

def test_starts_the_child(child):
    pass

def test_has_the_child_write_2_mib(child, tmp_path):
    child.stdin.write(f"{tmp_path / 'two.bin'}\n")
    child.stdin.flush()
    assert child.stdout.readline() == "done\n"

def test_is_last_so_the_child_is_reaped_in_its_teardown(child):
    pass
"""


def test_a_live_child_s_writes_count_toward_the_item_it_writes_in_not_the_one_that_reaps_it(
    inner, monkeypatch, disk_tmp_path
):
    # A module fixture's process (e.g. test_build.py's forkserver, whose reaped workers' bytes are its own) is reaped
    # at the module's end: /proc/self/io alone would give its whole writes to the last item.
    writes = disk_tmp_path / "writes.tsv"
    monkeypatch.setenv("TTIOM_TEST_WRITES", str(writes))
    inner.makepyfile(test_child=CHILD_WRITING_TESTS)
    inner.runpytest(f"--basetemp={disk_tmp_path / 'base'}", "-p", "no:cacheprovider", "test_child.py").assert_outcomes(
        passed=3
    )
    lines = (line.split("\t") for line in writes.read_text().splitlines())
    rows = {case.removeprefix("test_child.py::"): int(written) for written, _, case in lines}
    mib, slack = 1 << 20, 64 * 1024
    assert 2 * mib <= rows["test_has_the_child_write_2_mib"] < 2 * mib + slack
    assert rows["test_starts_the_child"] < slack
    assert rows["test_is_last_so_the_child_is_reaped_in_its_teardown"] < slack


BACKGROUND_TESTS = r"""
import os, sys, threading
import pytest

WRITE = "import sys; open(sys.argv[1], 'wb').write(b'x' * (2 << 20))"

@pytest.fixture(scope="module")
def background(request, fixture_writes, tmp_path_factory):
    path = tmp_path_factory.mktemp("background") / "two.bin"
    pid = os.posix_spawn(sys.executable, [sys.executable, "-B", "-c", WRITE, str(path)], os.environ)
    fixture_writes.measured(pid)
    status = []
    thread = threading.Thread(target=lambda: status.append(fixture_writes.reap(request, pid)))
    thread.start()

    def wait():
        thread.join()
        return status[0]

    return wait

def test_starts_it_and_waits_for_it(background):
    assert os.waitstatus_to_exitcode(background()) == 0

def test_comes_after(background):
    pass
"""


def test_a_fixture_s_background_process_gets_the_fixture_s_line_not_the_item_it_runs_in(
    inner, monkeypatch, disk_tmp_path
):
    # test_build.py's reference build runs while the SIGKILL test does: fixture_writes.reap gives its bytes to the
    # fixture's line and leaves them out of the item's (docs/TESTING_MANUAL.md § Test disk writes).
    writes = disk_tmp_path / "writes.tsv"
    monkeypatch.setenv("TTIOM_TEST_WRITES", str(writes))
    inner.makepyfile(test_background=BACKGROUND_TESTS)
    inner.runpytest(
        f"--basetemp={disk_tmp_path / 'base'}", "-p", "no:cacheprovider", "test_background.py"
    ).assert_outcomes(passed=2)
    rows = {}
    for line in writes.read_text().splitlines():
        written, _, case = line.split("\t")
        key = case.removeprefix("test_background.py::")
        rows[key] = rows.get(key, 0) + int(written)
    mib, slack = 1 << 20, 64 * 1024
    assert 2 * mib <= rows["background (fixture)"] < 2 * mib + slack
    assert rows["test_starts_it_and_waits_for_it"] < slack
    assert rows["test_comes_after"] < slack


def test_a_passing_run_keeps_no_temp_files_a_failing_one_keeps_its_failed_tests(pytestconfig):
    # With pytest's numbered base directories (no --basetemp, as in pytest_host), "failed" removes the whole base
    # directory of a passing run, session fixtures' directories included.
    assert pytestconfig.getini("tmp_path_retention_policy") == "failed"


GENERATING_TESTS = """
from pathlib import Path

def test_writes_a_cached_input(cached_dir, tmp_path):
    out = cached_dir("fx", lambda out: (out / "two.bin").write_bytes(b"x" * (2 << 20)), root=tmp_path / "cache")
    assert (out / "two.bin").stat().st_size == 2 << 20

def test_comes_after():
    pass
"""


def test_a_cached_dir_write_gets_a_generated_line_that_the_item_leaves_out(inner, monkeypatch, disk_tmp_path):
    # Generated inputs have their own budget per cold run (docs/TESTING_MANUAL.md § Test disk writes).
    writes = disk_tmp_path / "writes.tsv"
    monkeypatch.setenv("TTIOM_TEST_WRITES", str(writes))
    inner.makepyfile(test_generating=GENERATING_TESTS)
    inner.runpytest(
        f"--basetemp={disk_tmp_path / 'base'}", "-p", "no:cacheprovider", "test_generating.py"
    ).assert_outcomes(passed=2)
    rows = {}
    for line in writes.read_text().splitlines():
        written, _, case = line.split("\t")
        rows[case.removeprefix("test_generating.py::")] = int(written)
    mib, slack = 1 << 20, 64 * 1024
    assert 2 * mib <= rows["fx (generated)"] < 2 * mib + slack
    assert rows["test_writes_a_cached_input"] < slack


@pytest.fixture
def tmpfs_tmp_path(disk_tmp_path):
    """A new directory under this checkout's tmpfs temp dir ($TTIOM_TEST_TMP_DIR/<checkout>), removed after the test."""
    base = os.environ.get("TTIOM_TEST_TMP_DIR")
    if not base:
        pytest.skip("TTIOM_TEST_TMP_DIR is not set: no tmpfs temp dir")
    checkout = Path(base) / ROOT.name
    checkout.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="tmpfs-writes-", dir=checkout))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


TMPFS_TESTS = r"""
import os, sys, threading
import pytest

WRITE = "import sys; open(sys.argv[1], 'wb').write(b'x' * (3 << 20))"

@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    (tmp_path_factory.mktemp("shared") / "one.bin").write_bytes(b"x" * (1 << 20))

@pytest.fixture(scope="module")
def background(request, fixture_writes, tmp_path_factory):
    root = tmp_path_factory.mktemp("background")
    pid = os.posix_spawn(sys.executable, [sys.executable, "-B", "-c", WRITE, str(root / "three.bin")], os.environ)
    fixture_writes.measured(pid, root)
    return lambda: fixture_writes.reap(request, pid)

def test_writes_2_mib(tmp_path):
    (tmp_path / "two.bin").write_bytes(b"x" * (2 << 20))

def test_writes_and_removes_a_file(tmp_path):
    (tmp_path / "gone.bin").write_bytes(b"x" * (2 << 20))
    (tmp_path / "gone.bin").unlink()

def test_sets_up_the_shared_fixture(shared):
    pass

def test_waits_for_the_background_process(background):
    assert os.waitstatus_to_exitcode(background()) == 0
"""


def test_on_tmpfs_each_item_and_shared_fixture_gets_a_tmpfs_line_for_what_it_left(
    inner, monkeypatch, disk_tmp_path, tmpfs_tmp_path
):
    # write_bytes leaves out tmpfs, where pytest_host's TMPDIR is: what an item leaves there counts too
    # (docs/TESTING_MANUAL.md § Test disk writes).
    writes = disk_tmp_path / "writes.tsv"
    monkeypatch.setenv("TTIOM_TEST_WRITES", str(writes))
    inner.makepyfile(test_tmpfs=TMPFS_TESTS)
    inner.runpytest(f"--basetemp={tmpfs_tmp_path / 'base'}", "-p", "no:cacheprovider", "test_tmpfs.py").assert_outcomes(
        passed=4
    )
    rows = {}
    for line in writes.read_text().splitlines():
        written, _, case = line.split("\t")
        key = case.removeprefix("test_tmpfs.py::")
        rows[key] = rows.get(key, 0) + int(written)
    mib, slack = 1 << 20, 64 * 1024
    assert 2 * mib <= rows["test_writes_2_mib (tmpfs)"] < 2 * mib + slack
    assert rows.get("test_writes_and_removes_a_file (tmpfs)", 0) < slack
    assert mib <= rows["shared (fixture) (tmpfs)"] < mib + slack
    assert rows.get("test_sets_up_the_shared_fixture (tmpfs)", 0) < slack
    assert 3 * mib <= rows["background (fixture) (tmpfs)"] < 3 * mib + slack
    assert rows.get("test_waits_for_the_background_process (tmpfs)", 0) < slack
