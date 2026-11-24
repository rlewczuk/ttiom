# SPDX-License-Identifier: Apache-2.0
"""scripts/device-run, run as a subprocess in a clean environment with a temporary lock directory and a fake reset.

The environment shortens device-run's second to SECOND_MS ms (its test hook TTIOM_DEVICE_RUN_SECOND_MS), so
`--timeout 1`, `--wait 1` and TTIOM_KILL_GRACE=1 last 0.2 s while the arguments and messages stay whole seconds.
test_timeout_stops_the_job_with_124 runs without it, so the real second stays checked end to end.
"""

import fcntl
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "device-run"
SECOND_MS = 200

FAKE_RESET = """#!/bin/sh
if flock -n {locks}/device.lock true; then echo free; else echo locked; fi >> {tmp}/resets
echo "fake reset output"
exit $(cat {tmp}/reset-status 2>/dev/null || echo 0)
"""


@dataclass
class Machine:
    tmp: Path
    locks: Path
    env: dict[str, str]

    def run(self, *args, timeout=45, env=None, cwd=None, script=SCRIPT, input=None):
        return subprocess.run(
            [str(script), *args],
            env=self.env if env is None else env,
            cwd=cwd,
            input=input,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def resets(self):
        log = self.tmp / "resets"
        return log.read_text().split() if log.exists() else []

    def free(self, name):
        """Whether <locks>/<name>.lock can be taken right now (on a fresh open, as another process would)."""
        with open(self.locks / f"{name}.lock", "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(f, fcntl.LOCK_UN)
            return True


@pytest.fixture
def machine(tmp_path):
    locks = tmp_path / "locks"  # not created: device-run makes it
    reset = tmp_path / "reset"
    reset.write_text(FAKE_RESET.format(locks=locks, tmp=tmp_path))
    reset.chmod(0o755)
    env_file = tmp_path / "machine.env"
    env_file.write_text(f"TTIOM_LOCK_DIR={locks}\nTTIOM_DEVICE_RESET={reset}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TTIOM_")}
    env["TTIOM_ENV"] = str(env_file)
    env["TTIOM_DEVICE_RUN_SECOND_MS"] = str(SECOND_MS)
    return Machine(tmp_path, locks, env)


def running(pid):
    """Whether pid is a live process; a zombie waiting to be reaped counts as gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@contextmanager
def hold(path):
    """Hold the lock at path in this process; Python's descriptors are not inherited, so device-run sees a conflict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# Exit status and usage


@pytest.mark.parametrize(("job", "status"), [(["true"], 0), (["sh", "-c", "exit 3"], 3)])
def test_status_of_the_job_passes_through(machine, job, status):
    assert machine.run("--", *job).returncode == status


@pytest.mark.parametrize("options", [[], ["--device"]])
def test_status_stdout_carries_only_the_jobs_output(machine, options):
    result = machine.run(*options, "--", "echo", "hi")
    assert result.returncode == 0
    assert result.stdout == "hi\n"
    assert only_device_run_lines(result.stderr)


def test_status_stdin_reaches_the_job(machine):
    result = machine.run("--", "cat", input="x\n")
    assert result.stdout == "x\n"


@pytest.mark.parametrize(
    "args",
    [
        ["touch", "{ran}"],
        ["--timeout", "5", "touch", "{ran}"],
        ["--"],
        [],
        ["--bogus", "--", "touch", "{ran}"],
        ["--timeout", "0", "--", "touch", "{ran}"],
        ["--timeout", "-1", "--", "touch", "{ran}"],
        ["--timeout", "--", "touch", "{ran}"],
        ["--wait", "x", "--", "touch", "{ran}"],
        ["--wait", "0", "--", "touch", "{ran}"],
        ["--wait"],
    ],
)
def test_usage_error_exits_64_without_running_the_job(machine, args):
    marker = machine.tmp / "ran"
    result = machine.run(*(arg.format(ran=marker) for arg in args))
    assert result.returncode == 64
    assert result.stdout == ""
    assert result.stderr.startswith("device-run: ")
    assert "usage: " in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("option", ["-h", "--help"])
def test_usage_help_exits_0_with_the_usage_on_stdout(machine, option):
    result = machine.run(option)
    assert result.returncode == 0
    assert "usage: scripts/device-run [--device] [--ram] [--timeout S] [--wait S] -- CMD [ARGS...]" in result.stdout
    for text in ("--device", "--ram", "--timeout", "--wait", "3600", "600", "64", "70", "75", "124", "137"):
        assert text in result.stdout
    for text in ("TTIOM_KILL_GRACE", "default 30 s", "TTIOM_DEVICE_WAIT"):
        assert text in result.stdout


# Machine values and environment

PRINT_VALUES = ["--device", "--", "sh", "-c", 'echo "$TTIOM_LOCK_DIR $TTIOM_DEVICE_RESET"']


def test_env_file_values_reach_the_job_and_name_the_lock_directory(machine):
    result = machine.run(*PRINT_VALUES)
    assert result.returncode == 0
    assert result.stdout == f"{machine.locks} {machine.tmp / 'reset'}\n"
    assert (machine.locks / "device.lock").exists()


def test_env_value_already_in_the_environment_wins_over_the_file(machine):
    other = machine.tmp / "other-locks"
    result = machine.run(*PRINT_VALUES, env=machine.env | {"TTIOM_LOCK_DIR": str(other)})
    assert result.returncode == 0
    assert result.stdout.split()[0] == str(other)
    assert other.is_dir()
    assert not machine.locks.exists()


def test_env_file_defaults_to_the_checkouts_cswd(machine):
    # A copy of the script resolves <copy>/../.cswd/machine.env, so the real .cswd is never read.
    (machine.tmp / "scripts").mkdir()
    copy = machine.tmp / "scripts" / "device-run"
    copy.write_bytes(SCRIPT.read_bytes())
    copy.chmod(0o755)
    (machine.tmp / ".cswd").mkdir()
    (machine.tmp / "machine.env").rename(machine.tmp / ".cswd" / "machine.env")
    env = {k: v for k, v in machine.env.items() if k != "TTIOM_ENV"}
    result = machine.run(*PRINT_VALUES, env=env, script=copy)
    assert result.returncode == 0
    assert result.stdout == f"{machine.locks} {machine.tmp / 'reset'}\n"


def test_env_missing_file_is_not_an_error(machine):
    result = machine.run("--", "true", env=machine.env | {"TTIOM_ENV": str(machine.tmp / "missing.env")})
    assert result.returncode == 0


@pytest.mark.parametrize(
    ("option", "unset"),
    [("--ram", "TTIOM_LOCK_DIR"), ("--device", "TTIOM_LOCK_DIR"), ("--device", "TTIOM_DEVICE_RESET")],
)
def test_env_unset_variable_exits_64_without_running_the_job(machine, option, unset):
    env_file = machine.tmp / "machine.env"
    env_file.write_text("".join(line + "\n" for line in env_file.read_text().splitlines() if unset not in line))
    marker = machine.tmp / "ran"
    result = machine.run(option, "--", "touch", str(marker))
    assert result.returncode == 64
    assert result.stderr.startswith("device-run: ")
    assert unset in result.stderr
    assert not marker.exists()


def test_env_ram_alone_needs_no_reset_command(machine):
    (machine.tmp / "machine.env").write_text(f"TTIOM_LOCK_DIR={machine.locks}\n")
    assert machine.run("--ram", "--", "true").returncode == 0


def test_env_lock_directory_that_cannot_be_made_exits_64(machine):
    (machine.tmp / "file").write_text("")
    result = machine.run("--ram", "--", "true", env=machine.env | {"TTIOM_LOCK_DIR": str(machine.tmp / "file" / "x")})
    assert result.returncode == 64
    assert result.stderr.startswith("device-run: ")


def test_env_missing_lock_directory_is_created(machine):
    assert machine.run("--device", "--", "true").returncode == 0
    assert machine.locks.is_dir()


PRINT_TMPDIR = ["--", "sh", "-c", 'printf %s "$TMPDIR"']


def with_tmp_dir(machine, value):
    """The machine's env file with TTIOM_TMP_DIR=value added."""
    env_file = machine.tmp / "machine.env"
    env_file.write_text(env_file.read_text() + f"TTIOM_TMP_DIR={value}\n")


def test_env_tmp_dir_of_the_checkout_is_created_and_becomes_the_jobs_tmpdir(machine):
    # The checkout's own directory, $TTIOM_TMP_DIR/<checkout dir name>, which scripts/clean-tmp removes.
    tmp_dir = machine.tmp / "big" / "tmp"
    with_tmp_dir(machine, tmp_dir)
    result = machine.run(*PRINT_TMPDIR)
    assert result.returncode == 0
    assert result.stdout == str(tmp_dir / ROOT.name)
    assert (tmp_dir / ROOT.name).is_dir()


def test_env_tmp_dir_wins_over_an_inherited_tmpdir(machine):
    with_tmp_dir(machine, machine.tmp / "big")
    result = machine.run(*PRINT_TMPDIR, env=machine.env | {"TMPDIR": str(machine.tmp / "inherited")})
    assert result.stdout == str(machine.tmp / "big" / ROOT.name)


def test_env_tmp_dir_is_the_same_for_a_nested_device_run(machine):
    with_tmp_dir(machine, machine.tmp / "big")
    result = machine.run("--", str(SCRIPT), *PRINT_TMPDIR)
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(machine.tmp / "big" / ROOT.name)


@pytest.mark.parametrize("inherited", [None, "/elsewhere"])
def test_env_tmp_dir_holds_openmpis_shared_memory_segments_unless_set(machine, inherited):
    with_tmp_dir(machine, machine.tmp / "big")
    env = {k: v for k, v in machine.env.items() if k != "OMPI_MCA_btl_sm_backing_directory"}
    if inherited:
        env["OMPI_MCA_btl_sm_backing_directory"] = inherited
    result = machine.run("--", "sh", "-c", 'printf %s "$OMPI_MCA_btl_sm_backing_directory"', env=env)
    assert result.stdout == (inherited or str(machine.tmp / "big" / ROOT.name))


def test_env_tmp_dir_unset_leaves_an_inherited_tmpdir(machine):
    result = machine.run(*PRINT_TMPDIR, env=machine.env | {"TMPDIR": str(machine.tmp / "inherited")})
    assert result.returncode == 0
    assert result.stdout == str(machine.tmp / "inherited")


def test_env_tmp_dir_that_cannot_be_made_exits_64_without_running_the_job(machine):
    (machine.tmp / "file").write_text("")
    with_tmp_dir(machine, machine.tmp / "file" / "x")
    marker = machine.tmp / "ran"
    result = machine.run("--", "touch", str(marker))
    assert result.returncode == 64
    assert result.stderr.startswith("device-run: ")
    assert "TTIOM_TMP_DIR" in result.stderr
    assert not marker.exists()


def test_env_runs_from_outside_the_repository_in_the_callers_directory(machine):
    result = machine.run("--device", "--", "pwd", cwd=machine.tmp)
    assert result.returncode == 0
    assert result.stdout == f"{machine.tmp}\n"


# Locks


def test_lock_busy_exits_75_without_running_the_job(machine):
    marker = machine.tmp / "ran"
    with hold(machine.locks / "device.lock"):
        start = time.monotonic()
        result = machine.run("--device", "--wait", "1", "--", "touch", str(marker))
        elapsed = time.monotonic() - start
    assert result.returncode == 75
    assert elapsed < 1.5
    assert not marker.exists()
    assert "device-run: waiting for device.lock" in result.stderr
    assert "device-run: device.lock busy" in result.stderr


def busy_run(machine, *options, env=None):
    """device-run --device with device.lock held elsewhere: (result, elapsed s, whether the job ran)."""
    marker = machine.tmp / "ran"
    with hold(machine.locks / "device.lock"):
        start = time.monotonic()
        result = machine.run("--device", *options, "--", "touch", str(marker), env=env)
        elapsed = time.monotonic() - start
    return result, elapsed, marker.exists()


def test_lock_wait_default_comes_from_ttiom_device_wait(machine):
    result, elapsed, ran = busy_run(machine, env=machine.env | {"TTIOM_DEVICE_WAIT": "1"})
    assert result.returncode == 75
    assert elapsed < 1.5
    assert not ran
    assert "device-run: waiting for device.lock (up to 1 s)" in result.stderr
    assert "device-run: device.lock busy for 1 s; job not run" in result.stderr


def test_lock_wait_option_wins_over_ttiom_device_wait(machine):
    result, elapsed, ran = busy_run(machine, "--wait", "1", env=machine.env | {"TTIOM_DEVICE_WAIT": "600"})
    assert result.returncode == 75
    assert elapsed < 1.5
    assert not ran
    assert "device-run: device.lock busy for 1 s; job not run" in result.stderr


@pytest.mark.parametrize(("in_file", "in_env"), [("1", None), ("600", "1")])
def test_lock_wait_from_the_env_file_is_used_and_the_environment_wins(machine, in_file, in_env):
    env_file = machine.tmp / "machine.env"
    env_file.write_text(env_file.read_text() + f"TTIOM_DEVICE_WAIT={in_file}\n")
    env = machine.env | ({"TTIOM_DEVICE_WAIT": in_env} if in_env else {})
    result, elapsed, ran = busy_run(machine, env=env)
    assert result.returncode == 75
    assert elapsed < 1.5
    assert not ran
    assert "device-run: device.lock busy for 1 s; job not run" in result.stderr


@pytest.mark.parametrize("wait", ["0", "x", "1.5", "-1"])
def test_lock_wait_variable_that_is_not_a_positive_integer_exits_64_without_running_the_job(machine, wait):
    marker = machine.tmp / "ran"
    result = machine.run("--", "touch", str(marker), env=machine.env | {"TTIOM_DEVICE_WAIT": wait})
    assert result.returncode == 64
    assert result.stderr.startswith("device-run: ")
    assert f"TTIOM_DEVICE_WAIT={wait}" in result.stderr
    assert not marker.exists()


def test_lock_device_is_held_while_waiting_for_ram(machine):
    marker = machine.tmp / "ran"
    with hold(machine.locks / "ram.lock"):
        proc = subprocess.Popen(
            [SCRIPT, "--device", "--ram", "--wait", "3", "--", "touch", marker],
            env=machine.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        stderr = ""
        while "device-run: waiting for ram.lock" not in stderr and (line := proc.stderr.readline()):
            stderr += line
        device_held = not machine.free("device")
        stderr += proc.stderr.read()
        proc.wait(timeout=15)
    assert "device-run: waiting for ram.lock" in stderr
    assert device_held
    assert proc.returncode == 75
    assert "device-run: ram.lock busy" in stderr
    assert not marker.exists()
    assert machine.free("device") and machine.free("ram")


def flock_child(pid):
    """The pid of pid's child named flock, waited for up to 5 s."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        except FileNotFoundError:
            children = []
        for child in children:
            try:
                if Path(f"/proc/{child}/comm").read_text().strip() == "flock":
                    return int(child)
            except FileNotFoundError:
                pass
        time.sleep(0.01)
    pytest.fail(f"no flock child under device-run {pid}")


@pytest.mark.parametrize(("sig", "status"), [(signal.SIGTERM, 143), (signal.SIGINT, 130), (signal.SIGHUP, 129)])
def test_lock_signal_during_the_wait_ends_the_waiting_flock(machine, sig, status):
    marker = machine.tmp / "ran"
    with hold(machine.locks / "ram.lock"):
        # A parent that ignores SIGINT would make device-run's trap a no-op.
        proc = subprocess.Popen(
            ["env", "--default-signal=INT,QUIT", SCRIPT, "--ram", "--wait", "600", "--", "touch", marker],
            env=machine.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        stderr = ""
        while "device-run: waiting for ram.lock" not in stderr and (line := proc.stderr.readline()):
            stderr += line
        flock_pid = flock_child(proc.pid)
        proc.send_signal(sig)
        proc.wait(timeout=5)
        flock_left = running(flock_pid)
        still_held = not machine.free("ram")
    # Only now: a flock left behind keeps the pipe open until it gets the lock released above.
    stderr += proc.stderr.read()
    assert proc.returncode == status
    assert not flock_left
    assert still_held
    assert not marker.exists()
    assert f"device-run: got {sig.name} while waiting for ram.lock; job not run" in stderr
    assert only_device_run_lines(stderr)


def test_lock_two_device_jobs_run_one_after_the_other(machine):
    # Jobs that overlapped would log start start end end.
    log = machine.tmp / "log"
    job = f"echo start >>{log}; sleep 0.3; echo end >>{log}"
    start = time.monotonic()
    procs = [
        subprocess.Popen([SCRIPT, "--device", "--wait", "10", "--", "sh", "-c", job], env=machine.env, text=True)
        for _ in range(2)
    ]
    statuses = [proc.wait(timeout=30) for proc in procs]
    assert statuses == [0, 0]
    assert log.read_text().split() == ["start", "end", "start", "end"]
    assert time.monotonic() - start >= 0.6


@pytest.mark.parametrize(
    ("options", "held"),
    [(["--device", "--ram"], "device,ram"), (["--ram", "--device"], "device,ram"), (["--ram"], "ram")],
)
def test_lock_job_sees_the_held_locks(machine, options, held):
    result = machine.run(*options, "--", "sh", "-c", 'echo "$TTIOM_LOCKS_HELD"')
    assert result.returncode == 0
    assert result.stdout == f"{held}\n"
    assert all(f"device-run: acquired {lock}.lock after " in result.stderr for lock in held.split(","))


def test_lock_held_list_passes_through_without_a_lock_option(machine):
    env = machine.env | {"TTIOM_LOCKS_HELD": " ram , device "}
    result = machine.run("--", "sh", "-c", 'echo "$TTIOM_LOCKS_HELD"', env=env)
    assert result.stdout == " ram , device \n"


def test_lock_inherited_lock_is_not_taken_again(machine):
    env = machine.env | {"TTIOM_LOCKS_HELD": " device "}
    with hold(machine.locks / "device.lock"):
        result = machine.run("--device", "--ram", "--wait", "1", "--", "sh", "-c", 'echo "$TTIOM_LOCKS_HELD"', env=env)
    assert result.returncode == 0
    assert result.stdout == "device,ram\n"
    assert "device.lock" not in result.stderr


def test_lock_nested_device_run_does_not_wait_for_the_outer_lock(machine):
    start = time.monotonic()
    result = machine.run("--device", "--", "sh", "-c", '"$0" --device -- true', str(SCRIPT))
    assert result.returncode == 0
    assert time.monotonic() - start < 2


def test_lock_device_while_an_inherited_ram_is_held_exits_64(machine):
    marker = machine.tmp / "ran"
    result = machine.run("--device", "--", "touch", str(marker), env=machine.env | {"TTIOM_LOCKS_HELD": "ram"})
    assert result.returncode == 64
    assert result.stderr.startswith("device-run: ")
    assert not marker.exists()


def test_lock_left_behind_process_does_not_keep_the_locks(machine):
    pid_file = machine.tmp / "pid"
    job = f"sleep 30 </dev/null >/dev/null 2>&1 & echo $! >{pid_file}"
    result = machine.run("--device", "--ram", "--", "sh", "-c", job)
    pid = int(pid_file.read_text())
    try:
        assert result.returncode == 0
        assert running(pid)
        assert machine.free("device") and machine.free("ram")
    finally:
        os.kill(pid, signal.SIGKILL)


# Reset


def test_reset_runs_once_holding_the_device_lock_after_a_failing_job(machine):
    result = machine.run("--device", "--", "sh", "-c", "echo hi; exit 3")
    assert result.returncode == 3
    assert machine.resets() == ["locked"]
    assert result.stdout == "hi\n"
    assert "device-run: job ended with status 3" in result.stderr
    assert "device-run: resetting the device: " in result.stderr
    assert "fake reset output" in result.stderr
    assert "device-run: reset done in " in result.stderr


def test_reset_runs_once_after_a_job_killed_by_sigkill(machine):
    result = machine.run("--device", "--", "sh", "-c", "kill -KILL $$")
    assert result.returncode == 137
    assert machine.resets() == ["locked"]


@pytest.mark.parametrize(
    ("options", "job", "env", "status"),
    [
        (["--device"], "exit 0", {}, 0),
        (["--ram"], "exit 3", {}, 3),
        (["--ram"], "exit 0", {}, 0),
        (["--device"], "exit 3", {"TTIOM_LOCKS_HELD": "device"}, 3),
        (["--device", "--ram"], "exit 3", {"TTIOM_LOCKS_HELD": "device"}, 3),
    ],
)
def test_reset_never_runs_after_success_a_ram_job_or_a_nested_device_job(machine, options, job, env, status):
    result = machine.run(*options, "--", "sh", "-c", job, env=machine.env | env)
    assert result.returncode == status
    assert machine.resets() == []
    assert "resetting" not in result.stderr


@pytest.mark.parametrize(("outer_exit", "status", "resets"), [("exit 0", 0, []), ("exit $?", 3, ["locked"])])
def test_reset_is_run_only_by_the_outer_device_run(machine, outer_exit, status, resets):
    outer_job = f'"$0" --device -- sh -c "exit 3"; {outer_exit}'
    result = machine.run("--device", "--", "sh", "-c", outer_job, str(SCRIPT))
    assert result.returncode == status
    assert machine.resets() == resets


def test_reset_failure_exits_70(machine):
    (machine.tmp / "reset-status").write_text("1\n")
    result = machine.run("--device", "--", "sh", "-c", "exit 3")
    assert result.returncode == 70
    assert machine.resets() == ["locked"]
    assert "device-run: reset failed with status 1 after " in result.stderr


@pytest.mark.parametrize("command", ["no-such-command-xyz", "cd", "./machine.env"])
def test_reset_never_runs_for_a_command_that_cannot_be_run(machine, command):
    result = machine.run("--device", "--", command, cwd=machine.tmp)
    assert result.returncode == 127
    assert machine.resets() == []
    assert f"device-run: cannot run {command}" in result.stderr
    assert only_device_run_lines(result.stderr)


def test_reset_never_runs_when_a_lock_was_busy(machine):
    with hold(machine.locks / "ram.lock"):
        assert machine.run("--device", "--ram", "--wait", "1", "--", "true").returncode == 75
    with hold(machine.locks / "device.lock"):
        assert machine.run("--device", "--wait", "1", "--", "true").returncode == 75
    assert machine.resets() == []


# Timeout and signals


def timed(machine, *args, **kwargs):
    start = time.monotonic()
    result = machine.run(*args, **kwargs)
    return result, time.monotonic() - start


def only_device_run_lines(stderr):
    """bash's own reports, such as "Killed" lines, must not reach stderr."""
    return all(line.startswith("device-run: ") for line in stderr.splitlines())


@pytest.mark.parametrize(
    ("code", "message"), [("exit 200", "status 200\n"), ("kill -TERM $$", "status 143 (SIGTERM)\n")]
)
def test_status_message_names_the_signal_only_for_a_signal(machine, code, message):
    result = machine.run("--", "sh", "-c", code)
    assert result.stderr == f"device-run: job ended with {message}"


def test_timeout_stops_the_job_with_124(machine):
    env = {k: v for k, v in machine.env.items() if k != "TTIOM_DEVICE_RUN_SECOND_MS"}  # the real second
    result, elapsed = timed(machine, "--timeout", "1", "--", "sleep", "30", env=env)
    assert result.returncode == 124
    assert 1 <= elapsed < 3
    assert "device-run: timeout after 1 s" in result.stderr
    assert only_device_run_lines(result.stderr)


def test_timeout_stops_the_whole_process_group(machine):
    pid_file = machine.tmp / "pid"
    job = f"sleep 60 >/dev/null 2>&1 & echo $! >{pid_file}; wait"
    result, elapsed = timed(machine, "--timeout", "1", "--", "sh", "-c", job)
    assert result.returncode == 124
    assert elapsed < 1.5
    assert not running(int(pid_file.read_text()))


def test_timeout_of_a_device_job_resets_once_holding_the_lock(machine):
    result = machine.run("--device", "--timeout", "1", "--", "sleep", "30")
    assert result.returncode == 124
    assert machine.resets() == ["locked"]


def test_timeout_of_a_job_ignoring_sigterm_kills_it_with_137(machine):
    pid_file = machine.tmp / "pid"
    job = f'trap "" TERM; sleep 60 >/dev/null 2>&1 & echo $! >{pid_file}; wait'
    env = machine.env | {"TTIOM_KILL_GRACE": "1"}
    result, elapsed = timed(machine, "--timeout", "1", "--", "sh", "-c", job, env=env)
    assert result.returncode == 137
    assert elapsed < 2
    assert not running(int(pid_file.read_text()))
    assert "device-run: job ignored SIGTERM for 1 s; sending SIGKILL" in result.stderr
    assert only_device_run_lines(result.stderr)


@pytest.mark.parametrize("grace", ["x", "0", "1.5"])
def test_timeout_kill_grace_that_is_not_a_positive_integer_exits_64_without_running_the_job(machine, grace):
    marker = machine.tmp / "ran"
    result = machine.run("--", "touch", str(marker), env=machine.env | {"TTIOM_KILL_GRACE": grace})
    assert result.returncode == 64
    assert result.stderr.startswith("device-run: ")
    assert "TTIOM_KILL_GRACE" in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("second_ms", ["x", "0"])
def test_timeout_test_second_that_is_not_a_positive_integer_exits_64_without_running_the_job(machine, second_ms):
    marker = machine.tmp / "ran"
    result = machine.run("--", "touch", str(marker), env=machine.env | {"TTIOM_DEVICE_RUN_SECOND_MS": second_ms})
    assert result.returncode == 64
    assert result.stderr.startswith("device-run: ")
    assert "TTIOM_DEVICE_RUN_SECOND_MS" in result.stderr
    assert not marker.exists()


def test_timeout_job_killed_by_sigkill_leaves_no_shell_report(machine):
    result = machine.run("--", "sh", "-c", "kill -KILL $$")
    assert result.returncode == 137
    assert only_device_run_lines(result.stderr)


def wait_for_pid(pid_file):
    """The pid the job writes to pid_file once it runs."""
    deadline = time.monotonic() + 7.5
    while not (pid_file.exists() and pid_file.read_text().endswith("\n")) and time.monotonic() < deadline:
        time.sleep(0.02)
    return int(pid_file.read_text())


def kill_timer(proc, within=1.5):
    """SIGTERM to device-run's timer: its only direct child named sleep (the job's sleeps are the job's own).

    Polls against a deadline, not a count, so that pgrep's own start time on a loaded machine
    does not shorten the wait."""
    deadline = time.monotonic() + within
    while True:
        found = subprocess.run(["pgrep", "-P", str(proc.pid), "-x", "sleep"], capture_output=True, text=True)
        pids = found.stdout.split()
        if len(pids) == 1:
            os.kill(int(pids[0]), signal.SIGTERM)
            return
        if time.monotonic() >= deadline:
            pytest.fail(f"no single timer under device-run: {pids}")
        time.sleep(0.02)


EARLY_TIMER = "device-run: timer ended early (status 143, SIGTERM) with "


@pytest.mark.parametrize(("code", "resets"), [(0, []), (3, ["locked"])])
def test_timeout_timer_killed_early_does_not_stop_the_job(machine, code, resets):
    # As when another process runs `pkill -f 'sleep 600'` during a device-run --timeout 600.
    pid_file, go = machine.tmp / "pid", machine.tmp / "go"
    job = f"echo $$ >{pid_file}; while [ ! -e {go} ]; do sleep 0.02; done; exit {code}"
    proc = subprocess.Popen(
        [SCRIPT, "--device", "--timeout", "50", "--", "sh", "-c", job],
        env=machine.env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    job_pid = wait_for_pid(pid_file)
    kill_timer(proc)
    time.sleep(0.3)
    assert proc.poll() is None
    assert running(job_pid)
    go.touch()
    _, stderr = proc.communicate(timeout=15)
    assert proc.returncode == code
    assert "device-run: timeout" not in stderr
    assert EARLY_TIMER in stderr
    assert machine.resets() == resets
    assert only_device_run_lines(stderr.replace("fake reset output\n", ""))


def test_timeout_timer_killed_early_still_stops_the_job_at_the_limit(machine):
    pid_file = machine.tmp / "pid"
    # A loop, not `exec sleep`, so that the timer stays device-run's only direct child named sleep.
    job = f"echo $$ >{pid_file}; while :; do sleep 0.02; done"
    # 2 s at SECOND_MS: the timer is still running when kill_timer looks for it, even on a loaded
    # machine (at 0.6 s it ran out first under load 88).
    limit = 10
    wall = limit * SECOND_MS / 1000
    start = time.monotonic()
    proc = subprocess.Popen(
        [SCRIPT, "--timeout", str(limit), "--", "sh", "-c", job],
        env=machine.env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    job_pid = wait_for_pid(pid_file)
    kill_timer(proc)
    _, stderr = proc.communicate(timeout=15)
    elapsed = time.monotonic() - start
    assert proc.returncode == 124
    # Slack for a loaded machine: device-run's start and its stop of the job took 3.3 s more at load
    # 42. A job never stopped still fails communicate's 15 s.
    assert wall <= elapsed < wall + 5
    assert EARLY_TIMER in stderr
    assert f"device-run: timeout after {limit} s" in stderr
    assert not running(job_pid)


@pytest.mark.parametrize(
    ("sig", "options", "status"),
    [
        (signal.SIGTERM, ["--device"], 143),
        (signal.SIGINT, ["--device"], 130),
        (signal.SIGHUP, ["--device"], 129),
        (signal.SIGTERM, ["--device", "--ram"], 143),
    ],
)
def test_signal_to_device_run_stops_the_job_and_resets_once(machine, sig, options, status):
    pid_file = machine.tmp / "pid"
    # A parent that ignores SIGINT would make device-run's trap a no-op.
    proc = subprocess.Popen(
        ["env", "--default-signal=INT,QUIT", SCRIPT, *options, "--", "sh", "-c", f"echo $$ >{pid_file}; exec sleep 60"],
        env=machine.env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 7.5
    while not (pid_file.exists() and pid_file.read_text().endswith("\n")) and time.monotonic() < deadline:
        time.sleep(0.02)
    pid = int(pid_file.read_text())
    start = time.monotonic()
    proc.send_signal(sig)
    _, stderr = proc.communicate(timeout=15)
    assert proc.returncode == status
    assert time.monotonic() - start < 5
    assert not running(pid)
    assert machine.resets() == ["locked"]
    assert machine.free("device") and machine.free("ram")
    assert f"device-run: got {sig.name}; stopping the job" in stderr


@pytest.mark.parametrize(
    ("args", "status"),
    [
        # 1 s at SECOND_MS: the job writes its pid before the timeout, even on a loaded machine.
        (["--timeout", "5", "--", "sh", "-c", "echo $$ >{pid}; exec sleep 30"], 124),
        # The job keeps the default SIGPIPE: it dies of its own write, as it would without device-run.
        (["--", "sh", "-c", "echo $$ >{pid}; echo lost >&2; exit 3"], 141),
    ],
)
def test_signal_pipe_closed_stderr_does_not_end_device_run(machine, args, status):
    # As in `device-run … 2>&1 | head -2` once head has exited: every write to stderr fails.
    pid_file = machine.tmp / "pid"
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        result = subprocess.run(
            [SCRIPT, "--device", *(arg.format(pid=pid_file) for arg in args)],
            env=machine.env,
            stdout=subprocess.DEVNULL,
            stderr=write_end,
            timeout=45,
        )
    finally:
        os.close(write_end)
    assert result.returncode == status
    assert machine.resets() == ["locked"]
    assert not running(int(pid_file.read_text()))
    assert machine.free("device")
