# SPDX-License-Identifier: Apache-2.0
"""scripts/clean-tmp, copied into a scratch repository (a main checkout and a Worktree) and run with a scratch env
file, from outside both checkouts."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "clean-tmp"


@dataclass
class Repo:
    tmp: Path  # TTIOM_TMP_DIR
    main: Path
    worktree: Path
    env: dict[str, str]

    def run(self, checkout, *args, env=None):
        return subprocess.run(
            [str(checkout / "scripts" / "clean-tmp"), *args],
            cwd=self.tmp.parent,
            env=self.env if env is None else env,
            capture_output=True,
            text=True,
            timeout=30,
        )


def git(*args, cwd):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def repo(tmp_path):
    main, worktree, tmp = tmp_path / "main", tmp_path / "wt-a", tmp_path / "tmp"
    main.mkdir()
    git("init", "-q", "-b", "main", cwd=main)
    git("commit", "-q", "--allow-empty", "-m", "start", cwd=main)
    git("worktree", "add", "-q", "--detach", str(worktree), cwd=main)
    for checkout in (main, worktree):
        (checkout / "scripts").mkdir()
        (checkout / "scripts" / "clean-tmp").write_bytes(SCRIPT.read_bytes())
        (checkout / "scripts" / "clean-tmp").chmod(0o755)
    for name in ("main", "wt-a", "gone"):
        (tmp / name / "pytest-of-u" / "pytest-0").mkdir(parents=True)
    env_file = tmp_path / "machine.env"
    env_file.write_text(f"TTIOM_TMP_DIR={tmp}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TTIOM_", "GIT_"))}
    env["TTIOM_ENV"] = str(env_file)
    return Repo(tmp, main, worktree, env)


def left(repo):
    return sorted(p.name for p in repo.tmp.iterdir())


def test_removes_its_own_checkouts_directory_only(repo):
    result = repo.run(repo.worktree)
    assert result.returncode == 0, result.stderr
    assert left(repo) == ["gone", "main"]


def test_nothing_to_remove_exits_0(repo):
    assert repo.run(repo.worktree).returncode == 0
    assert repo.run(repo.worktree).returncode == 0


def test_refuses_the_main_checkouts_directory(repo):
    result = repo.run(repo.main)
    assert result.returncode == 64
    assert result.stderr.startswith("clean-tmp: ")
    assert left(repo) == ["gone", "main", "wt-a"]


def test_refuses_a_checkout_named_like_the_main_checkout(repo, tmp_path):
    twin = tmp_path / "elsewhere" / "main"
    git("worktree", "add", "-q", "--detach", str(twin), cwd=repo.main)
    (twin / "scripts").mkdir()
    (twin / "scripts" / "clean-tmp").write_bytes(SCRIPT.read_bytes())
    (twin / "scripts" / "clean-tmp").chmod(0o755)
    result = repo.run(twin)
    assert result.returncode == 64
    assert left(repo) == ["gone", "main", "wt-a"]


@pytest.mark.parametrize("arg", ["gone", "pytest-of-u", "main", ".."])
def test_refuses_any_argument_but_help(repo, arg):
    """No form names another directory: TTIOM_TMP_DIR's other entries may be the user's."""
    (repo.tmp / "pytest-of-u").mkdir()
    result = repo.run(repo.worktree, arg)
    assert result.returncode == 64
    assert result.stderr.startswith("clean-tmp: ")
    assert left(repo) == ["gone", "main", "pytest-of-u", "wt-a"]


def test_a_working_directory_inside_keeps_it_and_exits_75_naming_the_process(repo):
    inside = repo.tmp / "wt-a" / "pytest-of-u" / "pytest-0"
    with subprocess.Popen(["sleep", "30"], cwd=inside) as sleeper:
        try:
            result = repo.run(repo.worktree)
        finally:
            sleeper.kill()
    assert result.returncode == 75
    assert f"{sleeper.pid} sleep 30" in result.stderr
    assert inside.is_dir()


@pytest.mark.parametrize("spelling", ["trailing slash", "symlink"])
def test_a_user_is_found_whatever_the_spelling_of_tmp_dir(repo, spelling):
    """/proc shows canonical paths; TTIOM_TMP_DIR may be any spelling of the directory."""
    if spelling == "symlink":
        (repo.tmp.parent / "tmp-link").symlink_to(repo.tmp)
        tmp_dir = str(repo.tmp.parent / "tmp-link")
    else:
        tmp_dir = f"{repo.tmp}/"
    inside = repo.tmp / "wt-a" / "pytest-of-u"
    with subprocess.Popen(["sleep", "30"], cwd=inside) as sleeper:
        try:
            result = repo.run(repo.worktree, env=repo.env | {"TTIOM_TMP_DIR": tmp_dir})
        finally:
            sleeper.kill()
    assert result.returncode == 75, result.stderr
    assert inside.is_dir()


def test_an_open_file_inside_keeps_it_and_exits_75(repo):
    with open(repo.tmp / "wt-a" / "log", "w"):
        result = repo.run(repo.worktree)
    assert result.returncode == 75
    assert f"{os.getpid()} " in result.stderr
    assert left(repo) == ["gone", "main", "wt-a"]


def test_tmp_dir_unset_removes_nothing_and_exits_0(repo):
    result = repo.run(repo.worktree, env=repo.env | {"TTIOM_ENV": str(repo.tmp.parent / "none.env")})
    assert result.returncode == 0
    assert "TTIOM_TMP_DIR" in result.stderr
    assert left(repo) == ["gone", "main", "wt-a"]
