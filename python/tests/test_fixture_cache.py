# SPDX-License-Identifier: Apache-2.0
"""cached_dir (python/tests/conftest.py): a deterministic session fixture written once per machine while its inputs
stay the same, in the cache every checkout shares (docs/TESTING_MANUAL.md § Test disk writes)."""

import fcntl
import importlib.util
import inspect
import os
import time
from pathlib import Path

import pytest


@pytest.fixture
def setup(tmp_path):
    """(inputs, root, writer): one input file, the cache root, and a writer that counts its calls."""
    source = tmp_path / "src"
    source.mkdir()
    (source / "gen.py").write_text("one")
    calls = []

    def write(out: Path):
        calls.append(out)
        (out / "data.bin").write_text((source / "gen.py").read_text())

    write.calls = calls
    return [source], tmp_path / "cache", write


def test_the_directory_is_written_once_while_the_inputs_stay_the_same(cached_dir, setup):
    inputs, root, write = setup
    first = cached_dir("fx", write, inputs, root=root)
    assert cached_dir("fx", write, inputs, root=root) == first
    assert len(write.calls) == 1
    assert (first / "data.bin").read_text() == "one"


def test_a_changed_input_writes_a_new_directory_and_keeps_the_old_one_while_it_is_used(cached_dir, setup):
    # Other checkouts may still be on the old inputs.
    inputs, root, write = setup
    first = cached_dir("fx", write, inputs, root=root)
    (inputs[0] / "gen.py").write_text("two")
    second = cached_dir("fx", write, inputs, root=root)
    assert second != first and first.is_dir()
    assert (second / "data.bin").read_text() == "two"


def test_each_use_touches_the_stamp_and_a_new_entry_evicts_those_unused_for_a_day(cached_dir, setup):
    inputs, root, write = setup
    first = cached_dir("fx", write, inputs, root=root)
    stamp = Path(f"{first}.used")
    day = time.time() - 24 * 3600 - 60
    os.utime(stamp, (day, day))
    assert cached_dir("fx", write, inputs, root=root) == first
    assert stamp.stat().st_mtime > day + 60  # used again: kept
    os.utime(stamp, (day, day))
    other = cached_dir("other", write, inputs, root=root)  # another name evicts nothing of fx
    assert first.is_dir()
    (inputs[0] / "gen.py").write_text("two")
    second = cached_dir("fx", write, inputs, root=root)
    assert not first.exists() and not stamp.exists()
    assert sorted(p.name for p in root.iterdir()) == sorted(
        [other.name, f"{other.name}.used", second.name, f"{second.name}.used"]
    )


def test_pycache_leaves_the_key_and_another_name_or_extra_changes_it(cached_dir, setup):
    inputs, root, write = setup
    first = cached_dir("fx", write, inputs, root=root)
    (inputs[0] / "__pycache__").mkdir()
    (inputs[0] / "__pycache__" / "gen.pyc").write_bytes(b"x")
    assert cached_dir("fx", write, inputs, root=root) == first
    assert cached_dir("other", write, inputs, root=root) != first
    assert cached_dir("fx", write, inputs, root=root, extra="converter 2") != first
    assert len(write.calls) == 3


def test_a_writer_that_fails_leaves_nothing_and_the_next_call_writes_again(cached_dir, setup):
    inputs, root, write = setup

    def broken(out: Path):
        (out / "partial").write_text("x")
        raise RuntimeError("broken")

    with pytest.raises(RuntimeError, match="broken"):
        cached_dir("fx", broken, inputs, root=root)
    assert list(root.iterdir()) == []
    assert (cached_dir("fx", write, inputs, root=root) / "data.bin").exists()


def test_the_default_root_is_the_machine_wide_cache_under_ttiom_tmp_dir(cached_dir, setup, monkeypatch, tmp_path):
    inputs, _, write = setup
    monkeypatch.setenv("TTIOM_TMP_DIR", str(tmp_path / "base"))
    assert cached_dir("fx", write, inputs).parent == tmp_path / "base" / "ttiom-cache"


def test_the_key_names_the_checkouts_files_by_their_relative_paths(cached_dir, monkeypatch, tmp_path):
    # Another checkout with the same contents has the same key, so it shares the entry.
    conftest = inspect.getmodule(cached_dir)

    for checkout in ("one", "two"):
        (tmp_path / checkout / "gen").mkdir(parents=True)
        (tmp_path / checkout / "gen" / "a.py").write_text("same")
    keys = []
    for checkout in ("one", "two"):
        monkeypatch.setattr(conftest, "ROOT", tmp_path / checkout)
        keys.append(conftest._key("fx", [tmp_path / checkout / "gen"]))
    assert keys[0] == keys[1]
    (tmp_path / "two" / "gen" / "a.py").write_text("changed")
    assert conftest._key("fx", [tmp_path / "two" / "gen"]) != keys[0]


def test_a_change_to_the_file_that_defines_the_writer_writes_a_new_directory(cached_dir, tmp_path):
    # A writer defined in a test file (a lambda, a local function) depends on that file, which is not in python/src.
    module = tmp_path / "writer_module.py"
    module.write_text("def write(out):\n    (out / 'data.bin').write_text('one')\n")
    spec = importlib.util.spec_from_file_location("writer_module", module)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    first = cached_dir("fx", loaded.write, root=tmp_path / "cache")
    assert cached_dir("fx", loaded.write, root=tmp_path / "cache") == first
    module.write_text(module.read_text() + "# changed\n")
    assert cached_dir("fx", loaded.write, root=tmp_path / "cache") != first


def test_the_cached_files_are_read_only(cached_dir, setup):
    inputs, root, write = setup
    data = cached_dir("fx", write, inputs, root=root) / "data.bin"
    with pytest.raises(PermissionError):
        data.open("r+b")


def test_where_the_file_system_refuses_the_cache_lock_the_directory_is_still_written_and_used(
    cached_dir, setup, monkeypatch
):
    # As the guard does (cmake/ttiom-test-guard.sh): e.g. NFS, where an exclusive flock through a read-only fd fails.
    def refuse(fd, operation):
        raise OSError(9, "Bad file descriptor")

    monkeypatch.setattr(fcntl, "flock", refuse)
    inputs, root, write = setup
    first = cached_dir("fx", write, inputs, root=root)
    assert cached_dir("fx", write, inputs, root=root) == first
    assert len(write.calls) == 1
