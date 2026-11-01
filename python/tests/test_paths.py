# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from ttiom import paths


@pytest.fixture
def env(monkeypatch):
    # machine.env or the shell may have set the real values.
    for name in paths.NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_get_gives_none_for_an_unset_option(env):
    assert paths.get("TTIOM_MODEL_DIR") is None


def test_get_gives_none_for_an_empty_option(env):
    env.setenv("TTIOM_MODEL_DIR", "")
    assert paths.get("TTIOM_MODEL_DIR") is None


def test_get_gives_the_value_as_a_path_without_checking_it_exists(env):
    env.setenv("TTIOM_DATA_DIR", "/nonexistent/ttiom-data")
    assert paths.get("TTIOM_DATA_DIR") == Path("/nonexistent/ttiom-data")


def test_get_expands_the_home_directory(env, tmp_path):
    env.setenv("HOME", str(tmp_path))
    env.setenv("TTIOM_CHECKPOINT_DIR", "~/models/checkpoint")
    assert paths.get("TTIOM_CHECKPOINT_DIR") == tmp_path / "models" / "checkpoint"


def test_get_rejects_a_name_that_is_not_a_path_option(env):
    env.setenv("TTIOM_MODELDIR", "/typo")
    with pytest.raises(ValueError, match="TTIOM_MODELDIR"):
        paths.get("TTIOM_MODELDIR")


def test_require_names_the_option_and_the_readme_section_when_unset(env):
    env.setenv("TTIOM_LOCK_DIR", "")
    with pytest.raises(paths.PathNotSet) as raised:
        paths.require("TTIOM_LOCK_DIR")
    assert isinstance(raised.value, RuntimeError)
    assert str(raised.value) == 'TTIOM_LOCK_DIR is not set; see README "Path options"'


def test_require_gives_the_path_when_set(env):
    env.setenv("TTIOM_LOCK_DIR", "/var/lock/ttiom")
    assert paths.require("TTIOM_LOCK_DIR") == Path("/var/lock/ttiom")


ACCESSORS = [
    ("model_dir", "TTIOM_MODEL_DIR"),
    ("data_dir", "TTIOM_DATA_DIR"),
    ("lock_dir", "TTIOM_LOCK_DIR"),
    ("device_reset", "TTIOM_DEVICE_RESET"),
    ("checkpoint_dir", "TTIOM_CHECKPOINT_DIR"),
    ("ista_dir", "TTIOM_ISTA_DIR"),
]


@pytest.mark.parametrize(("accessor", "name"), ACCESSORS)
def test_accessor_gives_its_option(env, accessor, name):
    env.setenv(name, f"/srv/{name.lower()}")
    assert getattr(paths, accessor)() == Path(f"/srv/{name.lower()}")


@pytest.mark.parametrize(("accessor", "name"), ACCESSORS)
def test_accessor_requires_its_option(env, accessor, name):
    for other in paths.NAMES:
        env.setenv(other, "/elsewhere")
    env.delenv(name)
    with pytest.raises(paths.PathNotSet, match=f"^{name} is not set"):
        getattr(paths, accessor)()


def test_names_are_the_six_path_options_in_readme_order():
    assert paths.NAMES == (
        "TTIOM_MODEL_DIR",
        "TTIOM_DATA_DIR",
        "TTIOM_LOCK_DIR",
        "TTIOM_DEVICE_RESET",
        "TTIOM_CHECKPOINT_DIR",
        "TTIOM_ISTA_DIR",
    )
