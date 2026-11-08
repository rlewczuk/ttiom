# SPDX-License-Identifier: Apache-2.0
"""build_command's argv, and the fixture's skip when build/ttiom is missing."""

import pytest

from ttiom.client import build_command

from .conftest import ENGINE, ROOT, SKIP_REASON, require_engine

DEVICE_RUN = str(ROOT / "scripts" / "device-run")


def test_device_run_argv_with_timeout():
    argv = build_command(
        "/models/d", config="/c.json", sets=[("cache.budget_mib", 0), "log.level=debug", ("a.b", True)], timeout_s=900
    )
    assert argv == [
        DEVICE_RUN,
        "--device",
        "--ram",
        "--timeout",
        "900",
        "--",
        str(ENGINE),
        "--model-dir",
        "/models/d",
        "--config",
        "/c.json",
        "--set",
        "cache.budget_mib=0",
        "--set",
        "log.level=debug",
        "--set",
        "a.b=true",
    ]


def test_device_run_argv_without_timeout_and_own_engine():
    argv = build_command("/m", engine="/x/ttiom", sets=[("placement.policy", "static")])
    assert argv == [DEVICE_RUN, "--device", "--ram", "--", "/x/ttiom", "--model-dir", "/m"] + [
        "--set",
        "placement.policy=static",
    ]
    assert "--timeout" not in argv


def test_model_dir_defaults_to_paths(monkeypatch):
    monkeypatch.setenv("TTIOM_MODEL_DIR", "/env/model")
    assert build_command()[-2:] == ["--model-dir", "/env/model"]


def test_no_device_run():
    assert build_command("/m", device_run=False, timeout_s=5) == [str(ENGINE), "--model-dir", "/m"]


def test_fake_argv_ignores_device_run_and_model_dir(monkeypatch):
    monkeypatch.delenv("TTIOM_MODEL_DIR", raising=False)
    argv = build_command("/m", fake=True, timeout_s=5, sets=["fake.step_ms=3"])
    assert argv == [str(ENGINE), "--set", "fake.step_ms=3", "--fake-backend"]


@pytest.mark.parametrize("sets", [["noequals"], [("a",)], [3]])
def test_bad_sets(sets):
    with pytest.raises(ValueError):
        build_command(fake=True, sets=sets)


@pytest.mark.parametrize("timeout_s", [0, 1.5, "10"])
def test_bad_timeout(timeout_s):
    with pytest.raises(ValueError):
        build_command("/m", timeout_s=timeout_s)


def test_missing_engine_skips(tmp_path):
    with pytest.raises(pytest.skip.Exception, match=r"^build/ttiom not built \(cmake --build build\)$"):
        require_engine(tmp_path / "missing")
    assert SKIP_REASON == "build/ttiom not built (cmake --build build)"
