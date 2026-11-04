# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the tests that run model.py in a subprocess (runner.py)."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ttiom_golden import REPO

from ttiom import paths  # isort: skip  (python/src: ttiom_golden puts it on sys.path)
from ttiom.ref import golden  # isort: skip

RUNNER = Path(__file__).with_name("runner.py")
SRC = REPO / "tools" / "golden" / "src"


def _run(scenario: str, out: Path, *args: str, timeout: int = 1200) -> Path:
    """runner.py's scenario in a fresh `python -I`; fails with its stderr."""
    proc = subprocess.run(
        [sys.executable, "-I", str(RUNNER), str(SRC), scenario, str(out), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, proc.stderr[-5000:]
    return out


def _read_set(set_dir: Path) -> dict[tuple[int, int | None, str], tuple[torch.Tensor, dict]]:
    """{(start_pos, layer or None, point): (tensor, metadata)} of a set's dump files."""
    out = {}
    for path in sorted(set_dir.rglob("*.safetensors")):
        if "calls" in path.relative_to(set_dir).parts:
            continue
        tensors, meta = golden.read(path)
        layer = None if meta["layer"] == "top" else int(meta["layer"])
        for name, t in tensors.items():
            out[int(meta["start_pos"]), layer, name] = (t, meta | {"file": path.relative_to(set_dir).as_posix()})
    return out


def pytest_configure(config):
    # Before any tmp_path: pytest picks its base temp directory lazily, from tempfile.gettempdir().
    paths.apply_tmp_dir()


@pytest.fixture(scope="session")
def run():
    return _run


@pytest.fixture(scope="session")
def read_set():
    return _read_set
