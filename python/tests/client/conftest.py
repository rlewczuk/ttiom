# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "build" / "ttiom"
SKIP_REASON = "build/ttiom not built (cmake --build build)"
T = 10  # the timeout of every blocking call, seconds


def require_engine(path: Path = ENGINE) -> Path:
    if not Path(path).is_file():
        pytest.skip(SKIP_REASON)
    return Path(path)


@pytest.fixture(scope="module")
def engine_bin() -> Path:
    return require_engine()


# Writes config (protocol PROTOCOL), cache_loaded, then ready (the order of Reproducible Mode, without it) and a
# non-JSON line to stderr, then answers nothing and exits 0 at EOF.
STUB = """
import json, sys
PROTOCOL = {protocol}
for event in ({{"type": "config", "protocol": PROTOCOL, "config": {{}}}},
              {{"type": "cache_loaded", "ms": 0.0, "experts": 0, "failed": 0}},
              {{"type": "ready", "protocol": PROTOCOL, "startup_ms": 0.0, "kv_mib": 0.0, "cache_slots": 0, "vocab": 259,
               "sessions": 1, "context_length": 131072}}):
    print(json.dumps(event), file=sys.stderr, flush=True)
print("not json", file=sys.stderr, flush=True)
sys.stdin.read()
"""


def write_stub(path: Path, protocol: int) -> Path:
    path.write_text(f"#!{sys.executable}\n{STUB.format(protocol=protocol)}")
    path.chmod(0o755)
    return path


@pytest.fixture
def stub_engine(tmp_path) -> Path:
    return write_stub(tmp_path / "stub-engine", 2)


@pytest.fixture
def stub_engine_v1(tmp_path) -> Path:
    """The stub, speaking protocol 1."""
    return write_stub(tmp_path / "stub-engine-v1", 1)
