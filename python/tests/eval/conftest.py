# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "build" / "ttiom"
SKIP_REASON = "build/ttiom is missing: build it first"
T = 10  # the timeout of every blocking call, seconds


def require_engine(path: Path = ENGINE) -> Path:
    if not Path(path).is_file():
        pytest.skip(SKIP_REASON)
    return Path(path)


@pytest.fixture(scope="module")
def engine_bin() -> Path:
    return require_engine()


# An engine that answers every score request one position short: len(tokens) - 2 score events, then its final.
SHORT = """
import json, sys
build = {"ttiom_commit": "stub", "ttiom_dirty": False, "tt_metal_commit": "stub"}
for event in ({"type": "config", "build": build, "config": {}}, {"type": "cache_loaded", "ms": 0.0},
              {"type": "ready", "startup_ms": 0.0}):
    print(json.dumps(event), file=sys.stderr, flush=True)
top = [[i, -5.0] for i in range(64)]
for line in sys.stdin:
    req = json.loads(line)
    t = req["tokens"]
    for p in range(len(t) - 2):
        print(json.dumps({"type": "score", "id": req["id"], "pos": p, "target": t[p + 1], "logp": -5.0, "argmax": 0,
                          "logp_argmax": -5.0, "logp_eos": -5.0, "top": top}), flush=True)
    print(json.dumps({"type": "final", "id": req["id"], "finish_reason": "done"}), flush=True)
"""


@pytest.fixture
def short_engine(tmp_path) -> Path:
    path = tmp_path / "short-engine"
    path.write_text(f"#!{sys.executable}\n{SHORT}")
    path.chmod(0o755)
    return path
