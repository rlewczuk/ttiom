# SPDX-License-Identifier: Apache-2.0
import os
import shlex
import sys
from pathlib import Path

import pytest

from ttiom.eval import hygiene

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
config = {"memory.lock_host_variants": True, "moe.host_fill": True}
for event in ({"type": "config", "protocol": 2, "build": build, "config": config}, {"type": "cache_loaded", "ms": 0.0},
              {"type": "ready", "startup_ms": 0.0}, {"type": "host_cache_loaded", "ms": 0.0}):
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


# The startup events of a stub engine, then its request loop: STUB_HEAD + one of the bodies below. NO_FILL_HEAD: the
# same but host_cache_loaded, which never comes. OLD_HEAD: a build before the Host Cache fill, whose config has no
# moe.host_fill and which writes no host_cache_loaded.
STUB_HEAD = """
import json, sys
build = {"ttiom_commit": "stub", "ttiom_dirty": False, "tt_metal_commit": "stub"}
config = {"memory.lock_host_variants": True, "moe.host_fill": True}
for event in ({"type": "config", "protocol": 2, "build": build, "config": config}, {"type": "cache_loaded", "ms": 0.0},
              {"type": "ready", "startup_ms": 0.0}, {"type": "host_cache_loaded", "ms": 0.0}):
    print(json.dumps(event), file=sys.stderr, flush=True)
"""
NO_FILL_HEAD = STUB_HEAD.replace(', {"type": "host_cache_loaded", "ms": 0.0}', "")
assert NO_FILL_HEAD != STUB_HEAD
OLD_HEAD = NO_FILL_HEAD.replace(', "moe.host_fill": True', "")
assert OLD_HEAD != NO_FILL_HEAD
# Answers every generate with 257 tokens and a well-formed final, then exits 1 at EOF.
EXIT_1 = """
stats = {"routed_picks": 2, "hot_picks": 1, "promotions": 0, "promotion_failures": 0, "evictions": 0}
for line in sys.stdin:
    req = json.loads(line)
    for i in range(257):
        print(json.dumps({"type": "token", "id": req["id"], "token": 3, "text": "a", "ms": 1.0}), flush=True)
    print(json.dumps({"type": "final", "id": req["id"], "finish_reason": "length", "prompt_tokens": len(req["tokens"]),
                      "completion_tokens": 257, "timings": {"prefill_tok_s": 1.0}, "stats": stats}), flush=True)
sys.exit(1)
"""
# Answers every generate as `ttiom-eval speed` needs (257 tokens, a final with timings and a minimal breakdown), then
# exits 0 at EOF.
SPEED = """
stats = {"routed_picks": 2, "hot_picks": 1, "promotions": 0, "promotion_failures": 0, "evictions": 0}
breakdown = {"prefill": {"total_ms": 10.0, "steps": 1}, "decode": {"total_ms": 256.0, "steps": 256}}
for line in sys.stdin:
    req = json.loads(line)
    for i in range(257):
        print(json.dumps({"type": "token", "id": req["id"], "token": 3, "text": "a", "ms": 1.0}), flush=True)
    print(json.dumps({"type": "final", "id": req["id"], "finish_reason": "length", "prompt_tokens": len(req["tokens"]),
                      "completion_tokens": 257, "timings": {"prefill_tok_s": 1.0, "breakdown": breakdown},
                      "stats": stats}), flush=True)
"""
# Never answers a request.
SILENT = """
for line in sys.stdin:
    pass
"""


def write_stub(path: Path, body: str, head: str = STUB_HEAD) -> Path:
    path.write_text(f"#!{sys.executable}\n{head}{body}")
    path.chmod(0o755)
    return path


def marker_head(marker: Path) -> str:
    """STUB_HEAD that first creates `marker`, to show the stub was started."""
    return f"open({str(marker)!r}, 'w').close()\n{STUB_HEAD}"


@pytest.fixture
def quiet_machine(monkeypatch):
    """hygiene.check always quiet, with no busy process, so --cold tests do not depend on the machine's load."""
    monkeypatch.setattr(hygiene, "check", lambda proc=None, sys=None, pid=None: hygiene.Check(True, {}, []))


# The systemd tools of the scope runner, as /bin/sh shims in $DIR first on PATH. Each appends its argv to $DIR/calls.
SYSTEMD_SHIMS = {
    "systemd-run": 'while [ $# -gt 0 ]; do a=$1; shift; [ "$a" = -- ] && exec "$@"; done\nexit 1\n',
    "systemctl": 'for a in "$@"; do\n    [ "$a" = show ] && { cat "$d/show"; exit "$(cat "$d/show_rc")"; }\ndone\n',
    "journalctl": 'cat "$d/journal"\n',
}


@pytest.fixture
def fake_systemd(tmp_path, monkeypatch) -> Path:
    """systemd-run (execs the command after --), systemctl and journalctl shimmed first on PATH. Returns their
    directory, where `show` (systemctl show's stdout), `show_rc` (its exit code) and `journal` (journalctl's stdout)
    set the answers and `calls` logs every call's argv."""
    d = tmp_path / "systemd"
    d.mkdir()
    (d / "show").write_text("Result=success\nActiveState=inactive\n")
    (d / "show_rc").write_text("0\n")
    (d / "journal").write_text("")
    (d / "calls").write_text("")
    for name, body in SYSTEMD_SHIMS.items():
        shim = d / name
        shim.write_text(f'#!/bin/sh\nd={shlex.quote(str(d))}\necho "{name} $*" >> "$d/calls"\n{body}')
        shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{d}{os.pathsep}{os.environ['PATH']}")
    return d
