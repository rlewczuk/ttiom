# SPDX-License-Identifier: Apache-2.0
"""test/data/chat/encoding_cases.jsonl is current with encoding.py and test/chat/encoding_oracle.py."""

import importlib.util
from pathlib import Path

ORACLE = Path(__file__).resolve().parents[3] / "test" / "chat" / "encoding_oracle.py"


def load_oracle():
    spec = importlib.util.spec_from_file_location("encoding_oracle", ORACLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_cases_are_current():
    oracle = load_oracle()
    assert oracle.OUT.read_text(encoding="utf-8") == oracle.lines()
