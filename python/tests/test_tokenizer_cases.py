# SPDX-License-Identifier: Apache-2.0
"""The fast check of the committed sweep in test/tokenizer/gen_cases.py (check_sweep)."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

GEN_CASES = Path(__file__).resolve().parents[2] / "test" / "tokenizer" / "gen_cases.py"
pytestmark = pytest.mark.needs("TTIOM_CHECKPOINT_DIR")


def load_gen_cases():
    spec = importlib.util.spec_from_file_location("gen_cases", GEN_CASES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gen():
    module = load_gen_cases()
    checkpoint = Path(os.environ["TTIOM_CHECKPOINT_DIR"])
    return module, module.Generator(checkpoint / "tokenizer.json", checkpoint)


@pytest.fixture(scope="module")
def committed(gen):
    module, _ = gen
    return (module.DATA / "cases.jsonl").read_text(encoding="utf-8").removesuffix("\n").rsplit("\n", 1)[1]


def line(sweep: dict) -> str:
    return json.dumps({"sweep": sweep}, ensure_ascii=False, separators=(",", ":"))


def tampered(committed: str, change) -> str:
    sweep = json.loads(committed)["sweep"]
    change(sweep["ranges"], sweep)
    return line(sweep)


def wide_range_after(ranges, start: int = 100) -> int:
    """The index of a range from `start` on that holds more than one codepoint."""
    return next(i for i in range(start, len(ranges)) if ranges[i][1] > ranges[i][0])


def test_committed_sweep_passes(gen, committed):
    _, generator = gen
    generator.check_sweep(committed)


def change_lengths(ranges, _):
    i = wide_range_after(ranges)
    ranges[i][2][0] = [*ranges[i][2][0], 1]


def shift_boundary(ranges, _):
    i = wide_range_after(ranges) - 1  # the next range loses its first codepoint to this one
    ranges[i][1] += 1
    ranges[i + 1][0] += 1


def drop_range(ranges, _):
    del ranges[100]


def merge_ranges(ranges, _):
    ranges[100][1] = ranges[101][1]
    del ranges[101]


def split_range(ranges, _):
    i = wide_range_after(ranges)
    first, last, lengths = ranges[i]
    ranges[i : i + 1] = [[first, first, lengths], [first + 1, last, lengths]]


def other_probes(_, sweep):
    sweep["probes"] = [*sweep["probes"][:-1], ["", "", 3]]


def reformatted(committed: str) -> str:
    return json.dumps(json.loads(committed), ensure_ascii=False)  # default separators


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (change_lengths, "lengths at"),
        (shift_boundary, "lengths at"),
        (drop_range, "tile"),
        (merge_ranges, "lengths at"),
        (split_range, "maximal"),
        (other_probes, "probes"),
    ],
)
def test_tampered_sweep_fails(gen, committed, change, message):
    _, generator = gen
    with pytest.raises(SystemExit, match=message):
        generator.check_sweep(tampered(committed, change))


def test_reformatted_sweep_fails(gen, committed):
    _, generator = gen
    with pytest.raises(SystemExit, match="compact JSON"):
        generator.check_sweep(reformatted(committed))
