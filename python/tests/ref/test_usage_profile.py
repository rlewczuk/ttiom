# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from ttiom.ref import usage_profile
from ttiom.ref.usage_profile import UsageProfile

from .formats_doc import usage_profile_example

# docs/formats.md § Usage Profile, Example: its parameters as the prose gives them.
EXAMPLE = dict(counts=[[3, 0, 4, 1], [2, 2, 0, 4]], k=2, tokens=4, source="example", model="example-2x4")


def test_write_gives_the_doc_example_bytes(tmp_path):
    path = tmp_path / "p.bin"
    usage_profile.write(path, UsageProfile(**EXAMPLE))
    assert path.read_bytes() == usage_profile_example()


@pytest.mark.parametrize("delta", [-1, 1])
def test_write_refuses_a_layer_off_k_times_tokens_and_writes_no_file(tmp_path, delta):
    counts = np.array(EXAMPLE["counts"])
    counts[1, 3] += delta
    path = tmp_path / "p.bin"
    with pytest.raises(ValueError, match="layer 1"):
        usage_profile.write(path, UsageProfile(**{**EXAMPLE, "counts": counts}))
    assert not path.exists()


def test_write_accepts_a_later_layer_short_by_whole_tokens_and_refuses_layer_0(tmp_path):
    # A prompt under prefill.layer_skip counts no picks past the skip source for its skipped rows: a later layer sums
    # to k times fewer tokens; layer 0 counts every token (docs/formats.md § Usage Profile).
    counts = np.array(EXAMPLE["counts"])
    counts[1, 3] -= 2  # one token fewer, k = 2
    usage_profile.write(tmp_path / "short.bin", UsageProfile(**{**EXAMPLE, "counts": counts}))
    assert usage_profile.read(tmp_path / "short.bin").counts[1].sum() == 6
    counts = np.array(EXAMPLE["counts"])
    counts[0, 2] -= 2
    with pytest.raises(ValueError, match="layer 0"):
        usage_profile.write(tmp_path / "layer0.bin", UsageProfile(**{**EXAMPLE, "counts": counts}))
    counts = np.array(EXAMPLE["counts"])
    counts[1, 3] += 2
    with pytest.raises(ValueError, match="layer 1"):
        usage_profile.write(tmp_path / "over.bin", UsageProfile(**{**EXAMPLE, "counts": counts}))


@pytest.mark.parametrize(("field", "width"), [("source", 56), ("model", 32)])
def test_write_refuses_a_string_over_its_field_and_accepts_a_full_one(tmp_path, field, width):
    usage_profile.write(tmp_path / "full.bin", UsageProfile(**{**EXAMPLE, field: "é" * (width // 2)}))
    assert usage_profile.read(tmp_path / "full.bin").__dict__[field] == "é" * (width // 2)
    with pytest.raises(ValueError, match=field):
        usage_profile.write(tmp_path / "long.bin", UsageProfile(**{**EXAMPLE, field: "a" * (width - 1) + "é"}))
    assert not (tmp_path / "long.bin").exists()


def test_write_refuses_counts_that_are_not_2d(tmp_path):
    with pytest.raises(ValueError, match="2-D"):
        usage_profile.write(tmp_path / "p.bin", UsageProfile(**{**EXAMPLE, "counts": [8, 8]}))


def _assert_profile(got, want):
    assert got.counts.dtype == np.uint64 and got.counts.flags.c_contiguous
    np.testing.assert_array_equal(got.counts, np.asarray(want.counts, np.uint64))
    assert (got.k, got.tokens, got.source, got.model) == (want.k, want.tokens, want.source, want.model)
    assert all(type(v) is int for v in (got.k, got.tokens))


def test_read_of_the_doc_example_bytes(tmp_path):
    path = tmp_path / "p.bin"
    path.write_bytes(usage_profile_example())
    got = usage_profile.read(path)
    _assert_profile(got, UsageProfile(**EXAMPLE))
    got.counts[0, 0] += 1  # a writable copy


def _random_profile(layers, experts=384, k=6, tokens=1000, seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(k * tokens, np.full(experts, 1 / experts), size=layers)
    return UsageProfile(counts, k, tokens, "test", "DeepSeek-V4.1-Flash-1017")


def test_a_40x384_profile_round_trips_through_write_read_and_check(tmp_path):
    path, profile = tmp_path / "p.bin", _random_profile(40, tokens=1_776_873)
    usage_profile.write(path, profile)
    assert path.stat().st_size == 123_008
    _assert_profile(usage_profile.read(path), profile)
    _assert_profile(usage_profile.check(path), profile)


@pytest.mark.parametrize(
    ("offset", "value", "match"),
    [
        (0, b"TTIOM-UQ", "magic"),
        (8, (2).to_bytes(2, "little"), "major"),
        (24, (2).to_bytes(4, "little"), "count type"),
        (12, (120).to_bytes(4, "little"), "header_bytes"),
    ],
)
def test_read_refuses_a_bad_header(tmp_path, offset, value, match):
    data = bytearray(usage_profile_example())
    data[offset : offset + len(value)] = value
    (tmp_path / "p.bin").write_bytes(data)
    with pytest.raises(ValueError, match=match):
        usage_profile.read(tmp_path / "p.bin")


@pytest.mark.parametrize("data", [usage_profile_example()[:-8], usage_profile_example() + bytes(8), b"TTIOM-UP"])
def test_read_refuses_a_file_of_the_wrong_size(tmp_path, data):
    (tmp_path / "p.bin").write_bytes(data)
    with pytest.raises(ValueError):
        usage_profile.read(tmp_path / "p.bin")


def test_read_accepts_a_minor_1_file_with_a_longer_header(tmp_path):
    data = usage_profile_example()
    patched = bytearray(data[:128])
    patched[10:12] = (1).to_bytes(2, "little")
    patched[12:16] = (136).to_bytes(4, "little")
    (tmp_path / "p.bin").write_bytes(bytes(patched) + b"newfield" + data[128:])
    _assert_profile(usage_profile.read(tmp_path / "p.bin"), UsageProfile(**EXAMPLE))


def test_check_takes_the_layer_count_of_the_run(tmp_path):
    path, profile = tmp_path / "p.bin", _random_profile(4)
    usage_profile.write(path, profile)
    _assert_profile(usage_profile.check(path, layers=4), profile)
    with pytest.raises(ValueError, match="layers"):
        usage_profile.check(path)


def test_check_accepts_extra_rows_and_returns_them(tmp_path):
    path, profile = tmp_path / "p.bin", _random_profile(43)
    usage_profile.write(path, profile)
    _assert_profile(usage_profile.check(path), profile)


def test_check_refuses_383_experts(tmp_path):
    path = tmp_path / "p.bin"
    usage_profile.write(path, _random_profile(40, experts=383))
    with pytest.raises(ValueError, match="experts"):
        usage_profile.check(path)


def test_check_refuses_a_layer_off_k_times_tokens_that_read_accepts(tmp_path):
    path, profile = tmp_path / "p.bin", _random_profile(40)
    usage_profile.write(path, profile)
    data = bytearray(path.read_bytes())
    offset = 128 + 8 * (2 * 384 + 5)  # layer 2, expert 5
    data[offset : offset + 8] = (int(profile.counts[2, 5]) + 1).to_bytes(8, "little")
    path.write_bytes(data)
    assert usage_profile.read(path).counts[2].sum() == 6 * 1000 + 1
    with pytest.raises(ValueError, match="layer 2"):
        usage_profile.check(path)
