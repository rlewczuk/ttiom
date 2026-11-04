# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert strata-profile: Strata's raw u32 profile into a Usage Profile (docs/formats.md § Usage Profile)."""

from pathlib import Path

import numpy as np
import pytest

from ttiom.convert import cli, strata
from ttiom.ref import usage_profile

SHIPPED = Path(__file__).resolve().parents[3] / "data" / "usage-profile" / "usage-profile.shipped"
STRATA_PROFILE = Path("/home/rlew/tt/src/ttiom.ref/Strata/data/dsv41/profile-2.25.bin")
STAND_IN = "strata:data/dsv41/profile-2.25.bin"  # the committed file's source until PROFILE/RUN replaces it

BIG = 3 << 30  # two of them in a row wrap a u32 sum


def _rows(rng: np.random.Generator) -> np.ndarray:
    """43 x 384 u32: rows 0-39 permutations of one base whose sum, 6 * (2^30 + 764), is divisible by 6;
    rows 40-42 zero."""
    base = np.array([BIG, BIG] + [12] * 382, np.uint64)
    rows = np.zeros((43, 384), np.uint64)
    for r in range(40):
        rows[r] = rng.permutation(base)
    return rows


def _write(path: Path, rows: np.ndarray) -> Path:
    path.write_bytes(rows.astype("<u4").tobytes())
    return path


@pytest.fixture
def rows():
    return _rows(np.random.default_rng(1017))


def test_convert_widens_rows_0_to_39_and_sets_the_fixed_fields(tmp_path, rows):
    src, dst = _write(tmp_path / "in.bin", rows), tmp_path / "out.up"
    returned = strata.convert(src, dst)
    written = usage_profile.check(dst)
    for profile in (returned, written):
        assert profile.counts.dtype == np.uint64
        assert (profile.counts == rows[:40]).all()
        assert profile.k == 6
        assert profile.tokens == (2 * BIG + 382 * 12) // 6
        assert profile.source == "strata:data/dsv41/profile-2.25.bin"
        assert profile.model == "DeepSeek-V4.1-Flash-1017"
    assert dst.stat().st_size == 123_008


def test_convert_overwrites_an_existing_out(tmp_path, rows):
    src, dst = _write(tmp_path / "in.bin", rows), tmp_path / "out.up"
    dst.write_bytes(b"old")
    strata.convert(src, dst)
    assert dst.stat().st_size == 123_008


def _refused(tmp_path, data: bytes, match: str) -> None:
    src, dst = tmp_path / "in.bin", tmp_path / "out.up"
    src.write_bytes(data)
    with pytest.raises(ValueError, match=f"^{src}: {match}"):
        strata.convert(src, dst)
    assert not dst.exists()


@pytest.mark.parametrize("size", [66_044, 66_052])
def test_convert_refuses_a_wrong_size(tmp_path, size):
    _refused(tmp_path, bytes(size), f"{size} bytes, not 66048")


def test_convert_refuses_a_drafter_row_that_is_not_all_zero(tmp_path, rows):
    rows[41, 7] = rows[42, 0] = 1
    _refused(tmp_path, rows.astype("<u4").tobytes(), "row 41 .*not all zero")


def test_convert_refuses_unequal_backbone_row_sums(tmp_path, rows):
    s0 = 2 * BIG + 382 * 12
    rows[17, 3] += 6
    rows[30, 5] += 6
    _refused(tmp_path, rows.astype("<u4").tobytes(), f"row 17 sums to {s0 + 6}, row 0 to {s0}")


def test_convert_refuses_sums_not_divisible_by_6(tmp_path, rows):
    rows[:40, :] = 1  # every row sums to 384 = 6 * 64, so make it 385
    rows[:40, 0] = 2
    _refused(tmp_path, rows.astype("<u4").tobytes(), "row 0 sums to 385, not a multiple of k = 6")


# the CLI, in-process


def test_cli_writes_out_and_exits_0(tmp_path, rows, capsys):
    src, dst = _write(tmp_path / "in.bin", rows), tmp_path / "out.up"
    assert cli.main(["strata-profile", str(src), str(dst)]) == 0
    assert (usage_profile.check(dst).counts == rows[:40]).all()
    assert capsys.readouterr().err == ""


def test_cli_refusal_exits_1_with_the_error_on_stderr(tmp_path, capsys):
    src, dst = tmp_path / "in.bin", tmp_path / "out.up"
    src.write_bytes(bytes(66_044))
    assert cli.main(["strata-profile", str(src), str(dst)]) == 1
    assert capsys.readouterr().err.startswith(f"ttiom-convert: error: {src}: 66044 bytes, not 66048")
    assert not dst.exists()


def test_cli_missing_out_parent_exits_1(tmp_path, rows, capsys):
    src = _write(tmp_path / "in.bin", rows)
    assert cli.main(["strata-profile", str(src), str(tmp_path / "absent" / "out.up")]) == 1
    assert capsys.readouterr().err.startswith("ttiom-convert: error: ")


def test_cli_help_lists_strata_profile(capsys):
    assert cli.main(["--help"]) == 0
    assert "strata-profile" in capsys.readouterr().out


def test_cli_without_a_subcommand_runs_build(monkeypatch, capsys):
    for name in ("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR"):
        monkeypatch.delenv(name, raising=False)
    assert cli.main([]) == 1
    assert capsys.readouterr().err.startswith("ttiom-convert: error: TTIOM_CHECKPOINT_DIR is not set")


def test_cli_without_out_exits_2(tmp_path, capsys):
    assert cli.main(["strata-profile", str(tmp_path / "in.bin")]) == 2
    assert "OUT" in capsys.readouterr().err


# the committed file and the real Strata file


def test_the_shipped_profile_passes_check_and_while_the_stand_in_has_formats_md_s_numbers():
    profile = usage_profile.check(SHIPPED)
    if profile.source != STAND_IN:
        return
    assert SHIPPED.stat().st_size == 123_008
    assert profile.counts.shape == (40, 384)
    assert (profile.k, profile.tokens, profile.model) == (6, 1_776_873, "DeepSeek-V4.1-Flash-1017")
    assert profile.counts[0, :4].tolist() == [44_694, 21_957, 108_759, 10_136]
    assert int(profile.counts.max()) == 863_873


def test_converting_strata_s_profile_keeps_rows_0_to_39_and_reproduces_the_stand_in(tmp_path):
    if not STRATA_PROFILE.is_file():
        pytest.skip(f"{STRATA_PROFILE} is absent")
    dst = tmp_path / "usage-profile.shipped"
    strata.convert(STRATA_PROFILE, dst)
    source = np.frombuffer(STRATA_PROFILE.read_bytes(), "<u4").reshape(43, 384)
    assert (usage_profile.check(dst).counts == source[:40]).all()
    if usage_profile.read(SHIPPED).source == STAND_IN:
        assert dst.read_bytes() == SHIPPED.read_bytes()
