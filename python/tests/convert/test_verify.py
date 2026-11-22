# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert verify on LOADER's synthetic Model Directory (test/loader/make_fixtures.py).

Expected offsets, checksums, names and the shape come from its record.json, never from ttiom.convert.verify. The cases
mirror test/loader/test_model_dir.cpp. Cases that change files work on a copy; the shared output is never written.
"""

import builtins
import errno
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ttiom.convert import cli
from ttiom.convert.gguf import cs_file
from ttiom.convert.testing import LINKED, copy_sparse, hollow_copy, restore_blocks
from ttiom.convert.verify import ModelShape, VerifyError, full_check, quick_check, replica_check

ROOT = Path(__file__).resolve().parents[3]
PACK, ENGRAM, PROFILE, CODED = "device-pack.gguf", "engram.gguf", "usage-profile.shipped", "coded-pack.gguf"
HOST = "host-pack.gguf"
PACK_D, ENGRAM_D = 1 << 24, 1 << 16


# The file's first item (test_quick_check_names_manifest_json_when_it_is_missing) pays this setup when it writes:
# ~3 s quiet (load 15-17), up to 6 s at load 33; no faster version keeps its coverage
# (002-ENGINE/CONVERT-VERIFY-FIXTURE-FAST, 002-ENGINE/SLOW-UNDER-LOAD-REASONS). ~386 MiB, a generated input (the Pack
# variants, the Coded Pack and its coded variants are at least 16 MiB each, their fixed D), so written once per machine
# while the generator and ttiom's Python stay the same (cached_dir).
@pytest.fixture(scope="session")
def out(cached_dir) -> Path:
    args = ["--layers", "3", "--experts", "2", "--hidden", "256", "--intermediate", "256"]

    def write(out: Path) -> None:
        subprocess.run([sys.executable, "-B", str(ROOT / "test/loader/make_fixtures.py"), str(out), *args], check=True)

    return cached_dir("loader-fixtures", write, [ROOT / "test/loader/make_fixtures.py", ROOT / "test/loader/fixtures"])


@pytest.fixture(scope="session")
def record(out) -> dict:
    return json.loads((out / "record.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def shape(record) -> ModelShape:
    return ModelShape(**record["modeldir"]["shape"])


@pytest.fixture(scope="session")
def shared(out) -> Path:
    """The shared Model Directory: read only (make_fixtures.py leaves its files so)."""
    return out / "model"


@pytest.fixture(scope="session")
def writable(shared, tmp_path_factory) -> tuple[Path, dict[str, bytes]]:
    """One writable copy of the shared directory's files over LINKED but the Coded Pack and the Host Pack, and their
    bytes: copy links them, and a test may change them in place; restore_blocks undoes it. ~19 MiB once per session
    (the Pack is at least D, 16 MiB), on its first user, and the same in RAM. No case writes the Coded or the Host Pack
    (another D each), so copy symlinks them to the shared read-only files."""
    writable = tmp_path_factory.mktemp("linked")
    original = {}
    for path in shared.iterdir():
        if path.stat().st_size > LINKED and path.name not in (CODED, HOST):
            original[path.name] = path.read_bytes()
            (writable / path.name).write_bytes(original[path.name])
    return writable, original


@pytest.fixture
def copy(shared, writable, tmp_path):
    """A Model Directory of the test's own: the small files copied, the others hard links to writable's, restored when
    the test ends. A full copy wrote ~20 MB per test (docs/TESTING_MANUAL.md § Test disk writes). Tests run one at a
    time, so they share writable's files. The restore compares every block, since an in-place change need not move
    the mtime (a coarse timestamp)."""
    linked, original = writable
    copy = tmp_path / "model"
    copy.mkdir()
    for path in shared.iterdir():
        if path.name in original:
            os.link(linked / path.name, copy / path.name)
        elif path.name in (CODED, HOST):
            os.symlink(path, copy / path.name)
        else:
            shutil.copyfile(path, copy / path.name)
    yield copy
    for name, want in original.items():
        restore_blocks(linked / name, want)


def listed(record) -> list[str]:
    return [f["name"] for f in record["modeldir"]["files"]]


def shard(record, i: int) -> str:
    return listed(record)[2 + i]


# Helpers, as in test_model_dir.cpp.


def flip(path: Path, offset: int) -> None:
    """XOR 0x01 into the byte at offset."""
    with open(path, "r+b") as f:
        f.seek(offset)
        byte = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([byte ^ 0x01]))


def set_byte(path: Path, offset: int, value: int) -> None:
    with open(path, "r+b") as f:
        f.seek(offset)
        f.write(bytes([value]))


def edit_manifest(dir: Path, edit) -> None:
    path = dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def entry(manifest: dict, name: str) -> dict:
    (found,) = [e for e in manifest["files"] if e["name"] == name]
    return found


def refresh_entry(dir: Path, name: str) -> None:
    """The entry's size and checksum set to the file's, so a deliberate change reaches the check behind them."""

    def edit(manifest):
        e = entry(manifest, name)
        size = (dir / name).stat().st_size
        e["size"] = size
        e["checksum"] = cs_file(dir / name, 0, e["header_bytes"] if e["covers"] == "header" else size).hex()

    edit_manifest(dir, edit)


def use_instead(dir: Path, name: str, source: Path) -> None:
    """dir/name a symbolic link to source (read only, faster than a copy), with its entry refreshed."""
    (dir / name).unlink()
    (dir / name).symlink_to(source)
    refresh_entry(dir, name)


def filler_offset(path: Path, key: str, d: int) -> int:
    """A byte inside the <arch>.header_pad spaces: after the key, its u32 type and its u64 length."""
    header = path.read_bytes()[:d]
    at = header.find(key.encode())
    assert at >= 0
    offset = at + len(key) + 4 + 8 + 100
    assert header[offset] == 0x20
    return offset


def raises(fn, file: str, *parts: str, tensor: str | None = None) -> VerifyError:
    """fn raises VerifyError about file (and tensor, if given) whose message holds every one of parts."""
    with pytest.raises(VerifyError) as info:
        fn()
    e = info.value
    assert e.file == file, str(e)
    if tensor is not None:
        assert e.tensor == tensor, str(e)
    for part in parts:
        assert part in str(e), f"{part!r} not in {str(e)!r}"
    return e


# quick_check: manifest and entries.


def test_quick_check_names_manifest_json_when_it_is_missing(copy, shape):
    (copy / "manifest.json").unlink()
    raises(lambda: quick_check(copy, shape=shape), "manifest.json", "missing")


def test_quick_check_names_manifest_json_when_it_is_not_json(copy, shape):
    (copy / "manifest.json").write_text("{nope")
    raises(lambda: quick_check(copy, shape=shape), "manifest.json")


@pytest.mark.parametrize(
    ("field", "value", "parts"),
    [
        ("format", "ttiom-other", ["format", "ttiom-other", "ttiom-manifest"]),
        ("version", [2, 0], ["version", "2", "1"]),
        ("checksum", {"algorithm": "sha256", "piece_bytes": 1 << 28}, ["sha256", "xxh3-128"]),
        ("checksum", {"algorithm": "xxh3-128", "piece_bytes": 1024}, ["1024", "268435456"]),
    ],
)
def test_quick_check_names_manifest_json_for_a_wrong_header_field(copy, shape, field, value, parts):
    edit_manifest(copy, lambda m: m.update({field: value}))
    raises(lambda: quick_check(copy, shape=shape), "manifest.json", *parts)


# (file, the entry's major, the major this reader knows); a Pack entry [1, 0] is an old Pack.
@pytest.mark.parametrize(
    ("name", "major", "known"), [(PACK, 1, 2), (PACK, 3, 2), (ENGRAM, 2, 1), (PROFILE, 2, 1), (CODED, 2, 1)]
)
def test_quick_check_names_the_entry_of_an_unknown_major(copy, shape, name, major, known):
    edit_manifest(copy, lambda m: entry(m, name).update(version=[major, 0]))
    raises(
        lambda: quick_check(copy, shape=shape),
        name,
        "manifest.json",
        f"version major {major}, this reader knows {known}",
    )


def test_quick_check_names_an_old_pack_header_behind_a_2_0_entry_and_both_majors(copy, shape):
    key = b"ttiom-pack.version_major"
    at = (copy / PACK).read_bytes()[:4096].find(key)
    assert at > 0
    value = at + len(key) + 4  # the UINT32 after the key and its type
    assert (copy / PACK).read_bytes()[value] == 2
    set_byte(copy / PACK, value, 1)
    refresh_entry(copy, PACK)  # the header checksum passes: the GGUF major check is the one reached
    raises(lambda: quick_check(copy, shape=shape), PACK, "ttiom-pack.version_major: 1, this reader knows 2")


def test_quick_check_names_each_fixed_file_missing_from_the_manifest(copy, shape, record):
    original = (copy / "manifest.json").read_text(encoding="utf-8")
    for name in listed(record):
        if name == HOST:  # optional: the Host Pack cases at the end of this file
            continue
        (copy / "manifest.json").write_text(original, encoding="utf-8")
        edit_manifest(copy, lambda m, name=name: m.update(files=[e for e in m["files"] if e["name"] != name]))
        raises(lambda: quick_check(copy, shape=shape), name, "manifest.json")


@pytest.mark.parametrize(
    ("name", "edit", "parts"),
    [
        (ENGRAM, {"size": "12"}, ["size", "string"]),
        (ENGRAM, {"checksum": "xyz"}, ["checksum", "xyz"]),
        (PROFILE, {"covers": "half"}, ["covers", "half"]),
        (ENGRAM, {"header_bytes": 4096}, ["4096", "65536"]),
        (PACK, {"covers": "file"}, ["covers", "header"]),
    ],
)
def test_quick_check_names_a_malformed_entry_its_index_and_the_key(copy, shape, name, edit, parts):
    edit_manifest(copy, lambda m: entry(m, name).update(edit))
    raises(lambda: quick_check(copy, shape=shape), name, "manifest.json", "files[", *parts)


def test_quick_check_names_a_role_on_a_fixed_name_and_a_name_listed_twice(copy, shape, record):
    edit_manifest(copy, lambda m: entry(m, shard(record, 1)).update(role="engram"))
    raises(lambda: quick_check(copy, shape=shape), shard(record, 1), "engram", "ista-shard")
    edit_manifest(copy, lambda m: entry(m, shard(record, 1)).update(role="ista-shard"))
    edit_manifest(copy, lambda m: m["files"].append(entry(m, PROFILE)))
    raises(lambda: quick_check(copy, shape=shape), PROFILE, "twice")


@pytest.mark.parametrize("name", ["sub/x", "usage-profile.learned", ".ttiom-convert.journal", "manifest.json"])
def test_quick_check_names_manifest_json_for_a_name_it_never_lists(copy, shape, name):
    edit_manifest(copy, lambda m: m["files"].append(entry(m, PROFILE) | {"name": name, "role": "extra"}))
    raises(lambda: quick_check(copy, shape=shape), "manifest.json", name)


# quick_check: the files.


def test_quick_check_names_each_listed_file_deleted(copy, shape, record):
    for name in listed(record):
        moved = copy / (name + ".moved")
        (copy / name).rename(moved)
        raises(lambda: quick_check(copy, shape=shape), name, "missing")
        moved.rename(copy / name)


def test_quick_check_names_a_listed_file_replaced_by_a_directory(copy, shape):
    (copy / PROFILE).unlink()
    (copy / PROFILE).mkdir()
    raises(lambda: quick_check(copy, shape=shape), PROFILE, "regular")


def test_quick_check_names_a_shard_with_a_byte_appended_and_both_sizes(copy, shape, record):
    path = copy / shard(record, 2)
    size = path.stat().st_size
    with open(path, "ab") as f:
        f.write(b"\0")
    raises(lambda: quick_check(copy, shape=shape), shard(record, 2), str(size + 1), str(size))


def test_quick_check_names_the_profile_truncated_by_one_byte_and_both_sizes(copy, shape):
    path = copy / PROFILE
    size = path.stat().st_size
    path.write_bytes(path.read_bytes()[:-1])
    raises(lambda: quick_check(copy, shape=shape), PROFILE, str(size - 1), str(size))


def test_quick_check_names_a_covers_header_file_shorter_than_header_bytes(copy, shape):
    with open(copy / ENGRAM, "r+b") as f:
        f.truncate(ENGRAM_D - 1)
    edit_manifest(copy, lambda m: entry(m, ENGRAM).update(size=ENGRAM_D - 1))
    raises(lambda: quick_check(copy, shape=shape), ENGRAM, str(ENGRAM_D - 1), "65536")


@pytest.mark.parametrize("index", [0, 1, 2, 5, 6, 7])  # the Pack, the Engram File, shards 1 and 4, the profile, Coded
def test_quick_check_names_a_listed_file_it_cannot_read(copy, shape, record, monkeypatch, index):
    name, real_open = listed(record)[index], builtins.open

    def open_(file, *args, **kwargs):
        if Path(file).name == name:
            raise PermissionError(errno.EACCES, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_)
    raises(lambda: quick_check(copy, shape=shape), name, "cannot read", "Permission denied")


# quick_check: the Device Pack and the Engram File.


@pytest.mark.parametrize(("name", "arch", "d"), [(PACK, "ttiom-pack", PACK_D), (ENGRAM, "ttiom-engram", ENGRAM_D)])
def test_quick_check_names_a_flipped_header_filler_byte_as_a_manifest_checksum_mismatch(
    copy, shape, record, name, arch, d
):
    flip(copy / name, filler_offset(copy / name, f"{arch}.header_pad", d))
    expected = {f["name"]: f["checksum"] for f in record["modeldir"]["files"]}[name]
    raises(lambda: quick_check(copy, shape=shape), name, expected, "checksum")


@pytest.mark.parametrize("name", [PACK, ENGRAM])
def test_quick_check_names_a_header_gguf_py_cannot_parse(copy, shape, name):
    set_byte(copy / name, 0, ord("X"))  # the GGUF magic
    refresh_entry(copy, name)
    raises(lambda: quick_check(copy, shape=shape), name, "magic")


def test_quick_check_names_a_pack_whose_architecture_differs(copy, shape):
    path = copy / PACK
    at = path.read_bytes()[:PACK_D].find(b"ttiom-pack", path.read_bytes().find(b"general.architecture"))
    set_byte(path, at + len("ttiom-pa"), ord("x"))  # "ttiom-paxk"
    refresh_entry(copy, PACK)
    raises(lambda: quick_check(copy, shape=shape), PACK, "general.architecture", "ttiom-paxk", "ttiom-pack")


# LOADER's broken Packs (test/loader/fixtures/pack.py variants()) and Engram Files (engram.py BAD), at the mini shape.
PACK_CASES = ("minor", "arch", "major", "offset", "alignment", "length", "code", "code3", "tile", "padded")
PACK_CASES += ("size", "source", "truncated")
ENGRAM_BAD = ("major2.gguf", "row-bytes.gguf", "short-table.gguf")


@pytest.mark.parametrize("case", PACK_CASES)
def test_quick_check_names_the_pack_and_the_item_of_each_of_loaders_broken_packs(copy, shape, out, record, case):
    assert sorted(record["pack"]["variants"]) == sorted(PACK_CASES)
    variant = record["pack"]["variants"][case]
    use_instead(copy, PACK, out / variant["file"])
    file = PACK
    if variant["opens"]:  # every item opens; then the Coded Pack, of the directory's model, is not of the variant's
        file, parts = CODED, ["differs from the Device Pack's"]
    elif variant["message"] == Path(variant["file"]).name:  # LOADER names the path: here device-pack.gguf
        parts = []
    else:
        parts = [variant["message"]]
    raises(lambda: quick_check(copy, shape=shape), file, *parts)


@pytest.mark.parametrize("name", ENGRAM_BAD)
def test_quick_check_names_the_engram_file_and_the_rule_of_each_of_loaders_broken_ones(copy, shape, out, record, name):
    bad = record["engram"]["bad"]
    assert sorted(bad) == sorted(f"engram-bad/{n}" for n in ENGRAM_BAD)
    use_instead(copy, ENGRAM, out / "engram-bad" / name)
    raises(lambda: quick_check(copy, shape=shape), ENGRAM, bad[f"engram-bad/{name}"])


# quick_check: the ISTA shards.


def test_quick_check_names_a_shard_whose_split_no_differs_from_its_name(copy, shape, record):
    name = shard(record, 1)
    at = (copy / name).read_bytes().find(b"split.no")
    set_byte(copy / name, at + len("split.no") + 4, 0)  # the UINT16 after the key and its type
    refresh_entry(copy, name)
    raises(lambda: quick_check(copy, shape=shape), name, "split.no", "0", "1")


def test_quick_check_names_shard_1_for_a_stacked_tensor_in_no_shard(copy, shape, record):
    (expert,) = [x for x in record["ista"]["experts"] if x["layer"] == 2 and x["matrix"] == "up"]
    name = shard(record, expert["shard"])
    data = (copy / name).read_bytes()
    at = data.find(expert["name"].encode())
    set_byte(copy / name, at + len(expert["name"]) - 1, ord("X"))  # "...weighX"
    refresh_entry(copy, name)
    raises(lambda: quick_check(copy, shape=shape), shard(record, 0), expert["name"], "no shard")


# quick_check: dimensions, the Usage Profile, and the passing directory.


def test_quick_check_passes_on_the_synthetic_directory_and_returns_its_manifest(shared, shape, record):
    manifest = quick_check(shared, shape=shape)
    assert [f["name"] for f in manifest["files"]] == listed(record)
    assert manifest["format"] == "ttiom-manifest"


def test_quick_check_with_the_real_shape_names_the_pack_and_both_layer_counts(shared, shape):
    raises(lambda: quick_check(shared), PACK, f"{shape.layers}, expected 40")


@pytest.mark.parametrize(
    ("field", "step", "file"),
    [("layers", 1, 0), ("experts", 1, 0), ("hidden", 256, 0), ("ista_tensors", 1, 1)],
)
def test_quick_check_names_both_numbers_and_the_first_file_holding_a_changed_shape_field(
    shared, shape, record, field, step, file
):
    good = getattr(shape, field)
    changed = ModelShape(**(vars(shape) | {field: good + step}))
    names = [PACK, shard(record, 0)]
    raises(lambda: quick_check(shared, shape=changed), names[file], str(good), str(good + step))


# The intermediate field is checked on the Coded Pack's [N, K] only.
def test_quick_check_names_a_coded_pack_matrix_of_another_n_k_and_both_shapes(shared, shape):
    changed = ModelShape(**(vars(shape) | {"intermediate": shape.intermediate + 256}))
    raises(
        lambda: quick_check(shared, shape=changed),
        CODED,
        f"[{shape.intermediate}, {shape.hidden}]",
        f"[{changed.intermediate}, {shape.hidden}]",
        tensor="layers.0.ffn.experts.0.w1.weight",
    )


@pytest.mark.parametrize(
    ("offset", "value", "parts"),
    [
        (7, ord("X"), ["TTIOM-UX", "TTIOM-UP"]),
        (8, 2, ["major", "2", "1"]),
        (12, 64, ["header_bytes", "64", "128"]),
        (16, None, ["layers"]),
        (20, None, ["experts"]),
        (24, 2, ["count type", "2", "1"]),
    ],
)
def test_quick_check_names_the_profile_and_both_values_for_a_wrong_header(copy, shape, offset, value, parts):
    if value is None:  # layers or experts, one more than the shape's
        value = {16: shape.layers, 20: shape.experts}[offset] + 1
        parts = [*parts, str(value), str(value - 1)]
    set_byte(copy / PROFILE, offset, value)
    refresh_entry(copy, PROFILE)
    raises(lambda: quick_check(copy, shape=shape), PROFILE, *parts)


def test_quick_check_names_the_profile_with_a_count_missing(copy, shape):
    path = copy / PROFILE
    path.write_bytes(path.read_bytes()[:-8])
    refresh_entry(copy, PROFILE)
    raises(lambda: quick_check(copy, shape=shape), PROFILE, "size")


def ignored_variants(dir: Path, record):
    """dir with an unlisted file, then its ignored files replaced by directories, then by empty files."""
    (dir / "notes.txt").write_text("not listed")
    yield "as written"
    ignored = record["modeldir"]["ignored"]
    for name in ignored:
        (dir / name).unlink()
        (dir / name).mkdir()
    yield "directories"
    for name in ignored:
        (dir / name).rmdir()
        (dir / name).write_bytes(b"")
    yield "empty files"


def test_quick_check_never_looks_at_ignored_or_unlisted_files(copy, shape, record):
    for variant in ignored_variants(copy, record):
        assert len(quick_check(copy, shape=shape)["files"]) == 9, variant


# full_check.

TWO_PIECES = "ab48184653c398f724ecb9e333a6902c"  # docs/formats.md § Checksum: 2^28 + 1 zero bytes


def progress_calls(dir: Path, threads: int, **kwargs) -> dict[str, list[float]]:
    calls: dict[str, list[float]] = {}
    full_check(dir, threads=threads, progress=lambda file, done: calls.setdefault(file, []).append(done), **kwargs)
    return calls


def check_progress(calls: dict[str, list[float]], names: list[str]) -> None:
    """Every listed file reported, in [0, 1], never decreasing, ending with its only 1.0; no other name."""
    assert sorted(calls) == sorted(names)
    for file, values in calls.items():
        assert values == sorted(values), file
        assert 0.0 <= values[0] and values[-1] == 1.0, file
        assert values.count(1.0) == 1, file


def test_full_check_passes_with_1_and_8_threads_and_reports_what_it_hashed(shared, shape, record):
    files = record["modeldir"]["files"]
    tensors = record["pack"]["tensors"] + record["engram"]["tensors"] + record["coded"]["tensors"]
    tensors += record["host"]["records"]  # their rec(L) bytes, not the padding
    whole = sum(f["size"] for f in files if f["covers"] == "file")
    for threads in (1, 8):
        report = full_check(shared, threads=threads, shape=shape)
        assert (report.files, report.tensors) == (9, len(tensors))
        assert report.bytes == sum(t["size"] for t in tensors) + whole
        assert report.seconds > 0


def test_full_check_reports_progress_of_every_listed_file(shared, shape, record):
    check_progress(progress_calls(shared, 8, shape=shape), listed(record))


def tensor_flips(record) -> list[tuple[str, str | None, int, int, int, str]]:
    """(file, tensor, offset to flip, item offset, item size, expected hex) of AC 5's flipped bytes."""

    def tensor(part: str, file: str, name: str, at: int):
        (t,) = [t for t in record[part]["tensors"] if t["name"] == name]
        return file, name, t["offset"] + at, t["offset"], t["size"], t["checksum"]

    flips = [
        tensor("pack", PACK, record["pack"]["tensors"][0]["name"], 77),
        tensor("pack", PACK, "embed.weight", 3),
        tensor("engram", ENGRAM, "layers.14.engram.rows", 1000),
        tensor("engram", ENGRAM, "engram_token_map.weight", 5),
    ]
    checksums = {f["name"]: (f["size"], f["checksum"]) for f in record["modeldir"]["files"]}
    for i in range(4):
        t = record["ista"]["shards"][i]["tensors"][0]
        flips.append((shard(record, i), None, t["offset"] + t["size"] // 2, 0, *checksums[shard(record, i)]))
    flips.append((PROFILE, None, 128 + 8 * 3, 0, *checksums[PROFILE]))
    return flips


def test_full_check_names_the_file_and_tensor_of_a_flipped_payload_byte_with_both_digests(copy, shape, record):
    for file, tensor, at, offset, size, expected in tensor_flips(record):
        quick_check(copy, shape=shape)
        flip(copy / file, at)
        found = cs_file(copy / file, offset, size).hex()
        e = raises(lambda: full_check(copy, threads=4, shape=shape), file, expected, found)
        assert e.tensor == tensor
        flip(copy / file, at)


def test_full_check_stops_at_the_first_mismatch(copy, shape, record):
    first = record["pack"]["tensors"][0]
    flip(copy / PACK, first["offset"])
    calls: dict[str, list[float]] = {}
    with pytest.raises(VerifyError) as info:
        full_check(copy, threads=1, shape=shape, progress=lambda f, d: calls.setdefault(f, []).append(d))
    assert (info.value.file, info.value.tensor) == (PACK, first["name"])
    assert set(calls) <= {PACK}


def test_full_check_combines_the_pieces_of_an_extra_file_of_2_28_plus_1_bytes(copy, shape, record):
    name, size = "extra.bin", (1 << 28) + 1
    with open(copy / name, "wb") as f:
        f.truncate(size)  # sparse: zeros never written
    extra = {"name": name, "role": "extra", "format": "raw", "version": [1, 0], "size": size}
    edit_manifest(copy, lambda m: m["files"].append(extra | {"checksum": TWO_PIECES, "covers": "file"}))
    quick_check(copy, shape=shape)
    check_progress(progress_calls(copy, 8, shape=shape), [*listed(record), name])
    set_byte(copy / name, size - 1, 1)
    raises(lambda: full_check(copy, threads=8, shape=shape), name, TWO_PIECES)


def test_full_check_never_looks_at_ignored_or_unlisted_files(copy, shape, record):
    for variant in ignored_variants(copy, record):
        calls = progress_calls(copy, 4, shape=shape)
        assert sorted(calls) == sorted(listed(record)), variant


def test_full_check_reads_the_manifest_given_in_place_of_manifest_json(copy, shape, record):
    tmp = copy / ".ttiom-manifest.json.tmp"
    (copy / "manifest.json").rename(tmp)
    full_check(copy, manifest=tmp, shape=shape)
    raises(lambda: full_check(copy, shape=shape), "manifest.json", "missing")
    flip(copy / PACK, [t for t in record["pack"]["tensors"] if t["name"] == "embed.weight"][0]["offset"] + 3)
    raises(lambda: full_check(copy, manifest=tmp, shape=shape), PACK, tensor="embed.weight")


def test_full_check_reads_buffered_where_o_direct_is_refused(copy, shape, record, monkeypatch):
    real_open, refused = os.open, []

    def open_(path, flags, *args, **kwargs):
        if flags & os.O_DIRECT:
            refused.append(path)
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_)
    full_check(copy, threads=2, shape=shape)
    assert refused
    flip(copy / PROFILE, 128)
    raises(lambda: full_check(copy, threads=2, shape=shape), PROFILE)


def test_full_check_names_the_file_and_tensor_of_a_read_that_ends_early(copy, shape, record, monkeypatch):
    first, real_preadv, calls = record["pack"]["tensors"][0], os.preadv, []

    def preadv(fd, buffers, offset):  # the first read gets half the tensor, as if the file had shrunk
        got = real_preadv(fd, buffers, offset)
        calls.append(offset)
        return min(got, first["size"] // 2) if len(calls) == 1 else got

    monkeypatch.setattr(os, "preadv", preadv)
    end = first["offset"] + first["size"] // 2
    raises(lambda: full_check(copy, threads=1, shape=shape), PACK, f"ended at {end}", "shrank", tensor=first["name"])
    assert calls[0] == first["offset"]


# The CLI, in-process.


def shape_arg(shape: ModelShape) -> str:
    return ",".join(str(v) for v in vars(shape).values())


def test_cli_verify_prints_ok_lines_and_exits_0(copy, shape, record, capsys):
    assert cli.main(["verify", "--model-dir", str(copy), "--shape", shape_arg(shape), "--threads", "4"]) == 0
    captured = capsys.readouterr()
    assert re.fullmatch(r"verify: ok: 9 files, \d+ tensors, [\d.]+ GB in [\d.]+ s \([\d.]+ GB/s\)\n", captured.out)
    assert sorted(captured.err.splitlines()) == sorted(f"verify: {name} ok" for name in listed(record))


def test_cli_verify_exits_1_naming_the_file_and_tensor_of_a_flipped_byte(copy, shape, record, capsys):
    flip(copy / PACK, [t for t in record["pack"]["tensors"] if t["name"] == "embed.weight"][0]["offset"] + 3)
    assert cli.main(["verify", "--model-dir", str(copy), "--shape", shape_arg(shape)]) == 1
    err = capsys.readouterr().err
    assert "ttiom-convert: error: device-pack.gguf: embed.weight: " in err


def test_cli_verify_takes_the_directory_from_ttiom_model_dir(copy, shape, monkeypatch, capsys):
    monkeypatch.setenv("TTIOM_MODEL_DIR", str(copy))
    assert cli.main(["verify", "--shape", shape_arg(shape)]) == 0
    monkeypatch.delenv("TTIOM_MODEL_DIR")
    assert cli.main(["verify", "--shape", shape_arg(shape)]) == 1
    assert "TTIOM_MODEL_DIR" in capsys.readouterr().err


@pytest.mark.parametrize("args", [["--shape", "1,2,3"], ["--shape", "1,2,3,4,0"], ["--threads", "-1"]])
def test_cli_verify_exits_2_for_a_malformed_value(copy, args, capsys):
    assert cli.main(["verify", "--model-dir", str(copy), *args]) == 2


def test_cli_help_lists_verify(capsys, monkeypatch):
    monkeypatch.delenv("TTIOM_MODEL_DIR", raising=False)
    assert cli.main(["--help"]) == 0
    assert "verify" in capsys.readouterr().out
    assert cli.main(["verify", "--help"]) == 0


# verify --replica (005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES).


def linked_replica(shared: Path, dir: Path, names=(CODED, HOST)) -> Path:
    """dir, a Replica of symlinks to the shared directory's packs."""
    dir.mkdir()
    for name in names:
        (dir / name).symlink_to(shared / name)
    return dir


@pytest.fixture(scope="session")
def coded_replica(shared, tmp_path_factory) -> tuple[Path, bytes]:
    """A Replica holding a real copy of the Coded Pack, for in-place flips (restore_blocks undoes each), and its bytes.
    copy_sparse writes its data extents once per session: ~17 MiB, over 8 MiB because the header alone is D = 16 MiB
    of non-zero bytes and a flipped byte must be in a file of the Replica's own."""
    dir = tmp_path_factory.mktemp("coded-replica")
    copy_sparse(shared / CODED, dir / CODED)
    return dir, (dir / CODED).read_bytes()


def test_replica_check_of_symlinks_hashes_the_replicas_packs_only(shared, shape, record, tmp_path):
    both = linked_replica(shared, tmp_path / "both")
    coded = linked_replica(shared, tmp_path / "coded", (CODED,))
    calls: dict[str, list[float]] = {}
    reports = replica_check(
        shared, [both, coded], threads=4, shape=shape, progress=lambda f, d: calls.setdefault(f, []).append(d)
    )
    assert [(r.files, r.tensors) for r in reports] == [
        (2, len(record["coded"]["tensors"]) + len(record["host"]["records"])),
        (1, len(record["coded"]["tensors"])),
    ]
    assert reports[1].bytes == sum(t["size"] for t in record["coded"]["tensors"])
    assert set(calls) == {str(both / CODED), str(both / HOST), str(coded / CODED)}  # no Model Directory file


def test_cli_verify_replica_prints_an_ok_line_per_replica_and_exits_0(shared, shape, tmp_path, capsys):
    a, b = linked_replica(shared, tmp_path / "a"), linked_replica(shared, tmp_path / "b", (HOST,))
    argv = ["verify", "--model-dir", str(shared), "--shape", shape_arg(shape), "--replica", str(a), "--replica", str(b)]
    assert cli.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    for line, dir, files in ((lines[0], a, 2), (lines[1], b, 1)):
        rest = r" tensors, [\d.]+ GB in [\d.]+ s \([\d.]+ GB/s\)"
        pattern = rf"verify: ok: replica {re.escape(str(dir))}: {files} files, \d+" + rest
        assert re.fullmatch(pattern, line), line


def test_replica_check_names_the_replicas_file_and_tensor_of_a_flipped_payload_byte(
    shared, shape, record, coded_replica, capsys
):
    dir, original = coded_replica
    t = record["coded"]["tensors"][len(record["coded"]["tensors"]) // 2]
    flip(dir / CODED, t["offset"] + t["size"] // 2)
    try:
        found = cs_file(dir / CODED, t["offset"], t["size"]).hex()
        raises(
            lambda: replica_check(shared, [dir], threads=2, shape=shape),
            str(dir / CODED),
            t["checksum"],
            found,
            tensor=t["name"],
        )
        argv = ["verify", "--model-dir", str(shared), "--shape", shape_arg(shape), "--replica", str(dir)]
        assert cli.main(argv) == 1
        assert f"ttiom-convert: error: {dir / CODED}: {t['name']}: " in capsys.readouterr().err
    finally:
        restore_blocks(dir / CODED, original)
    assert len(replica_check(shared, [dir], shape=shape)) == 1


def test_replica_check_names_a_wrong_size_pack_and_both_sizes(shared, shape, record, tmp_path):
    dir = tmp_path / "r"
    dir.mkdir()
    (dir / CODED).symlink_to(shared / PACK)
    sizes = {f["name"]: f["size"] for f in record["modeldir"]["files"]}
    raises(
        lambda: replica_check(shared, [dir], shape=shape),
        str(dir / CODED),
        f"size {sizes[PACK]} B, manifest {sizes[CODED]} B",
    )


def test_replica_check_names_a_missing_replica_and_one_holding_no_listed_pack(shared, shape, tmp_path):
    missing = tmp_path / "missing"
    raises(lambda: replica_check(shared, [missing], shape=shape), str(missing), "cannot open the directory")
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.txt").write_text("x")
    raises(
        lambda: replica_check(shared, [empty], shape=shape),
        str(empty),
        f"holds no pack the manifest lists ({CODED}, {HOST})",
    )
    good = linked_replica(shared, tmp_path / "good")
    raises(lambda: replica_check(shared, [good, missing], shape=shape), str(missing))  # in order: the first failure


# Last case of the file: no case wrote under the shared fixture output.


def test_the_shared_fixture_is_unchanged(shared, record):
    for f in record["modeldir"]["files"]:
        path = shared / f["name"]
        assert path.stat().st_size == f["size"], f["name"]
        covered = f["header_bytes"] if f["covers"] == "header" else f["size"]
        assert cs_file(path, 0, covered).hex() == f["checksum"], f["name"]


# The Host Pack (test/loader/fixtures/host.py, cut from the fixture shards by numpy, never by the converter); the cases
# mirror test/loader/test_host_pack.cpp and test_model_dir.cpp. A case that changes the Host Pack writes a hollow copy
# of it (its filler a hole, a few hundred KiB).

HOST_D = 1 << 24
VARIANTS = (
    "minor arch major0 major2 alignment offset name config layers experts order shape tensor_offset types_length "
    "types_unknown types_gate_up block_count swiglu checksum_length"
).split()


@pytest.mark.parametrize("case", VARIANTS)
def test_quick_check_names_the_host_pack_and_the_item_of_each_of_loaders_broken_ones(copy, shape, out, record, case):
    assert sorted(record["host"]["variants"]) == sorted(VARIANTS)
    variant = record["host"]["variants"][case]
    use_instead(copy, HOST, out / variant["file"])
    if variant["opens"]:  # minor 3 with an unknown key
        quick_check(copy, shape=shape)
    else:
        raises(lambda: quick_check(copy, shape=shape), HOST, variant["message"])


def test_quick_check_names_a_wrong_size(copy, shape):
    edit_manifest(copy, lambda m: entry(m, HOST).update(size=entry(m, HOST)["size"] + 4096))
    raises(lambda: quick_check(copy, shape=shape), HOST, "size")


def _own(copy: Path) -> Path:
    """copy's Host Pack replaced by a hollow copy of its own, its manifest entry refreshed."""
    path = copy / HOST
    source = path.resolve()
    path.unlink()
    hollow_copy(source, path, "ttiom-host")
    return path


def test_quick_check_names_a_flipped_header_byte_as_a_manifest_checksum_mismatch(copy, shape):
    flip(_own(copy), HOST_D - 100)  # in the filler
    raises(lambda: quick_check(copy, shape=shape), HOST, "checksum", "does not match the manifest's")


def test_quick_check_names_a_source_checksum_other_than_its_shards_manifest_checksum(copy, shape, record):
    shard = record["host"]["source_files"][2]
    edit_manifest(copy, lambda m: entry(m, shard).update(checksum="0" * 32))
    raises(lambda: quick_check(copy, shape=shape), HOST, "ttiom-host.source.checksum[2]", shard)


def test_full_check_names_the_record_of_a_flipped_byte_and_passes_a_flipped_padding_byte(copy, shape, record):
    path = _own(copy)
    refresh_entry(copy, HOST)  # the hollow filler: NUL bytes
    first, other = record["host"]["records"][0], record["host"]["records"][3]
    assert first["size"] % 4096
    flip(path, first["offset"] + first["size"] + 7)  # padding: no checksum covers it
    full_check(copy, shape=shape, threads=2)
    flip(path, other["offset"] + other["size"] // 2)
    quick_check(copy, shape=shape)
    raises(lambda: full_check(copy, shape=shape, threads=2), HOST, tensor=other["name"])


def test_full_check_hashes_each_record_once(shared, shape, record):
    calls = []
    full_check(shared, shape=shape, threads=4, progress=lambda f, done: calls.append((f, done)))
    host = [done for f, done in calls if f == HOST]
    assert host[-1] == 1.0 and len(host) == len(record["host"]["records"])  # one call per record hashed


@pytest.mark.parametrize("version", [[1, 1], [1, 2]])
def test_a_directory_without_the_host_pack_entry_passes_both_checks(copy, shape, out, record, version):
    if version == [1, 1]:
        model = out / record["modeldir"]["no_host"]
        assert json.loads((model / "manifest.json").read_text())["version"] == [1, 1]
    else:
        model = copy
        edit_manifest(copy, lambda m: m.update(files=[e for e in m["files"] if e["name"] != HOST]))
        (copy / HOST).unlink()
    assert len(quick_check(model, shape=shape)["files"]) == 8
    report = full_check(model, shape=shape, threads=2)
    assert report.files == 8 and not (model / HOST).exists()


def test_the_host_pack_entry_lists_the_shards_with_their_checksums(shared, record):
    m = json.loads((shared / "manifest.json").read_text())
    assert m["version"] == [1, 2]
    sources = entry(m, HOST)["sources"]
    assert [s["name"] for s in sources] == record["host"]["source_files"]
    assert [s["checksum"] for s in sources] == [cs_file(shared / s["name"]).hex() for s in sources]
