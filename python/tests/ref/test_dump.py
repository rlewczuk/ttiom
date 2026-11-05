# SPDX-License-Identifier: Apache-2.0
import dataclasses
import json
import re
import struct
from pathlib import Path

import pytest
import torch

from ttiom.ref import Model, Rounding, dump, points
from ttiom.ref.testing import write_checkpoint
from ttiom.ref.weights import CheckpointSource

from . import ref_dump_sample
from .conftest import CONFIG, CachedSource

SAMPLE = Path(__file__).resolve().parents[3] / "test" / "data" / "ref_dump_sample.safetensors"

# --- module helpers


def test_point_sets_are_every_point_and_the_core_points_of_the_dumps_section():
    assert dump.POINT_SETS["all"] == frozenset(points.POINTS)
    assert dump.POINT_SETS["core"] == {
        "in",
        "out",
        "attn.topk",
        "attn.out",
        "router.scores",
        "router.picks",
        "router.weights",
        "ffn.out",
        "engram.gate",
        "ids",
        "final.x",
        "final.norm",
        "logits",
        "argmax",
    }


def test_point_names_take_sets_groups_and_names_and_refuse_unknown_names():
    assert dump.point_names("core") == dump.POINT_SETS["core"]
    assert dump.point_names(["routing"]) == {"router.scores", "router.picks", "router.weights"}
    assert dump.point_names(["core", "indexer.candidates"]) == dump.POINT_SETS["core"] | {"indexer.candidates"}
    with pytest.raises(ValueError, match="attn.nope"):
        dump.point_names(["core", "attn.nope"])


def test_rounding_name_is_official_none_or_the_enabled_fields():
    assert dump.rounding_name(Rounding.official()) == "official"
    assert dump.rounding_name(Rounding.none()) == "none"
    some = Rounding(linear=True, window_kv=False, compressed_kv=False, indexer=True, attn_out=False)
    assert dump.rounding_name(some) == "linear+indexer"


def test_commit_is_the_checkout_head_or_unknown_outside_git(monkeypatch, tmp_path):
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", dump.commit())
    monkeypatch.setattr(dump, "_PACKAGE_DIR", tmp_path)
    assert dump.commit() == "unknown"


def _header(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8 : 8 + n]), raw[8 + n :]


def test_the_committed_sample_holds_the_sample_and_main_reproduces_it(tmp_path):
    assert SAMPLE.stat().st_size <= 65536
    tensors, metadata = dump.read(SAMPLE)
    assert metadata == ref_dump_sample.METADATA
    assert tensors.keys() == ref_dump_sample.TENSORS.keys()
    for name, expected in ref_dump_sample.TENSORS.items():
        assert tensors[name].dtype == expected.dtype, name
        assert torch.equal(tensors[name], expected), name

    # safetensors writes __metadata__ in hash order, so the header is compared parsed, the data byte for byte
    ref_dump_sample.main(tmp_path / "s.safetensors")
    assert _header(tmp_path / "s.safetensors") == _header(SAMPLE)


def test_write_gives_the_same_bytes_for_the_same_tensors_and_metadata(tmp_path):
    # safetensors writes __metadata__ in hash order, which changes between processes and calls; write sorts it
    tensors = {"x": torch.arange(6, dtype=torch.float32), "c": torch.zeros(2, 3, dtype=torch.uint8)}
    metadata = {k: f"value {k}" for k in ("variant", "block", "seed", "source", "n_random", "a", "z")}
    for name in ("a", "b", "c"):
        dump.write(tmp_path / f"{name}.safetensors", tensors, metadata)
    raw = (tmp_path / "a.safetensors").read_bytes()
    assert raw == (tmp_path / "b.safetensors").read_bytes() == (tmp_path / "c.safetensors").read_bytes()
    header, _ = _header(tmp_path / "a.safetensors")
    assert list(header["__metadata__"]) == sorted(metadata)
    got, meta = dump.read(tmp_path / "a.safetensors")
    assert meta == metadata and all(torch.equal(got[k], v) for k, v in tensors.items())


# --- dump_prompt on the config: a prefill of 16 ids and 2 decode steps

# The dumps need a model, not the config's widths: CONFIG's layers, compress ratios and KV, index and candidate sources,
# with a small vocabulary and narrow projections, so that its checkpoint is ~6.1 MiB instead of config_checkpoint's
# 606 MiB, which the module's fixture would write in every run (docs/TESTING_MANUAL.md § Test disk writes).
SMALL = dataclasses.replace(
    CONFIG, vocab_size=512, dim=256, n_heads=4, o_groups=4, moe_inter_dim=128, q_lora_rank=128, o_lora_rank=128
)
T = 16
IDS = torch.randint(0, SMALL.vocab_size, (T,), generator=torch.Generator().manual_seed(3)).tolist()
LAYERS = range(SMALL.n_layers)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return Model(CachedSource(CheckpointSource(write_checkpoint(tmp_path_factory.mktemp("small"), SMALL, seed=0))))


def _recording(model):
    """A hook on every point that keeps {(phase, step, layer | "top", point): value without the batch dim}; step is
    "" in prefill and the decode step from start_pos, since the prefill has T positions."""
    seen = {}

    def hook(ctx, point, value):
        step = "" if ctx.phase == "prefill" else f"{ctx.start_pos - T:02d}"
        seen[ctx.phase, step, "top" if ctx.layer is None else ctx.layer, point] = value[0].clone()

    return seen, model.add_hook(hook)


def _dump(model, out, **kw):
    """dump_prompt's result and the values a recording hook saw during it."""
    seen, handle = _recording(model)
    try:
        decoded = dump.dump_prompt(model, IDS, out, **kw)
    finally:
        handle.remove()
    return decoded, seen


@pytest.fixture(scope="module")
def full(model, tmp_path_factory):
    """The step-2 dump: all points, every layer, under <root>/ref/fx/p as a fixture would write it."""
    root = tmp_path_factory.mktemp("data")
    out = root / "ref" / "fx" / "p"
    decoded, seen = _dump(model, out, n_decode=2, fixture="fx", prompt="p")
    return root, out, decoded, seen


def _files(out):
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def _file(phase, step, layer):
    d = "prefill" if phase == "prefill" else f"decode/{step}"
    return f"{d}/{'top' if layer == 'top' else f'L{layer:02d}'}.safetensors"


CALLS = [("prefill", "", 0), ("decode", "00", T), ("decode", "01", T + 1)]


def test_a_dump_has_every_layer_and_top_per_call_and_the_ids(full):
    _, out, _, _ = full
    expected = [_file(phase, step, lay) for phase, step, _ in CALLS for lay in [*LAYERS, "top"]]
    assert _files(out) == sorted([*expected, "ids.json"])


def test_dumped_values_are_the_hook_values_without_the_batch_dim(full):
    _, out, _, seen = full
    for phase, step, _ in CALLS:
        for lay in [*LAYERS, "top"]:
            tensors, _ = dump.read(out / _file(phase, step, lay))
            expected = {name: v for (ph, st, la, name), v in seen.items() if (ph, st, la) == (phase, step, lay)}
            assert tensors.keys() == expected.keys(), (phase, step, lay)
            for name, v in expected.items():
                assert tensors[name].dtype == v.dtype, (phase, step, lay, name)
                assert torch.equal(tensors[name], v), (phase, step, lay, name)


def test_every_file_has_the_nine_metadata_strings(full):
    _, out, _, _ = full
    for phase, step, start_pos in CALLS:
        for lay in [*LAYERS, "top"]:
            _, metadata = dump.read(out / _file(phase, step, lay))
            assert metadata == {
                "fixture": "fx",
                "prompt": "p",
                "phase": phase,
                "step": str(int(step)) if step else "",
                "start_pos": str(start_pos),
                "first_pos": str(start_pos),
                "layer": str(lay),
                "rounding": "official",
                "commit": dump.commit(),
            }, (phase, step, lay)


def test_ids_json_holds_the_prompt_and_the_greedy_ids(full):
    _, out, decoded, seen = full
    ids = json.loads((out / "ids.json").read_text())
    assert ids == {"prompt": IDS, "decode": decoded}
    assert len(decoded) == 3
    assert decoded[0] == int(seen["prefill", "", "top", "logits"][-1].argmax())
    for k in range(2):
        tensors, _ = dump.read(out / _file("decode", f"{k:02d}", "top"))
        assert tensors["argmax"].tolist() == [decoded[k + 1]]


def test_values_are_copied_at_hook_time_before_later_in_place_changes(model, tmp_path):
    def round_in_place(ctx, point, value):
        value.zero_()

    writer = dump.Writer(model, tmp_path, points=["final.norm"])
    later = model.add_hook(round_in_place, points=["final.norm"])
    try:
        model.prefill(torch.tensor([IDS]), logits=1)
        writer.close()
    finally:
        later.remove()
    tensors, _ = dump.read(tmp_path / "prefill" / "top.safetensors")
    assert tensors["final.norm"].abs().sum() > 0


# --- filters, last_n and B


def _check_filtered(out, seen, wanted, layers, top):
    """The files under out hold exactly the recorded values of the wanted points at the wanted layers."""
    expected: dict[str, dict] = {}
    for (phase, step, lay, name), v in seen.items():
        if name in wanted and (lay in layers if lay != "top" else top):
            expected.setdefault(_file(phase, step, lay), {})[name] = v
    assert _files(out) == sorted([*expected, "ids.json"])
    for f, values in expected.items():
        tensors, _ = dump.read(out / f)
        assert tensors.keys() == values.keys(), f
        assert all(torch.equal(tensors[n], v) for n, v in values.items()), f


def test_the_core_set_dumps_exactly_the_core_points_that_fired(model, tmp_path):
    _, seen = _dump(model, tmp_path, n_decode=1, points="core")
    _check_filtered(tmp_path, seen, dump.POINT_SETS["core"], LAYERS, True)


def test_a_point_added_to_a_set_is_dumped_where_it_fires(model, tmp_path):
    _, seen = _dump(model, tmp_path, n_decode=1, points=["core", "indexer.candidates"])
    _check_filtered(tmp_path, seen, dump.POINT_SETS["core"] | {"indexer.candidates"}, LAYERS, True)
    files = [f for f in _files(tmp_path) if f.endswith(".safetensors")]
    assert [f for f in files if "indexer.candidates" in dump.read(tmp_path / f)[0]] == [
        "decode/00/L03.safetensors",
        "prefill/L03.safetensors",
    ]


def test_an_unknown_point_name_is_refused(model, tmp_path):
    with pytest.raises(ValueError, match="attn.nope"):
        dump.dump_prompt(model, IDS, tmp_path, points=["core", "attn.nope"])


def test_layers_and_top_select_the_files(model, tmp_path):
    _, seen = _dump(model, tmp_path, n_decode=1, layers=[0, 2], top=False)
    _check_filtered(tmp_path, seen, dump.POINT_SETS["all"], {0, 2}, False)
    assert _files(tmp_path) == [
        "decode/00/L00.safetensors",
        "decode/00/L02.safetensors",
        "ids.json",
        "prefill/L00.safetensors",
        "prefill/L02.safetensors",
    ]


WHOLE = {"attn.latent", "attn.compress_kv", "indexer.k", *(n for n in points.POINTS if n.startswith("cache."))}


def test_last_n_keeps_the_last_rows_of_the_positional_prefill_points(model, full, tmp_path):
    _, out, decoded, _ = full
    got = dump.dump_prompt(model, IDS, tmp_path, n_decode=0, last_n=4)
    assert got == decoded[:1]
    assert dump.read(out / _file("prefill", "", 3))[0]["attn.latent"].size(0) == T  # ratio 1: trimming would show
    for lay in [*LAYERS, "top"]:
        tensors, metadata = dump.read(tmp_path / _file("prefill", "", lay))
        whole, _ = dump.read(out / _file("prefill", "", lay))
        assert metadata["first_pos"] == str(T - 4) and metadata["start_pos"] == "0"
        assert tensors.keys() == whole.keys(), lay
        for name, v in tensors.items():
            expected = whole[name] if name in WHOLE else whole[name][-4:]
            assert v.size(0) == (expected.size(0) if name in WHOLE else 4), (lay, name)
            assert torch.equal(v, expected), (lay, name)


def test_a_batch_of_two_is_refused(model):
    writer = dump.Writer(model, "/nonexistent")
    try:
        with pytest.raises(ValueError, match="B = 2"):
            model.prefill(torch.zeros(2, 8, dtype=torch.int64))
    finally:
        writer.remove()


# --- reading a fixture's dump back from $TTIOM_DATA_DIR


def test_load_reads_a_fixture_dump_from_the_data_dir(full, monkeypatch):
    root, out, decoded, _ = full
    monkeypatch.setenv("TTIOM_DATA_DIR", str(root))
    for args, f in [(("prefill", 0), _file("prefill", "", 0)), (("decode", "top", 1), _file("decode", "01", "top"))]:
        got = dump.load("fx", "p", *args)
        expected, _ = dump.read(out / f)
        assert got.keys() == expected.keys() and all(torch.equal(got[n], expected[n]) for n in got), args
    assert dump.load_ids("fx", "p") == {"prompt": IDS, "decode": decoded}


def test_load_refuses_a_decode_without_a_step_and_names_a_missing_file(full, monkeypatch):
    root, _, _, _ = full
    monkeypatch.setenv("TTIOM_DATA_DIR", str(root))
    with pytest.raises(ValueError, match="step"):
        dump.load("fx", "p", "decode", 0)
    with pytest.raises(ValueError, match="step"):
        dump.load("fx", "p", "prefill", 0, step=0)
    with pytest.raises(FileNotFoundError, match=re.escape(str(root / "ref" / "fx" / "p" / "decode" / "07" / "L00"))):
        dump.load("fx", "p", "decode", 0, step=7)
