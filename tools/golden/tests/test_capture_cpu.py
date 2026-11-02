# SPDX-License-Identifier: Apache-2.0
"""The golden capture against PORT-CHECKS's recorder, on the CPU with REF's kernel shim, in a subprocess."""

import json
import os

import pytest
import torch

from ttiom.ref import golden, points  # isort: skip  (python/src: ttiom_golden puts it on sys.path)
from ttiom.ref.dump import POINT_SETS  # isort: skip
from ttiom.ref.testing import NO_SITE, SITES  # isort: skip

pytestmark = pytest.mark.skipif(not os.environ.get("TTIOM_CHECKPOINT_DIR"), reason="needs TTIOM_CHECKPOINT_DIR")

NINE = {"fixture", "prompt", "phase", "step", "start_pos", "first_pos", "layer", "rounding", "commit"}
PROMPT = 40


@pytest.fixture(scope="module")
def captured(tmp_path_factory, run):
    return run("capture_cpu", tmp_path_factory.mktemp("capture"))


def test_capture_equals_deepseek_reference_points_bitwise(captured, read_set):
    reference = torch.load(captured / "reference.pt")
    expected = {}
    for key, value in reference.items():
        start_pos, layer, name = key.split("/")
        expected[int(start_pos), None if layer == "None" else int(layer), name] = value[0]
    got = read_set(captured / "full")

    assert got.keys() == expected.keys()
    for key, (value, _) in got.items():
        assert value.dtype == expected[key].dtype and torch.equal(value, expected[key]), key
    run_logits = torch.load(captured / "full.pt")
    for a, b in zip(run_logits["logits"], run_logits["reference_logits"], strict=True):
        assert torch.equal(a, b)


def test_every_point_fires_at_its_layers_with_its_shape_and_dtype(captured, read_set):
    from ttiom_golden import stream

    args = stream.SMALL["engram"]
    got = read_set(captured / "full")
    prefill = {(layer, name) for (start_pos, layer, name) in got if start_pos == 0}

    assert {name for _, name in prefill} == SITES.keys()
    assert not SITES.keys() & NO_SITE.keys()
    for name in SITES:
        layers = {layer for layer, n in prefill if n == name}
        if name in points.TOP:
            assert layers == {None}, name
        elif name == "indexer.score":  # SITES: at the candidate source only
            assert layers == {args.candidate_source_layer}
        else:
            assert layers == set(points.layers(name, args)), name
    for (start_pos, _, name), (value, _) in got.items():
        assert value.dtype == points.POINTS[name].dtype, name
        if points.POINTS[name].shape[0] == "T":
            assert value.shape[0] == (PROMPT if start_pos == 0 else 1), (name, start_pos)


def test_files_and_metadata_follow_the_dump_layout(captured, read_set):
    full = captured / "full"
    files = sorted(p.relative_to(full).as_posix() for p in full.rglob("*.safetensors"))

    assert files == [
        *(f"decode/{k:02d}/{s}.safetensors" for k in (0, 1) for s in ("L00", "L01", "L02", "L03", "L04", "top")),
        *(f"prefill/{s}.safetensors" for s in ("L00", "L01", "L02", "L03", "L04", "top")),
    ]
    for (start_pos, layer, _), (_, meta) in read_set(full).items():
        assert NINE <= meta.keys() and meta["source"] == "golden"
        assert meta["fixture"] == "test/full" and meta["prompt"] == "full" and meta["rounding"] == "official"
        assert meta["layer"] == ("top" if layer is None else str(layer))
        assert meta["start_pos"] == meta["first_pos"] == str(start_pos)
        assert meta["phase"] == ("prefill" if start_pos == 0 else "decode")
        assert meta["step"] == ("" if start_pos == 0 else str(start_pos - PROMPT))


def test_last_n_and_the_layer_filter_follow_dump_writer(captured, read_set):
    full, trim = read_set(captured / "full"), read_set(captured / "trim")

    assert {layer for _, layer, _ in trim} == {1, 3, None}
    assert {k for k in full if k[1] in (1, 3, None)} == trim.keys()
    for key, (value, meta) in trim.items():
        whole = full[key][0]
        if key[0] != 0:  # decode is never trimmed
            assert torch.equal(value, whole) and meta["first_pos"] == meta["start_pos"], key
        elif points.POINTS[key[2]].shape[0] in ("T", "Tp"):
            assert torch.equal(value, whole[-8:]) and meta["first_pos"] == str(PROMPT - 8), key
        else:  # C, Ctot, window, r: kept whole
            assert torch.equal(value, whole), key


# runner.py's mixed plan, written out: (rule points, layers or None, prefill rows or None)
EVERY = {"routed.out", "router.picks", "router.weights", "attn.topk"}
ENGRAM_1 = {"in", "engram.in", "engram.gate"}
WIDE_3 = POINT_SETS["all"] - points.TOP - {"attn.q", "attn.o", "routed.h", "routed.each"}
CORE_LAYER = POINT_SETS["core"] - points.TOP


def _mixed_rows(layer, name) -> int | None:
    """The prefill rows the mixed plan keeps of a layer point (KeyError: not selected)."""
    if name in EVERY or (layer == 1 and name in ENGRAM_1) or (layer == 3 and name in WIDE_3):
        return PROMPT
    if name in CORE_LAYER:
        return 8
    raise KeyError(name)


def test_a_mixed_plan_keeps_each_layers_points_with_their_rows_and_equal_values(captured, read_set):
    from ttiom_golden import capture

    full, mixed = read_set(captured / "full"), read_set(captured / "mixed")
    expected = {}
    for start_pos, layer, name in full:
        if start_pos != 0:
            expected[start_pos, layer, name] = None
        elif layer is None and name in {"ids", "embed"}:
            expected[0, None, name] = PROMPT
        elif layer is None and name in POINT_SETS["core"]:
            expected[0, None, name] = 8
        elif layer is not None:
            try:
                expected[0, layer, name] = _mixed_rows(layer, name)
            except KeyError:
                pass
    expected |= {(sp, layer, "routed.out"): PROMPT if sp == 0 else None for sp, layer, n in full if n == "ffn.out"}

    assert mixed.keys() == expected.keys()
    assert {name for sp, layer, name in mixed if sp == 0 and layer == 0} == EVERY | {"in", "out", "attn.out", "ffn.out"}
    for key, (value, _) in mixed.items():
        if key[2] == "routed.out":
            each, picks = full[key[:2] + ("routed.each",)][0], full[key[:2] + ("router.picks",)][0]
            whole = capture.routed_out(each, picks)
        else:
            whole = full[key][0]
        rows = expected[key]
        if rows is not None and points.POINTS[key[2]].shape[0] in ("T", "Tp"):
            assert value.dtype == whole.dtype and torch.equal(value, whole[-rows:]), key
        else:
            assert torch.equal(value, whole), key


def test_a_mixed_plan_records_first_pos_per_file_and_per_later_point(captured, read_set):
    mixed = read_set(captured / "mixed")
    files = {}
    for (start_pos, _, name), (value, meta) in mixed.items():
        files.setdefault(meta["file"], (start_pos, meta, {}))[2][name] = value

    for path, (start_pos, meta, values) in files.items():
        later = {k.removeprefix("first_pos."): int(v) for k, v in meta.items() if k.startswith("first_pos.")}
        if start_pos != 0:
            assert meta["first_pos"] == meta["start_pos"] and later == {}, path
            continue
        firsts = {n: PROMPT - v.shape[0] for n, v in values.items() if points.POINTS[n].shape[0] in ("T", "Tp")}
        assert int(meta["first_pos"]) == min(firsts.values()) == 0, path
        assert later == {n: f for n, f in firsts.items() if f > 0}, path
    top = json.loads((captured / "mixed.json").read_text())["prefill"]["top"]
    assert top == {"embed": 0, "ids": 0} | dict.fromkeys(["argmax", "final.norm", "final.x", "logits"], PROMPT - 8)


def test_a_mixed_plans_selection_lists_every_written_file_and_point(captured, read_set):
    selected = json.loads((captured / "mixed.json").read_text())
    mixed = read_set(captured / "mixed")

    for phase, step_start in (("prefill", 0), ("decode", PROMPT)):
        got = {}
        for (start_pos, layer, name), (value, _) in mixed.items():
            if start_pos == step_start:
                stem = "top" if layer is None else f"L{layer:02d}"
                positional = points.POINTS[name].shape[0] in ("T", "Tp")
                got.setdefault(stem, {})[name] = (
                    start_pos + (PROMPT if phase == "prefill" else 1) - value.shape[0] if positional else None
                )
        assert selected[phase] == got, phase
    assert selected["prefill"]["L03"]["attn.latent"] is None and selected["prefill"]["L03"]["in"] == 0


def test_the_capture_derives_routed_out_and_refuses_a_file_where_it_and_shared_out_miss_ffn_out(captured):
    corrupt = json.loads((captured / "corrupt.json").read_text())

    assert "routed.out" in corrupt["error"] and "layer 3" in corrupt["error"]
    assert corrupt["written"] == [f"prefill/L{ll:02d}.safetensors" for ll in range(3)]


@pytest.fixture(scope="module")
def streamed(tmp_path_factory, run):
    return run("streamed_vs_whole", tmp_path_factory.mktemp("stream"), "cpu")


def test_streamed_equals_whole_bitwise_in_every_point_and_the_logits(streamed, read_set):
    whole, stream_set = read_set(streamed / "whole"), read_set(streamed / "streamed")

    assert whole.keys() == stream_set.keys()
    assert {name for _, _, name in whole} == SITES.keys()
    for key, (value, _) in stream_set.items():
        assert value.dtype == whole[key][0].dtype and torch.equal(value, whole[key][0]), key
    a, b = torch.load(streamed / "streamed.pt")["logits"], torch.load(streamed / "whole.pt")["logits"]
    assert len(a) == len(b) == 3 and all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_gathered_engram_rows_equal_the_full_table(streamed):
    engram = torch.load(streamed / "engram.pt")

    for full, gathered in zip(engram["full"], engram["gathered"], strict=True):
        assert gathered.dtype == torch.bfloat16 and gathered.shape == (1, 300, 24, 64)
        assert torch.equal(gathered, full)


def test_streamed_loader_reads_the_checkpoint_layout_names(streamed):
    from ttiom_golden import stream

    from ttiom.ref.weights import checkpoint_layout  # isort: skip

    loaded = set(json.loads((streamed / "names.json").read_text()))
    layout = set(checkpoint_layout(stream.SMALL["engram"]))

    # model.py drops wo_a's scale (convert.py dequantizes wo_a) and has no bias_vl without vision
    assert layout - loaded == {n for n in layout if n.endswith(("attn.wo_a.scale", "ffn.gate.bias_vl"))}
    assert loaded <= layout


@pytest.fixture(scope="module")
def sets_run(tmp_path_factory, run):
    return run("sets_cpu", tmp_path_factory.mktemp("sets"))


def test_call_records_cover_the_planned_layers_and_steps_with_weight_names(sets_run):
    from ttiom_golden import stream

    from ttiom.ref.weights import checkpoint_layout  # isort: skip

    root = sets_run / "calls"
    files = sorted(p.relative_to(root / "calls").as_posix() for p in (root / "calls").rglob("*.safetensors"))
    layout = checkpoint_layout(stream.SMALL["engram"])

    assert {f.rsplit("/", 1)[0] for f in files} == {"prefill/L00", "prefill/L03", "decode/00/L00", "decode/00/L03"}
    kernels = set()
    for f in files:
        tensors, meta = golden.read(root / "calls" / f)
        phase_dir, layer_dir, stem = f.rsplit("/", 2)
        n, kernel = stem.removesuffix(".safetensors").split("-", 1)
        kernels.add(kernel)
        assert NINE <= meta.keys() and meta["source"] == "golden"
        assert (meta["kernel"], meta["call"], meta["layer"]) == (kernel, n, str(int(layer_dir[1:])))
        assert meta["phase"] == ("prefill" if phase_dir == "prefill" else "decode")
        assert meta["module"].startswith(f"layers.{int(layer_dir[1:])}")
        weights = json.loads(meta["weights"])
        assert set(weights.values()) <= layout.keys(), weights
        args = json.loads(meta["args"])
        if args.get("inplace"):
            assert {"before.x", "after.x"} <= tensors.keys() and "out" not in tensors
        else:
            assert any(k.startswith("out") for k in tensors), f
        if kernel in ("fp8_gemm", "fp4_gemm"):
            assert set(weights) == {"b", "b_s"} and tensors["a"].dtype == torch.float8_e4m3fn
            assert tensors["a_s"].dtype == torch.float8_e8m0fnu
        if kernel == "sparse_attn":
            assert set(weights) == {"attn_sink"} and {"q", "kv", "topk_idxs", "out"} <= tensors.keys()
    assert kernels == {"act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn", "hc_split_sinkhorn", "fp4_act_quant"}
    numbers = sorted(int(f.rsplit("/", 1)[1][:4]) for f in files if f.startswith("prefill/L00/"))
    assert numbers == list(range(len(numbers)))


def test_a_planned_prompt_writes_ids_json_and_its_points_only(sets_run, read_set):
    root = sets_run / "calls"
    ids = json.loads((root / "ids.json").read_text())
    dumps = sorted(
        r for p in root.rglob("L*.safetensors") if not (r := p.relative_to(root).as_posix()).startswith("calls/")
    )

    assert len(ids["prompt"]) == PROMPT and len(ids["decode"]) == 3
    assert dumps == [f"{d}/L{ll:02d}.safetensors" for d in ("decode/00", "decode/01", "prefill") for ll in range(5)]
    assert {name for (_, _, name) in read_set(root)} == {"out"}


def test_a_logits_only_prompt_writes_the_prefill_logits_and_ids_json_only(sets_run):
    root = sets_run / "teacher"
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    tensors, meta = golden.read(root / "prefill" / "top.safetensors")
    ids = json.loads((root / "ids.json").read_text())

    assert files == ["ids.json", "manifest.json", "prefill/top.safetensors"]
    assert list(tensors) == ["logits"] and tensors["logits"].shape == (PROMPT, 129280)
    assert tensors["logits"].dtype == torch.float32
    assert ids["decode"] == [int(tensors["logits"][-1].argmax())] and len(ids["prompt"]) == PROMPT
