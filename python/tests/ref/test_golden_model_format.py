# SPDX-License-Identifier: Apache-2.0
"""The model golden sets in $TTIOM_DATA_DIR/refdata/model (docs/REFDATA.md § Model sets), checked from the safetensors
headers (a little-endian u64, then JSON) and a few small tensors, so the whole check stays within seconds.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ref/test_dense_testkit_expected.py (slices of s2,
c1, l1-inject, bitwise), ctest host_dense_testkit_golden; integrity: scripts/golden verify."""

import dataclasses
import json
import stat
import struct
from pathlib import Path

import pytest

from ttiom import paths
from ttiom.ref import points
from ttiom.ref.dump import POINT_SETS
from ttiom.ref.testing import NO_SITE
from ttiom.ref.weights import config

from .conftest import CONFIG, ENGRAM_CONFIG

pytestmark = [pytest.mark.long, pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR")]

NINE = {"fixture", "prompt", "phase", "step", "start_pos", "first_pos", "layer", "rounding", "commit"}
DTYPES = {"BF16": "bfloat16", "F32": "float32", "I64": "int64", "I32": "int32", "BOOL": "bool", "U8": "uint8"}
# The REF Epic's § Golden data, per prompt: (points, last_n, decode steps)
ALL, CORE = POINT_SETS["all"], POINT_SETS["core"]
EPIC = {
    "s1": (ALL, None, 4),
    "s2": (ALL, None, 4),
    "m1": (CORE, None, 4),
    "l1": (CORE | {"indexer.candidates"}, 64, 4),
    "c1": (ALL, None, 32),
    "c2": (CORE, None, 32),
    "cs1": (ALL, None, 32),
    "cs2": (CORE, 256, 32),
}
TEACHER = ("teacher-code", "teacher-docs", "teacher-english", "teacher-multilingual", "teacher-agent")
# GOLDEN-MODEL spec § Capture, required points
REQUIRED = {
    "in", "out", "attn.x", "attn.q", "attn.topk", "attn.kv", "attn.out", "ffn.x", "router.picks", "router.weights",
    "shared.out", "routed.each", "ffn.out", "engram.in", "ids", "embed", "final.x", "final.norm", "logits", "argmax",
}  # fmt: skip
CALL_LAYERS = (0, 2, 14, 20, 39)
# GOLDEN-EXTRA spec § The set l1-inject: the sets beyond prompts.json's, by their prompt
EXTRA = {"l1-inject": "l1"}


def _model() -> Path:
    return paths.data_dir() / "refdata" / "model"


def header(path: Path) -> tuple[dict, dict]:
    """({tensor: {dtype, shape, data_offsets}}, metadata) of a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    return {k: v for k, v in h.items() if k != "__metadata__"}, h.get("__metadata__", {})


def raw(path: Path, name: str) -> bytes:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        begin, end = json.loads(f.read(n))[name]["data_offsets"]
        f.seek(8 + n + begin)
        return f.read(end - begin)


def int64s(path: Path, name: str) -> list[int]:
    data = raw(path, name)
    return list(struct.unpack(f"<{len(data) // 8}q", data))


def manifest(rel: str) -> dict:
    return json.loads((_model() / rel / "manifest.json").read_text())


def calls_of(n_decode: int) -> list[str]:
    return ["prefill", *(f"decode/{k:02d}" for k in range(n_decode))]


@pytest.fixture(scope="module")
def prompts_json() -> dict:
    return json.loads((_model() / "prompts.json").read_text())


@pytest.fixture(scope="module")
def args():
    return config()


def test_every_dump_and_call_file_has_dumps_nine_keys_and_source_golden():
    files = [p for p in _model().rglob("*.safetensors") if "checkpoint" not in p.relative_to(_model()).parts]

    assert len(files) > 1000
    for path in files:
        meta = header(path)[1]
        assert NINE <= meta.keys() and meta["source"] == "golden", path
        assert meta["rounding"] == "official" and meta["fixture"] in path.as_posix(), path


def test_the_real_sets_are_the_prompts_of_prompts_json_and_the_extra_sets(prompts_json):
    assert sorted(p.name for p in (_model() / "real").iterdir()) == sorted([*prompts_json, *EXTRA])
    assert set(EXTRA.values()) <= prompts_json.keys()
    assert [n for n, e in prompts_json.items() if e["logits_only"]] == list(TEACHER)


@pytest.mark.parametrize("name", EPIC)
def test_epic_prompts_hold_the_epic_points_last_n_and_decode_steps(name):
    m = manifest(f"real/{name}")
    expected, last_n, n_decode = EPIC[name]
    d = _model() / "real" / name

    assert set(m["points"]) == expected - NO_SITE.keys()
    assert set(m["points"]) | set(m["absent"]) == expected and set(m["absent"]) == expected & NO_SITE.keys()
    assert (m["last_n"], m["prompt"]["n_decode"], m["layers"]) == (last_n, n_decode, list(range(40)))
    assert sorted(p.name for p in (d / "decode").iterdir()) == [f"{k:02d}" for k in range(n_decode)]


@pytest.mark.parametrize("name", EPIC)
def test_epic_prompts_hold_the_required_points_at_their_layers_with_shapes_and_dtypes(name, args, prompts_json):
    m = manifest(f"real/{name}")
    expected, last_n, n_decode = EPIC[name]
    d = _model() / "real" / name
    ids = json.loads((d / "ids.json").read_text())
    n_tokens = m["prompt"]["n_tokens"]
    wanted = REQUIRED & expected

    assert ids["prompt"] == prompts_json[name]["ids"][:n_tokens] and len(ids["decode"]) == n_decode + 1
    for call in calls_of(n_decode):
        prefill = call == "prefill"
        rows = (n_tokens if last_n is None else min(last_n, n_tokens)) if prefill else 1
        files = {p.name: header(p) for p in (d / call).glob("*.safetensors")}
        assert set(files) == {f"L{ll:02d}.safetensors" for ll in range(40)} | {"top.safetensors"}, call
        for point in wanted:
            layers = ["top"] if point in points.TOP else sorted(points.layers(point, args))
            for layer in layers:
                stem = "top" if layer == "top" else f"L{layer:02d}"
                tensors, meta = files[f"{stem}.safetensors"]
                assert point in tensors, (call, stem, point)
                info = tensors[point]
                sizes = {d: n for d, n in zip(points.POINTS[point].shape, info["shape"], strict=False)}
                sizes["T"] = rows
                if prefill and point in ("logits", "argmax"):
                    assert sizes["Tp"] == rows
                elif point in ("logits", "argmax"):
                    assert sizes["Tp"] == 1
                lay = None if layer == "top" else layer
                assert tuple(info["shape"]) == points.shape(point, args, lay, **sizes), (call, stem, point)
                assert DTYPES[info["dtype"]] == str(points.POINTS[point].dtype).removeprefix("torch."), point
                first = n_tokens - rows if prefill else n_tokens + int(call[-2:])
                assert meta["first_pos"] == str(first), (call, stem)


@pytest.mark.parametrize("name", ["s2", "cs1"])
def test_call_records_cover_the_call_layers_in_the_prefill_and_decode_step_0(name):
    d = _model() / "real" / name / "calls"

    assert sorted(p.relative_to(d).as_posix() for p in d.glob("*/L*")) == [f"prefill/L{ll:02d}" for ll in CALL_LAYERS]
    assert sorted(p.relative_to(d).as_posix() for p in d.glob("decode/*/L*")) == [
        f"decode/00/L{ll:02d}" for ll in CALL_LAYERS
    ]
    for layer_dir in [*d.glob("prefill/L*"), *d.glob("decode/00/L*")]:
        kernels = {p.name.split("-", 1)[1].removesuffix(".safetensors") for p in layer_dir.iterdir()}
        assert {"act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn", "hc_split_sinkhorn"} <= kernels, layer_dir


def test_s2_decode_argmax_chain_follows_ids_json():
    d = _model() / "real" / "s2"
    decoded = json.loads((d / "ids.json").read_text())["decode"]

    assert int64s(d / "prefill" / "top.safetensors", "argmax")[-1] == decoded[0]
    for k in range(len(decoded) - 1):
        assert int64s(d / "decode" / f"{k:02d}" / "top.safetensors", "argmax") == [decoded[k + 1]], k


def test_s2_each_layers_out_is_the_next_layers_in_bitwise(args):
    d = _model() / "real" / "s2"
    engram = set(args.engram_layer_ids)

    for call in calls_of(EPIC["s2"][2]):
        for layer in range(39):
            nxt = d / call / f"L{layer + 1:02d}.safetensors"
            out = raw(d / call / f"L{layer:02d}.safetensors", "out")
            assert out == raw(nxt, "engram.in" if layer + 1 in engram else "in"), (call, layer)


def test_manifests_hold_the_capture_fields(prompts_json):
    keys = {"prompt", "points", "layers", "last_n", "absent", "adaptations", "deviations", "allocator"}
    keys |= {"wall_seconds", "peak_gpu_bytes", "provenance", "max_seq_len", "prompts_sha256", "logits_rows", "calls"}
    for name in [*prompts_json, *EXTRA]:
        m = manifest(f"real/{name}")
        prompt = EXTRA.get(name, name)
        assert keys <= m.keys(), name
        assert m["deviations"] == [] and m["provenance"]["deviations"] == []
        assert m["prompt"]["name"] == prompt and m["prompt"]["logits_only"] == prompts_json[prompt]["logits_only"]
        cut = m["prompt"]["cut"]
        assert m["prompt"]["n_tokens"] == (prompts_json[prompt]["n_tokens"] if cut is None else cut["to"])
        managed = m["allocator"].startswith("cudaMallocManaged")
        assert managed == any(a.startswith("CUDA managed memory") for a in m["adaptations"]), name
        assert m["provenance"]["compute_capability"] == [12, 0]
        assert m["provenance"]["nvidia_kernel_module"] == m["provenance"]["libcuda_version"]


@pytest.mark.parametrize("name", TEACHER)
def test_teacher_sets_hold_the_prefill_logits_only(name, prompts_json):
    d = _model() / "real" / name
    files = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())
    tensors, _ = header(d / "prefill" / "top.safetensors")
    ids = json.loads((d / "ids.json").read_text())

    assert files == ["ids.json", "manifest.json", "prefill/top.safetensors"]
    assert tensors == {"logits": tensors["logits"]} and tensors["logits"]["shape"] == [1000, 129280]
    assert tensors["logits"]["dtype"] == "F32"
    assert ids["prompt"] == prompts_json[name]["ids"] and len(ids["decode"]) == 1
    assert manifest(f"real/{name}")["prompt"]["n_decode"] == 0


@pytest.mark.parametrize("cfg", ["noengram", "engram"])
def test_small_sets_hold_the_checkpoint_and_r0_r1_with_every_layer_and_call_records(cfg):
    d = _model() / "small" / cfg
    m = manifest(f"small/{cfg}")
    n_layers = m["config"]["n_layers"]
    stems = {f"L{ll:02d}.safetensors" for ll in range(n_layers)} | {"top.safetensors"}

    assert (d / "checkpoint" / "model.safetensors.index.json").is_file()
    assert sorted(m["prompts"]) == ["r0", "r1"]
    for prompt in ("r0", "r1"):
        ids = json.loads((d / prompt / "ids.json").read_text())
        assert len(ids["prompt"]) == 300 and len(ids["decode"]) == 9
        for call in calls_of(8):
            assert {p.name for p in (d / prompt / call).glob("*.safetensors")} == stems, (prompt, call)
            assert {p.name for p in (d / prompt / "calls" / call).glob("L*")} == {
                f"L{ll:02d}" for ll in range(n_layers)
            }, (prompt, call)


@pytest.mark.parametrize(("cfg", "expected"), [("noengram", CONFIG), ("engram", ENGRAM_CONFIG)])
def test_small_sets_were_captured_with_refs_test_configs(cfg, expected):
    # stream.SMALL copies conftest's configs; a recapture must not drift from what REF's tests use
    assert manifest(f"small/{cfg}")["config"] == json.loads(json.dumps(dataclasses.asdict(expected)))


# l1-inject (GOLDEN-EXTRA spec § The set l1-inject), its table written out: prefill rows per point, None = every one
INJECT_EVERY = {"routed.out", "router.picks", "router.weights", "attn.topk"}
INJECT_ENGRAM = {"in", "engram.in", "engram.hash", "engram.rows", "engram.kv", "engram.gate"}
INJECT_WIDE_LAYERS = (2, 3, 8, 14, 20, 21, 24, 39)
INJECT_WIDE = ALL - points.TOP - {"attn.q", "attn.o", "attn.o_a", "routed.h", "routed.each"}
INJECT_TOP = {"logits": 1024, "argmax": 1024, "final.x": 1024, "final.norm": 1024, "ids": None, "embed": None}
INJECT_T, INJECT_DECODE, INJECT_ROWS = 17000, 32, 1024
NO_SITE_INJECT = NO_SITE.keys() - {"routed.out"}  # routed.out is derived


def _fires(name: str, layer: int, args, phase: str) -> bool:
    if name.startswith("cache.") and phase == "decode":  # the state after the prefill
        return False
    if name == "routed.out":
        return True
    if name == "indexer.score":  # SITES: the candidate source only
        return layer == args.candidate_source_layer
    return layer in points.layers(name, args)


def inject_points(phase: str, layer, args) -> dict[str, int | None]:
    """{point: prefill rows} of an l1-inject file, by the spec's table."""
    if layer == "top":
        return INJECT_TOP if phase == "prefill" else dict.fromkeys(points.TOP)
    if phase == "decode":
        want = dict.fromkeys(ALL - points.TOP)
    else:
        want = dict.fromkeys(CORE - points.TOP, INJECT_ROWS) | dict.fromkeys(INJECT_EVERY)
        if layer in (1, 14):
            want |= dict.fromkeys(INJECT_ENGRAM)
        if layer in INJECT_WIDE_LAYERS:
            want |= dict.fromkeys(INJECT_WIDE)
    return {n: r for n, r in want.items() if n not in NO_SITE_INJECT and _fires(n, layer, args, phase)}


def _inject() -> Path:
    return _model() / "real" / "l1-inject"


def _first(meta: dict, name: str) -> int:
    return int(meta.get(f"first_pos.{name}", meta["first_pos"]))


def test_l1_inject_manifest_holds_the_spec_table_and_its_provenance(prompts_json):
    m = manifest("real/l1-inject")
    requested = ALL | CORE

    assert m["set"] == "model/real/l1-inject" and m["prompt"]["name"] == "l1"
    assert (m["prompt"]["n_tokens"], m["prompt"]["n_decode"], m["prompt"]["cut"]) == (INJECT_T, INJECT_DECODE, None)
    assert prompts_json["l1"]["n_tokens"] == INJECT_T
    assert set(m["points"]) == requested - NO_SITE_INJECT and m["absent"].keys() == NO_SITE_INJECT
    assert list(m["derived"]) == ["routed.out"] and "ascending expert id" in m["derived"]["routed.out"]
    assert (m["last_n"], m["logits_rows"], m["layers"]) == (None, INJECT_ROWS, list(range(40)))
    assert m["allocator"].startswith("cudaMallocManaged") and m["max_seq_len"] == manifest("real/l1")["max_seq_len"]
    assert any("chunks of 64 rows" in a for a in m["adaptations"])
    assert m["provenance"]["upstream_sha256"] == manifest("real/l1")["provenance"]["upstream_sha256"]


def test_l1_inject_ids_are_l1s_with_32_decode_steps(prompts_json):
    ids = json.loads((_inject() / "ids.json").read_text())

    assert ids["prompt"] == prompts_json["l1"]["ids"] and len(ids["decode"]) == INJECT_DECODE + 1
    assert sorted(p.name for p in (_inject() / "decode").iterdir()) == [f"{k:02d}" for k in range(INJECT_DECODE)]
    assert not (_inject() / "calls").exists()


def test_l1_inject_files_hold_the_table_points_with_shapes_rows_and_first_pos(args):
    m = manifest("real/l1-inject")
    for call in calls_of(INJECT_DECODE):
        phase = "prefill" if call == "prefill" else "decode"
        start = 0 if phase == "prefill" else INJECT_T + int(call[-2:])
        t = INJECT_T if phase == "prefill" else 1
        files = {p.name: header(p) for p in (_inject() / call).glob("*.safetensors")}
        assert set(files) == {f"L{ll:02d}.safetensors" for ll in range(40)} | {"top.safetensors"}, call
        for layer in [*range(40), "top"]:
            stem = "top" if layer == "top" else f"L{layer:02d}"
            tensors, meta = files[f"{stem}.safetensors"]
            want = inject_points(phase, layer, args)
            assert tensors.keys() == want.keys(), (call, stem, want.keys() ^ tensors.keys())
            assert NINE <= meta.keys() and meta["start_pos"] == str(start) and meta["layer"] == str(layer)
            firsts = {}
            for name, rows in want.items():
                info = tensors[name]
                lay = None if layer == "top" else layer
                kept = t if rows is None else min(rows, t)
                sizes = dict(zip(points.POINTS[name].shape, info["shape"], strict=False)) | {"T": kept}
                if points.POINTS[name].shape[0] == "Tp":
                    assert sizes["Tp"] == kept, (call, stem, name)
                assert tuple(info["shape"]) == points.shape(name, args, lay, **sizes), (call, stem, name)
                assert DTYPES[info["dtype"]] == str(points.POINTS[name].dtype).removeprefix("torch."), name
                if points.POINTS[name].shape[0] in ("T", "Tp"):
                    firsts[name] = start + t - kept
                    assert _first(meta, name) == firsts[name], (call, stem, name)
            assert int(meta["first_pos"]) == min(firsts.values()), (call, stem)
            later = {k.removeprefix("first_pos."): int(v) for k, v in meta.items() if k.startswith("first_pos.")}
            assert later == {n: f for n, f in firsts.items() if f > int(meta["first_pos"])}, (call, stem)
            if call in ("prefill", "decode/00"):
                listed = m["select"][phase][stem]
                assert listed == {n: firsts.get(n) for n in want}, (call, stem)


def test_l1_inject_is_read_only():
    for p in [_inject(), *_inject().rglob("*")]:
        mode = stat.S_IMODE(p.stat().st_mode)
        assert mode == (0o555 if p.is_dir() else 0o444), p


# The value checks read GBs (row tails by byte range where they can): marked `model`, out of the Quickcheck


def tail(path: Path, name: str, rows: int) -> bytes:
    """The bytes of the last `rows` rows of a tensor (its first dimension)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        info = json.loads(f.read(n))[name]
        begin, end = info["data_offsets"]
        row = (end - begin) // info["shape"][0]
        rows = min(rows, info["shape"][0])
        f.seek(8 + n + end - rows * row)
        return f.read(rows * row)


def rows_of(path: Path, name: str) -> int:
    return header(path)[0][name]["shape"][0]


@pytest.mark.model
def test_l1_inject_routed_out_and_shared_out_give_ffn_out_bitwise():
    import torch

    from ttiom.ref import golden

    checked = 0
    for call in calls_of(INJECT_DECODE):
        for path in sorted((_inject() / call).glob("L*.safetensors")):
            if not {"routed.out", "shared.out", "ffn.out"} <= header(path)[0].keys():
                continue
            v, _ = golden.read(path)
            n = min(v["routed.out"].size(0), v["shared.out"].size(0), v["ffn.out"].size(0))
            got = (v["routed.out"][-n:] + v["shared.out"][-n:]).bfloat16()
            assert torch.equal(got.view(torch.int16), v["ffn.out"][-n:].view(torch.int16)), path
            checked += 1
    assert checked == len(INJECT_WIDE_LAYERS) + 40 * INJECT_DECODE


@pytest.mark.model
def test_l1_inject_equals_l1_on_its_last_64_prefill_rows_logits_and_first_4_decode_steps():
    l1 = _model() / "real" / "l1"
    ids, ids_l1 = (json.loads((d / "ids.json").read_text()) for d in (_inject(), l1))

    assert ids["decode"][:5] == ids_l1["decode"]
    for path in sorted((l1 / "prefill").glob("*.safetensors")):
        mine = _inject() / "prefill" / path.name
        for name in header(path)[0]:
            assert rows_of(path, name) == (64 if points.POINTS[name].shape[0] in ("T", "Tp") else rows_of(mine, name))
            assert tail(mine, name, rows_of(path, name)) == raw(path, name), (path.name, name)
    for k in range(4):
        for path in sorted((l1 / "decode" / f"{k:02d}").glob("*.safetensors")):
            mine = _inject() / "decode" / f"{k:02d}" / path.name
            for name in header(path)[0]:
                assert raw(mine, name) == raw(path, name), (k, path.name, name)


@pytest.mark.model
def test_l1_inject_candidate_filter_is_active_beyond_16384_positions(args):
    import torch

    source = args.candidate_source_layer
    path = _inject() / "prefill" / f"L{source:02d}.safetensors"
    t = rows_of(path, "indexer.candidates")
    n = t - 16384
    shape = header(path)[0]["indexer.candidates"]["shape"]
    cand = torch.frombuffer(bytearray(tail(path, "indexer.candidates", n)), dtype=torch.bool).view(n, shape[1])
    reachable = (torch.arange(16384, t) + 1) // args.compress_ratios[source]  # model.py L567's compress_lens

    assert source == 20 and t == INJECT_T
    assert (cand.sum(-1) < reachable).all()
    for layer in (20, 24):
        p = _inject() / "prefill" / f"L{layer:02d}.safetensors"
        width = header(p)[0]["attn.topk"]["shape"][1]
        topk = torch.frombuffer(bytearray(tail(p, "attn.topk", n)), dtype=torch.int32).view(n, width)
        assert width == args.window_size + args.index_topk == 640
        assert ((topk[:, args.window_size :] >= 0).sum(-1) == args.index_topk).all(), layer


@pytest.mark.model
def test_l1_inject_each_layers_out_is_the_next_layers_stream_on_the_rows_both_hold(args):
    engram = set(args.engram_layer_ids)
    for call in calls_of(INJECT_DECODE):
        for layer in range(39):
            here = _inject() / call / f"L{layer:02d}.safetensors"
            nxt = _inject() / call / f"L{layer + 1:02d}.safetensors"
            name = "engram.in" if layer + 1 in engram else "in"
            rows = min(rows_of(here, "out"), rows_of(nxt, name))
            assert rows >= (INJECT_ROWS if call == "prefill" else 1)
            assert tail(here, "out", rows) == tail(nxt, name, rows), (call, layer)
