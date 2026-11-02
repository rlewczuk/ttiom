# SPDX-License-Identifier: Apache-2.0
"""The model golden sets in $TTIOM_DATA_DIR/refdata/model (docs/REFDATA.md § Model sets), checked from the safetensors
headers (a little-endian u64, then JSON) and a few small tensors, so the whole check stays within seconds."""

import dataclasses
import json
import struct
from pathlib import Path

import pytest

from ttiom import paths
from ttiom.ref import points
from ttiom.ref.dump import POINT_SETS
from ttiom.ref.testing import NO_SITE
from ttiom.ref.weights import config

from .conftest import CONFIG, ENGRAM_CONFIG

pytestmark = pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR")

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


def test_the_real_sets_are_the_prompts_of_prompts_json(prompts_json):
    assert sorted(p.name for p in (_model() / "real").iterdir()) == sorted(prompts_json)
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
    for name in prompts_json:
        m = manifest(f"real/{name}")
        assert keys <= m.keys(), name
        assert m["deviations"] == [] and m["provenance"]["deviations"] == []
        assert m["prompt"]["name"] == name and m["prompt"]["logits_only"] == prompts_json[name]["logits_only"]
        cut = m["prompt"]["cut"]
        assert m["prompt"]["n_tokens"] == (prompts_json[name]["n_tokens"] if cut is None else cut["to"])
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
