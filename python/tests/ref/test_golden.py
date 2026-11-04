# SPDX-License-Identifier: Apache-2.0
# Mixed (docs/TESTING_MANUAL.md § Which language): the Model-backed items are long. Default coverage of the readers
# on real sets: ref/test_dense_testkit_expected.py, quality/test_ids.py.
import dataclasses
import json

import pytest
import torch
from safetensors.torch import save_file

from ttiom.ref import Model, dump, golden, testing
from ttiom.ref.weights import CheckpointSource

from .conftest import CachedSource


def _bf16(*bits: int) -> torch.Tensor:
    return torch.tensor(bits, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def test_read_restores_the_dtype_of_raw_bytes_and_keeps_the_others(tmp_path):
    # E4M3 0x38 = 1.0, 0xB8 = -1.0; E8M0 0x7F = 2^0, 0x80 = 2^1; FP4 0x21 = (0.5, 1.0) low nibble first.
    tensors = {
        "a": torch.tensor([0x38, 0xB8], dtype=torch.uint8),
        "a_s": torch.tensor([0x7F, 0x80], dtype=torch.uint8),
        "b": torch.tensor([[0x21]], dtype=torch.uint8),
        "c": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
    }
    metadata = {
        "set": "gemm",
        "dtype.a": "float8_e4m3fn",
        "dtype.a_s": "float8_e8m0fnu",
        "dtype.b": "float4_e2m1fn_x2",
    }
    save_file(tensors, tmp_path / "case.safetensors", metadata=metadata)

    got, meta = golden.read(tmp_path / "case.safetensors")

    assert meta == metadata
    assert got["a"].dtype == torch.float8_e4m3fn and got["a"].float().tolist() == [1.0, -1.0]
    assert got["a_s"].dtype == torch.float8_e8m0fnu and got["a_s"].float().tolist() == [1.0, 2.0]
    assert got["b"].dtype == torch.float4_e2m1fn_x2 and got["b"].view(torch.uint8).tolist() == [[0x21]]
    assert got["c"].dtype == torch.bfloat16 and got["c"].tolist() == [1.5, -2.0]


def test_refdata_dir_and_manifest_read_under_the_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    (tmp_path / "refdata" / "kernels" / "gemm").mkdir(parents=True)
    (tmp_path / "refdata" / "kernels" / "gemm" / "manifest.json").write_text(json.dumps({"cases": ["x"]}))

    assert golden.refdata_dir() == tmp_path / "refdata"
    assert golden.manifest("kernels/gemm") == {"cases": ["x"]}


def test_ulp_distance_counts_bf16_steps_across_zero():
    # 0x3F80 = 1.0 and its neighbour 0x3F81; 0x0001 the smallest positive subnormal next to +0 (0x0000) and
    # -0 (0x8000); 0x8001 its negative, next to both zeros; 0x7F7F the largest finite value, 0x3F80 vs 0xBF80 = 1 vs -1.
    a = _bf16(0x3F80, 0x0001, 0x0001, 0x8001, 0x8001, 0x0000, 0x3F80, 0x0001)
    b = _bf16(0x3F81, 0x0000, 0x8000, 0x0000, 0x8000, 0x8000, 0xBF80, 0x8001)

    got = golden.ulp_distance(a, b)

    assert got.dtype == torch.int64
    assert got.tolist() == [1, 1, 1, 1, 1, 0, 2 * 0x3F80, 2]


def test_ulp_distance_rejects_other_dtypes():
    with pytest.raises(TypeError):
        golden.ulp_distance(torch.zeros(2), torch.zeros(2))


def test_identical_fraction_counts_bit_identical_values_with_signed_zeros_equal():
    a = torch.tensor([1.0, 0.0, -0.0, 2.0], dtype=torch.bfloat16)
    b = torch.tensor([1.0, -0.0, 0.0, 2.015625], dtype=torch.bfloat16)

    assert golden.identical_fraction(a, b) == 0.75


def test_identical_fraction_of_fp32_compares_bits():
    a = torch.tensor([1.0, 1.0 + 2**-23, 0.0, float("nan")])
    b = torch.tensor([1.0, 1.0, -0.0, float("nan")])

    assert golden.identical_fraction(a, b) == 0.75


def test_rel_l2_and_max_abs_take_the_second_argument_as_the_golden():
    a = torch.tensor([3.0, 4.0, 1.0])
    b = torch.tensor([0.0, 4.0, 1.0])  # |a - b| = (3, 0, 0), |b| = sqrt(17)

    assert golden.rel_l2(a, b) == pytest.approx(3 / 17**0.5, rel=1e-15)
    assert golden.max_abs(a, b) == 3.0
    assert golden.max_abs(b, a) == 3.0


def test_metrics_require_equal_shapes():
    with pytest.raises(ValueError):
        golden.rel_l2(torch.zeros(2), torch.zeros(3))


def test_rel_l2_and_max_abs_skip_entries_not_finite_in_both():
    inf = float("inf")
    a = torch.tensor([-inf, 3.0, 4.0, 1.0])
    b = torch.tensor([-inf, 0.0, 4.0, 1.0])

    assert golden.rel_l2(a, b) == pytest.approx(3 / 17**0.5, rel=1e-15)
    assert golden.max_abs(a, b) == 3.0


def test_rel_l2_of_zero_tensors_is_zero_and_of_a_zero_golden_infinite():
    assert golden.rel_l2(torch.zeros(3), torch.zeros(3)) == 0.0
    assert golden.rel_l2(torch.ones(3), torch.zeros(3)) == float("inf")


def test_nonfinite_equal_compares_the_positions_and_values_of_non_finite_entries():
    inf, nan = float("inf"), float("nan")

    assert golden.nonfinite_equal(torch.tensor([-inf, 1.0, nan]), torch.tensor([-inf, 2.0, nan]))
    assert not golden.nonfinite_equal(torch.tensor([-inf, 1.0]), torch.tensor([1.0, 1.0]))
    assert not golden.nonfinite_equal(torch.tensor([-inf]), torch.tensor([inf]))


def _kl_by_hand(p_logits: list[float], q_logits: list[float]) -> float:
    import math

    lp = [x - math.log(sum(math.exp(y) for y in p_logits)) for x in p_logits]
    lq = [x - math.log(sum(math.exp(y) for y in q_logits)) for x in q_logits]
    return sum(math.exp(a) * (a - b) for a, b in zip(lp, lq, strict=True))


def test_kl_is_zero_for_equal_logits_and_matches_a_float64_hand_computation():
    g = torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0], [0.0, 0.0, 0.0]])
    o = torch.tensor([[1.5, 2.0, 2.0], [0.5, -1.0, 2.0], [3.0, 0.0, -3.0]])

    got = golden.kl(g, o)

    assert got.dtype == torch.float64 and got.shape == (3,)
    assert golden.kl(g, g).tolist() == [0.0, 0.0, 0.0]
    for row in range(3):
        assert got[row].item() == pytest.approx(_kl_by_hand(g[row].tolist(), o[row].tolist()), rel=1e-12)


def test_kl_takes_leading_dims_and_chunks_rows():
    g, o = torch.randn(2, 5, 7), torch.randn(2, 5, 7)

    assert torch.equal(golden.kl(g, o, chunk=3), golden.kl(g.view(10, 7), o.view(10, 7)).view(2, 5))


def test_top1_agreement_is_the_fraction_of_equal_argmax():
    a = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 2.0], [3.0, 1.0]])
    b = torch.tensor([[0.0, 5.0], [0.0, 1.0], [0.0, 2.5], [1.0, 3.0]])

    assert golden.top1_agreement(a, b) == 0.5


def test_topk_sets_are_equal_in_any_order():
    g = torch.tensor([[3, 1, 2], [0, -1, -1]])
    o = torch.tensor([[2, 3, 1], [-1, 0, -1]])
    scores = torch.tensor([[0.0, 1.0, 2.0, 3.0], [9.0, 1.0, 1.0, 1.0]])

    assert golden.topk_sets_equal_modulo_ties(g, o, scores).tolist() == [True, True]


def test_topk_sets_accept_a_swap_of_tied_indices_only():
    # row 0: index 1 and 2 tie at the k-th (2nd) largest score, so {0, 1} and {0, 2} are both right;
    # row 1: index 3 is not tied with the k-th largest (index 1), so {0, 3} is wrong.
    g = torch.tensor([[0, 1], [0, 1]])
    o = torch.tensor([[0, 2], [0, 3]])
    scores = torch.tensor([[5.0, 2.0, 2.0, 1.0], [5.0, 2.0, 1.0, 1.0]])

    assert golden.topk_sets_equal_modulo_ties(g, o, scores).tolist() == [True, False]


def test_topk_sets_of_different_sizes_are_unequal_even_when_tied():
    g = torch.tensor([[0, 1, -1]])
    o = torch.tensor([[0, 1, 2]])
    scores = torch.tensor([[1.0, 1.0, 1.0]])

    assert golden.topk_sets_equal_modulo_ties(g, o, scores).tolist() == [False]


def test_topk_sets_accept_near_ties_within_a_tolerance_of_the_rows_largest_score():
    # k = 2; the 2nd largest score is 2.0, the largest |score| 10.0: with tol 1e-2 an index within 0.1 of 2.0 ties
    g = torch.tensor([[0, 1], [0, 1]])
    o = torch.tensor([[0, 2], [0, 3]])
    scores = torch.tensor([[10.0, 2.0, 1.95, 1.0], [10.0, 2.0, 1.95, 1.85]])

    assert golden.topk_sets_equal_modulo_ties(g, o, scores).tolist() == [False, False]
    assert golden.topk_sets_equal_modulo_ties(g, o, scores, tol=1e-2).tolist() == [True, False]


def test_topk_sets_tie_at_minus_infinity():
    # a masked position (-inf) picked in place of another masked one: both tie at the k-th largest, -inf
    ninf = float("-inf")
    g = torch.tensor([[0, 2]])
    o = torch.tensor([[0, 3]])
    scores = torch.tensor([[1.0, ninf, ninf, ninf]])

    assert golden.topk_sets_equal_modulo_ties(g, o, scores).tolist() == [True]


# --- a fake golden set: REF's own dump of the test config, laid out as refdata/model/{real,small}


T, N_DECODE, LAST_N = 160, 2, 8  # T > window_size and index_topk * ratio, so the window wraps and top-k selects
GOLDEN_POINTS = sorted(dump.point_names("all") - set(testing.NO_SITE))


@pytest.fixture(scope="module")
def source(config_checkpoint):
    return CachedSource(CheckpointSource(config_checkpoint))


@pytest.fixture(scope="module")
def model(source):
    return Model(source)


def _manifest(name: str, n_layers: int, last_n: int | None) -> dict:
    return {
        "prompt": {"name": name, "n_tokens": T, "n_decode": N_DECODE, "logits_only": False, "cut": None},
        "points": GOLDEN_POINTS,
        "layers": list(range(n_layers)),
        "last_n": last_n,
        "logits_rows": last_n,
        "absent": dict(testing.NO_SITE),
        "calls": None,
    }


@pytest.fixture(scope="module")
def data_dir(model, tmp_path_factory):
    """refdata with the real-set prompts `fake` and `fake-last` (last_n = 8) and the small set `small/cfg` (r0)."""
    root = tmp_path_factory.mktemp("data")
    model_dir = root / "refdata" / "model"
    ids = torch.randint(0, model.args.vocab_size, (T,), generator=torch.Generator().manual_seed(1))
    n = model.n_layers
    for name, last_n in (("fake", None), ("fake-last", LAST_N)):
        d = model_dir / "real" / name
        dump.dump_prompt(model, ids, d, n_decode=N_DECODE, points=GOLDEN_POINTS, last_n=last_n)
        (d / "manifest.json").write_text(json.dumps(_manifest(name, n, last_n)))
    dump.dump_prompt(model, ids, model_dir / "small" / "cfg" / "r0", n_decode=N_DECODE, points=GOLDEN_POINTS)
    # a logits-only set, as the teacher-* sets: no layer files, no decode
    d = model_dir / "real" / "fake-logits"
    dump.dump_prompt(model, ids, d, n_decode=0, points=["logits"])
    logits_only = _manifest("fake-logits", n, None) | {"points": ["logits"], "layers": []}
    logits_only["prompt"] |= {"n_decode": 0, "logits_only": True}
    (d / "manifest.json").write_text(json.dumps(logits_only))
    small = {"prompts": {"r0": _manifest("r0", n, None)}}
    (model_dir / "small" / "cfg" / "manifest.json").write_text(json.dumps(small))
    return root


@pytest.fixture
def at_data_dir(data_dir, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    return data_dir


def _edit(path, name, fn):
    """Rewrites one tensor of a dump file in place."""
    tensors, meta = dump.read(path)
    tensors[name] = fn(tensors[name].clone())
    save_file(tensors, path, metadata=meta)


@pytest.fixture
def edited(at_data_dir, tmp_path, monkeypatch):
    """A writable copy of the fake set as prompt `fake`, for tests that change a golden value by hand."""
    import shutil

    root = tmp_path / "data"
    shutil.copytree(at_data_dir / "refdata", root / "refdata", symlinks=True)
    monkeypatch.setenv("TTIOM_DATA_DIR", str(root))
    return root / "refdata" / "model" / "real" / "fake"


class Recorder:
    """A hook that keeps a copy of every value it sees, by (phase, start_pos, layer, point)."""

    def __init__(self, model, points):
        self.values = {}
        self.handle = model.add_hook(self, points)

    def __call__(self, ctx, name, value):
        self.values[ctx.phase, ctx.start_pos, ctx.layer, name] = value.clone()


def _run(model, info):
    """The prefill (logits of every row, or of the last logits_rows) and the decode steps fed with golden ids."""
    logits = [model.prefill(torch.tensor([info["ids"]]), logits=info["logits_rows"] or "all")]
    for k in range(info["n_decode"]):
        logits.append(model.decode(torch.tensor([[info["decode"][k]]])))
    return logits


# --- readers


@pytest.mark.long
def test_golden_prompt_reads_the_ids_and_the_manifest(at_data_dir):
    info = golden.golden_prompt("fake-last")
    ids = json.loads((at_data_dir / "refdata/model/real/fake-last/ids.json").read_text())

    assert info["ids"] == ids["prompt"] and info["decode"] == ids["decode"]
    assert (info["n_tokens"], info["n_decode"], info["cut"]) == (T, N_DECODE, None)
    assert (info["last_n"], info["logits_rows"]) == (LAST_N, LAST_N)
    assert info["path"] == at_data_dir / "refdata/model/real/fake-last"
    assert info["set"] == "real" and info["checkpoint"] is None
    assert info["points"] == GOLDEN_POINTS


@pytest.mark.long
def test_golden_prompt_names_a_small_prompt_by_path_or_by_set(at_data_dir):
    by_path, by_set = golden.golden_prompt("small/cfg/r0"), golden.golden_prompt("r0", set="small/cfg")

    assert by_path == by_set
    assert by_path["name"] == "small/cfg/r0" and by_path["set"] == "small/cfg"
    assert by_path["path"] == at_data_dir / "refdata/model/small/cfg/r0"
    assert by_path["checkpoint"] == at_data_dir / "refdata/model/small/cfg/checkpoint"


@pytest.mark.long
def test_load_reads_one_dump_file_by_phase_step_and_layer(at_data_dir):
    root = at_data_dir / "refdata/model"

    got = golden.load("fake", "decode", 2, step=1)
    small = golden.load("r0", "prefill", "top", set="small/cfg")

    assert torch.equal(got["out"], dump.read(root / "real/fake/decode/01/L02.safetensors")[0]["out"])
    assert torch.equal(small["logits"], dump.read(root / "small/cfg/r0/prefill/top.safetensors")[0]["logits"])
    with pytest.raises(ValueError):
        golden.load("fake", "decode", 2)
    with pytest.raises(FileNotFoundError):
        golden.load("fake", "prefill", 99)


# --- TeacherForcing


def _other_experts(t):
    """router.picks with every row moved to two other experts of the test config's 8."""
    return (t + 1) % 8


def _golden(prompt, phase, pos, layer, name):
    return golden.load(prompt, phase, "top" if layer is None else layer, step=None if phase == "prefill" else pos - T)[
        name
    ]


@pytest.mark.long
def test_teacher_forcing_hands_on_the_golden_values_of_the_named_points_only(model, edited):
    _edit(edited / "prefill/L02.safetensors", "router.picks", _other_experts)
    _edit(edited / "decode/01/L02.safetensors", "router.picks", _other_experts)
    _edit(edited / "prefill/L01.safetensors", "attn.topk", lambda t: t.flip(-1))  # not forced
    forcing = golden.TeacherForcing(model, "fake", points=("router.picks",))
    after = Recorder(model, ["router.picks", "attn.topk"])
    try:
        _run(model, golden.golden_prompt("fake"))
    finally:
        after.handle.remove()
        forcing.close()

    picks = {k: v for k, v in after.values.items() if k[3] == "router.picks"}
    assert len(picks) == model.n_layers * (1 + N_DECODE)
    for (phase, pos, layer, name), value in picks.items():
        assert torch.equal(value[0], _golden("fake", phase, pos, layer, name)), (phase, pos, layer)
    assert not torch.equal(after.values["prefill", 0, 1, "attn.topk"][0], _golden("fake", "prefill", 0, 1, "attn.topk"))


@pytest.mark.long
def test_teacher_forcing_with_inputs_also_hands_on_in_pre_mix_and_the_shared_kv(model, edited):
    # layer 3 is a KV source of the test config (kv_source_layers 1 and 3): its caches reach layer 4
    for name, fn in (("in", lambda t: t * 2), ("attn.pre_mix", lambda t: t / 2)):
        _edit(edited / "prefill/L02.safetensors", name, fn)
    for name in ("cache.compress_kv", "cache.index_k", "attn.compress_kv", "indexer.k"):
        _edit(edited / "prefill/L03.safetensors", name, lambda t: t * 2)
    forcing = golden.TeacherForcing(model, "fake", inputs=True)
    after = Recorder(
        model, ["in", "attn.pre_mix", "cache.compress_kv", "cache.index_k", "attn.compress_kv", "indexer.k"]
    )
    try:
        _run(model, golden.golden_prompt("fake"))
    finally:
        after.handle.remove()
        forcing.close()

    for layer, name in ((2, "in"), (2, "attn.pre_mix"), (3, "cache.compress_kv"), (3, "cache.index_k")):
        assert torch.equal(after.values["prefill", 0, layer, name][0], _golden("fake", "prefill", 0, layer, name)), name
    for name in ("attn.compress_kv", "indexer.k"):  # the source layer runs on its own compressor
        assert not torch.equal(after.values["prefill", 0, 3, name][0], _golden("fake", "prefill", 0, 3, name)), name


@pytest.mark.long
def test_teacher_forcing_under_last_n_hands_on_the_golden_rows_only(model, edited):
    last = edited.parent / "fake-last"
    _edit(last / "prefill/L02.safetensors", "router.picks", _other_experts)
    forcing = golden.TeacherForcing(model, "fake-last")
    after = Recorder(model, ["router.picks"])
    try:
        _run(model, golden.golden_prompt("fake-last"))
    finally:
        after.handle.remove()
        forcing.close()

    got = after.values["prefill", 0, 2, "router.picks"][0]
    assert torch.equal(got[-LAST_N:], _golden("fake-last", "prefill", 0, 2, "router.picks"))
    assert torch.equal(got[:-LAST_N], _golden("fake", "prefill", 0, 2, "router.picks")[:-LAST_N])


@pytest.mark.long
def test_teacher_forcing_close_restores_the_free_run(model, edited):
    _edit(edited / "prefill/L02.safetensors", "router.picks", _other_experts)
    info = golden.golden_prompt("fake")
    free = _run(model, info)
    forced = golden.TeacherForcing(model, "fake")
    changed = _run(model, info)
    forced.close()

    again = _run(model, info)

    assert not torch.equal(changed[0], free[0])
    for a, b in zip(again, free, strict=True):
        assert torch.equal(a, b)


@pytest.mark.long
def test_teacher_forcing_refuses_points_the_set_lacks(model, at_data_dir):
    with pytest.raises(ValueError, match="router.scores"):
        golden.TeacherForcing(model, "fake", points=("router.scores",))


# --- compare and failures


def _float_points(report):
    for phase, layers in report["points"].items():
        for layer, pts in layers.items():
            for name, m in pts.items():
                if "rel_l2" in m:
                    yield phase, layer, name, m


@pytest.mark.long
def test_chain_against_refs_own_dump_is_exact_everywhere(model, at_data_dir):
    report = golden.compare(model, "fake", "chain")

    assert golden.failures(report) == [] and report["failures"] == []
    assert report["run"] | {"points": None} == {
        "prompt": "fake",
        "set": "real",
        "mode": "chain",
        "n_tokens": T,
        "n_decode": N_DECODE,
        "last_n": None,
        "logits_rows": None,
        "points": None,
    }
    assert len(report["positions"]["kl"]) == T + N_DECODE
    assert report["summary"]["mean_kl"] == 0.0 and report["summary"]["top1"] == 1.0
    floats = list(_float_points(report))
    assert {name for *_, name, _ in floats} >= {"in", "out", "attn.q", "indexer.score", "logits", "cache.kv_state"}
    assert all(m["rel_l2"] == 0.0 and m["identical"] == 1.0 for *_, m in floats)
    assert set(report["points"]) == {"prefill", "decode/00", "decode/01"}
    assert set(report["points"]["prefill"]) == {"top", *map(str, range(model.n_layers))}
    assert report["sets"]["router.picks"]["2"] == {"rows": T + N_DECODE, "unequal": 0, "untied": 0, "gap": 0.0}
    assert report["sets"]["indexer.candidates"]["3"] == {"rows": T + N_DECODE, "unequal": 0, "untied": 0, "gap": 0.0}
    assert report["missing"] == []
    # the golden indexer.score is forced at every index source here, so ties are exact
    tols = {pts["attn.topk"].get("tie_tol") for pts in report["points"]["prefill"].values() if "attn.topk" in pts}
    assert tols == {None, 0.0}  # None: a window-only layer
    assert report["commit"] == dump.commit() and report["torch"] == torch.__version__
    assert report["rounding"] == "official" and report["wall_s"] > 0 and report["peak_rss_anon"] > 0
    assert report["bound"] == dataclasses.asdict(golden.BOUNDS[("real", "chain")])


@pytest.mark.long
def test_an_error_at_one_point_is_the_first_failure_with_its_layers_numbers(model, edited):
    _edit(edited / "prefill/L02.safetensors", "attn.out", lambda t: (t.double() * 1.01).to(t.dtype))

    report = golden.compare(model, "fake", "chain")

    first = report["failures"][0]
    assert (first["phase"], first["step"], first["layer"], first["point"]) == ("prefill", None, 2, "attn.out")
    assert first["metric"] == "rel_l2" and first["value"] == pytest.approx(1e-2, rel=0.05) and first["bound"] == 5e-3
    assert first["at_layer"]["attn.out"]["rel_l2"] == first["value"] and "out" in first["at_layer"]
    assert report["failures"] == golden.failures(report)


@pytest.mark.long
def test_set_mismatches_are_counted_on_refs_own_values_and_fail_chain(model, edited):
    _edit(edited / "prefill/L02.safetensors", "router.picks", _other_experts)

    report = golden.compare(model, "fake", "chain")

    picks = report["points"]["prefill"]["2"]["router.picks"]
    assert (picks["rows"], picks["unequal"], picks["untied"]) == (T, T, T) and picks["gap"] > 0
    first = report["failures"][0]
    assert (first["layer"], first["point"], first["metric"]) == (2, "router.picks", "untied")


@pytest.mark.long
def test_a_reordered_topk_row_is_an_equal_set(model, edited):
    def reorder(t):
        t[:, 128:] = t[:, 128:].flip(-1)  # the compressed columns, after the window's min(T, 128)
        return t

    _edit(edited / "prefill/L02.safetensors", "attn.topk", reorder)

    report = golden.compare(model, "fake", "free")

    topk = report["points"]["prefill"]["2"]["attn.topk"]
    assert topk == {"rows": T, "unequal": 0, "untied": 0, "gap": 0.0, "gaps": [], "tie_tol": golden.TIE_TOL}


@pytest.mark.long
def test_a_golden_point_ref_never_fires_is_missing(model, edited):
    tensors, meta = dump.read(edited / "prefill/L01.safetensors")
    tensors["indexer.candidates"] = torch.zeros(T, T // 2, dtype=torch.bool)  # REF fires it at layer 3 only
    save_file(tensors, edited / "prefill/L01.safetensors", metadata=meta)

    report = golden.compare(model, "fake", "chain")

    assert report["missing"] == [{"phase": "prefill", "layer": "1", "point": "indexer.candidates"}]
    assert report["failures"][0]["metric"] == "missing"


@pytest.mark.long
def test_compare_runs_a_set_without_layer_points(model, at_data_dir):
    report = golden.compare(model, "fake-logits", "free", set="real")

    assert report["summary"]["positions"] == T and report["summary"]["mean_kl"] == 0.0
    assert report["points"] == {"prefill": {"top": {"logits": report["points"]["prefill"]["top"]["logits"]}}}
    assert report["sets"] == {} and report["failures"] == [] and report["bound"] is None


@pytest.mark.long
def test_a_differing_window_row_counts_once(model, edited):
    def window_and_compressed(t):
        t[150, 0] = t[150, 1]  # a window column (the first min(T, 128))
        t[150, -1] = -1  # and a compressed one: a set of another size, not a tie
        return t

    _edit(edited / "prefill/L02.safetensors", "attn.topk", window_and_compressed)

    report = golden.compare(model, "fake", "free")

    topk = report["points"]["prefill"]["2"]["attn.topk"]
    assert (topk["rows"], topk["unequal"], topk["untied"]) == (T, 1, 1)


def test_float_metrics_are_the_public_functions():
    inf, nan = float("inf"), float("nan")
    cases = [
        (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.5, 3.0])),
        (torch.tensor([-inf, 2.0, nan, 4.0]), torch.tensor([-inf, 1.0, nan, 4.5])),
        (torch.tensor([inf, 2.0]), torch.tensor([1.0, 2.0])),
        (torch.zeros(3), torch.zeros(3)),
        (torch.ones(2), torch.zeros(2)),
        (torch.tensor([1.0, 2.0], dtype=torch.bfloat16), torch.tensor([1.0, 2.0], dtype=torch.bfloat16)),
    ]
    for a, b in cases:
        got = golden._float_metrics(a, b)
        assert got == {
            "rel_l2": golden.rel_l2(a, b),
            "max_abs": golden.max_abs(a, b),
            "identical": golden.identical_fraction(a, b),
            "nonfinite_equal": golden.nonfinite_equal(a, b),
        }, (a, b)


@pytest.mark.long
def test_forced_under_last_n_compares_the_golden_rows(model, at_data_dir):
    report = golden.compare(model, "fake-last", "forced", n_decode=1)

    assert report["bound"] == dataclasses.asdict(golden.BOUNDS[("real", "forced")])

    assert len(report["positions"]["kl"]) == LAST_N + 1
    assert report["summary"]["mean_kl"] == 0.0
    assert report["points"]["prefill"]["2"]["router.picks"]["rows"] == LAST_N
    assert report["points"]["prefill"]["2"]["cache.window"]["identical"] == 1.0
    assert "decode/01" not in report["points"] and report["failures"] == []


def test_bounds_are_the_decided_ones():
    small, real = golden.BOUNDS[("small", "chain")], golden.BOUNDS[("real", "chain")]
    assert small == real and (small.rel_l2, small.equal, small.sets) == (5e-3, True, True)
    per_layer = golden.BOUNDS[("real", "per-layer")]
    assert (per_layer.rel_l2, dict(per_layer.rel_l2_at)) == (5e-2, {"out": 1e-2})
    forced = golden.BOUNDS[("real", "forced")]
    assert (forced.mean_kl, forced.top1) == (0.05, 0.85)
    assert set(golden.BOUNDS) == {("small", "chain"), ("real", "chain"), ("real", "per-layer"), ("real", "forced")}


def test_forced_coding_sessions_are_reported_only():
    for prompt, expected in (("cs1", None), ("cs2", None), ("c1", golden.BOUNDS[("real", "forced")])):
        assert golden.bound({"prompt": prompt, "set": "real", "mode": "forced"}) == expected
    report = {
        "run": {"prompt": "cs1", "set": "real", "mode": "forced"},
        "points": {},
        "missing": [],
        "summary": {"mean_kl": 0.3, "top1": 0.8},
    }

    assert golden.failures(report) == []


def test_forced_fails_on_kl_or_top1_over_the_bound():
    report = {
        "run": {"prompt": "s2", "set": "real", "mode": "forced"},
        "points": {},
        "missing": [],
        "summary": {"mean_kl": 0.06, "top1": 0.8},
    }

    got = golden.failures(report)

    assert [(f["metric"], f["value"], f["bound"]) for f in got] == [("mean_kl", 0.06, 0.05), ("top1", 0.8, 0.85)]
