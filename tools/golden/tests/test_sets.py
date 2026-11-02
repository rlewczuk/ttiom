# SPDX-License-Identifier: Apache-2.0
import dataclasses
import json

import pytest
import torch

from ttiom_golden import cli, prompts, sets, store

from ttiom.ref.dump import POINT_SETS  # isort: skip  (python/src: ttiom_golden puts it on sys.path)
from ttiom.ref.points import TOP  # isort: skip
from ttiom.ref.testing import NO_SITE  # isort: skip

ALL, CORE = POINT_SETS["all"], POINT_SETS["core"]
TEACHER = ["teacher-code", "teacher-docs", "teacher-english", "teacher-multilingual", "teacher-agent"]
EPIC = ["s1", "s2", "m1", "l1", "c1", "c2", "cs1", "cs2"]  # the prompts of prompts.json with a PLAN set


def test_plan_is_the_epic_golden_data_table():
    # (points, decode, last_n, call records) per prompt, Epic § Golden data
    expected = {
        "s1": (ALL, 4, None, None),
        "s2": (ALL, 4, None, (0, 2, 14, 20, 39)),
        "m1": (CORE, 4, None, None),
        "l1": (CORE | {"indexer.candidates"}, 4, 64, None),
        "c1": (ALL, 32, None, None),
        "c2": (CORE, 32, None, None),
        "cs1": (ALL, 32, None, (0, 2, 14, 20, 39)),
        "cs2": (CORE, 32, 256, None),
    }

    epic = {name: p for name, p in sets.PLAN.items() if name in EPIC}
    assert {name: (p.points, p.n_decode, p.last_n, p.calls) for name, p in epic.items()} == expected
    assert all(p.layers is None and not p.logits_only and p.prompt is None for p in epic.values())
    assert list(sets.PLAN) == [*EPIC, "l1-inject"]
    assert sets.CALL_STEPS == ("prefill", 0)


def test_captured_points_leave_out_those_without_a_site_and_record_them():
    plan = sets.PLAN["m1"]

    assert plan.captured == CORE - {"router.scores"}
    assert plan.absent == {"router.scores": NO_SITE["router.scores"]}
    assert sets.LOGITS_ONLY.captured == {"logits"} and sets.LOGITS_ONLY.layers == ()
    assert sets.LOGITS_ONLY.n_decode == 0 and sets.LOGITS_ONLY.absent == {}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    return tmp_path / "refdata"


def _prompts_json(names, flagged=()):
    entries = {n: {"ids": [0, 1], "source_files": {}, "n_tokens": 2, "logits_only": n in flagged} for n in names}
    store.write_file(prompts.REL, prompts.dumps(entries), force=True)


def test_plans_give_the_teacher_rows_logits_only_in_prompts_json_order(root):
    _prompts_json([*EPIC, *TEACHER], TEACHER)

    plans = sets.plans(prompts.load(), prompts.logits_only())

    # a set follows its prompt: l1-inject is l1's second set
    assert list(plans) == ["s1", "s2", "m1", "l1", "l1-inject", "c1", "c2", "cs1", "cs2", *TEACHER]
    assert all(plans[t] == sets.LOGITS_ONLY for t in TEACHER)
    assert all(plans[n] == sets.PLAN[n] for n in sets.PLAN)


@pytest.mark.parametrize(
    ("names", "flagged", "message"),
    [
        ([*EPIC, "teacher-code"], (), r"no plan for \['teacher-code'\]"),
        ([n for n in EPIC if n != "cs2"], (), r"no prompt for \['cs2'\]"),
        ([n for n in EPIC if n != "l1"], (), r"no prompt for \['l1', 'l1-inject'\]"),
        ([*EPIC, "l1-inject"], (), r"no plan for \['l1-inject'\]"),
        ([*EPIC], ("s1",), "in PLAN and flagged logits_only in prompts.json: s1"),
        ([*EPIC], ("l1",), "in PLAN and flagged logits_only in prompts.json: l1"),
    ],
)
def test_plans_refuse_a_prompt_without_a_plan_a_plan_without_a_prompt_or_both(root, names, flagged, message):
    _prompts_json(names, flagged)

    with pytest.raises(sets.PlanError, match=message):
        sets.plans(prompts.load(), prompts.logits_only())


def test_the_model_command_refuses_a_prompts_json_that_plan_does_not_cover(root, monkeypatch, capsys):
    _prompts_json([*EPIC, "teacher-new"])
    monkeypatch.setattr(cli, "_gpu", lambda managed: "test")

    assert cli.main(["model"]) == 1
    assert "no plan for ['teacher-new']" in capsys.readouterr().err


def test_the_model_and_small_commands_refuse_a_dirty_tools_golden(root, monkeypatch, capsys):
    _prompts_json([*EPIC, *TEACHER], TEACHER)
    monkeypatch.setattr(cli, "_gpu", lambda managed: "test")
    monkeypatch.setattr(store, "golden_tree_dirty", lambda: True)

    assert cli.main(["model", "--prompts", "s1"]) == 1
    assert cli.main(["small"]) == 1
    assert capsys.readouterr().err.count("uncommitted changes") == 2


def _oom_above(limit, tried):
    def attempt(ids):
        tried.append(len(ids))
        if len(ids) > limit:
            raise torch.OutOfMemoryError("fake")
        return "ok"

    return attempt


def test_cut_keeps_the_longest_multiple_of_1024_that_fits():
    tried = []

    assert sets.with_cut(list(range(5000)), _oom_above(2500, tried), cut=True) == ("ok", {"from": 5000, "to": 2048})
    assert tried == [5000, 4096, 3072, 2048]


def test_without_cut_an_out_of_memory_error_propagates_and_a_fitting_prompt_is_whole():
    tried = []
    with pytest.raises(torch.OutOfMemoryError):
        sets.with_cut(list(range(5000)), _oom_above(100, tried), cut=False)
    assert tried == [5000]

    assert sets.with_cut(list(range(3000)), _oom_above(3000, []), cut=True) == ("ok", None)
    with pytest.raises(torch.OutOfMemoryError, match="no cut"):
        sets.with_cut(list(range(3000)), _oom_above(10, []), cut=True)


def test_manifest_holds_the_spec_capture_fields():
    from ttiom_golden import stream

    args = stream.SMALL["engram"]
    plan = sets.PLAN["cs2"]
    m = sets.manifest(
        rel="model/real/cs2",
        name="cs2",
        ids=list(range(4096)),
        plan=plan,
        args=args,
        result=sets.Result([1, 2], 256),
        adaptations=[sets.ADAPT_MANAGED],
        allocator="cudaMallocManaged (ttiom_golden.managed)",
        wall_seconds=12.34,
        peak_gpu_bytes=5,
        provenance={"deviations": []},
        cut={"from": 5000, "to": 4096},
        prompts_digest="abc",
    )

    cut = {"from": 5000, "to": 4096}
    assert m["prompt"] == {"name": "cs2", "n_tokens": 4096, "n_decode": 32, "logits_only": False, "cut": cut}
    assert m["points"] == sorted(plan.captured) and m["absent"] == plan.absent
    assert m["layers"] == list(range(args.n_layers)) and m["last_n"] == 256 and m["logits_rows"] == 256
    assert m["calls"] is None and m["deviations"] == [] and m["adaptations"] == [sets.ADAPT_MANAGED]
    assert (m["wall_seconds"], m["peak_gpu_bytes"], m["prompts_sha256"]) == (12.3, 5, "abc")
    assert {"max_seq_len", "allocator", "provenance", "set"} <= m.keys()
    json.dumps(m)


# Plan rules: a per-(phase, layer) selection with per-point rows (plan Decisions 2, 5)


def test_a_uniform_plan_selects_its_points_at_its_layers_with_last_n_and_top_points_at_top():
    plan = sets.Plan(frozenset({"in", "out", "router.scores", "logits", "ids"}), 2, layers=(1, 3), last_n=8)

    for phase in ("prefill", "decode"):
        assert plan.select(phase, 1) == plan.select(phase, 3) == {"in": 8, "out": 8}
        assert plan.select(phase, 0) == {}
        assert plan.select(phase, "top") == {"logits": 8, "ids": 8}
    assert sets.PLAN["s1"].select("prefill", 7) == dict.fromkeys(ALL - TOP - NO_SITE.keys())
    assert sets.LOGITS_ONLY.select("prefill", 0) == {} and sets.LOGITS_ONLY.select("prefill", "top") == {"logits": None}


def test_rules_merge_to_the_most_rows_per_point_and_respect_their_layers_and_phases():
    plan = sets.Plan.from_rules(
        4,
        [
            sets.Rule(frozenset({"in", "out"}), last_n=16),
            sets.Rule(frozenset({"in"}), layers=(2,), last_n=64, phases=("prefill",)),
            sets.Rule(frozenset({"out"}), layers=(2,), phases=("prefill",)),
            sets.Rule(frozenset({"logits"}), last_n=4),
            sets.Rule(frozenset({"ids"}), phases=("decode",)),
        ],
    )

    assert plan.select("prefill", 2) == {"in": 64, "out": None}
    assert plan.select("prefill", 3) == {"in": 16, "out": 16}
    assert plan.select("decode", 2) == {"in": 16, "out": 16}
    assert plan.select("prefill", "top") == {"logits": 4}
    assert plan.select("decode", "top") == {"logits": 4, "ids": None}
    assert plan.points == {"in", "out", "logits", "ids"} and plan.last_n is None and plan.layers is None


def test_a_rule_refuses_layers_for_top_points_and_unknown_phases():
    with pytest.raises(ValueError, match="top points"):
        sets.Rule(frozenset({"logits", "in"}), layers=(1,))
    with pytest.raises(ValueError, match="phase"):
        sets.Rule(frozenset({"in"}), phases=("prefil",))


def test_a_derived_point_is_captured_not_absent_and_only_routed_out_can_be_derived():
    plan = sets.Plan.from_rules(
        1, [sets.Rule(frozenset({"routed.out", "router.scores", "ffn.out"}))], derive={"routed.out"}
    )

    assert plan.captured == {"routed.out", "ffn.out"}
    assert plan.absent == {"router.scores": NO_SITE["router.scores"]}
    assert list(plan.derived) == ["routed.out"] and "ascending expert id" in plan.derived["routed.out"]
    assert plan.select("prefill", 0) == {"routed.out": None, "ffn.out": None}
    assert sets.PLAN["s1"].derived == {} and "routed.out" in sets.PLAN["s1"].absent
    with pytest.raises(ValueError, match="derive"):
        sets.Plan.from_rules(1, [sets.Rule(frozenset({"router.scores"}))], derive={"router.scores"})
    with pytest.raises(ValueError, match="derive"):
        sets.Plan.from_rules(1, [sets.Rule(frozenset({"ffn.out"}))], derive={"routed.out"})


def test_l1_inject_is_the_spec_table():
    plan = sets.PLAN["l1-inject"]
    every = {"routed.out", "router.picks", "router.weights", "attn.topk"}
    engram = {"in", "engram.in", "engram.hash", "engram.rows", "engram.kv", "engram.gate"}
    wide = ALL - TOP - {"attn.q", "attn.o", "attn.o_a", "routed.h", "routed.each"} - NO_SITE.keys() | {"routed.out"}
    core = CORE - TOP - NO_SITE.keys()

    assert (plan.prompt, plan.n_decode, plan.calls, plan.head_rows) == ("l1", 32, None, 64)
    assert set(plan.derived) == {"routed.out"}
    for layer in range(40):
        got = plan.select("prefill", layer)
        expected = dict.fromkeys(core, 1024) | dict.fromkeys(every)
        if layer in (1, 14):
            expected |= dict.fromkeys(engram)
        if layer in (2, 3, 8, 14, 20, 21, 24, 39):
            expected |= dict.fromkeys(wide)
        assert got == expected, layer
        assert plan.select("decode", layer) == dict.fromkeys(ALL - TOP - NO_SITE.keys() | {"routed.out"}), layer
    top = {"logits": 1024, "argmax": 1024, "final.x": 1024, "final.norm": 1024, "ids": None, "embed": None}
    assert plan.select("prefill", "top") == top
    assert plan.select("decode", "top") == dict.fromkeys(TOP)
    assert plan.absent == {n: NO_SITE[n] for n in sorted(NO_SITE.keys() - {"routed.out"})}


@pytest.fixture(scope="module")
def real_args():
    import os

    if not os.environ.get("TTIOM_CHECKPOINT_DIR"):
        pytest.skip("needs TTIOM_CHECKPOINT_DIR")
    from ttiom.ref.weights import config

    return config()


# du -sb of the captured sets without call records (GOLDEN-MODEL research/capture-log.md § Step 6). The estimate
# counts tensor bytes only (no headers, no ids.json), and indexer.score at every index source (captured: layer 20)
@pytest.mark.parametrize(
    ("name", "n_tokens", "size"),
    [
        ("s1", 16, 321_298_101),
        ("m1", 1200, 5_700_906_047),
        ("l1", 17000, 323_446_083),
        ("c1", 2000, 32_278_308_785),
        ("cs2", 15217, 1_364_778_921),
    ],
)
def test_the_size_estimate_is_within_one_percent_of_the_captured_sets(real_args, name, n_tokens, size):
    estimate = sets.estimate_bytes(sets.PLAN[name], real_args, n_tokens)

    assert 0.99 * size < estimate < 1.01 * size, estimate / size


def test_only_l1_inject_has_a_set_budget():
    assert {name: p.budget for name, p in sets.PLAN.items() if p.budget is not None} == {"l1-inject": 60 * 10**9}
    assert sets.LOGITS_ONLY.budget is None and sets.SMALL_PLAN.budget is None


def test_every_plan_set_is_estimated_within_its_budget_on_its_prompt(real_args):
    import os

    if not os.environ.get("TTIOM_DATA_DIR") or not (store.root_dir() / prompts.REL).exists():
        pytest.skip("needs TTIOM_DATA_DIR with model/prompts.json")
    entries = prompts.load()
    plans = sets.plans(entries, prompts.logits_only())

    for name, plan in plans.items():
        if plan.budget is not None:
            estimate = sets.estimate_bytes(plan, real_args, len(entries[plan.prompt or name]))
            assert 40e9 < estimate < plan.budget, name


def test_the_model_command_takes_set_names_and_refuses_an_unknown_one(root, monkeypatch, capsys):
    _prompts_json([*EPIC, *TEACHER], TEACHER)
    monkeypatch.setattr(cli, "_gpu", lambda managed: "test")

    assert cli.main(["model", "--prompts", "s1,l1-injected"]) == 1
    assert "unknown sets ['l1-injected']" in capsys.readouterr().err


def test_the_model_command_refuses_a_set_whose_prompt_is_missing(root, monkeypatch, capsys):
    _prompts_json([n for n in EPIC if n != "l1"])
    monkeypatch.setattr(cli, "_gpu", lambda managed: "test")

    assert cli.main(["model"]) == 1
    assert "no prompt for ['l1', 'l1-inject']" in capsys.readouterr().err


class _Built(Exception):
    pass


def _no_build(monkeypatch):
    monkeypatch.setattr(cli, "_gpu", lambda managed: "test")
    monkeypatch.setattr(store, "golden_tree_dirty", lambda: False)

    def built():
        raise _Built

    monkeypatch.setattr(cli, "_model_py", built)


def test_the_model_command_refuses_a_set_over_its_budget_before_it_builds_a_model(root, monkeypatch, capsys, real_args):
    _prompts_json([*EPIC, *TEACHER], TEACHER)
    _no_build(monkeypatch)
    tight = {n: dataclasses.replace(sets.PLAN[n], budget=10**6) for n in ("s1", "l1-inject")}
    monkeypatch.setattr(sets, "PLAN", sets.PLAN | tight)

    assert cli.main(["model", "--prompts", "s1,l1-inject"]) == 1
    err = capsys.readouterr().err
    assert "model/real/s1: estimated" in err and "model/real/l1-inject: estimated" in err
    assert err.count("over its budget of 0 GB") == 2 and "nothing captured" in err
    assert not (root / "model" / "real").exists()


def test_the_model_command_builds_a_set_without_a_budget_however_large(root, monkeypatch, real_args):
    # cs1: all points at 3,800 ids with call records, ~61·10^9 bytes estimated; it has no budget
    _prompts_json([*EPIC, *TEACHER], TEACHER)
    entries = json.loads(store.read_file(prompts.REL))
    entries["cs1"] |= {"ids": list(range(3800)), "n_tokens": 3800}
    store.write_file(prompts.REL, prompts.dumps(entries), force=True)
    _no_build(monkeypatch)

    assert sets.estimate_bytes(sets.PLAN["cs1"], real_args, 3800) > 60 * 10**9
    with pytest.raises(_Built):
        cli.main(["model", "--prompts", "cs1"])


def test_the_manifest_of_a_rule_plan_names_its_set_prompt_selection_and_derived_point():
    from ttiom_golden import stream

    plan = sets.PLAN["l1-inject"]
    select = {"prefill": {"L00": {"in": 15976, "routed.out": 0}, "top": {"logits": 15976}}, "decode": {}}
    m = sets.manifest(
        rel="model/real/l1-inject",
        name="l1",
        ids=list(range(17000)),
        plan=plan,
        args=stream.SMALL["engram"],
        result=sets.Result([1, 2], 1024, select),
        adaptations=[],
        allocator="cudaMallocManaged (ttiom_golden.managed)",
        wall_seconds=1.0,
        peak_gpu_bytes=5,
        provenance={},
    )

    assert m["set"] == "model/real/l1-inject" and m["prompt"]["name"] == "l1" and m["prompt"]["n_decode"] == 32
    assert m["select"] == select and m["derived"] == plan.derived and list(m["derived"]) == ["routed.out"]
    assert m["last_n"] is None and m["logits_rows"] == 1024 and m["points"] == sorted(plan.captured)
    assert "routed.out" in m["points"] and "routed.out" not in m["absent"] and m["absent"] == plan.absent
    json.dumps(m)
