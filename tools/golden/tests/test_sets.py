# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from ttiom_golden import cli, prompts, sets, store

from ttiom.ref.dump import POINT_SETS  # isort: skip  (python/src: ttiom_golden puts it on sys.path)
from ttiom.ref.testing import NO_SITE  # isort: skip

ALL, CORE = POINT_SETS["all"], POINT_SETS["core"]
TEACHER = ["teacher-code", "teacher-docs", "teacher-english", "teacher-multilingual", "teacher-agent"]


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

    assert {name: (p.points, p.n_decode, p.last_n, p.calls) for name, p in sets.PLAN.items()} == expected
    assert all(p.layers is None and not p.logits_only for p in sets.PLAN.values())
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
    _prompts_json([*sets.PLAN, *TEACHER], TEACHER)

    plans = sets.plans(prompts.load(), prompts.logits_only())

    assert list(plans) == [*sets.PLAN, *TEACHER]
    assert all(plans[t] == sets.LOGITS_ONLY for t in TEACHER)
    assert all(plans[n] == sets.PLAN[n] for n in sets.PLAN)


@pytest.mark.parametrize(
    ("names", "flagged", "message"),
    [
        ([*sets.PLAN, "teacher-code"], (), r"no plan for \['teacher-code'\]"),
        ([n for n in sets.PLAN if n != "cs2"], (), r"no prompt for \['cs2'\]"),
        ([*sets.PLAN], ("s1",), "in PLAN and flagged logits_only in prompts.json: s1"),
    ],
)
def test_plans_refuse_a_prompt_without_a_plan_a_plan_without_a_prompt_or_both(root, names, flagged, message):
    _prompts_json(names, flagged)

    with pytest.raises(sets.PlanError, match=message):
        sets.plans(prompts.load(), prompts.logits_only())


def test_the_model_command_refuses_a_prompts_json_that_plan_does_not_cover(root, monkeypatch, capsys):
    _prompts_json([*sets.PLAN, "teacher-new"])
    monkeypatch.setattr(cli, "_gpu", lambda managed: "test")

    assert cli.main(["model"]) == 1
    assert "no plan for ['teacher-new']" in capsys.readouterr().err


def test_the_model_and_small_commands_refuse_a_dirty_tools_golden(root, monkeypatch, capsys):
    _prompts_json([*sets.PLAN, *TEACHER], TEACHER)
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
