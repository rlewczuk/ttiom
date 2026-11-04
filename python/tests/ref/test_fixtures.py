# SPDX-License-Identifier: Apache-2.0
"""The fixture registry on fake fixtures, in a temporary git repository with a fake checkpoint.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: ctest rounding_device (reads
$TTIOM_DATA_DIR/ref/rounding and the golden rounding set)."""

import dataclasses
import hashlib
import json
import re
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from ttiom import paths
from ttiom.ref import cli, dump, fixtures, rounding, upstream
from ttiom.ref.weights import CheckpointSource

from . import numpy_ref
from .conftest import CachedSource, scratch_checkpoint

pytestmark = pytest.mark.long

_REAL_PINS = dict(upstream.PINS)
_REAL_CHECKPOINT = paths.get("TTIOM_CHECKPOINT_DIR")

# --- the world: a temporary checkout, a fake checkpoint, a data directory and a fresh registry

_LOCK = """version = 1

[[package]]
name = "numpy"
version = "2.3.0"

[[package]]
name = "torch"
version = "{}"

[[package]]
name = "torch"
version = "2.15.0+cpu"
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@dataclasses.dataclass
class World:
    repo: Path
    checkpoint: Path
    data: Path
    builds: list[str]  # fixture names, in build order
    collects: list[str]  # the fixtures built so far, at each gc.collect()

    def write(self, rel: str, text: str, *, pin: bool = True) -> None:
        """Writes a checkpoint file and, with pin, updates its PINS entry."""
        path = self.checkpoint / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if pin:
            upstream.PINS[rel] = hashlib.sha256(text.encode()).hexdigest()

    def commit(self, rel: str, text: str) -> None:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-qm", rel)

    def fake(self, name, *, inputs=None, after=(), out=None, extra=None, fail=False):
        """Registers a fixture whose build records its name, checks that ctx.out is empty and writes inputs.json."""

        def build(ctx: fixtures.Context):
            self.builds.append(name)
            assert ctx.name == name and ctx.out.is_dir() and not any(ctx.out.iterdir())
            (ctx.out / "inputs.json").write_text(json.dumps(ctx.inputs))
            if fail:
                raise RuntimeError(f"{name} broke")
            return extra

        fixtures.register(name, build, inputs or (lambda: {"v": 1}), after=after, out=out)

    def out(self, name: str) -> Path:
        return self.data / "ref" / name

    def manifest(self, name: str) -> dict:
        return json.loads((self.out(name) / "manifest.json").read_text())


@pytest.fixture
def world(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "python" / "src" / "ttiom" / "ref").mkdir(parents=True)
    (repo / "python" / "src" / "ttiom" / "ref" / "a.py").write_text("A = 1\n")
    (repo / "python" / "uv.lock").write_text(_LOCK.format("2.15.0"))
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    monkeypatch.setattr(fixtures, "_REPO", repo)

    w = World(repo, tmp_path / "checkpoint", tmp_path / "data", [], [])
    # gc.collect() takes ~50 ms with torch loaded; the stub records it
    monkeypatch.setattr(fixtures, "gc", types.SimpleNamespace(collect=lambda: w.collects.append(list(w.builds))))
    monkeypatch.setattr(upstream, "PINS", {})
    w.write("inference/config.json", '{"n_layers": 2}\n')
    w.write("model.safetensors.index.json", '{"weight_map": {}}\n')
    w.write("inference/model.py", "# model\n")
    monkeypatch.setenv("TTIOM_DATA_DIR", str(w.data))
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(w.checkpoint))
    monkeypatch.setattr(fixtures, "REGISTRY", fixtures.Registry())
    monkeypatch.setattr(fixtures, "MODULES", ())
    return w


def _fixtures(capsys, *argv: str) -> tuple[int, str, str]:
    code = cli.main(["fixtures", *argv])
    out, err = capsys.readouterr()
    return code, out, err


def _status(err: str) -> dict[str, str]:
    """{name: built|skipped|failed} from the per-fixture stderr lines."""
    return dict(re.findall(r"^ttiom-ref fixtures: (\S+) (built|skipped|failed)\b", err, re.M))


# --- register


def test_a_duplicate_name_raises(world):
    world.fake("a")
    with pytest.raises(ValueError, match="'a'"):
        world.fake("a", out="other/a")


@pytest.mark.parametrize(
    "out", ["ref/a", "ref/a/", "ref", "ref/a/inner", "/abs", "ref/../x", "ref/a.tmp", "ref/a.old", "ref/a.tmp/x"]
)
def test_an_out_equal_to_or_nesting_another_or_its_tmp_or_old_or_outside_the_data_dir_raises(world, out):
    world.fake("a")
    with pytest.raises(ValueError):
        world.fake("b", out=out)


@pytest.mark.parametrize("out", ["ref/b.tmp", "ref/b.old", "ref/b.old/x"])
def test_an_out_that_is_a_later_fixtures_tmp_or_old_raises(world, out):
    world.fake("a", out=out)
    with pytest.raises(ValueError):
        world.fake("b")


def test_neighbouring_outs_are_allowed(world):
    world.fake("a")
    world.fake("ab", out="ref/ab")
    world.fake("c", out="c")
    world.fake("d", out="ref/a.tmpx")
    assert list(fixtures.REGISTRY.fixtures) == ["a", "ab", "c", "d"]


# --- build


def test_fixtures_build_in_after_order_with_ties_in_registration_order(world, capsys):
    world.fake("d")
    world.fake("c", after=("b",))
    world.fake("a")
    world.fake("b", after=("a",))
    code, _, err = _fixtures(capsys)
    assert code == 0, err
    assert world.builds == ["d", "a", "b", "c"]
    assert world.collects == [["d"], ["d", "a"], ["d", "a", "b"], ["d", "a", "b", "c"]]  # after each build
    assert _status(err) == dict.fromkeys("dcab", "built")


@pytest.mark.parametrize("after", [{"a": ("x",)}, {"a": ("b",), "b": ("a",)}, {"a": ("a",)}])
def test_an_unknown_after_or_a_cycle_raises(world, after):
    for name in ("a", "b"):
        world.fake(name, after=after.get(name, ()))
    with pytest.raises(ValueError):
        fixtures.REGISTRY.run()
    assert world.builds == []


def test_the_manifest_has_the_registry_fields_then_the_builds_own(world, capsys):
    world.fake("a", extra={"rounding": "official", "prompts": [{"name": "p"}]})
    code, _, err = _fixtures(capsys)
    assert code == 0, err
    m = world.manifest("a")
    assert list(m) == [
        "name",
        "inputs_hash",
        "checkpoint",
        "commit",
        "torch",
        "upstream",
        "cpu",
        "peak_rss_anon",
        "wall_s",
        "built_at",
        "rounding",
        "prompts",
    ]
    assert m["name"] == "a" and re.fullmatch(r"[0-9a-f]{64}", m["inputs_hash"])
    assert m["checkpoint"] == {
        "config_sha256": upstream.PINS["inference/config.json"],
        "index_sha256": upstream.PINS["model.safetensors.index.json"],
    }
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", m["commit"])
    assert m["torch"] == torch.__version__ and m["upstream"] == upstream.PINS
    assert m["cpu"]["model"] and m["cpu"]["capability"] == torch.backends.cpu.get_cpu_capability()
    assert m["peak_rss_anon"] > 0 and m["wall_s"] >= 0
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", m["built_at"])
    assert m["rounding"] == "official" and m["prompts"] == [{"name": "p"}]
    assert sorted(p.name for p in world.out("a").iterdir()) == ["inputs.json", "manifest.json"]


def test_the_manifest_commit_is_head_when_the_run_starts(world, capsys, monkeypatch):
    head = {"now": "c0ffee"}
    monkeypatch.setattr(dump, "commit", lambda: head["now"])

    def build(ctx):
        head["now"] = "moved"  # HEAD moves while a long build runs

    fixtures.register("a", build, lambda: {"v": 1})
    fixtures.register("b", build, lambda: {"v": 2})
    assert _fixtures(capsys)[0] == 0
    assert world.manifest("a")["commit"] == world.manifest("b")["commit"] == "c0ffee"


def test_extra_fields_may_not_replace_registry_fields(world, capsys):
    world.fake("a", extra={"commit": "x"})
    code, _, err = _fixtures(capsys)
    assert code == 1 and "commit" in err and not world.out("a").exists()


def test_a_build_replaces_the_old_directory_and_clears_leftovers(world, capsys):
    world.fake("a", out="sub/a")
    out = world.data / "sub" / "a"
    for d, f in [(out, "stale.txt"), (out.with_name("a.tmp"), "junk"), (out.with_name("a.old"), "junk")]:
        d.mkdir(parents=True)
        (d / f).write_text("x")
    code, _, err = _fixtures(capsys)
    assert code == 0, err
    assert sorted(p.name for p in out.iterdir()) == ["inputs.json", "manifest.json"]
    assert sorted(p.name for p in out.parent.iterdir()) == ["a"]


# --- the inputs hash


def _two(world, state):
    """a, and b after a, with inputs from state."""
    world.fake("a", inputs=lambda: {"ids": list(state["a"])})
    world.fake("b", inputs=lambda: {"ids": list(state["b"])}, after=("a",))


_CHANGES = {
    "a's inputs": (lambda world, state: state["a"].append(7), ["a", "b"]),
    "b's prompt ids": (lambda world, state: state["b"].append(7), ["b"]),
    "ref_tree": (lambda world, state: world.commit("python/src/ttiom/ref/a.py", "A = 22\n"), ["a", "b"]),
    "config.json": (lambda world, state: world.write("inference/config.json", '{"n_layers": 40}\n'), ["a", "b"]),
    "index": (
        lambda world, state: world.write("model.safetensors.index.json", '{"weight_map": {"x": 1}}\n'),
        ["a", "b"],
    ),
    "a pin": (lambda world, state: world.write("inference/model.py", "# model, changed\n"), ["a", "b"]),
    "locked torch": (lambda world, state: world.commit("python/uv.lock", _LOCK.format("2.16.0")), ["a", "b"]),
}


@pytest.mark.parametrize("change", _CHANGES)
def test_a_change_to_a_part_of_the_inputs_hash_rebuilds_the_fixture_and_its_dependents(world, capsys, change):
    state = {"a": [0, 1], "b": [0, 2]}
    _two(world, state)
    assert _fixtures(capsys)[0] == 0
    before = {n: world.manifest(n)["inputs_hash"] for n in "ab"}
    world.builds.clear()

    mutate, rebuilt = _CHANGES[change]
    mutate(world, state)
    code, _, err = _fixtures(capsys)
    assert code == 0, err
    assert world.builds == rebuilt
    assert _status(err) == {n: "built" if n in rebuilt else "skipped" for n in "ab"}
    for n in "ab":
        assert (world.manifest(n)["inputs_hash"] != before[n]) == (n in rebuilt)


def test_without_a_change_nothing_is_built(world, capsys):
    _two(world, {"a": [0], "b": [0]})
    assert _fixtures(capsys)[0] == 0
    manifests = {n: (world.out(n) / "manifest.json").read_bytes() for n in "ab"}
    world.builds.clear()
    code, _, err = _fixtures(capsys)
    assert code == 0 and world.builds == []
    assert _status(err) == {"a": "skipped", "b": "skipped"}
    assert {n: (world.out(n) / "manifest.json").read_bytes() for n in "ab"} == manifests


def test_the_hash_covers_the_name_out_and_every_field(world, capsys):
    world.fake("a")
    assert _fixtures(capsys)[0] == 0
    fields = {
        "name": "a",
        "out": "ref/a",
        "inputs": {"v": 1},
        "ref_tree": _git(world.repo, "rev-parse", "HEAD:python/src/ttiom/ref").strip(),
        "config_sha256": upstream.PINS["inference/config.json"],
        "index_sha256": upstream.PINS["model.safetensors.index.json"],
        "upstream": upstream.PINS,
        "torch": ["2.15.0", "2.15.0+cpu"],
        "after": {},
    }
    expected = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert world.manifest("a")["inputs_hash"] == expected
    assert json.loads((world.out("a") / "inputs.json").read_text()) == {"v": 1}


# --- ttiom-ref fixtures: failures and options


def _tree(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_a_failing_build_keeps_its_old_output_and_tmp_and_skips_its_dependents(world, capsys):
    state = {"fail": False, "v": 1}

    def a_build(ctx):
        world.builds.append("a")
        (ctx.out / "partial.txt").write_text("half")
        if state["fail"]:
            raise RuntimeError("a broke")

    fixtures.register("a", a_build, lambda: {"v": state["v"]})
    world.fake("b", after=("a",))
    world.fake("c", after=("b",))
    world.fake("d")
    assert _fixtures(capsys)[0] == 0
    old = _tree(world.out("a"))

    state.update(fail=True, v=2)
    world.builds.clear()
    code, _, err = _fixtures(capsys)
    assert code == 1
    assert world.builds == ["a"]  # b and c skipped; d up to date
    assert "RuntimeError: a broke" in err
    assert _status(err) == {"a": "failed", "b": "skipped", "c": "skipped", "d": "skipped"}
    assert "b skipped (after a failed)" in err and "c skipped (after b failed)" in err
    assert re.search(r"^ttiom-ref fixtures: failed: a; skipped: b, c$", err, re.M)
    assert _tree(world.out("a")) == old
    assert _tree(world.data / "ref" / "a.tmp") == {"partial.txt": b"half"}


def test_the_independent_fixtures_still_build_after_a_failure(world, capsys):
    world.fake("a", fail=True)
    world.fake("b", after=("a",))
    world.fake("c")
    code, _, err = _fixtures(capsys)
    assert code == 1 and world.builds == ["a", "c"]
    assert _status(err) == {"a": "failed", "b": "skipped", "c": "built"}
    assert not world.out("a").exists() and world.out("c").is_dir()


@pytest.mark.parametrize("change", ["modified", "untracked"])
def test_uncommitted_changes_under_ref_exit_2_and_build_nothing_but_list_works(world, capsys, change):
    world.fake("a")
    name = "a.py" if change == "modified" else "new.py"
    (world.repo / "python" / "src" / "ttiom" / "ref" / name).write_text("A = 2\n")
    code, _, err = _fixtures(capsys)
    assert code == 2 and world.builds == [] and not world.data.exists()
    assert f"python/src/ttiom/ref/{name}" in err
    code, out, _ = _fixtures(capsys, "--list")
    assert code == 0 and out == "a\tmissing\tref/a\n"


def test_changes_outside_ref_do_not_block_the_build(world, capsys):
    world.fake("a")
    (world.repo / "python" / "other.py").write_text("x = 1\n")
    assert _fixtures(capsys)[0] == 0 and world.builds == ["a"]


def test_list_prints_up_to_date_stale_and_missing(world, capsys):
    state = {"b": 1}
    world.fake("a")
    world.fake("b", inputs=lambda: {"v": state["b"]})
    world.fake("c", out="elsewhere/c")
    assert _fixtures(capsys, "--only", "a,b")[0] == 0
    state["b"] = 2
    world.builds.clear()
    code, out, _ = _fixtures(capsys, "--list")
    assert code == 0 and world.builds == []
    assert out.splitlines() == [
        "a\tup-to-date\tref/a",
        "b\tstale\tref/b",
        "c\tmissing\telsewhere/c",
    ]


def test_status_is_the_list_status_of_one_fixture(world, capsys):
    state = {"b": 1}
    world.fake("a")
    world.fake("b", inputs=lambda: {"v": state["b"]}, after=["a"])
    assert fixtures.REGISTRY.status("b") == "missing"
    assert _fixtures(capsys)[0] == 0
    assert fixtures.REGISTRY.status("b") == "up-to-date"
    state["b"] = 2
    assert fixtures.REGISTRY.status("b") == "stale"
    with pytest.raises(KeyError):
        fixtures.REGISTRY.status("nope")


def test_only_builds_the_named_fixtures_and_refuses_unknown_names(world, capsys):
    world.fake("a")
    world.fake("b")
    world.fake("c")
    code, _, err = _fixtures(capsys, "--only", "c,a")
    assert code == 0 and world.builds == ["a", "c"]
    code, _, err = _fixtures(capsys, "--only", "a,zz")
    assert code == 2 and "zz" in err and world.builds == ["a", "c"]


def test_only_fails_a_fixture_whose_after_fixture_is_not_up_to_date(world, capsys):
    world.fake("a")
    world.fake("b", after=("a",))
    code, _, err = _fixtures(capsys, "--only", "b")
    assert code == 1 and world.builds == []
    assert _status(err) == {"b": "failed"} and "after a" in err
    assert _fixtures(capsys, "--only", "a")[0] == 0
    assert _fixtures(capsys, "--only", "b")[0] == 0 and world.builds == ["a", "b"]


def test_force_rebuilds_up_to_date_fixtures(world, capsys):
    world.fake("a")
    world.fake("b")
    assert _fixtures(capsys)[0] == 0
    built_at = world.manifest("b")["built_at"]
    b_manifest = (world.out("b") / "manifest.json").read_bytes()
    world.builds.clear()
    code, _, err = _fixtures(capsys, "--force", "--only", "a")
    assert code == 0 and world.builds == ["a"] and _status(err) == {"a": "built"}
    assert (world.out("b") / "manifest.json").read_bytes() == b_manifest and world.manifest("b")["built_at"] == built_at


@pytest.mark.parametrize("name", ["TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR"])
@pytest.mark.parametrize("argv", [[], ["--list"]])
def test_an_unset_path_option_exits_2(world, capsys, monkeypatch, name, argv):
    world.fake("a")
    monkeypatch.delenv(name)
    code, _, err = _fixtures(capsys, *argv)
    assert code == 2 and name in err and world.builds == []


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
@pytest.mark.parametrize("argv", [[], ["--list"]])
def test_a_changed_upstream_file_exits_1_naming_it_and_builds_nothing(world, capsys, monkeypatch, tmp_path, argv):
    monkeypatch.setattr(upstream, "PINS", dict(_REAL_PINS))
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(_REAL_CHECKPOINT))
    (tmp_path / "scratch").mkdir()
    scratch_checkpoint(tmp_path / "scratch", monkeypatch, "inference/kernel.py", b"import", b"imporT")
    world.fake("a")
    code, out, err = _fixtures(capsys, *argv)
    assert code == 1 and out == "" and world.builds == [] and not world.data.exists()
    assert "inference/kernel.py" in err


def test_modules_are_imported_before_the_run(world, capsys, monkeypatch, tmp_path):
    (tmp_path / "late_fixtures.py").write_text(
        "from ttiom.ref import fixtures\n"
        "def build(ctx):\n"
        "    (ctx.out / 'x').write_text('x')\n"
        "fixtures.register('late', build, lambda: {})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(fixtures, "MODULES", ("late_fixtures",))
    code, _, err = _fixtures(capsys)
    assert code == 0 and _status(err) == {"late": "built"}


# --- REF's fixtures

# convert.py's FP4_TABLE (CK/inference/convert.py L13-15, MIT, sha256 03502834...), with entry 8 = -0.0: REF keeps
# the sign of zero, convert.py has +0 there.
_FP4_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64
)
_ROUNDING = {"fp8_e8m0": 32, "fp4_e8m0": 32, "fp4_e4m3": 16}


def _bits(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).numpy()


_ROUNDING_INPUTS = {"variants": list(_ROUNDING), "n_random": 4096, "n_extra": 1024, "seed": 0}


@pytest.mark.parametrize("extra", [False, True])
def test_rounding_holds_x_y_scale_and_code_of_each_variant(tmp_path, extra):
    assert not fixtures.build_rounding(fixtures.Context("rounding", tmp_path, _ROUNDING_INPUTS))
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"{n}_{b}{suffix}.safetensors" for n, b in _ROUNDING.items() for suffix in ("", "_extra")
    )
    for name, block in _ROUNDING.items():
        t, meta = dump.read(tmp_path / f"{name}_{block}{'_extra' if extra else ''}.safetensors")
        if extra:
            assert meta == {"variant": name, "block": str(block), "n_random": "1024", "seed": "0", "source": "extra"}
            x = rounding.extra_cases(name, 1024)
        else:
            assert meta == {"variant": name, "block": str(block), "n_random": "4096", "seed": "0"}
            x = rounding.cases(name, 4096)
        n = x.shape[0]
        assert n > 6  # the edge-case rows, then 8 random rows; or the zero row, then 3 x 2 random rows
        assert {k: (v.dtype, tuple(v.shape)) for k, v in t.items()} == {
            "x": (torch.bfloat16, (n, 512)),
            "y": (torch.bfloat16, (n, 512)),
            "scale": (torch.float32, (n, 512 // block)),
            "code": (torch.uint8, (n, 512)),
        }
        assert np.array_equal(_bits(t["x"]), _bits(x))
        code = t["code"].numpy()
        values = numpy_ref.e4m3(code) if name == "fp8_e8m0" else _FP4_TABLE[code]
        assert name == "fp8_e8m0" or code.max() < 16
        y = values * np.repeat(t["scale"].numpy().astype(np.float64), block, axis=-1)
        assert np.array_equal(_bits(torch.from_numpy(y).bfloat16()), _bits(t["y"]))


def test_two_rounding_builds_give_byte_identical_files(tmp_path):
    for out in ("a", "b"):
        (tmp_path / out).mkdir()
        assert not fixtures.build_rounding(fixtures.Context("rounding", tmp_path / out, _ROUNDING_INPUTS))
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "b").iterdir()) and len(names) == 6
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


def test_ref_registers_its_four_fixtures():
    # REF-ISTA's fixtures register too once ttiom.ref.ista_fixtures is imported
    own = {n: f.out for n, f in fixtures.REGISTRY.fixtures.items() if not f.out.startswith("ref/ista/")}
    assert own == {
        "fast": "ref/fast",
        "full": "ref/full",
        "long": "ref/long",
        "rounding": "ref/rounding",
    }
    assert fixtures.REGISTRY.fixtures["rounding"].inputs() == {
        "variants": ["fp8_e8m0", "fp4_e8m0", "fp4_e4m3"],
        "n_random": 2**20,
        "n_extra": 2**19,
        "seed": 0,
    }
    assert fixtures.REGISTRY.fixtures["rounding"].build is fixtures.build_rounding


_FAST = [0, 1, 2, 3, 14, 20, 21, 24, 39]


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_the_dump_fixtures_inputs_are_epic_fixtures_table():
    def prompt(name, layers, points, last_n=None):
        from ttiom.ref import prompts

        return {
            "name": name,
            "ids": prompts.ids(name),
            "points": points,
            "layers": layers,
            "top": True,
            "last_n": last_n,
        }

    every = list(range(40))
    expected = {
        "fast": [prompt("s1", _FAST, "all"), prompt("s2", _FAST, "all")],
        "full": [prompt("s1", every, "all"), prompt("s2", every, "all"), prompt("m1", every, "core")],
        "long": [prompt("l1", [20, 21, 22, 23, 24], ["core", "indexer.candidates"], last_n=32)],
    }
    for name, prompts_ in expected.items():
        f = fixtures.REGISTRY.fixtures[name]
        assert f.build is fixtures._dump_build and f.after == ()
        assert f.inputs() == {"prompts": prompts_, "n_decode": 4, "rounding": "official"}, name
    lengths = {p["name"]: len(p["ids"]) for ps in expected.values() for p in ps}
    assert {k: v for k, v in lengths.items() if k != "s1"} == {"s2": 200, "m1": 1200, "l1": 17000}


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_dump_build_writes_each_prompts_dumps_and_returns_the_manifest_fields(
    tmp_path, monkeypatch, at_tools_checkpoint
):
    source = CachedSource(CheckpointSource(at_tools_checkpoint))
    monkeypatch.setattr(fixtures, "CheckpointSource", lambda d: source if Path(d) == at_tools_checkpoint else None)
    ids = [0, 523, 9081, 33, 1200, 77, 4096, 12]
    p = {"name": "p", "ids": ids, "points": "core", "layers": [0, 1], "top": True, "last_n": None}
    inputs = {"prompts": [p], "n_decode": 1, "rounding": "official"}
    extra = fixtures._dump_build(fixtures.Context("tiny", tmp_path, inputs))
    assert extra == {
        "rounding": "official",
        "prompts": [
            {"name": "p", "n_tokens": 8, "n_decode": 1, "points": "core", "layers": [0, 1], "top": True, "last_n": None}
        ],
    }
    files = sorted(q.relative_to(tmp_path).as_posix() for q in tmp_path.rglob("*") if q.is_file())
    stems = ["L00", "L01", "top"]
    assert files == [
        *(f"p/decode/00/{s}.safetensors" for s in stems),
        "p/ids.json",
        *(f"p/prefill/{s}.safetensors" for s in stems),
    ]
    tensors, meta = dump.read(tmp_path / "p" / "prefill" / "L01.safetensors")
    assert meta["fixture"] == "tiny" and meta["prompt"] == "p" and meta["rounding"] == "official"
    assert set(tensors) == dump.POINT_SETS["core"] - {"engram.gate", "ids", "final.x", "final.norm", "logits", "argmax"}
    got = json.loads((tmp_path / "p" / "ids.json").read_text())
    assert got["prompt"] == ids and len(got["decode"]) == 2


# --- ttiom-ref run --dump


@pytest.mark.needs("TTIOM_CHECKPOINT_DIR")
def test_run_dump_writes_the_core_points_of_every_layer_and_the_printed_ids(
    tmp_path, monkeypatch, capsys, at_tools_checkpoint
):
    source = CachedSource(CheckpointSource(at_tools_checkpoint))
    monkeypatch.setattr(cli, "CheckpointSource", lambda d: source)
    f, d = tmp_path / "ids.json", tmp_path / "d"
    f.write_text(json.dumps([0, 523, 9081, 33, 1200, 77, 4096]))
    code = cli.main(["run", "--ids", str(f), "--decode", "2", "--dump", str(d), "--points", "core"])
    out, err = capsys.readouterr()
    assert code == 0, err
    printed = json.loads(out)
    assert json.loads((d / "ids.json").read_text()) == {"prompt": printed["prompt"], "decode": printed["decode"]}
    assert len(printed["decode"]) == 3
    stems = [f"L{layer:02d}" for layer in range(source.config().n_layers)] + ["top"]
    for phase in ("prefill", "decode/00", "decode/01"):
        assert sorted(p.stem for p in (d / phase).iterdir()) == stems
    names = set().union(*(dump.read(p)[0].keys() for p in d.rglob("*.safetensors")))
    assert names == dump.POINT_SETS["core"] - {"engram.gate"}  # the small checkpoint has no Engram


def test_points_without_dump_is_a_usage_error(capsys):
    assert cli.main(["run", "--ids", "x.json", "--points", "core"]) == 2
