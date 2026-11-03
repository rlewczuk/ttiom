# SPDX-License-Identifier: Apache-2.0
"""The fixture registry behind `ttiom-ref fixtures`: it rebuilds every registered fixture whose inputs hash changed,
into $TTIOM_DATA_DIR/<out>/ with a manifest.json.

Later Issues register their fixtures with register() in their own module and add the module to MODULES.
The tmp/rename scheme and the tree hash adapt tools/golden/src/ttiom_golden/store.py (write_set, golden_tree_dirty).
"""

import dataclasses
import datetime
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
import traceback
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath

import torch

from ttiom import paths
from ttiom.ref import dump, prompts, resources, rounding, upstream
from ttiom.ref.model import Model, Rounding
from ttiom.ref.weights import CheckpointSource, config

_REPO = Path(__file__).resolve().parents[4]  # the checkout holding ttiom; tests point it at a scratch repository
_REF = "python/src/ttiom/ref"
_PREFIX = "ttiom-ref fixtures:"

# Modules that `ttiom-ref fixtures` imports before it runs, so that their register() calls happen.
MODULES: tuple[str, ...] = ("ttiom.ref.ista_fixtures",)


@dataclasses.dataclass(frozen=True)
class Context:
    name: str
    out: Path  # an empty directory the build writes into
    inputs: dict  # the evaluated inputs()


Build = Callable[[Context], dict | None]


@dataclasses.dataclass(frozen=True)
class Fixture:
    name: str
    build: Build
    inputs: Callable[[], dict]
    after: tuple[str, ...]
    out: str  # relative to $TTIOM_DATA_DIR


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(_REPO), *args], check=True, capture_output=True, text=True).stdout


def ref_tree() -> str:
    """The git tree hash of python/src/ttiom/ref at HEAD."""
    return _git("rev-parse", f"HEAD:{_REF}").strip()


def ref_dirty() -> list[str]:
    """The `git status --porcelain` lines of python/src/ttiom/ref, untracked files included."""
    return _git("status", "--porcelain", "--", _REF).splitlines()


def locked_torch() -> list[str]:
    """The sorted versions of every torch package in python/uv.lock."""
    with open(_REPO / "python" / "uv.lock", "rb") as f:
        lock = tomllib.load(f)
    return sorted(p["version"] for p in lock.get("package", []) if p.get("name") == "torch")


def _cpu() -> dict[str, str]:
    model = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            model = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), model)
    except OSError:
        pass
    return {"model": model, "capability": torch.backends.cpu.get_cpu_capability()}


def _sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _claimed(out: PurePosixPath) -> tuple[PurePosixPath, ...]:
    """The directories a build of out writes or removes: out, out.tmp and out.old."""
    return out, out.with_name(out.name + ".tmp"), out.with_name(out.name + ".old")


def _checkpoint() -> dict[str, str]:
    root = paths.checkpoint_dir()
    return {
        "config_sha256": upstream.sha256(root / "inference" / "config.json"),
        "index_sha256": upstream.sha256(root / "model.safetensors.index.json"),
    }


class Registry:
    def __init__(self):
        self.fixtures: dict[str, Fixture] = {}

    def register(
        self, name: str, build: Build, inputs: Callable[[], dict], after: Iterable[str] = (), out: str | None = None
    ) -> None:
        """Registers a fixture; out is relative to $TTIOM_DATA_DIR (default ref/<name>). ValueError on a duplicate
        name, or an out that is not relative, or equals or nests another fixture's out, or its .tmp or .old."""
        if name in self.fixtures:
            raise ValueError(f"fixture {name!r} is registered twice")
        rel = PurePosixPath(out if out is not None else f"ref/{name}")
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"fixture {name!r}: out {str(rel)!r} must be a relative path inside $TTIOM_DATA_DIR")
        for other in self.fixtures.values():
            pairs = [(a, b) for a in _claimed(rel) for b in _claimed(PurePosixPath(other.out))]
            if any(a.is_relative_to(b) or b.is_relative_to(a) for a, b in pairs):
                raise ValueError(f"fixture {name!r}: out {str(rel)!r} overlaps {other.name!r}'s out {other.out!r}")
        self.fixtures[name] = Fixture(name, build, inputs, tuple(after), str(rel))

    def _order(self) -> list[Fixture]:
        """Every fixture after its `after` fixtures, ties in registration order. ValueError on an unknown name or a
        cycle."""
        for f in self.fixtures.values():
            unknown = [a for a in f.after if a not in self.fixtures]
            if unknown:
                raise ValueError(f"fixture {f.name!r}: unknown after {', '.join(unknown)}")
        done: dict[str, Fixture] = {}
        while len(done) < len(self.fixtures):
            ready = next(
                (f for f in self.fixtures.values() if f.name not in done and set(f.after) <= done.keys()), None
            )
            if ready is None:
                raise ValueError(f"the after lists form a cycle among {', '.join(self.fixtures.keys() - done.keys())}")
            done[ready.name] = ready
        return list(done.values())

    def run(self, only: Iterable[str] | None = None, force: bool = False, list_: bool = False) -> int:
        """Builds the selected fixtures (all by default) whose inputs hash changed, or every selected one with force;
        with list_, prints their status and builds nothing. Exit codes: 0, 1 a build failed, 2 an unknown name in
        only, or uncommitted changes under python/src/ttiom/ref. upstream.UpstreamMismatch when a pinned checkpoint
        file changed."""
        only = list(only) if only is not None else None
        unknown = [n for n in only or () if n not in self.fixtures]
        if unknown:
            print(
                f"{_PREFIX} error: unknown fixture {', '.join(unknown)}; known: {', '.join(self.fixtures)}",
                file=sys.stderr,
            )
            return 2
        order = self._order()
        upstream.verify(*upstream.PINS)  # before hashing: a changed upstream file stops the build
        hashes, inputs = self._hashes(order)
        selected = [f for f in order if only is None or f.name in only]

        if list_:
            for f in selected:
                print(f"{f.name}\t{self._status(f, hashes[f.name])}\t{f.out}")
            return 0
        dirty = ref_dirty()
        if dirty:
            print(f"{_PREFIX} error: uncommitted changes under {_REF}; build from a commit:", file=sys.stderr)
            print("\n".join(f"  {line}" for line in dirty), file=sys.stderr)
            return 2

        commit = dump.commit()  # with ref_tree, at the start: HEAD may move during a build that lasts hours
        failed: list[str] = []
        skipped: list[str] = []
        for f in selected:
            broken = [a for a in f.after if a in failed or a in skipped]
            if broken:
                print(f"{_PREFIX} {f.name} skipped (after {broken[0]} failed)", file=sys.stderr)
                skipped.append(f.name)
                continue
            stale = [a for a in f.after if self._status(self.fixtures[a], hashes[a]) != "up-to-date"]
            if stale:
                print(f"{_PREFIX} {f.name} failed: after {', '.join(stale)}, which is not up to date", file=sys.stderr)
                failed.append(f.name)
                continue
            if not force and self._status(f, hashes[f.name]) == "up-to-date":
                print(f"{_PREFIX} {f.name} skipped: up to date", file=sys.stderr)
                continue
            if not self._build(f, hashes[f.name], inputs[f.name], commit):
                failed.append(f.name)
        if failed or skipped:
            print(f"{_PREFIX} failed: {', '.join(failed)}; skipped: {', '.join(skipped) or '-'}", file=sys.stderr)
            return 1
        return 0

    def status(self, name: str) -> str:
        """up-to-date, stale or missing, as --list prints it; evaluates every fixture's inputs. KeyError for an
        unknown name."""
        f = self.fixtures[name]
        hashes, _ = self._hashes(self._order())
        return self._status(f, hashes[name])

    def _dir(self, f: Fixture) -> Path:
        return paths.data_dir() / f.out

    def _hashes(self, order: list[Fixture]) -> tuple[dict[str, str], dict[str, dict]]:
        """Each fixture's inputs hash and evaluated inputs()."""
        common = {
            "ref_tree": ref_tree(),
            **_checkpoint(),
            "upstream": dict(upstream.PINS),
            "torch": locked_torch(),
        }
        hashes: dict[str, str] = {}
        inputs: dict[str, dict] = {}
        for f in order:
            inputs[f.name] = f.inputs()
            fields = {
                "name": f.name,
                "out": f.out,
                "inputs": inputs[f.name],
                **common,
                "after": {a: hashes[a] for a in f.after},
            }
            hashes[f.name] = _sha256_json(fields)
        return hashes, inputs

    def _status(self, f: Fixture, inputs_hash: str) -> str:
        try:
            manifest = json.loads((self._dir(f) / "manifest.json").read_text())
        except FileNotFoundError:
            return "missing"
        except (OSError, ValueError):
            return "stale"
        return "up-to-date" if isinstance(manifest, dict) and manifest.get("inputs_hash") == inputs_hash else "stale"

    def _build(self, f: Fixture, inputs_hash: str, inputs: dict, commit: str) -> bool:
        """Builds f into <out>.tmp/ and renames it over <out>/; on failure prints the traceback, keeps <out>.tmp/ and
        leaves <out>/ untouched."""
        final = self._dir(f)
        tmp, old = final.with_name(final.name + ".tmp"), final.with_name(final.name + ".old")
        for leftover in (tmp, old):
            if leftover.exists():
                shutil.rmtree(leftover)
        tmp.mkdir(parents=True)
        usage = None
        try:
            ctx = Context(f.name, tmp, inputs)
            with resources.sample() as usage:
                extra = f.build(ctx) or {}
            manifest = {
                "name": f.name,
                "inputs_hash": inputs_hash,
                "checkpoint": _checkpoint(),
                "commit": commit,
                "torch": torch.__version__,
                "upstream": dict(upstream.PINS),
                "cpu": _cpu(),
                "peak_rss_anon": usage.peak_rss_anon,
                "wall_s": round(usage.wall_s, 1),
                "built_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            }
            clash = manifest.keys() & extra.keys()
            if clash:
                raise ValueError(f"the build returned manifest fields of the registry: {', '.join(sorted(clash))}")
            (tmp / "manifest.json").write_text(json.dumps({**manifest, **extra}, indent=2) + "\n")
        except Exception:
            traceback.print_exc()
            summary = f": {usage.summary()}" if usage is not None else ""
            print(f"{_PREFIX} {f.name} failed{summary}; its output stays in {tmp}", file=sys.stderr)
            return False
        finally:
            gc.collect()  # the build's model is gone before the next build starts
        if final.exists():
            os.rename(final, old)  # os.rename cannot replace a non-empty directory
        os.rename(tmp, final)
        if old.exists():
            shutil.rmtree(old)
        print(f"{_PREFIX} {f.name} built: {usage.summary()}", file=sys.stderr)
        return True


REGISTRY = Registry()


def register(
    name: str, build: Build, inputs: Callable[[], dict], after: Iterable[str] = (), out: str | None = None
) -> None:
    """Registers a fixture with REGISTRY (Registry.register); REGISTRY is looked up at call time."""
    REGISTRY.register(name, build, inputs, after=after, out=out)


# REF's fixtures (the Epic's § Fixtures)


def _dump_build(ctx: Context) -> dict:
    """fast, full and long: one Model, then dump_prompt per prompt of ctx.inputs into <out>/<prompt>/."""
    model = Model(CheckpointSource(paths.checkpoint_dir()), rounding=Rounding.official())
    n_decode, done = ctx.inputs["n_decode"], []
    for p in ctx.inputs["prompts"]:
        dump.dump_prompt(
            model,
            p["ids"],
            ctx.out / p["name"],
            n_decode=n_decode,
            points=p["points"],
            layers=p["layers"],
            top=p["top"],
            last_n=p["last_n"],
            fixture=ctx.name,
            prompt=p["name"],
        )
        done.append({"name": p["name"], "n_tokens": len(p["ids"]), "n_decode": n_decode})
        done[-1].update({k: p[k] for k in ("points", "layers", "top", "last_n")})
    return {"rounding": dump.rounding_name(model.rounding), "prompts": done}


def _prompt(name: str, layers: list[int], points: str | list[str], last_n: int | None = None) -> dict:
    return {"name": name, "ids": prompts.ids(name), "points": points, "layers": layers, "top": True, "last_n": last_n}


def _dump_inputs(prompt_runs: Callable[[], list[dict]]) -> Callable[[], dict]:
    return lambda: {"prompts": prompt_runs(), "n_decode": 4, "rounding": dump.rounding_name(Rounding.official())}


_FAST_LAYERS = [0, 1, 2, 3, 14, 20, 21, 24, 39]


def _full() -> list[dict]:
    every = list(range(config().n_layers))
    return [_prompt("s1", every, "all"), _prompt("s2", every, "all"), _prompt("m1", every, "core")]


register("fast", _dump_build, _dump_inputs(lambda: [_prompt(n, _FAST_LAYERS, "all") for n in ("s1", "s2")]))
register("full", _dump_build, _dump_inputs(_full))
register(
    "long",
    _dump_build,
    _dump_inputs(lambda: [_prompt("l1", list(range(20, 25)), ["core", "indexer.candidates"], last_n=32)]),
)


def build_rounding(ctx: Context) -> None:
    """rounding: per variant, KERNELS's cases and their rounding as <variant>_<block>.safetensors, and ROUNDING's
    extra cases as <variant>_<block>_extra.safetensors, each with x, y, scale and code."""
    seed = ctx.inputs["seed"]
    for name in ctx.inputs["variants"]:
        for cases, n_random, suffix, more in (
            (rounding.cases, ctx.inputs["n_random"], "", {}),
            (rounding.extra_cases, ctx.inputs["n_extra"], "_extra", {"source": "extra"}),
        ):
            x = cases(name, n_random, seed)
            y, scale, code = getattr(rounding, name)(x)
            block = x.shape[-1] // scale.shape[-1]
            metadata = {"variant": name, "block": str(block), "n_random": str(n_random), "seed": str(seed), **more}
            tensors = {"x": x, "y": y, "scale": scale, "code": code}
            dump.write(ctx.out / f"{name}_{block}{suffix}.safetensors", tensors, metadata)


register(
    "rounding",
    build_rounding,
    lambda: {"variants": ["fp8_e8m0", "fp4_e8m0", "fp4_e4m3"], "n_random": 2**20, "n_extra": 2**19, "seed": 0},
)
