# SPDX-License-Identifier: Apache-2.0
"""REF's dump files (the Epic's § Dumps): one safetensors file per (phase, step, layer) of a prompt, written from
hook values, and read back by the tests.

Layout under a prompt's directory: prefill/L{ll}.safetensors, prefill/top.safetensors,
decode/{kk}/L{ll}.safetensors, decode/{kk}/top.safetensors and ids.json.
"""

import dataclasses
import json
import subprocess
from collections.abc import Iterable
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

from ttiom import paths
from ttiom.ref import points as _points
from ttiom.ref.model import HookContext, Model, Rounding

POINT_SETS: dict[str, frozenset[str]] = {
    "all": frozenset(_points.POINTS),
    "core": frozenset(
        {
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
    ),
}

_PACKAGE_DIR = Path(__file__).resolve().parents[1]  # ttiom/; tests point it elsewhere


def point_names(points: str | Iterable[str]) -> frozenset[str]:
    """The point names of a set name, or of an iterable of set, point and group names. ValueError on unknown names."""
    if isinstance(points, str):
        points = [points]
    out: set[str] = set()
    for name in points:
        out |= POINT_SETS[name] if name in POINT_SETS else _points.expand([name])
    return frozenset(out)


# The roundings the CLI and the fixtures select by name.
ROUNDINGS: dict[str, Rounding] = {"official": Rounding.official(), "none": Rounding.none()}


def rounding_name(r: Rounding) -> str:
    """`official` (every field on), `none` (every field off), or the enabled fields joined by `+`, in field order."""
    on = [f.name for f in dataclasses.fields(r) if getattr(r, f.name)]
    if len(on) == len(dataclasses.fields(r)):
        return "official"
    return "+".join(on) or "none"


def commit() -> str:
    """HEAD of the checkout holding ttiom, with `-dirty` for uncommitted changes to tracked files; `unknown` outside
    git."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=_PACKAGE_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


def write(path: Path | str, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    """One safetensors file; creates the parent directories. The same tensors and metadata give the same bytes:
    safetensors writes __metadata__ in hash order, so the header is rewritten with the keys sorted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = save({k: v.contiguous() for k, v in tensors.items()}, metadata=metadata)
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + n])
    if "__metadata__" in header:
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    if len(text) > n:  # json escaped something differently from safetensors
        raise ValueError(f"{path}: the sorted header has {len(text)} bytes, safetensors' has {n}")
    with path.open("wb") as f:  # without copying the tensor bytes
        f.write(raw[:8])
        f.write(text.ljust(n))  # safetensors pads its header with spaces
        f.write(memoryview(raw)[8 + n :])


def read(path: Path | str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """({name: tensor}, metadata) of one safetensors file."""
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata() or {}


def positional(name: str) -> bool:
    """Whether the point's rows are the call's positions (T or Tp); the others (C, Ctot, window, r) are kept whole
    under last_n."""
    return _points.POINTS[name].shape[0] in ("T", "Tp")


class Writer:
    """A hook that buffers one model call's values per file and writes them on flush(); attached on construction.

    Callers call flush() after each model call and close() at the end. Decode steps are numbered 0, 1, ... in call
    order after each prefill. With last_n = N, prefill keeps the last N rows of the positional points.
    """

    def __init__(
        self,
        model: Model,
        out: Path | str,
        *,
        points: str | Iterable[str] = "all",
        layers: Iterable[int] | None = None,
        top: bool = True,
        last_n: int | None = None,
        fixture: str = "",
        prompt: str = "",
    ):
        if last_n is not None and last_n < 1:
            raise ValueError(f"last_n must be positive, not {last_n}")
        self.out, self._names = Path(out), point_names(points)
        self._layers = None if layers is None else frozenset(layers)
        self._top, self._last_n = top, last_n
        self._fixed = {"fixture": fixture, "prompt": prompt, "rounding": rounding_name(model.rounding)}
        self._fixed["commit"] = commit()  # once per Writer: git status takes ~10 ms
        self._buffer: dict[int | str, dict[str, torch.Tensor]] = {}
        self._call: dict[str, str] | None = None  # phase, step, start_pos, first_pos of the call being buffered
        self._step = 0
        # `ids` fires first in every call: it starts the call even when it is not written
        self._handle = model.add_hook(self._hook, self._names | {"ids"})

    def _start(self, ctx: HookContext, ids: torch.Tensor) -> None:
        if self._buffer:
            self._buffer.clear()
            raise RuntimeError("a model call started before flush() wrote the previous one; its values are dropped")
        if ctx.phase == "prefill":
            self._step = 0
            t = ids.size(1)
            first = t - min(self._last_n, t) if self._last_n is not None else ctx.start_pos
            self._call = {"phase": "prefill", "step": "", "start_pos": str(ctx.start_pos), "first_pos": str(first)}
        else:
            pos = str(ctx.start_pos)
            self._call = {"phase": "decode", "step": str(self._step), "start_pos": pos, "first_pos": pos}

    def _hook(self, ctx: HookContext, name: str, value: torch.Tensor) -> None:
        if value.size(0) != 1:
            raise ValueError(f"dumps need B = 1, but {name} has B = {value.size(0)}")
        if name == "ids":
            self._start(ctx, value)
        if name not in self._names:
            return
        if ctx.layer is None:
            if not self._top:
                return
            key: int | str = "top"
        else:
            if self._layers is not None and ctx.layer not in self._layers:
                return
            key = ctx.layer
        v = value.detach()[0]
        if ctx.phase == "prefill" and self._last_n is not None and positional(name):
            v = v[-self._last_n :]
        self._buffer.setdefault(key, {})[name] = v.clone()  # model code rounds some values in place later

    def flush(self) -> None:
        """Writes the buffered call's files; a decode call advances the step even when it wrote nothing."""
        call, self._call = self._call, None
        if call is None:
            return
        d = self.out / "prefill" if call["phase"] == "prefill" else self.out / "decode" / f"{int(call['step']):02d}"
        for key, tensors in self._buffer.items():
            stem = "top" if key == "top" else f"L{key:02d}"
            write(d / f"{stem}.safetensors", tensors, {**self._fixed, **call, "layer": str(key)})
        self._buffer.clear()
        if call["phase"] == "decode":
            self._step += 1

    def remove(self) -> None:
        """Detaches the hook without writing the buffered call."""
        self._handle.remove()
        self._buffer.clear()
        self._call = None

    def close(self) -> None:
        self.flush()
        self._handle.remove()


def dump_prompt(
    model: Model,
    ids: Iterable[int] | torch.Tensor,
    out: Path | str,
    *,
    n_decode: int = 4,
    points: str | Iterable[str] = "all",
    layers: Iterable[int] | None = None,
    top: bool = True,
    last_n: int | None = None,
    fixture: str = "",
    prompt: str = "",
) -> list[int]:
    """Prefills one prompt (B = 1), runs n_decode greedy decode steps, writes their dump files and ids.json under out,
    and returns the n_decode + 1 greedy ids."""
    ids = torch.as_tensor(ids, dtype=torch.int64)
    if ids.ndim == 1:
        ids = ids[None]
    if ids.ndim != 2 or ids.size(0) != 1:
        raise ValueError(f"dump_prompt takes one prompt, ids [T] or [1, T], not {tuple(ids.shape)}")
    out = Path(out)
    writer = Writer(model, out, points=points, layers=layers, top=top, last_n=last_n, fixture=fixture, prompt=prompt)
    try:
        model.reset()
        logits = model.prefill(ids, logits="all" if last_n is None else min(last_n, ids.size(1)))
        writer.flush()
        decoded = [int(logits[0, -1].argmax())]
        for _ in range(n_decode):
            logits = model.decode(torch.tensor([[decoded[-1]]]))
            writer.flush()
            decoded.append(int(logits[0, -1].argmax()))
    except BaseException:
        writer.remove()  # a failed call writes no partial files
        raise
    writer.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "ids.json").write_text(json.dumps({"prompt": ids[0].tolist(), "decode": decoded}) + "\n")
    return decoded


def _prompt_dir(fixture: str, prompt: str) -> Path:
    return paths.data_dir() / "ref" / fixture / prompt


def load(fixture: str, prompt: str, phase: str, layer: int | str, step: int | None = None) -> dict[str, torch.Tensor]:
    """The tensors of one dump file under $TTIOM_DATA_DIR/ref/<fixture>/<prompt>/; layer is an int or "top", and
    step is given exactly in decode."""
    if phase not in ("prefill", "decode"):
        raise ValueError(f'phase must be "prefill" or "decode", not {phase!r}')
    if (step is None) != (phase == "prefill"):
        raise ValueError(f"a {phase} file needs {'a' if phase == 'decode' else 'no'} step")
    d = _prompt_dir(fixture, prompt) / ("prefill" if phase == "prefill" else f"decode/{step:02d}")
    path = d / f"{'top' if layer == 'top' else f'L{layer:02d}'}.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"no dump file {path}")
    return read(path)[0]


def load_ids(fixture: str, prompt: str) -> dict:
    """That prompt's ids.json: {"prompt": [...], "decode": [...]}."""
    return json.loads((_prompt_dir(fixture, prompt) / "ids.json").read_text())
