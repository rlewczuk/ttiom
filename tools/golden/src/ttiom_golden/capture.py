# SPDX-License-Identifier: Apache-2.0
"""Dump points and kernel-call records from DeepSeek's model.py (GOLDEN-MODEL spec § Capture).

The sites are PORT-CHECKS's: `Capture` subclasses ttiom.ref.testing.Recorder, which owns every module hook and
function wrapper of testing.SITES, and only replaces `put`. Points without a site are testing.NO_SITE.
Files follow the REF dump layout (DUMP § Writer): prefill/L{ll}.safetensors, prefill/top.safetensors,
decode/{kk}/..., with DUMP's nine metadata keys; the sink adds source=golden.
"""

import contextlib
import functools
import inspect
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from ttiom import paths
from ttiom.ref import points as _points
from ttiom.ref.testing import NO_SITE, SITES, Recorder

# sink(relpath under the prompt's directory, tensors, metadata)
Sink = Callable[[str, dict[str, torch.Tensor], dict[str, str]], None]


def check_kernel():
    """Raises unless model.py's `kernel` is $TTIOM_CHECKPOINT_DIR/inference/kernel.py: REF's CPU shim must never
    reach a capture."""
    kernel = sys.modules.get("kernel")
    path = getattr(kernel, "__file__", None)
    inference = (paths.checkpoint_dir() / "inference").resolve()
    if path is None or Path(path).resolve() != inference / "kernel.py":
        raise RuntimeError(f"model.py runs with the kernel module {path}, not {inference / 'kernel.py'}")


def _positional(name: str) -> bool:
    return _points.POINTS[name].shape[0] in ("T", "Tp")


def _call_dir(phase: str, step: int | None) -> str:
    return "prefill" if phase == "prefill" else f"decode/{step:02d}"


class Capture(Recorder):
    """Records `points` of every model call (a prefill, then decode steps 0, 1, ...) at the layers `layers` (None:
    all) and hands each layer's file to `sink` when its Block returns, and the top file when the head returns.

    Values drop B (B = 1), keep their dtype and are checked against ttiom.ref.points; with last_n = N, the prefill
    keeps the last N rows of the positional points (DUMP § Writer). Metadata: `fixed` (fixture, prompt, rounding,
    commit) plus phase, step, start_pos, first_pos and layer. Call model(ids, start_pos) inside `wrapped(model_py)`.
    """

    def __init__(
        self,
        model,
        args,
        *,
        points: Iterable[str],
        sink: Sink,
        fixed: dict[str, str],
        layers: Iterable[int] | None = None,
        last_n: int | None = None,
        allow_shim: bool = False,
    ):
        if not allow_shim:
            check_kernel()
        names = frozenset(points)
        for name in sorted(names - SITES.keys()):
            raise ValueError(f"{name}: " + (f"no model.py site: {NO_SITE[name]}" if name in NO_SITE else "unknown"))
        if last_n is not None and last_n < 1:
            raise ValueError(f"last_n must be positive, not {last_n}")
        self.sink, self.fixed = sink, dict(fixed)
        self.layers = None if layers is None else frozenset(layers)
        self.last_n = last_n
        self.phase: str | None = None
        self.step: int | None = None
        self._next_step = 0
        self._rows = 0  # T of the call's positional points as written
        self._call_meta: dict[str, str] = {}
        self._buffer: dict[int | str, dict[str, torch.Tensor]] = {}
        super().__init__(model, args, names)
        for block in model.layers:
            block.register_forward_hook(lambda m, a, out, layer=block.layer_id: self._flush(layer))
        model.head.register_forward_hook(lambda m, a, out: self._flush("top"))

    def _call(self, module, args):
        ids, start_pos = args[0], args[1] if len(args) > 1 else 0
        if self._buffer:
            raise RuntimeError(f"a call started with unwritten values of {sorted(self._buffer, key=str)}")
        t = ids.size(1)
        if start_pos == 0:
            self.phase, self.step, self._next_step = "prefill", None, 0
            self._rows = t if self.last_n is None else min(self.last_n, t)
            first = t - self._rows
        else:
            self.phase, self.step = "decode", self._next_step
            self._next_step += 1
            self._rows, first = t, start_pos
        step = "" if self.step is None else str(self.step)
        self._call_meta = {"phase": self.phase, "step": step, "start_pos": str(start_pos), "first_pos": str(first)}
        super()._call(module, args)

    def put(self, name: str, value: torch.Tensor, top: bool = False) -> None:
        if name not in self.names:
            return
        layer = None if top else self.layer
        if layer is not None and self.layers is not None and layer not in self.layers:
            return
        if value.size(0) != 1:
            raise ValueError(f"captures need B = 1, but {name} has B = {value.size(0)}")
        v = value.detach()[0]
        if self.phase == "prefill" and self.last_n is not None and _positional(name):
            v = v[-self.last_n :]
        v = v.to("cpu", copy=True)
        self._check(name, v, layer)
        self._buffer.setdefault("top" if layer is None else layer, {})[name] = v

    def _check(self, name: str, v: torch.Tensor, layer: int | None):
        point = _points.POINTS[name]
        sizes = {d: n for d, n in zip(point.shape, v.shape, strict=False) if d in ("Tp", "C", "Ctot", "WK")}
        expected = _points.shape(name, self.args, layer, **({"T": self._rows} | sizes))
        if v.dtype != point.dtype or tuple(v.shape) != expected:
            raise AssertionError(
                f"{name} at layer {layer}: {v.dtype} {tuple(v.shape)}, ttiom.ref.points says {point.dtype} {expected}"
            )

    def _flush(self, key: int | str):
        tensors = self._buffer.pop(key, None)
        if not tensors:
            return
        stem = "top" if key == "top" else f"L{key:02d}"
        meta = {**self.fixed, **self._call_meta, "layer": str(key)}
        self.sink(f"{_call_dir(self.phase, self.step)}/{stem}.safetensors", tensors, meta)


class CallRecorder:
    """Records the inputs and outputs of every `kernel` call model.py makes in `layers`, in the calls `steps` (None:
    every call; otherwise "prefill" and decode step numbers), as calls/<prefill | decode/{kk}>/L{ll}/NNNN-<kernel>.

    Weight operands (any model parameter) are recorded by checkpoint name in the `weights` metadata, not copied. An
    in-place call records its tensor as before.<arg> and after.<arg>; other outputs are out, or out.0, out.1, ...
    Enter `wrapped(model_py)` before the Capture's, so its wrappers sit inside the Capture's."""

    KERNELS = ("act_quant", "fp4_act_quant", "fp8_gemm", "fp4_gemm", "sparse_attn", "hc_split_sinkhorn")

    def __init__(self, capture: Capture, model, *, layers: Iterable[int], steps: Iterable | None, sink: Sink):
        self.capture, self.sink = capture, sink
        self.layers = frozenset(layers)
        self.steps = None if steps is None else frozenset(steps)
        self.weights = {id(p): name for name, p in model.named_parameters()}
        self._stack: list[str] = []
        self._counts: dict[int, int] = {}
        model.register_forward_pre_hook(lambda m, a: self._counts.clear())
        for name, module in model.named_modules():
            if name.startswith("layers."):
                module.register_forward_pre_hook(lambda m, a, name=name: self._stack.append(name))
                module.register_forward_hook(self._pop)

    def _pop(self, module, args, out) -> None:  # None: a forward hook's result would replace the output
        self._stack.pop()

    def _layer(self) -> int | None:
        """The layer of the innermost running module of model.layers, None outside them."""
        if not self._stack:
            return None
        layer = int(self._stack[0].split(".")[1])
        c = self.capture
        wanted = self.steps is None or (c.phase == "prefill" and "prefill" in self.steps) or (c.step in self.steps)
        return layer if wanted and layer in self.layers else None

    @contextlib.contextmanager
    def wrapped(self, model_py):
        originals = {name: getattr(model_py, name) for name in self.KERNELS}
        for name, fn in originals.items():
            setattr(model_py, name, self._wrap(name, fn))
        try:
            yield
        finally:
            for name, fn in originals.items():
                setattr(model_py, name, fn)

    def _wrap(self, kernel: str, fn):
        signature = inspect.signature(fn)

        @functools.wraps(fn)  # the Capture's wrappers bind arguments through the signature
        def call(*args, **kwargs):
            layer = self._layer()
            if layer is None:
                return fn(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            inplace = bool(bound.arguments.get("inplace", False))
            tensors, weights, plain = {}, {}, {}
            for key, value in bound.arguments.items():
                if isinstance(value, torch.Tensor):
                    if id(value) in self.weights:
                        weights[key] = self.weights[id(value)]
                    else:
                        tensors[f"before.{key}" if inplace and key == "x" else key] = value.to("cpu", copy=True)
                else:
                    plain[key] = value if isinstance(value, int | float | str | bool | None) else str(value)
            out = fn(*args, **kwargs)
            if inplace:
                tensors["after.x"] = bound.arguments["x"].to("cpu", copy=True)
            elif isinstance(out, torch.Tensor):
                tensors["out"] = out.to("cpu", copy=True)
            else:
                tensors |= {f"out.{i}": o.to("cpu", copy=True) for i, o in enumerate(out)}
            n = self._counts.get(layer, 0)
            self._counts[layer] = n + 1
            c = self.capture
            meta = {**c.fixed, **c._call_meta, "first_pos": c._call_meta["start_pos"], "layer": str(layer)}
            meta |= {
                "kernel": kernel,
                "call": f"{n:04d}",
                "module": self._stack[-1],
                "args": json.dumps(plain),
                "weights": json.dumps(weights),
            }
            self.sink(f"calls/{_call_dir(c.phase, c.step)}/L{layer:02d}/{n:04d}-{kernel}.safetensors", tensors, meta)
            return out

        return call
