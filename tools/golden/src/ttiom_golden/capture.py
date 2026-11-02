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


def routed_out(each: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
    """The derived point routed.out, f32 [..., dim], from routed.each [..., k, dim] (pick order) and router.picks
    [..., k]: MoE.forward's sum (model.py L896-901), y = +0, then y[idx] += each expert's output in ascending expert
    id; the same IEEE f32 adds on any device."""
    order = picks.argsort(dim=-1)
    each = each.gather(-2, order.unsqueeze(-1).expand_as(each))
    out = torch.zeros(*each.shape[:-2], each.size(-1), dtype=torch.float32, device=each.device)
    for j in range(each.size(-2)):
        out += each[..., j, :]
    return out


def check_routed_out(routed: torch.Tensor, shared: torch.Tensor, ffn: torch.Tensor, where: str):
    """AssertionError unless bf16(routed.out + shared.out) is ffn.out bitwise (MoE.forward L905-906) on the last
    rows all three hold."""
    n = min(routed.size(0), shared.size(0), ffn.size(0))
    got = (routed[-n:] + shared[-n:]).to(ffn.dtype)
    differ = int((got.view(torch.int16) != ffn[-n:].view(torch.int16)).sum())
    if differ:
        raise AssertionError(f"bf16(routed.out + shared.out) != ffn.out at {where}: {differ} of {got.numel()} differ")


PHASES = ("prefill", "decode")
# the NO_SITE points a plan may derive from captured ones, and how
DERIVATIONS = {
    "routed.out": "the fp32 sum of routed.each (pick order) in ascending expert id of router.picks, from +0: "
    "MoE.forward's y[idx] += expert(...) (model.py L896-901), the same IEEE adds",
}
DERIVED = frozenset(DERIVATIONS)


class Capture(Recorder):
    """Records the points `select(phase, layer or "top")` gives of every model call (a prefill, then decode steps 0,
    1, ...) and hands each layer's file to `sink` when its Block returns, and the top file when the head returns.

    select gives {point: rows}: the prefill keeps the last `rows` rows of a positional point, all when None (DUMP §
    Writer); C, Ctot, window and state points stay whole. routed.out is derived from routed.each (`routed_out`) and
    checked against shared.out and ffn.out in each file that holds all three. Values drop B (B = 1), keep their dtype
    and are checked against ttiom.ref.points. Metadata: `fixed` (fixture, prompt, rounding, commit) plus phase, step,
    start_pos, layer, and first_pos, the first row of the file's positional points; a point starting later adds
    first_pos.<point>. `selected` lists each file's points with their first rows (None: not positional), for the
    prefill and decode step 0; later steps must hold the same. Call model(ids, start_pos) inside `wrapped(model_py)`.
    """

    def __init__(
        self,
        model,
        args,
        *,
        select: Callable[[str, int | str], dict[str, int | None]],
        sink: Sink,
        fixed: dict[str, str],
        allow_shim: bool = False,
    ):
        if not allow_shim:
            check_kernel()
        names: set[str] = set()
        for phase in PHASES:
            for key in [*range(args.n_layers), "top"]:
                names |= select(phase, key).keys()
        for name in sorted(names - SITES.keys() - DERIVED):
            raise ValueError(f"{name}: " + (f"no model.py site: {NO_SITE[name]}" if name in NO_SITE else "unknown"))
        if "routed.out" in names:
            names.add("routed.each")
        self.select, self.sink, self.fixed = select, sink, dict(fixed)
        self.phase: str | None = None
        self.step: int | None = None
        self.selected: dict[str, dict[str, dict[str, int | None]]] = {}
        self._next_step = 0
        self._t = 0  # the call's positions
        self._selection: dict[int | str, dict[str, int | None]] = {}
        self._call_meta: dict[str, str] = {}
        self._buffer: dict[int | str, dict[str, torch.Tensor]] = {}
        super().__init__(model, args, frozenset(names))
        for block in model.layers:
            block.register_forward_hook(lambda m, a, out, layer=block.layer_id: self._flush(layer))
        model.head.register_forward_hook(lambda m, a, out: self._flush("top"))

    def _call(self, module, args):
        ids, start_pos = args[0], args[1] if len(args) > 1 else 0
        if self._buffer:
            raise RuntimeError(f"a call started with unwritten values of {sorted(self._buffer, key=str)}")
        if start_pos == 0:
            self.phase, self.step, self._next_step = "prefill", None, 0
        else:
            self.phase, self.step = "decode", self._next_step
            self._next_step += 1
        self._t = ids.size(1)
        self._selection = {}
        step = "" if self.step is None else str(self.step)
        self._call_meta = {"phase": self.phase, "step": step, "start_pos": str(start_pos)}
        super()._call(module, args)

    def _selected(self, key: int | str) -> dict[str, int | None]:
        if key not in self._selection:
            self._selection[key] = self.select(self.phase, key)
        return self._selection[key]

    def put(self, name: str, value: torch.Tensor, top: bool = False) -> None:
        layer = None if top else self.layer
        selected = self._selected("top" if layer is None else layer)
        derive = name == "routed.each" and "routed.out" in selected
        if name not in selected and not derive:
            return
        if value.size(0) != 1:
            raise ValueError(f"captures need B = 1, but {name} has B = {value.size(0)}")
        v = value.detach()[0]
        if derive:
            self._keep("routed.out", routed_out(v, self.picks.view(*self.bt, -1)[0]), selected["routed.out"], layer)
        if name in selected:
            self._keep(name, v, selected[name], layer)

    def _keep(self, name: str, v: torch.Tensor, rows: int | None, layer: int | None):
        if self.phase == "prefill" and rows is not None and _positional(name):
            v = v[-rows:]
        v = v.to("cpu", copy=True)
        self._check(name, v, layer, rows)
        self._buffer.setdefault("top" if layer is None else layer, {})[name] = v

    def _check(self, name: str, v: torch.Tensor, layer: int | None, rows: int | None):
        point = _points.POINTS[name]
        t = self._t if self.phase == "decode" or rows is None else min(rows, self._t)
        sizes = {d: n for d, n in zip(point.shape, v.shape, strict=False) if d in ("Tp", "C", "Ctot", "WK")}
        expected = _points.shape(name, self.args, layer, **({"T": t} | sizes))
        if v.dtype != point.dtype or tuple(v.shape) != expected:
            raise AssertionError(
                f"{name} at layer {layer}: {v.dtype} {tuple(v.shape)}, ttiom.ref.points says {point.dtype} {expected}"
            )

    def _flush(self, key: int | str):
        tensors = self._buffer.pop(key, None)
        if not tensors:
            return
        if DERIVED | {"shared.out", "ffn.out"} <= tensors.keys():
            where = f"{self.phase} {'' if self.step is None else f'step {self.step} '}layer {key}"
            check_routed_out(tensors["routed.out"], tensors["shared.out"], tensors["ffn.out"], where)
        start = int(self._call_meta["start_pos"])
        firsts = {n: start + self._t - v.size(0) if _positional(n) else None for n, v in sorted(tensors.items())}
        first = min((f for f in firsts.values() if f is not None), default=start)
        stem = "top" if key == "top" else f"L{key:02d}"
        meta = {**self.fixed, **self._call_meta, "first_pos": str(first), "layer": str(key)}
        meta |= {f"first_pos.{n}": str(f) for n, f in firsts.items() if f is not None and f > first}
        self._record(stem, firsts)
        self.sink(f"{_call_dir(self.phase, self.step)}/{stem}.safetensors", tensors, meta)

    def _record(self, stem: str, firsts: dict[str, int | None]):
        if self.phase == "prefill" or self.step == 0:
            self.selected.setdefault(self.phase, {})[stem] = firsts
            return
        step0 = self.selected.get("decode", {}).get(stem)
        shifted = None if step0 is None else {n: None if f is None else f + self.step for n, f in step0.items()}
        if firsts != shifted:
            raise RuntimeError(f"decode step {self.step} {stem} holds {firsts}, decode step 0 held {step0}")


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
