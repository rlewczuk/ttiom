# SPDX-License-Identifier: Apache-2.0
"""Facts read with ast from DeepSeek's inference/ code in $TTIOM_CHECKPOINT_DIR, without importing it."""

import ast
import inspect

import torch

from ttiom import paths
from ttiom.ref import upstream


def _module(name: str) -> ast.Module:
    upstream.verify(f"inference/{name}")
    return ast.parse((paths.checkpoint_dir() / "inference" / name).read_text())


def fp4_table() -> list[float]:
    """convert.py's FP4_TABLE = torch.tensor([...], ...), as Python floats."""
    for node in _module("convert.py").body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "FP4_TABLE" for t in node.targets):
            return [float(v) for v in ast.literal_eval(node.value.args[0])]
    raise LookupError("FP4_TABLE not found in convert.py")


def _default(node: ast.expr | None):
    if node is None:
        return inspect.Parameter.empty
    if isinstance(node, ast.Attribute) and getattr(node.value, "id", None) == "torch":
        return getattr(torch, node.attr)  # torch.float32 and the like
    return ast.literal_eval(node)


def kernel_signature(name: str) -> list[tuple[str, object]]:
    """kernel.py's top-level function name: [(parameter, default or inspect.Parameter.empty)]."""
    for node in _module("kernel.py").body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            args = node.args.args
            defaults = [None] * (len(args) - len(node.args.defaults)) + node.args.defaults
            return [(a.arg, _default(d)) for a, d in zip(args, defaults, strict=True)]
    raise LookupError(f"{name} not found in kernel.py")


def model_args_fields() -> list[tuple[str, object]]:
    """model.py's ModelArgs fields in order: [(name, default)]. Defaults are evaluated, since 544 * 544 is not a
    literal."""
    for node in _module("model.py").body:
        if isinstance(node, ast.ClassDef) and node.name == "ModelArgs":
            return [
                (f.target.id, eval(compile(ast.Expression(f.value), "model.py", "eval"), {"__builtins__": {}}))
                for f in node.body
                if isinstance(f, ast.AnnAssign)
            ]
    raise LookupError("ModelArgs not found in model.py")
