# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden: golden data from DeepSeek's inference/ code on the RTX 5090 (docs/REFDATA.md).

The repository's python/src goes on sys.path, for ttiom.paths, ttiom.ref.rounding and ttiom.ref.quant (torch,
numpy and safetensors only). The golden project never depends on the ttiom package.

The shared venv's editable install points at the tree of the last `uv run --project <tree>/tools/golden`, so a run
from one Worktree can make another's processes import its code. scripts/golden exports TTIOM_GOLDEN_TREE, and the
import fails when this code comes from another tree.
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]  # <repo>/tools/golden/src/ttiom_golden/__init__.py

_TREE = os.environ.get("TTIOM_GOLDEN_TREE")
if _TREE and Path(_TREE).resolve() != REPO:
    raise ImportError(
        f"ttiom_golden is imported from {REPO}, but TTIOM_GOLDEN_TREE={_TREE}: another tree's run re-pointed the "
        f"shared venv; rerun scripts/golden from {_TREE}"
    )

if str(REPO / "python" / "src") not in sys.path:
    sys.path.append(str(REPO / "python" / "src"))

from ttiom_golden.upstream import sparse_attn_grouped  # noqa: E402

__all__ = ["REPO", "sparse_attn_grouped"]
