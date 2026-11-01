# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden: golden data from DeepSeek's inference/ code on the RTX 5090 (docs/REFDATA.md).

The repository's python/src goes on sys.path, for ttiom.paths, ttiom.ref.rounding and ttiom.ref.quant (torch,
numpy and safetensors only). The golden project never depends on the ttiom package.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]  # <repo>/tools/golden/src/ttiom_golden/__init__.py

if str(REPO / "python" / "src") not in sys.path:
    sys.path.append(str(REPO / "python" / "src"))

from ttiom_golden.upstream import sparse_attn_grouped  # noqa: E402

__all__ = ["REPO", "sparse_attn_grouped"]
