# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden trace against the model sets on the RTX 5090 (docs/REFDATA.md § Routing traces): deselected by
default, run under the locks from a clean commit:

    flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 \\
        <the golden uv run> pytest -m gpu tools/golden/tests/test_gpu_trace.py -v -s

Each run goes through scripts/golden, so the refusals, the provenance and the sidecar are the CLI's. The picks and
weights must equal the sets' router.picks and router.weights bitwise: the trace driver is GOLDEN-MODEL's computation.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from ttiom_golden import REPO
from ttiom_golden.trace import LAYERS

from ttiom.ref import golden  # isort: skip  (python/src: ttiom_golden puts it on sys.path)
from ttiom.ref.traces import read_trace  # isort: skip

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not os.environ.get("TTIOM_CHECKPOINT_DIR"), reason="needs TTIOM_CHECKPOINT_DIR"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def _same_lock(*sets: str):
    """Skips unless tools/golden/uv.lock is the one the sets were captured under."""
    lock = hashlib.sha256((REPO / "tools" / "golden" / "uv.lock").read_bytes()).hexdigest()
    for name in sets:
        captured = golden.manifest(f"model/real/{name}")["provenance"]["uv_lock_sha256"]
        if captured != lock:
            pytest.skip(f"tools/golden/uv.lock is {lock}, model/real/{name} was captured under {captured}")


def _golden_trace(*args: str) -> dict:
    """scripts/golden trace ARGS (…--out OUT.trace last); prints and returns OUT.json."""
    proc = subprocess.run(
        [str(REPO / "scripts" / "golden"), "trace", *args], capture_output=True, text=True, timeout=3000
    )
    assert proc.returncode == 0, proc.stderr[-5000:]
    sidecar = json.loads(Path(args[-1]).with_suffix(".json").read_text())
    numbers = {k: sidecar[k] for k in ("build_s", "load_s", "wall_s", "tokens_per_s", "peak_gpu_bytes")}
    print(f"\n{args[-1]}: {json.dumps(numbers)}")
    return sidecar


def _routes(path: Path) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """{(session, layer): (picks, weights)} of a trace, its records joined in position order."""
    parts: dict[tuple[int, int], list] = {}
    for kind, h, experts, weights, *_ in read_trace(path):
        assert kind == "step"
        parts.setdefault((h["session"], h["layer"]), []).append((h["pos"], experts, weights))
    out = {}
    for key, records in parts.items():
        records.sort(key=lambda r: r[0])
        out[key] = tuple(np.concatenate([r[i] for r in records]) for i in (1, 2))
    return out


def _assert_equals_set(routes, session: int, name: str):
    differ = []
    for layer in range(LAYERS):
        tensors, _ = golden.read(golden.refdata_dir() / f"model/real/{name}/prefill/L{layer:02d}.safetensors")
        picks, weights = routes[session, layer]
        expected = tensors["router.picks"].to(torch.int16).numpy(), tensors["router.weights"].numpy()
        if (
            picks.tobytes() != expected[0].tobytes()
            or weights.view(np.uint32).tobytes() != expected[1].view(np.uint32).tobytes()
        ):
            differ.append(layer)
    assert differ == [], f"{name}: layers whose picks or weights differ"


def test_c1_alone_equals_its_model_set_bitwise(tmp_path):
    _same_lock("c1")
    sidecar = _golden_trace("--prompt", "c1", "--out", str(tmp_path / "c1.trace"))

    assert sidecar["documents"] == [{"session": 0, "tokens": 2000}] and sidecar["max_seq_len"] == 4096
    _assert_equals_set(_routes(tmp_path / "c1.trace"), 0, "c1")


def test_a_batch_at_max_seq_len_6144_equals_the_model_sets_bitwise(tmp_path):
    from ttiom_golden import prompts

    _same_lock("s2", "c1", "m1")
    ids = prompts.load()
    documents = [ids["s2"], ids["c1"], ids["l1"][:6000], ids["m1"]]
    batch = tmp_path / "b.json"
    batch.write_text(
        json.dumps(
            {"batch": 0, "layers": LAYERS, "documents": [{"session": i, "ids": d} for i, d in enumerate(documents)]}
        )
    )
    sidecar = _golden_trace("--batch", str(batch), "--out", str(tmp_path / "b.trace"))

    assert sidecar["max_seq_len"] == 6144 and sidecar["allocator"].startswith("torch's caching allocator")
    routes = _routes(tmp_path / "b.trace")
    for session, name in ((0, "s2"), (1, "c1"), (3, "m1")):
        _assert_equals_set(routes, session, name)
