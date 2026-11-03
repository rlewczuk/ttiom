# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden trace (docs/REFDATA.md § Routing traces): the batch file, the layer-major driver against
Streamed.forward on the CPU with REF's kernel shim (runner.py's trace_cpu), the trace and its sidecar, the CLI's
refusals, and --finish."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from ttiom_golden import trace

VOCAB = 1000


def _batch_file(tmp_path: Path, documents, **fields) -> Path:
    path = tmp_path / "0003.json"
    path.write_text(json.dumps({"batch": 3, "layers": 40, "documents": documents} | fields))
    return path


def _doc(n=5, session=0, decode=()):
    return {"session": session, "ids": list(range(n)), "decode": [list(s) for s in decode]}


def test_a_batch_file_reads_into_documents_in_file_order(tmp_path):
    path = _batch_file(tmp_path, [_doc(5, 7, [(1, 2), (2, 4)]), _doc(3, 2)])

    batch = trace.read_batch(path, vocab_size=VOCAB)

    assert batch.batch == 3 and batch.layers == 40
    assert [d.session for d in batch.documents] == [7, 2]
    assert batch.documents[0].ids == [0, 1, 2, 3, 4]
    assert batch.documents[0].decode == [(1, 2), (2, 4)] and batch.documents[1].decode == []


def test_a_batch_file_without_layers_gives_none(tmp_path):
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"batch": 0, "documents": [_doc()]}))

    assert trace.read_batch(path, vocab_size=VOCAB).layers is None


@pytest.mark.parametrize(
    ("documents", "cause"),
    [
        ([], "no documents"),
        ([_doc(0)], "empty"),
        ([{"session": 0, "ids": [0, VOCAB], "decode": []}], "vocabulary"),
        ([{"session": 0, "ids": [0, -1], "decode": []}], "vocabulary"),
        ([{"session": 0, "ids": [0, 1.5], "decode": []}], "vocabulary"),
        ([_doc(5, decode=[(2, 4), (0, 1)])], "decode"),
        ([_doc(5, decode=[(0, 3), (2, 4)])], "decode"),
        ([_doc(5, decode=[(3, 6)])], "decode"),
        ([_doc(5, decode=[(-1, 2)])], "decode"),
        ([_doc(5, decode=[(2, 2)])], "decode"),
        ([{"session": -1, "ids": [0], "decode": []}], "session"),
        ([{"session": 1 << 32, "ids": [0], "decode": []}], "session"),
        ([{"ids": [0], "decode": []}], "session"),
    ],
)
def test_a_malformed_batch_file_is_refused_naming_the_cause(tmp_path, documents, cause):
    path = _batch_file(tmp_path, documents)

    with pytest.raises(trace.BatchError, match=cause):
        trace.read_batch(path, vocab_size=VOCAB)


def test_adjacent_decode_spans_are_accepted(tmp_path):
    path = _batch_file(tmp_path, [_doc(5, decode=[(0, 2), (2, 5)])])

    assert trace.read_batch(path, vocab_size=VOCAB).documents[0].decode == [(0, 2), (2, 5)]


@pytest.mark.parametrize("text", ["[1, 2]", "{", json.dumps({"documents": [_doc()]}), json.dumps({"batch": "x"})])
def test_a_batch_file_that_is_not_a_batch_object_is_refused(tmp_path, text):
    path = tmp_path / "b.json"
    path.write_text(text)

    with pytest.raises(trace.BatchError):
        trace.read_batch(path, vocab_size=VOCAB)


@pytest.mark.parametrize(
    ("longest", "forced", "managed"), [(12_288, False, False), (12_289, False, True), (100, True, True)]
)
def test_managed_memory_is_used_above_12288_tokens_or_when_forced(longest, forced, managed):
    assert trace.use_managed(longest, forced) is managed


def test_the_sidecar_is_the_trace_path_with_json_in_place_of_trace(tmp_path):
    assert trace.sidecar_path(tmp_path / "0007.trace") == tmp_path / "0007.json"
    with pytest.raises(ValueError, match=r"\.trace"):
        trace.sidecar_path(tmp_path / "0007.bin")


# --- the driver on the CPU (runner.py's trace_cpu: five documents of 300, 7, 129, 40 and 200 tokens) ---

LENGTHS = (300, 7, 129, 40, 200)
N_LAYERS = 5  # stream.SMALL["engram"]: 5 layers, top-2 of 8 Routed Experts
_ROUTED = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.")

needs_checkpoint = pytest.mark.skipif(not os.environ.get("TTIOM_CHECKPOINT_DIR"), reason="needs TTIOM_CHECKPOINT_DIR")


@pytest.fixture(scope="module")
def traced(tmp_path_factory, run):
    out = run("trace_cpu", tmp_path_factory.mktemp("trace"))
    routes = np.load(out / "routes.npz")
    return out, routes, json.loads((out / "logs.json").read_text())


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Bitwise: equal dtypes, shapes and bytes."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _layers(routes, run: str, doc: int) -> list[int]:
    return sorted({int(k.split("/")[2]) for k in routes.files if k.startswith(f"{run}/{doc}/")})


@needs_checkpoint
def test_route_of_a_batch_equals_one_document_runs_and_streamed_forward_bitwise(traced):
    _, routes, _ = traced

    for d, t in enumerate(LENGTHS):
        assert _layers(routes, "batch", d) == _layers(routes, "forward", d) == list(range(N_LAYERS))
        for layer in range(N_LAYERS):
            picks, weights = (routes[f"batch/{d}/{layer}/{x}"] for x in ("picks", "weights"))
            assert picks.dtype == np.int16 and weights.dtype == np.float32 and picks.shape == (t, 2)
            for other in ("alone", "forward"):
                assert _same(picks, routes[f"{other}/{d}/{layer}/picks"]), (other, d, layer)
                assert _same(weights, routes[f"{other}/{d}/{layer}/weights"]), (other, d, layer)


@needs_checkpoint
def test_a_batch_reads_each_routed_expert_at_most_once(traced):
    _, _, logs = traced
    routed = [n for n in logs["batch"]["names"] if _ROUTED.match(n)]

    assert routed and len(routed) == len(set(routed))
    assert {int(_ROUTED.match(n).group(1)) for n in routed} == set(range(N_LAYERS - 1))  # none of the last layer


@needs_checkpoint
def test_layers_3_records_layers_0_to_2_equal_to_the_full_run_and_loads_nothing_after(traced):
    _, routes, logs = traced
    names = logs["layers3"]["names"]

    for d in range(len(LENGTHS)):
        assert _layers(routes, "layers3", d) == [0, 1, 2]
        for layer in range(3):
            for x in ("picks", "weights"):
                assert _same(routes[f"layers3/{d}/{layer}/{x}"], routes[f"batch/{d}/{layer}/{x}"])
    assert any(n.startswith("layers.2.attn.") for n in names) and any(n.startswith("layers.1.") for n in names)
    assert not [n for n in names if n.startswith(("layers.3.", "layers.4.", "layers.2.ffn.experts.", "norm.", "head."))]
    assert 3 not in logs["layers3"]["tables"] and 1 in logs["layers3"]["tables"]


SESSIONS = (5, 9, 2, 0, 11)  # runner.TRACE_DOCS
DECODE = ([(100, 150), (200, 260)], [], [(120, 129)], [], [])
SIDECAR_KEYS = {
    "batch",
    "layers",
    "documents",
    "tokens",
    "wall_s",
    "build_s",
    "load_s",
    "tokens_per_s",
    "peak_gpu_bytes",
    "allocator",
    "max_seq_len",
    "adaptations",
    "trace_sha256",
    "provenance",
}


def _segments(decode, t):
    """[(start, end, phase)] of a document: decode inside the spans, prefill elsewhere."""
    cuts, pos = [], 0
    for s, e in decode:
        cuts += [(pos, s, 0)] if s > pos else []
        cuts.append((s, e, 1))
        pos = e
    return cuts + ([(pos, t, 0)] if pos < t else [])


@needs_checkpoint
def test_the_written_trace_reads_back_per_document_in_batch_order_split_at_the_decode_spans(traced):
    from ttiom.ref.traces import read_header, read_trace  # isort: skip

    out, routes, _ = traced
    records = list(read_trace(out / "b.trace"))
    header = read_header(out / "b.trace")

    assert header["layers"] == N_LAYERS and header["writer"] == "ttiom-golden trace"
    expected = [
        (SESSIONS[d], s, e, phase, layer)
        for d, t in enumerate(LENGTHS)
        for s, e, phase in _segments(DECODE[d], t)
        for layer in range(N_LAYERS)
    ]
    assert [(h["session"], h["pos"], h["pos"] + h["tokens"], h["phase"], h["layer"]) for _, h, *_ in records] == [
        x[:5] for x in expected
    ]
    assert {kind for kind, *_ in records} == {"step"} and {h["flags"] for _, h, *_ in records} == {0}
    for (_, h, experts, weights, on_device), (_, s, e, _, layer) in zip(records, expected, strict=True):
        d = SESSIONS.index(h["session"])
        assert on_device is None
        assert _same(np.asarray(experts), routes[f"batch/{d}/{layer}/picks"][s:e].astype("<i2"))
        assert _same(np.asarray(weights), routes[f"batch/{d}/{layer}/weights"][s:e].astype("<f4"))


@needs_checkpoint
def test_the_sidecar_has_the_spec_fields_and_the_trace_sha256(traced):
    import hashlib

    out, _, _ = traced
    sidecar = json.loads((out / "b.json").read_text())

    assert sidecar.keys() == SIDECAR_KEYS
    assert sidecar["trace_sha256"] == hashlib.sha256((out / "b.trace").read_bytes()).hexdigest()
    assert (sidecar["batch"], sidecar["layers"], sidecar["tokens"]) == (3, N_LAYERS, sum(LENGTHS))
    assert sidecar["documents"] == [{"session": s, "tokens": t} for s, t in zip(SESSIONS, LENGTHS, strict=True)]
    assert sidecar["max_seq_len"] == 4096 and sidecar["provenance"] == {"synthetic": True}
    assert 0 < sidecar["build_s"] <= sidecar["wall_s"] and 0 < sidecar["load_s"] < sidecar["wall_s"]
    assert sidecar["tokens_per_s"] == pytest.approx(sidecar["tokens"] / sidecar["wall_s"], rel=1e-3)
    assert any("layer-major" in a for a in sidecar["adaptations"])
    assert not any("every call through all layers in order" in a for a in sidecar["adaptations"])
    assert sorted(p.name for p in out.iterdir() if p.name.startswith("b.")) == ["b.json", "b.trace"]


# --- the CLI, in-process, with CUDA's entry points replaced by sentinels ---


class _Reached(Exception):
    """Raised by the patched _gpu: the CLI got past every refusal."""


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    from ttiom_golden import cli, store

    ckpt = tmp_path / "ckpt"
    (ckpt / "inference").mkdir(parents=True)
    (ckpt / "inference" / "config.json").write_text(json.dumps({"n_layers": 40, "vocab_size": VOCAB}))
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(ckpt))
    gpu_calls = []

    def gpu(managed):
        gpu_calls.append(managed)
        raise _Reached

    monkeypatch.setattr(cli, "_gpu", gpu)
    monkeypatch.setattr(cli, "_dirty", lambda: False)
    monkeypatch.setattr(cli, "_streamed", lambda config, max_seq_len: pytest.fail("built a model"))
    monkeypatch.setattr(store, "provenance", lambda: {})
    return cli, tmp_path, gpu_calls


def _trace_cli(cli, *args) -> int:
    return cli.main(["trace", *map(str, args)])


def test_an_existing_trace_is_refused_unchanged_before_cuda(cli_env):
    import torch

    cli, tmp, gpu_calls = cli_env
    out = tmp / "0003.trace"
    out.write_bytes(b"old trace")

    assert _trace_cli(cli, "--batch", _batch_file(tmp, [_doc()]), "--out", out) == 1
    assert out.read_bytes() == b"old trace" and gpu_calls == [] and not torch.cuda.is_initialized()


@pytest.mark.parametrize("leftover", ["0003.trace.tmp", "0003.json", "0003.json.tmp"])
def test_a_leftover_tmp_or_a_sidecar_without_its_trace_does_not_block_a_run(cli_env, leftover):
    cli, tmp, gpu_calls = cli_env
    (tmp / leftover).write_bytes(b"left over")

    with pytest.raises(_Reached):
        _trace_cli(cli, "--batch", _batch_file(tmp, [_doc()]), "--out", tmp / "0003.trace")
    assert gpu_calls == [False]


@pytest.mark.parametrize(
    ("documents", "extra"),
    [
        ([_doc(0)], []),
        ([{"session": 0, "ids": [VOCAB], "decode": []}], []),
        ([_doc(5, decode=[(3, 6)])], []),
        ([_doc(5, decode=[(2, 4), (0, 1)])], []),
        ([_doc(5, decode=[(0, 3), (2, 4)])], []),
        ([_doc()], ["--layers", "4"]),  # the batch file says 40
        ([_doc()], ["--layers", "0"]),
        ([_doc()], ["--layers", "41"]),
    ],
)
def test_a_malformed_batch_or_a_layers_mismatch_exits_1_before_any_gpu_work(cli_env, documents, extra):
    cli, tmp, gpu_calls = cli_env

    assert _trace_cli(cli, "--batch", _batch_file(tmp, documents), "--out", tmp / "0003.trace", *extra) == 1
    assert gpu_calls == [] and not (tmp / "0003.trace").exists()


def test_an_out_without_the_trace_suffix_is_refused(cli_env):
    cli, tmp, gpu_calls = cli_env

    assert _trace_cli(cli, "--batch", _batch_file(tmp, [_doc()]), "--out", tmp / "0003.bin") == 1
    assert gpu_calls == []


def test_a_batch_without_layers_runs_at_the_given_layers(cli_env):
    cli, tmp, gpu_calls = cli_env
    path = tmp / "b.json"
    path.write_text(json.dumps({"batch": 0, "documents": [_doc()]}))

    with pytest.raises(_Reached):
        _trace_cli(cli, "--batch", path, "--out", tmp / "0000.trace", "--layers", "3")


def test_the_default_layers_is_the_full_depth_finish_requires(cli_env, monkeypatch):
    cli, tmp, gpu_calls = cli_env
    monkeypatch.setattr(trace, "LAYERS", 7)
    path = tmp / "b.json"
    path.write_text(json.dumps({"batch": 0, "layers": 7, "documents": [_doc()]}))

    with pytest.raises(_Reached):
        _trace_cli(cli, "--batch", path, "--out", tmp / "0000.trace")


def test_an_unknown_prompt_is_refused(cli_env, monkeypatch):
    from ttiom_golden import prompts

    cli, tmp, gpu_calls = cli_env
    monkeypatch.setattr(prompts, "load", lambda: {"c1": [1, 2, 3]})

    assert _trace_cli(cli, "--prompt", "c9", "--out", tmp / "c9.trace") == 1
    assert gpu_calls == []
    with pytest.raises(_Reached):
        _trace_cli(cli, "--prompt", "c1", "--out", tmp / "c1.trace")


def test_uncommitted_changes_are_refused_after_the_output_check_and_before_the_gpu(cli_env, monkeypatch):
    cli, tmp, gpu_calls = cli_env
    monkeypatch.setattr(cli, "_dirty", lambda: True)

    assert _trace_cli(cli, "--batch", _batch_file(tmp, [_doc()]), "--out", tmp / "0003.trace") == 1
    assert gpu_calls == []


@pytest.mark.parametrize(
    ("n", "flag", "managed"), [(12_288, [], False), (12_289, [], True), (5, ["--managed-memory"], True)]
)
def test_the_cli_chooses_managed_memory_by_the_longest_document(cli_env, n, flag, managed):
    cli, tmp, gpu_calls = cli_env
    documents = [_doc(), {"session": 1, "ids": [1] * n, "decode": []}]

    with pytest.raises(_Reached):
        _trace_cli(cli, "--batch", _batch_file(tmp, documents), "--out", tmp / "0003.trace", *flag)
    assert gpu_calls == [managed]


def test_out_of_gpu_memory_exits_3_with_nothing_written(cli_env, monkeypatch):
    import torch

    cli, tmp, _ = cli_env
    monkeypatch.setattr(cli, "_gpu", lambda managed: "test allocator")

    def oom(config, max_seq_len):
        raise torch.OutOfMemoryError("test")

    monkeypatch.setattr(cli, "_streamed", oom)
    batch = _batch_file(tmp, [_doc()])
    (tmp / "0003.trace.tmp").write_bytes(b"left over")

    assert _trace_cli(cli, "--batch", batch, "--out", tmp / "0003.trace") == cli.OOM_EXIT == 3
    assert sorted(p.name for p in tmp.iterdir() if p.is_file()) == [batch.name]


# --- --finish: a staged run adopted as refdata/traces/calibration ---

REL = "traces/calibration"
PROVENANCE = {"ttiom_commit": "c0ffee", "uv_lock_sha256": "u1", "upstream_sha256": "x1", "torch": "2.11.0+cu130"}


def _staged_trace(path: Path, sessions, seed: int):
    from ttiom.ref.traces import TraceWriter  # isort: skip

    rng = np.random.default_rng(seed)
    with TraceWriter(path, 40, writer=trace.WRITER) as writer:
        for s in sessions:
            t = int(rng.integers(1, 9))
            experts = rng.integers(0, 384, (40, t, 6)).astype(np.int16)
            writer.document(s, experts, rng.random((40, t, 6), dtype=np.float32), [])


@pytest.fixture
def staging(tmp_path, monkeypatch):
    """$TTIOM_DATA_DIR/staging/traces/calibration with two complete batches and index.json."""
    import hashlib

    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "data" / "staging" / "traces" / "calibration"
    (root / "batches").mkdir(parents=True)
    for n, sessions in enumerate([(0, 1), (2,)]):
        name = f"{n:04d}"
        (root / "batches" / f"{name}.json").write_text(json.dumps({"batch": n, "layers": 40, "documents": []}))
        _staged_trace(root / f"{name}.trace", sessions, n)
        sidecar = {
            "batch": n,
            "layers": 40,
            "documents": [{"session": s, "tokens": 4} for s in sessions],
            "tokens": 4 * len(sessions),
            "wall_s": 100.0 + n,
            "build_s": 20.0,
            "load_s": 50.0,
            "tokens_per_s": 0.1,
            "peak_gpu_bytes": 1000 + n,
            "allocator": "caching",
            "max_seq_len": 4096,
            "adaptations": ["a", "b"] + (["managed"] if n else []),
            "trace_sha256": hashlib.sha256((root / f"{name}.trace").read_bytes()).hexdigest(),
            "provenance": PROVENANCE | {"command": f"ttiom-golden trace --batch {name}", "utc": f"2026-11-0{n + 4}"},
        }
        (root / f"{name}.json").write_text(json.dumps(sidecar))
    (root / "index.json").write_text(json.dumps({"files": {}, "options": {}}))
    return root


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _edit_sidecar(staging: Path, name: str, change):
    path = staging / f"{name}.json"
    sidecar = json.loads(path.read_text())
    change(sidecar)
    path.write_text(json.dumps(sidecar))


def _refdata(staging: Path) -> Path:
    return staging.parents[2] / "refdata"


@pytest.mark.parametrize(
    ("damage", "cause"),
    [
        (lambda s: (s / "0001.trace").unlink(), "0001.trace"),
        (lambda s: (s / "0001.json").unlink(), "0001.json"),
        (lambda s: (s / "0002.trace.tmp").write_bytes(b""), r"\.tmp"),
        (lambda s: (s / "0007.trace").write_bytes(b""), "0007.trace"),
        (lambda s: _edit_sidecar(s, "0000", lambda c: c.update(trace_sha256="0" * 64)), "trace_sha256"),
        (lambda s: _edit_sidecar(s, "0001", lambda c: c.update(layers=4)), "layers"),
        (lambda s: _edit_sidecar(s, "0001", lambda c: c["provenance"].update(ttiom_commit="beef")), "ttiom_commit"),
        (lambda s: _edit_sidecar(s, "0001", lambda c: c["provenance"].update(uv_lock_sha256="u2")), "uv_lock_sha256"),
        (lambda s: _edit_sidecar(s, "0000", lambda c: c["provenance"].update(upstream_sha256="x")), "upstream_sha256"),
        (
            lambda s: [
                _edit_sidecar(s, n, lambda c: c["provenance"].update(ttiom_commit="c0-dirty")) for n in ("0000", "0001")
            ],
            "dirty",
        ),
        (lambda s: (s / "index.json").unlink(), "index.json"),
        (lambda s: (_refdata(s) / REL).mkdir(parents=True), "exists"),
        (lambda s: [(_refdata(s) / REL).mkdir(parents=True), s.rename(s.with_name("typo"))], "exists"),
    ],
)
def test_finish_refuses_moves_nothing_and_names_the_cause(staging, damage, cause):
    damage(staging)
    before = _tree(staging)

    with pytest.raises(trace.FinishError, match=cause):
        trace.finish(staging, REL)
    assert _tree(staging) == before
    assert not (_refdata(staging) / REL / "manifest.json").exists()


@pytest.mark.parametrize("rel", ["/traces/calibration", "traces/../model", ""])
def test_finish_refuses_a_set_outside_refdata(staging, rel):
    with pytest.raises(trace.FinishError, match="relative"):
        trace.finish(staging, rel)


def test_finish_refuses_a_staging_inside_refdata(staging):
    inside = _refdata(staging) / "staging"
    inside.parent.mkdir(parents=True)
    staging.rename(inside)

    with pytest.raises(trace.FinishError, match="outside"):
        trace.finish(inside, REL)


@pytest.mark.parametrize("rel", ["traces", "model/real"])
def test_finish_without_staging_refuses_a_writable_refdata_directory_that_holds_sets(staging, rel):
    from ttiom_golden import store

    store.write_set(f"{rel}/c1", {}, {"set": f"{rel}/c1"})
    refdata = _refdata(staging)
    modes, sums = _modes(refdata / rel), (refdata / "SHA256SUMS").read_bytes()

    with pytest.raises(trace.FinishError, match="exists"):
        trace.finish(staging.with_name("typo"), rel)
    assert _modes(refdata / rel) == modes and (refdata / rel).stat().st_mode & 0o200
    assert (refdata / "SHA256SUMS").read_bytes() == sums
    store.write_set(f"{rel}/c2", {}, {"set": f"{rel}/c2"})


@pytest.mark.parametrize("manifest", [None, {"set": "traces/other"}])
def test_adopt_without_src_refuses_a_writable_directory_without_its_own_manifest(tmp_path, manifest):
    from ttiom_golden import store

    (tmp_path / "traces" / "x").mkdir(parents=True)
    if manifest:
        (tmp_path / "traces" / "x" / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(FileNotFoundError, match="not an interrupted adopt"):
        store.adopt(tmp_path / "gone", "traces/x", root=tmp_path)
    assert (tmp_path / "traces" / "x").stat().st_mode & 0o200 and not (tmp_path / "SHA256SUMS").exists()


def _modes(root: Path) -> set[tuple[bool, int]]:
    return {(p.is_dir(), p.stat().st_mode & 0o777) for p in [root, *root.rglob("*")]}


def test_finish_adopts_a_complete_staging_as_a_read_only_set(staging):
    from ttiom_golden import store

    before = _tree(staging)
    manifest = trace.finish(staging, REL)
    final = _refdata(staging) / REL

    after = _tree(final)
    assert after.pop("manifest.json") and after == before
    assert json.loads((final / "manifest.json").read_text()) == manifest
    assert _modes(final) == {(True, 0o555), (False, 0o444)}
    assert not staging.exists()
    assert store.verify() == len(before) + 2  # the set's files, its manifest and README.md
    assert manifest["set"] == REL and manifest["layers"] == 40 and manifest["index"] == "index.json"
    assert manifest["provenance"] == PROVENANCE | {"utc_first": "2026-11-04", "utc_last": "2026-11-05"}
    assert manifest["adaptations"] == ["a", "b", "managed"]
    assert (manifest["tokens"], manifest["wall_s"]) == (12, 201.0)
    assert manifest["batches"] == [
        {"file": "0000.trace", "batch": 0, "sessions": [0, 1], "tokens": 8, "wall_s": 100.0}
        | {"build_s": 20.0, "peak_gpu_bytes": 1000, "allocator": "caching"},
        {"file": "0001.trace", "batch": 1, "sessions": [2], "tokens": 4, "wall_s": 101.0}
        | {"build_s": 20.0, "peak_gpu_bytes": 1001, "allocator": "caching"},
    ]
    with pytest.raises(trace.FinishError, match="exists"):
        trace.finish(staging, REL)


def test_an_interrupted_finish_completes_on_a_rerun(staging, monkeypatch):
    from ttiom_golden import store

    before, write_sums, calls = _tree(staging), store._write_sums, []

    def interrupted(root, entries):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("interrupted")
        write_sums(root, entries)

    monkeypatch.setattr(store, "_write_sums", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        trace.finish(staging, REL)
    with pytest.raises(store.IntegrityError):
        store.verify()

    trace.finish(staging, REL)
    final = _refdata(staging) / REL
    assert store.verify() == len(before) + 2 and _modes(final) == {(True, 0o555), (False, 0o444)}
    assert {k: v for k, v in _tree(final).items() if k != "manifest.json"} == before


def test_an_adopt_interrupted_before_its_readme_completes_on_a_rerun(staging, monkeypatch):
    from ttiom_golden import store

    write_readme, calls = store.write_readme, []

    def interrupted(text, *, root=None):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("interrupted")
        write_readme(text, root=root)

    monkeypatch.setattr(store, "write_readme", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        trace.finish(staging, REL)

    trace.finish(staging, REL)
    refdata = _refdata(staging)
    assert (refdata / "README.md").read_text() == (store.REPO / "docs" / "REFDATA.md").read_text()
    assert _modes(refdata / REL) == {(True, 0o555), (False, 0o444)}


def test_the_manifest_of_a_single_batch_drops_its_command(staging):
    for f in ("0001.trace", "0001.json", "batches/0001.json"):
        (staging / f).unlink()

    manifest = trace.finish(staging, REL)
    assert manifest["provenance"] == PROVENANCE | {"utc_first": "2026-11-04", "utc_last": "2026-11-04"}


def test_trace_finish_on_the_cli_exits_1_on_a_refusal_and_0_when_adopted(staging):
    from ttiom_golden import cli

    (staging / "index.json").rename(staging / "index.json.bak")
    assert cli.main(["trace", "--finish", str(staging), "--set", REL]) == 1
    (staging / "index.json.bak").rename(staging / "index.json")
    assert cli.main(["trace", "--finish", str(staging), "--set", REL]) == 0
    assert (_refdata(staging) / REL / "manifest.json").is_file()
