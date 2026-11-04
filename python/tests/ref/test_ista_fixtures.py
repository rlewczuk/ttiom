# SPDX-License-Identifier: Apache-2.0
"""REF-ISTA's fixtures: the Host Variant expert FFNs against a float64 numpy oracle, the llama.cpp KL base file
against a reader that follows perplexity.cpp's, the rows pass on the small model, and ista-crosscheck with a fake
llama-perplexity.
Long (docs/TESTING_MANUAL.md § Which language). Default coverage: none needed, only `model` tests (hostexp_ista_*)
read its fixtures."""

import json
import re

import numpy as np
import pytest
import torch

from ttiom.ref import ista_fixtures as fx

pytestmark = pytest.mark.long

LIMIT = 10.0


def _np_q8_k(x: np.ndarray) -> np.ndarray:
    """quantize_row_q8_K_ref then dequantize_row_q8_K, value by value as the C does it, in float32."""
    out = np.empty_like(x, dtype=np.float32)
    for r, row in enumerate(x.astype(np.float32).reshape(-1, 256)):
        amax, mx = np.float32(0), np.float32(0)
        for v in row:
            if abs(v) > amax:
                amax, mx = abs(v), v
        if amax == 0:
            out.reshape(-1, 256)[r] = 0
            continue
        iscale = np.float32(-127) / mx
        q = np.minimum(127, np.rint(iscale * row))  # rint: half to even, as nearest_int
        out.reshape(-1, 256)[r] = (np.float32(1) / iscale) * q.astype(np.float32)
    return out.reshape(x.shape)


def _oracle(x, picks, weights, experts, q8k: bool):
    """The FFN of each (row, slot) in float64, from fp32 inputs."""
    xs = x.float().numpy().astype(np.float64)
    if q8k:
        xs = _np_q8_k(xs.astype(np.float32)).astype(np.float64)
    t, k = picks.shape
    res = {n: [[None] * k for _ in range(t)] for n in ("gate_pre", "up_pre", "h", "out")}
    for r in range(t):
        for s in range(k):
            w1, w2, w3 = (w.numpy().astype(np.float64) for w in experts[int(picks[r, s])])
            g, u = w1 @ xs[r], w3 @ xs[r]
            h = (
                float(weights[r, s])
                * (np.minimum(g, LIMIT) / (1 + np.exp(-np.minimum(g, LIMIT))))
                * np.clip(u, -LIMIT, LIMIT)
            )
            hin = _np_q8_k(h.astype(np.float32)).astype(np.float64) if q8k else h
            for n, v in (("gate_pre", g), ("up_pre", u), ("h", h), ("out", w2 @ hin)):
                res[n][r][s] = v
    return {n: np.array(v) for n, v in res.items()}


def _close(got: torch.Tensor, want: np.ndarray, name: str) -> None:
    """fp32 against float64: the fp32 sums' error scales with the largest value, not with each value."""
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-5, atol=1e-6 * np.abs(want).max(), err_msg=name)


@pytest.fixture(scope="module")
def case():
    g = torch.Generator().manual_seed(3)
    t, k, d, i, n_experts = 9, 3, 512, 256, 7
    x = (torch.randn(t, d, generator=g) * 2).bfloat16()
    x[4] = 0  # an all-zero row: Q8_K's d = 0
    picks = torch.stack([torch.randperm(n_experts, generator=g)[:k] for _ in range(t)]).int()
    weights = torch.rand(t, k, generator=g)
    experts = {
        e: (
            torch.randn(i, d, generator=g) * 0.3,
            torch.randn(d, i, generator=g) * 0.1,
            torch.randn(i, d, generator=g) * 0.3,
        )
        for e in range(n_experts)
    }
    calls = []

    def expert(e):
        calls.append(e)
        return experts[e]

    got = fx.expert_ffn(x, picks, weights, expert, LIMIT)
    return x, picks, weights, experts, got, calls


def test_expert_ffn_plain_keys_match_the_float64_oracle(case):
    x, picks, weights, experts, got, _ = case
    want = _oracle(x, picks, weights, experts, q8k=False)
    for name in ("gate_pre", "up_pre", "h", "out"):
        assert got[name].dtype == torch.float32 and got[name].shape == want[name].shape, name
        _close(got[name], want[name], name)


def test_expert_ffn_q8k_keys_match_the_oracle_with_its_own_q8k(case):
    x, picks, weights, experts, got, _ = case
    want = _oracle(x, picks, weights, experts, q8k=True)
    for name in ("gate_pre", "up_pre", "h"):
        _close(got[f"{name}_q8k"], want[name], name)
    # h is rounded to Q8_K from fp32 here and from float64 there: a code may differ at a near-tie
    rel = np.linalg.norm(got["out_q8k"].numpy() - want["out"]) / np.linalg.norm(want["out"])
    assert rel < 1e-5
    assert not torch.equal(got["out_q8k"], got["out"])


def test_expert_ffn_routed_is_the_fp32_sum_in_ascending_expert_id_bitwise(case):
    x, picks, _, _, got, _ = case
    for suffix in ("", "_q8k"):
        out, routed = got[f"out{suffix}"], got[f"routed{suffix}"]
        for r in range(picks.shape[0]):
            acc = torch.zeros(out.shape[-1])
            for s in sorted(range(picks.shape[1]), key=lambda s: int(picks[r, s])):
                acc = acc + out[r, s]
            assert torch.equal(routed[r], acc), (suffix, r)


def test_expert_ffn_reads_each_picked_expert_once_in_ascending_id(case):
    _, picks, _, _, _, calls = case
    assert calls == sorted(set(picks.flatten().tolist()))


# the llama.cpp KL base file


def _read_kld_base(path):
    """perplexity.cpp's kl_divergence reader (L1675-1850): the header, the tokens, and per chunk the log-probs of
    positions n_ctx/2 … n_ctx-2 decoded as scale * u16 + min_log_prob, with each row's (scale, min_log_prob)."""
    data = path.read_bytes()
    assert data[:8] == b"_logits_"
    n_ctx = int(np.frombuffer(data, np.uint32, 1, 8)[0])
    n_vocab, n_chunk = (int(v) for v in np.frombuffer(data, np.int32, 2, 12))
    tokens = np.frombuffer(data, np.int32, n_ctx * n_chunk, 20)
    nv = 2 * ((n_vocab + 1) // 2) + 4
    n_rows = n_ctx - 1 - n_ctx // 2
    body = np.frombuffer(data, np.uint16, offset=20 + 4 * n_ctx * n_chunk).reshape(n_chunk, n_rows, nv)
    head = body[:, :, :4].copy().view(np.float32)  # [chunk, row, 2]: scale, min_log_prob
    values = head[:, :, :1].astype(np.float64) * body[:, :, 4 : 4 + n_vocab] + head[:, :, 1:2]
    return n_ctx, n_vocab, n_chunk, tokens, head, values


def test_kld_base_file_is_what_llama_perplexity_reads(tmp_path):
    g = torch.Generator().manual_seed(5)
    n_ctx, vocab = 12, 301  # an odd vocabulary: one u16 of padding per row
    segments = [torch.randint(0, vocab, (n_ctx,), generator=g).tolist() for _ in range(3)]
    logits = torch.randn(3, n_ctx, vocab, generator=g) * 4
    logits[1, 7] = 0.5  # a flat row: scale 0
    logits[2, 8, :5] = 100  # a row whose spread passes 16
    path = tmp_path / "base.bin"

    fx.write_kld_base(path, segments, logits)

    got_ctx, got_vocab, n_chunk, tokens, head, values = _read_kld_base(path)
    assert (got_ctx, got_vocab, n_chunk) == (n_ctx, vocab, 3)
    assert path.stat().st_size == 20 + 4 * n_ctx * 3 + 3 * (n_ctx - 1 - n_ctx // 2) * (2 * ((vocab + 1) // 2) + 4) * 2
    assert tokens.tolist() == [t for s in segments for t in s]
    lp = logits.double().log_softmax(-1)[:, n_ctx // 2 : n_ctx - 1].numpy()
    scale = head[:, :, :1].astype(np.float64)
    floor = head[:, :, 1:2].astype(np.float64)
    assert head[1, 7 - n_ctx // 2, 0] == 0
    kept = lp > floor + 1e-6
    # kept values within half a step (plus float32 noise); the rest decode as the floor and lie at or below it
    bound = scale / 2 + 1e-5 + 1e-6 * np.abs(lp)
    assert (np.abs(values - lp)[kept] <= bound[kept]).all()
    assert (lp[~kept] <= np.broadcast_to(floor, lp.shape)[~kept] + 1e-5).all()
    spread = lp.max(-1) - floor[..., 0]
    assert np.allclose(spread[0], np.minimum(16, lp[0].max(-1) - lp[0].min(-1)), atol=1e-4)


def test_kld_base_rejects_segments_of_other_lengths(tmp_path):
    with pytest.raises(ValueError, match="length"):
        fx.write_kld_base(tmp_path / "b.bin", [[1, 2, 3, 4], [1, 2, 3]], torch.zeros(2, 4, 5))


# the rows pass


def test_rows_pass_gives_the_rows_of_one_batch_prefill(config_checkpoint, tmp_path):
    from ttiom.quality.rows import rows_from_logits
    from ttiom.ref import Model, Rounding
    from ttiom.ref.weights import CheckpointSource

    from .conftest import CachedSource

    source = CachedSource(CheckpointSource(config_checkpoint))
    g = torch.Generator().manual_seed(2)
    segments = {
        "a": torch.randint(3, 1000, (10,), generator=g).tolist(),
        "b": torch.randint(3, 1000, (10,), generator=g).tolist(),
    }

    rows, usage = fx.rows_pass(source, segments, Rounding.none(), tmp_path / "kld.bin")

    logits = Model(source, rounding=Rounding.none()).prefill(torch.tensor(list(segments.values())))
    assert rows == {n: rows_from_logits(ids, logits[i]) for i, (n, ids) in enumerate(segments.items())}
    assert usage.wall_s > 0 and usage.peak_rss_anon > 0
    _, _, n_chunk, tokens, _, values = _read_kld_base(tmp_path / "kld.bin")
    assert n_chunk == 2 and tokens.tolist() == segments["a"] + segments["b"]
    lp = logits.double().log_softmax(-1)[:, 5:9]
    assert values.argmax(-1).tolist() == lp.argmax(-1).tolist()


# ista-crosscheck

_SUMMARY = """llama_perplexity: computing over 3 chunks, n_ctx=12, batch_size=12, n_seq=1
====== Perplexity statistics ======
Mean PPL(Q)                   :   7.123456 ±   0.100000
Mean PPL(base)                :   7.000000 ±   0.100000
Cor(ln(PPL(Q)), ln(PPL(base))):  99.10%
Mean ln(PPL(Q)/PPL(base))     :   0.017479 ±   0.001000

====== KL divergence statistics ======
Mean    KLD:   0.012345 ±   0.000500
Maximum KLD:   1.234567

====== Token probability statistics ======
RMS Δp    :  3.210 ± 0.050 %
Same top p: 96.543 ± 0.123 %
"""


@pytest.fixture
def crosscheck_world(tmp_path, monkeypatch):
    """A data dir with an up-to-date ista-rows holding small KL base files, an empty shard 1 of the llama.cpp layout
    (the --model), and a fake llama-perplexity that records its arguments and prints _SUMMARY (or fails with
    FAKE_EXIT)."""
    from ttiom.ref import fixtures

    data, upstream = tmp_path / "data", tmp_path / "upstream"
    rows = data / "ref" / "ista" / "rows"
    rows.mkdir(parents=True)
    upstream.mkdir()
    model = upstream / "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf"
    model.write_bytes(b"")
    (rows / "manifest.json").write_text(json.dumps({"inputs_hash": "abc123"}))
    for mode in ("none", "official"):
        fx.write_kld_base(rows / f"kld-base-{mode}.bin", [list(range(12))] * 3, torch.zeros(3, 12, 5))
    fake = tmp_path / "llama-perplexity"
    fake.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = --version ]; then echo "version: 0.8.0-dev (build 11960, commit 8642541b2)" >&2; exit 0; fi\n'
        f'echo "$@" > {tmp_path}/argv\n'
        f"cat {tmp_path}/summary\n"
        'exit "${FAKE_EXIT:-0}"\n'
    )
    fake.chmod(0o755)
    (tmp_path / "summary").write_text(_SUMMARY)
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    monkeypatch.setenv("TTIOM_LOCKS_HELD", "ram")  # device-run takes no lock
    status = {"ista-rows": "up-to-date"}
    monkeypatch.setattr(fixtures.REGISTRY, "status", lambda name: status[name])
    return tmp_path, rows, fake, model, status


def _crosscheck(capsys, *argv):
    from ttiom.ref import cli

    code = cli.main(["ista-crosscheck", *argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_crosscheck_runs_llama_perplexity_and_writes_the_rounding_entry(crosscheck_world, capsys):
    tmp, rows, fake, model, _ = crosscheck_world

    code, out, err = _crosscheck(capsys, "--llama-perplexity", str(fake), "--model", str(model), "--threads", "8")

    assert code == 0, err
    argv = (tmp / "argv").read_text().split()
    assert argv == [
        "-m", str(model), "--kl-divergence-base", str(rows / "kld-base-none.bin"), "--kl-divergence",
        "-c", "12", "-b", "12", "-ngl", "0", "-t", "8",
    ]  # fmt: skip
    entry = json.loads((rows / "crosscheck.json").read_text())["none"]
    assert entry["positions"] == 3 * 5
    assert entry["mean_kld"] == 0.012345 and entry["same_top_p"] == pytest.approx(0.96543)
    assert entry["ln_ppl_ratio"] == 0.017479 and (entry["ppl"], entry["ppl_base"]) == (7.123456, 7.0)
    assert entry["llama_version"] == "version: 0.8.0-dev (build 11960, commit 8642541b2)"
    assert entry["command"][-len(argv) - 1 :] == [str(fake), *argv]
    assert "device-run" in entry["command"][0] and "--ram" in entry["command"]
    assert entry["command"][entry["command"].index("-m") + 1] == str(model)
    assert entry["ista_rows_inputs_hash"] == "abc123"
    assert "mean KLD 0.012345" in out


def test_crosscheck_keeps_the_other_roundings_entry(crosscheck_world, capsys):
    _, rows, fake, model, _ = crosscheck_world
    assert _crosscheck(capsys, "--llama-perplexity", str(fake), "--model", str(model))[0] == 0
    assert _crosscheck(capsys, "--llama-perplexity", str(fake), "--model", str(model), "--rounding", "official")[0] == 0

    assert set(json.loads((rows / "crosscheck.json").read_text())) == {"none", "official"}


def test_crosscheck_refuses_a_stale_ista_rows(crosscheck_world, capsys):
    tmp, rows, fake, model, status = crosscheck_world
    status["ista-rows"] = "stale"

    code, _, err = _crosscheck(capsys, "--llama-perplexity", str(fake), "--model", str(model))

    assert code == 1 and "ista-rows is stale" in err
    assert not (tmp / "argv").exists() and not (rows / "crosscheck.json").exists()


@pytest.mark.parametrize("broken", ["exit", "output"])
def test_crosscheck_fails_without_writing_when_llama_fails_or_prints_no_summary(
    crosscheck_world, capsys, monkeypatch, broken
):
    tmp, rows, fake, model, _ = crosscheck_world
    if broken == "exit":
        monkeypatch.setenv("FAKE_EXIT", "3")
    else:
        (tmp / "summary").write_text("llama_perplexity: something else\n")

    code, _, err = _crosscheck(capsys, "--llama-perplexity", str(fake), "--model", str(model))

    assert code == 1 and "llama-perplexity" in err
    assert not (rows / "crosscheck.json").exists()


def test_crosscheck_fails_with_1_for_a_binary_that_cannot_run(crosscheck_world, capsys):
    tmp, rows, _, model, _ = crosscheck_world
    not_executable = tmp / "plain-file"
    not_executable.write_text("")

    for path in (tmp / "missing", not_executable):
        code, _, err = _crosscheck(capsys, "--llama-perplexity", str(path), "--model", str(model))
        assert code == 1 and "ttiom-ref: error:" in err and "Traceback" not in err, path
    assert not (rows / "crosscheck.json").exists()


def test_crosscheck_requires_the_model(crosscheck_world, capsys):
    tmp, rows, fake, _, _ = crosscheck_world

    code, _, err = _crosscheck(capsys, "--llama-perplexity", str(fake))

    assert code == 2 and "--model" in err
    assert not (tmp / "argv").exists() and not (rows / "crosscheck.json").exists()


# inputs with an input missing


@pytest.fixture(scope="module")
def small_ista(tmp_path_factory):
    """The five ISTA file names, each a tiny valid GGUF: the inputs read only names, sizes and headers."""
    from gguf import GGUFWriter

    root = tmp_path_factory.mktemp("ista-headers")
    for name in (*fx.ista.shard_files("IQ2_XS"), fx.ista.ENGRAM_FILE):
        writer = GGUFWriter(root / name, "deepseek41")
        writer.add_tensor("x.weight", np.zeros(4, np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    return root


@pytest.mark.parametrize("fixture", ["ista-experts", "ista-rows"])
@pytest.mark.parametrize("case", ["no ista dir", "a gguf missing", "no golden sums or teacher"])
def test_inputs_mark_a_missing_input_and_the_build_fails_with_it(
    fixture, case, small_ista, config_checkpoint, tmp_path, monkeypatch
):
    from ttiom.ref import fixtures

    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(config_checkpoint))
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))  # no refdata, no teacher.tsv
    if case == "no ista dir":
        monkeypatch.delenv("TTIOM_ISTA_DIR", raising=False)
    elif case == "a gguf missing":
        partial = tmp_path / "partial"
        partial.mkdir()
        for f in small_ista.iterdir():
            if "-00003-of-" not in f.name:
                (partial / f.name).symlink_to(f)
        monkeypatch.setenv("TTIOM_ISTA_DIR", str(partial))
    else:
        monkeypatch.setenv("TTIOM_ISTA_DIR", str(small_ista))
    f = fixtures.REGISTRY.fixtures[fixture]

    inputs = f.inputs()

    assert set(inputs) == {"missing"} and inputs["missing"]
    with pytest.raises(ValueError, match=re.escape(f"{fixture}: {inputs['missing']}")):
        f.build(fixtures.Context(fixture, tmp_path / "out", inputs))


# the built fixtures (marks model and ram; they need $TTIOM_DATA_DIR/ref/ista/ from ttiom-ref fixtures)


def _ascending_sum(out: torch.Tensor, picks: torch.Tensor) -> torch.Tensor:
    """Σ over slots of out [T, k, D] from +0, in ascending expert id, in fp32."""
    order = picks.long().argsort(-1)
    ordered = out.gather(1, order[:, :, None].expand(-1, -1, out.shape[-1]))
    acc = torch.zeros(out.shape[0], out.shape[-1])
    for s in range(out.shape[1]):
        acc = acc + ordered[:, s]
    return acc


@pytest.mark.model
@pytest.mark.ram
@pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_ISTA_DIR", "TTIOM_CHECKPOINT_DIR")
def test_built_ista_experts_schema_and_consistency():
    from ttiom import paths
    from ttiom.ref import dump, golden, ista
    from ttiom.ref.weights import config

    root = paths.data_dir() / "ref" / "ista" / "experts"
    manifest = json.loads((root / "manifest.json").read_text())
    source, args = ista.IstaSource(), config()
    d, inter, k = args.dim, args.moe_inter_dim, args.n_activated_experts
    n_s2 = golden.golden_prompt("s2")["n_tokens"]
    assert sorted(int(p.stem[1:]) for p in (root / "full").glob("L*.safetensors")) == list(range(args.n_layers))
    assert sorted(int(p.stem[1:]) for p in root.glob("L*.safetensors")) == list(fx.FAST_LAYERS)
    for layer in range(args.n_layers):
        files = [("full", root / "full" / f"L{layer:02d}.safetensors")]
        if layer in fx.FAST_LAYERS:
            files.append(("fast", root / f"L{layer:02d}.safetensors"))
        for kind, path in files:
            t, meta = dump.read(path)
            sets = json.loads(meta["rows"])
            assert sets == fx.row_sets(n_s2, full=kind == "full")
            n = sum(s["n"] for s in sets)
            shapes = {"x": ((n, d), torch.bfloat16), "picks": ((n, k), torch.int32), "weights": ((n, k), torch.float32)}
            for suffix in ("", "_q8k"):
                shapes[f"routed{suffix}"] = ((n, d), torch.float32)
                if kind == "fast":
                    shapes |= {
                        f"{name}{suffix}": ((n, k, inter), torch.float32) for name in ("gate_pre", "up_pre", "h")
                    }
                    shapes[f"out{suffix}"] = ((n, k, d), torch.float32)
            assert {key: (tuple(v.shape), v.dtype) for key, v in t.items()} == shapes, (kind, layer)
            for role, m in json.loads(meta["matrices"]).items():
                assert (
                    m["type"] == source.index[m["tensor"]].type.name
                    and m["file"] == source.index[m["tensor"]].file.name
                )
                assert m["tensor"] == f"blk.{layer}.ffn_{role}_exps.weight"
            x, picks, weights = fx.golden_rows(layer, sets)
            assert torch.equal(t["x"], x) and torch.equal(t["picks"], picks) and torch.equal(t["weights"], weights)
            if kind == "fast":
                for suffix in ("", "_q8k"):
                    assert torch.equal(t[f"routed{suffix}"], _ascending_sum(t[f"out{suffix}"], t["picks"])), layer
                rel = fx.rel_l2(t["out_q8k"], t["out"])
                assert rel == pytest.approx(manifest["layers"][str(layer)]["rel_l2_out_q8k"], rel=1e-9)
            del t
        entry = manifest["layers"][str(layer)]
        assert entry["rel_l2_out_q8k"] <= 3e-2, (layer, entry)  # Q8_K's own error on h: 0.0203 on layer 5
        roles = {r: source.index[f"blk.{layer}.ffn_{r}_exps.weight"].type.name for r in ("gate", "up", "down")}
        assert entry["types"] == roles


@pytest.mark.model
@pytest.mark.ram
@pytest.mark.needs("TTIOM_DATA_DIR")
def test_built_ista_rows_kl_time_and_memory():
    from ttiom import paths

    root = paths.data_dir() / "ref" / "ista" / "rows"
    passes = json.loads((root / "manifest.json").read_text())["passes"]
    assert set(passes) == {"official", "none"}
    for mode, p in passes.items():
        assert p["wall_s"] <= 4 * 3600 and p["peak_rss_anon"] <= 64e9, mode
        assert p["compare"]["all"]["positions"] == 4995, mode
        assert (root / f"rows-{mode}.tsv").is_file() and (root / f"rows-{mode}.tsv.seg.json").is_file()
    assert 0.07 <= passes["official"]["compare"]["all"]["kl"] <= 0.14


@pytest.mark.model
@pytest.mark.ram
@pytest.mark.needs("TTIOM_DATA_DIR")
def test_built_crosscheck_is_within_the_bounds():
    import math

    from ttiom import paths

    path = paths.data_dir() / "ref" / "ista" / "rows" / "crosscheck.json"
    if not path.is_file():
        pytest.skip("no crosscheck.json: run ttiom-ref ista-crosscheck (002-ENGINE/REF-ISTA-XCHECK)")
    entry = json.loads(path.read_text())["none"]
    assert entry["positions"] == 2495
    assert entry["mean_kld"] <= 0.02 and entry["same_top_p"] >= 0.95 and abs(entry["ln_ppl_ratio"]) <= 0.02
    assert "commit" in entry["llama_version"] and entry["command"]
    assert entry["command"][entry["command"].index("-m") + 1].endswith("-00001-of-00006.gguf")  # the llama.cpp layout
    assert math.isfinite(entry["ppl"])
