# SPDX-License-Identifier: Apache-2.0
"""The `fast` fixture against the Epic's § Dumps table and the identities between its points.

The table and its layer sets are written here, not taken from ttiom.ref.points or config.json; only the shape
symbols come from inference/config.json."""

import json

import pytest
import torch

from ttiom import paths
from ttiom.ref import dump

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR")]

FIXTURE, PROMPTS, LAYERS, N_DECODE = "fast", ("s1", "s2"), (0, 1, 2, 3, 14, 20, 21, 24, 39), 4

BF16, F32, I64, I32, BOOL = torch.bfloat16, torch.float32, torch.int64, torch.int32, torch.bool
# Epic § Dumps: the layers of each point; None is every layer
EVERY, ENGRAM, KV, INDEX, CAND, STATE = None, (1, 14), (2, 8, 14, 20), (2, 8, 14, 20, 24, 28, 32, 36), (20,), (2, 8, 14)

# Epic § Dumps: point -> (dtype, shape, layers). Shapes use the symbols of the Issue's spec § Tests; strings are
# config.json fields or the symbols T, C, Ctot, W, K, r, hash, ekv.
TABLE = {
    "engram.in": (BF16, ("T", "hc_mult", "dim"), ENGRAM),
    "engram.hash": (I64, ("T", "hash"), ENGRAM),
    "engram.rows": (BF16, ("T", "hash", "engram_head_dim"), ENGRAM),
    "engram.kv": (BF16, ("T", "ekv"), ENGRAM),
    "engram.gate": (F32, ("T", "hc_mult"), ENGRAM),
    "in": (BF16, ("T", "hc_mult", "dim"), EVERY),
    "attn.pre_mix": (F32, ("T", "hc_mult"), EVERY),
    "attn.mix.pre": (F32, ("T", "hc_mult"), EVERY),
    "attn.mix.post": (F32, ("T", "hc_mult"), EVERY),
    "attn.mix.comb": (F32, ("T", "hc_mult", "hc_mult"), EVERY),
    "attn.x": (BF16, ("T", "dim"), EVERY),
    "attn.qr": (BF16, ("T", "q_lora_rank"), EVERY),
    "attn.q": (BF16, ("T", "n_heads", "head_dim"), EVERY),
    "attn.kv": (BF16, ("T", "head_dim"), EVERY),
    "attn.latent": (BF16, ("C", "head_dim"), KV),
    "attn.compress_kv": (BF16, ("C", "head_dim"), KV),
    "indexer.k": (BF16, ("C", "index_head_dim"), KV),
    "indexer.q": (BF16, ("T", "index_n_heads", "index_head_dim"), INDEX),
    "indexer.weights": (BF16, ("T", "index_n_heads"), INDEX),
    "indexer.score": (F32, ("T", "Ctot"), INDEX),
    "indexer.candidates": (BOOL, ("T", "Ctot"), CAND),
    "attn.topk": (I32, ("T", "WK"), EVERY),
    "attn.o": (BF16, ("T", "n_heads", "head_dim"), EVERY),
    "attn.o_a": (BF16, ("T", "o_groups", "o_lora_rank"), EVERY),
    "attn.out": (BF16, ("T", "dim"), EVERY),
    "attn.stream": (BF16, ("T", "hc_mult", "dim"), EVERY),
    "ffn.mix.pre": (F32, ("T", "hc_mult"), EVERY),
    "ffn.mix.post": (F32, ("T", "hc_mult"), EVERY),
    "ffn.mix.comb": (F32, ("T", "hc_mult", "hc_mult"), EVERY),
    "ffn.x": (BF16, ("T", "dim"), EVERY),
    "router.scores": (F32, ("T", "n_routed_experts"), EVERY),
    "router.picks": (I64, ("T", "n_activated_experts"), EVERY),
    "router.weights": (F32, ("T", "n_activated_experts"), EVERY),
    "shared.out": (BF16, ("T", "dim"), EVERY),
    "routed.h": (BF16, ("T", "n_activated_experts", "moe_inter_dim"), EVERY),
    "routed.each": (BF16, ("T", "n_activated_experts", "dim"), EVERY),
    "routed.out": (F32, ("T", "dim"), EVERY),
    "ffn.out": (BF16, ("T", "dim"), EVERY),
    "out": (BF16, ("T", "hc_mult", "dim"), EVERY),
}
# prefill files only, where they are required; decode files have none
CACHE = {
    "cache.window": (BF16, ("window_size", "head_dim"), EVERY),
    "cache.compress_kv": (BF16, ("Ctot", "head_dim"), KV),
    "cache.index_k": (BF16, ("Ctot", "index_head_dim"), KV),
    "cache.kv_state": (F32, ("r", "head_dim"), STATE),
    "cache.score_state": (F32, ("r", "head_dim"), STATE),
}
TOP = {
    "ids": (I64, ("T",)),
    "embed": (BF16, ("T", "dim")),
    "final.x": (BF16, ("T", "dim")),
    "final.norm": (BF16, ("T", "dim")),
    "logits": (F32, ("T", "vocab_size")),
    "argmax": (I64, ("T",)),
}
C_POINTS = {"attn.latent", "attn.compress_kv", "indexer.k"}  # may be absent, or empty, where C = 0


@pytest.fixture(scope="module")
def cfg() -> dict:
    with open(paths.checkpoint_dir() / "inference" / "config.json") as f:
        return json.load(f)


def _in(layers: tuple[int, ...] | None, layer: int) -> bool:
    return layers is None or layer in layers


def _sizes(cfg: dict, layer: int, t: int, start_pos: int, prefill: bool) -> dict[str, int]:
    end, r = start_pos + t, cfg["compress_ratios"][layer]
    w = min(t, cfg["window_size"]) if prefill else cfg["window_size"]
    k = min(cfg["index_topk"], end // r) if r > 0 else 0
    return {
        "T": t,
        "W": w,
        "WK": w + k,
        "C": end // r - start_pos // r if r > 0 else 0,
        "Ctot": end // r if r > 0 else 0,
        "r": r,
        "hash": (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"],
        "ekv": cfg["dim"] * (cfg["hc_mult"] + 1),
    }


def _shape(cfg: dict, symbols: tuple[str, ...], sizes: dict[str, int]) -> tuple[int, ...]:
    return tuple(sizes[s] if s in sizes else cfg[s] for s in symbols)


def _calls(prompt: str):
    """(phase, step, start_pos, T) of the prefill and each decode step."""
    t = len(dump.load_ids(FIXTURE, prompt)["prompt"])
    yield "prefill", None, 0, t
    for k in range(N_DECODE):
        yield "decode", k, t + k, 1


def _check(name: str, tensor: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...], where: str) -> None:
    assert (tensor.dtype, tuple(tensor.shape)) == (dtype, shape), f"{where} {name}"


@pytest.mark.parametrize("prompt", PROMPTS)
def test_every_layer_file_holds_the_points_of_its_layer_with_their_shapes_and_dtypes(cfg, prompt):
    for phase, step, start_pos, t in _calls(prompt):
        for layer in LAYERS:
            where = f"{prompt} {phase} {step} L{layer}"
            got = dump.load(FIXTURE, prompt, phase, layer, step)
            sizes = _sizes(cfg, layer, t, start_pos, phase == "prefill")
            expected = {n: spec for n, spec in TABLE.items() if _in(spec[2], layer)}
            if phase == "prefill":
                expected |= {n: spec for n, spec in CACHE.items() if _in(spec[2], layer)}
            optional = {n for n in C_POINTS if n in expected and sizes["C"] == 0}
            assert expected.keys() - optional <= got.keys() <= expected.keys(), where
            for name, tensor in got.items():
                dtype, symbols, _ = expected[name]
                _check(name, tensor, dtype, _shape(cfg, symbols, sizes), where)

        top = dump.load(FIXTURE, prompt, phase, "top", step)
        assert top.keys() == TOP.keys(), f"{prompt} {phase} {step} top"
        for name, (dtype, symbols) in TOP.items():
            _check(name, top[name], dtype, _shape(cfg, symbols, {"T": t}), f"{prompt} {phase} {step} top")


@pytest.mark.parametrize("prompt", PROMPTS)
def test_the_dumped_points_satisfy_the_identities(prompt):
    ids = dump.load_ids(FIXTURE, prompt)
    assert len(ids["decode"]) == N_DECODE + 1
    argmaxes = []
    for phase, step, _, _ in _calls(prompt):
        files = {layer: dump.load(FIXTURE, prompt, phase, layer, step) for layer in LAYERS}
        for layer, f in files.items():
            where = f"{prompt} {phase} {step} L{layer}"
            nxt = files.get(layer + 1)
            if nxt is not None:
                key = "engram.in" if layer + 1 in ENGRAM else "in"
                assert torch.equal(f["out"].view(torch.int16), nxt[key].view(torch.int16)), f"{where} out"

            # routed.out: the fp32 sum of routed.each from 0, in ascending expert id
            order = f["router.picks"].argsort(dim=-1)
            each = f["routed.each"].gather(1, order[..., None].expand_as(f["routed.each"]))
            acc = torch.zeros_like(f["routed.out"])
            for j in range(each.size(1)):
                acc = acc + each[:, j].float()
            assert torch.equal(acc.view(torch.int32), f["routed.out"].view(torch.int32)), f"{where} routed.out"

            ffn = (f["routed.out"] + f["shared.out"].float()).bfloat16()
            assert torch.equal(ffn.view(torch.int16), f["ffn.out"].view(torch.int16)), f"{where} ffn.out"

            sums = f["router.weights"].double().sum(dim=-1)
            assert torch.allclose(sums, torch.full_like(sums, 1.5), rtol=0, atol=1e-5), f"{where} router.weights"

        top = dump.load(FIXTURE, prompt, phase, "top", step)
        argmaxes.append(int(top["argmax"][-1]))
        if phase == "decode":
            assert top["ids"].tolist() == [argmaxes[-2]], f"{prompt} decode {step}: fed id"
            assert top["ids"].tolist() == [ids["decode"][step]], f"{prompt} decode {step}: ids.json"
    assert argmaxes == ids["decode"]
