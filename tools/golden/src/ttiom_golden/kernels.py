# SPDX-License-Identifier: Apache-2.0
"""The kernel sets refdata/kernels/<set>/: kernel.py's calls on the GPU with model.py's conventions (scale_fmt
"ue8m0", E8M0 scales, block 32), inputs built on the CPU from one seed per case (docs/REFDATA.md § Kernel sets).

Call forms, the 16-head sparse_attn loop and the grouping checks come from the REF Epic's GPU probes
(research/gpu-golden-probes/probe*.py).
"""

import contextlib
import json
import zlib
from dataclasses import dataclass, field

import torch
from ttiom.ref import quant, rounding

SETS = ("rounding", "gemm", "sparse_attn", "sinkhorn")
INPUTS = {
    "rounding": ("x",),
    "gemm": ("a", "a_s", "b", "b_s"),
    "sparse_attn": ("q", "kv", "attn_sink", "topk_idxs"),
    "sinkhorn": ("mixes", "hc_scale", "hc_base"),
}
E8M0 = torch.float8_e8m0fnu
BLOCK = 32  # model.py fp8_block_size

ROUNDING = {"fp8_e8m0_32": ("fp8_e8m0", 32), "fp4_e8m0_32": ("fp4_e8m0", 32), "fp4_e4m3_16": ("fp4_e4m3", 16)}
ROUNDING_N_RANDOM = 2**20
GEMM_M = (1, 32, 77, 300)
GEMM_NK = ((256, 5120), (5120, 2304))
ATTN = {"n900_topk640": (900, 640, 0.1), "n4096_topk640": (4096, 640, 0.0), "n300_topk128": (300, 128, 0.0)}
ATTN_QUERIES, ATTN_HEADS, ATTN_DIM = 16, 64, 512
ATTN_SCALE = ATTN_DIM**-0.5
ATTN_EARLY_END = 48  # row 1: valid indices end before slot 64, the kernel's tile
SINKHORN = {"rows1024": 1024}
SINKHORN_ARGS = {"hc_mult": 4, "sinkhorn_iters": 20, "eps": 1e-6}  # inference/config.json
_FINITE_E4M3 = torch.tensor([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=torch.uint8)


@dataclass
class Case:
    set: str
    name: str
    kernel: str
    args: dict
    inputs: dict[str, torch.Tensor]
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def metadata(self) -> dict[str, str]:
        base = {"set": self.set, "case": self.name, "kernel": self.kernel, "args": json.dumps(self.args)}
        return base | self.extra


def _gen(set_name: str, case: str) -> torch.Generator:
    """One seed per case, from its name, so adding a case changes no other case."""
    return torch.Generator().manual_seed(zlib.crc32(f"{set_name}/{case}".encode()))


def _e8m0_bytes(low: int, high: int, shape, gen) -> torch.Tensor:
    return torch.randint(low, high + 1, shape, generator=gen, dtype=torch.uint8).view(E8M0)


def _rounding_cases() -> list[Case]:
    out = []
    for name, (variant, block) in ROUNDING.items():
        x = rounding.cases(variant, ROUNDING_N_RANDOM)
        args = {"block_size": block, "inplace": True}
        args |= {"scale_dtype": "float8_e4m3fn"} if variant == "fp4_e4m3" else {}
        args |= {"scale_fmt": "ue8m0", "scale_dtype": "float8_e8m0fnu"} if variant == "fp8_e8m0" else {}
        kernel = "act_quant" if variant == "fp8_e8m0" else "fp4_act_quant"
        extra = {"variant": variant, "block": str(block), "n_random": str(ROUNDING_N_RANDOM), "seed": "0"}
        out.append(Case("rounding", name, kernel, args, {"x": x}, extra))
    return out


def _activations(m: int, k: int, gen) -> tuple[torch.Tensor, torch.Tensor]:
    """act_quant(x, 32, "ue8m0", E8M0) of random bf16 rows with magnitudes log-uniform in [2^-4, 2^4], through
    REF's rounding, which equals the GPU's bit for bit (the rounding set checks it)."""
    magnitude = torch.exp2(torch.rand(m, 1, generator=gen) * 8 - 4)
    x = (torch.randn(m, k, generator=gen) * magnitude).bfloat16()
    _, scale, code = rounding.fp8_e8m0(x, BLOCK)
    return code.view(torch.float8_e4m3fn), (scale.view(torch.int32) >> 23).to(torch.uint8).view(E8M0)


def _gemm_cases() -> list[Case]:
    out = []
    for kernel in ("fp8_gemm", "fp4_gemm"):
        for n, k in GEMM_NK:
            for m in GEMM_M:
                name = f"{kernel}_m{m}_n{n}_k{k}"
                gen = _gen("gemm", name)
                a, a_s = _activations(m, k, gen)
                if kernel == "fp8_gemm":
                    b = _FINITE_E4M3[torch.randint(0, len(_FINITE_E4M3), (n, k), generator=gen)]
                    b = b.view(torch.float8_e4m3fn)
                    b_s = _e8m0_bytes(120, 129, (-(-n // BLOCK), k // BLOCK), gen)
                    args = {"scale_dtype": "float8_e8m0fnu", "block_size": BLOCK}
                else:
                    b = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8).view(
                        torch.float4_e2m1fn_x2
                    )
                    b_s = _e8m0_bytes(120, 129, (n, k // 32), gen)
                    args = {"scale_dtype": "float8_e8m0fnu", "act_block_size": BLOCK}
                out.append(Case("gemm", name, kernel, args, {"a": a, "a_s": a_s, "b": b, "b_s": b_s}))
    return out


def _topk(n: int, topk: int, masked: float, gen) -> torch.Tensor:
    """int32 [1, queries, topk]: unique indices per row in random order (as topk gives); row 0 all -1, row 1 valid
    only in its first ATTN_EARLY_END slots, and a `masked` share of the other rows' slots -1."""
    rows = torch.stack([torch.randperm(n, generator=gen)[:topk] for _ in range(ATTN_QUERIES)]).int()
    rows[0] = -1
    rows[1, ATTN_EARLY_END:] = -1
    if masked:
        drop = torch.rand(ATTN_QUERIES - 2, topk, generator=gen) < masked
        rows[2:][drop] = -1
    return rows.unsqueeze(0)


def _sparse_attn_cases() -> list[Case]:
    out = []
    for name, (n, topk, masked) in ATTN.items():
        gen = _gen("sparse_attn", name)
        inputs = {
            "q": torch.randn(1, ATTN_QUERIES, ATTN_HEADS, ATTN_DIM, generator=gen).bfloat16(),
            "kv": torch.randn(1, n, ATTN_DIM, generator=gen).bfloat16(),
            "attn_sink": torch.rand(ATTN_HEADS, generator=gen) * 8 - 4,
            "topk_idxs": _topk(n, topk, masked, gen),
        }
        out.append(Case("sparse_attn", name, "sparse_attn", {"softmax_scale": ATTN_SCALE}, inputs))
    return out


def _sinkhorn_cases() -> list[Case]:
    out = []
    hc = SINKHORN_ARGS["hc_mult"]
    for name, rows in SINKHORN.items():
        gen = _gen("sinkhorn", name)
        inputs = {
            "mixes": torch.randn(1, rows, (2 + hc) * hc, generator=gen),
            "hc_scale": torch.rand(3, generator=gen),
            "hc_base": torch.randn((2 + hc) * hc, generator=gen),
        }
        out.append(Case("sinkhorn", name, "hc_split_sinkhorn", dict(SINKHORN_ARGS), inputs))
    return out


@contextlib.contextmanager
def default_dtype(dtype: torch.dtype):
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def build(set_name: str) -> list[Case]:
    """The cases of a set, inputs on the CPU. Built under fp32 as the default dtype, so the bytes do not depend on
    the caller's default (rounding.cases and the random draws use it)."""
    builders = {
        "rounding": _rounding_cases,
        "gemm": _gemm_cases,
        "sparse_attn": _sparse_attn_cases,
        "sinkhorn": _sinkhorn_cases,
    }
    with default_dtype(torch.float32):
        return builders[set_name]()


# --- GPU side: run a case with kernel.py ---


def _unpack_nibbles(q: torch.Tensor) -> torch.Tensor:
    b = q.view(torch.uint8)
    return torch.stack([b & 0x0F, b >> 4], dim=-1).flatten(-2)


def _run_rounding(K, case: Case, x: torch.Tensor) -> dict[str, torch.Tensor]:
    variant, block = ROUNDING[case.name]
    if variant == "fp8_e8m0":
        y = K.act_quant(x.clone(), block, "ue8m0", E8M0, True)
        q, s = K.act_quant(x, block, "ue8m0", E8M0)
        code, scale = q.view(torch.uint8).cpu(), quant.e8m0_to_float(s.cpu())
        values = code.view(torch.float8_e4m3fn).float()
    else:
        scale_dtype = torch.float8_e4m3fn if variant == "fp4_e4m3" else E8M0
        y = K.fp4_act_quant(x.clone(), block, True, scale_dtype=scale_dtype)
        q, s = K.fp4_act_quant(x, block, scale_dtype=scale_dtype)
        code = _unpack_nibbles(q.cpu())
        scale = s.cpu().float() if variant == "fp4_e4m3" else quant.e8m0_to_float(s.cpu())
        values = quant.FP4_TABLE[code.long()]
    y = y.cpu()
    # The in-place values must be the out-of-place codes times their scales (+-0 equal).
    expected = (values * scale.repeat_interleave(block, dim=-1)).bfloat16()
    if not torch.equal(y.float(), expected.float()):
        raise CaptureError(f"rounding/{case.name}: in-place y differs from code * scale")
    return {"y": y, "scale": scale, "code": code}


def _run(K, case: Case, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    with default_dtype(torch.bfloat16):  # generate.py's default: the GEMMs output in it
        return _run_bf16(K, case, inputs)


def _run_bf16(K, case: Case, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    from ttiom_golden.upstream import sparse_attn_grouped

    g = {k: v.cuda() for k, v in inputs.items()}
    if case.set == "rounding":
        return _run_rounding(K, case, g["x"])
    if case.set == "gemm":
        if case.kernel == "fp8_gemm":
            c = K.fp8_gemm(g["a"], g["a_s"], g["b"], g["b_s"], E8M0, BLOCK)
        else:
            c = K.fp4_gemm(g["a"], g["a_s"], g["b"], g["b_s"], E8M0, act_block_size=BLOCK)
        return {"c": c.cpu()}
    if case.set == "sparse_attn":
        o = sparse_attn_grouped(g["q"], g["kv"], g["attn_sink"], g["topk_idxs"], case.args["softmax_scale"])
        return {"o": o.cpu()}
    pre, post, comb = K.hc_split_sinkhorn(g["mixes"], g["hc_scale"], g["hc_base"], **case.args)
    return {"pre": pre.cpu(), "post": post.cpu(), "comb": comb.cpu()}


class CaptureError(RuntimeError):
    pass


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _grouping_checks(K, case: Case, o: torch.Tensor) -> dict[str, bool]:
    """Decision 7 of the plan: four direct 16-head kernel.sparse_attn calls (made in reverse order) equal the
    grouped result; the first 8 heads alone (one call, padded to 16 by kernel.py) equal heads 0-7 of it."""
    from ttiom_golden.upstream import sparse_attn_grouped

    q, kv, sink, idx = (case.inputs[k].cuda() for k in INPUTS["sparse_attn"])
    scale = case.args["softmax_scale"]
    direct = {
        i: K.sparse_attn(q[:, :, i : i + 16].contiguous(), kv, sink[i : i + 16].contiguous(), idx, scale).cpu()
        for i in reversed(range(0, ATTN_HEADS, 16))
    }
    eight = sparse_attn_grouped(q[:, :, :8].contiguous(), kv, sink[:8].contiguous(), idx, scale).cpu()
    return {
        "grouped_equals_four_direct_16_head_calls": _same_bits(torch.cat([direct[i] for i in sorted(direct)], 2), o),
        "heads_0_7_alone_equal_the_64_head_result": _same_bits(eight, o[:, :, :8].contiguous()),
    }


def _check_outputs(where: str, first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]):
    for key, t in first.items():
        if t.is_floating_point() and torch.isnan(t).any():
            raise CaptureError(f"{where}: {key} holds NaN")
        if not _same_bits(t, second[key]):
            raise CaptureError(f"{where}: {key} differs between runs")


def capture(K, set_name: str, log=print) -> tuple[dict, dict]:
    """Run every case of a set twice, check NaN, determinism and (sparse_attn) the grouping; returns the files
    and manifest fields for store.write_set."""
    files, cases, checks = {}, [], {}
    for case in build(set_name):
        where = f"{set_name}/{case.name}"
        first = _run(K, case, case.inputs)
        second = _run(K, case, case.inputs)
        _check_outputs(where, first, second)
        if set_name == "sparse_attn":
            with default_dtype(torch.bfloat16):
                checks[case.name] = _grouping_checks(K, case, first["o"])
            if not all(checks[case.name].values()):
                raise CaptureError(f"{where}: grouping check failed: {checks[case.name]}")
        files[case.name] = (case.inputs | first, case.metadata)
        shapes = {k: [list(t.shape), str(t.dtype).removeprefix("torch.")] for k, t in (case.inputs | first).items()}
        cases.append({"name": case.name, "kernel": case.kernel, "args": case.args, "tensors": shapes})
        log(f"{where}: ok")
    manifest = {"set": set_name, "inputs": list(INPUTS[set_name]), "cases": cases, "runs_bitwise_equal": 2}
    if set_name == "sparse_attn":
        manifest["adaptations"] = ["sparse_attn in groups of 16 heads (ttiom_golden.sparse_attn_grouped)"]
        manifest["checks"] = checks
    return files, manifest


def check(K, set_name: str, tensors_of, log=print) -> int:
    """Rerun the stored inputs of every case of a set and compare bitwise with the stored outputs (and NaN).
    tensors_of(case_name) -> the stored tensors. Returns the number of cases."""
    n = 0
    for case in build(set_name):
        stored = tensors_of(case.name)
        case.inputs = {k: stored[k] for k in INPUTS[set_name]}
        outputs = {k: v for k, v in stored.items() if k not in INPUTS[set_name]}
        _check_outputs(f"{set_name}/{case.name} (stored vs rerun)", outputs, _run(K, case, case.inputs))
        log(f"{set_name}/{case.name}: rerun bitwise equal")
        n += 1
    return n
