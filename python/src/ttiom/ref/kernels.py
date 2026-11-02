# SPDX-License-Identifier: Apache-2.0
# Port of DeepSeek-V4.1-Flash-1017 inference/kernel.py, MIT,
#   sha256 1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455.
# Adapts TileKernels tile_kernels/torch/cast.py and mhc.py (c1cf914a82e6901c679445f872051ce44ac2cc63), MIT.
# Adapts miles miles_plugins/models/deepseek_v4/ops/attention_core.py sparse_attn_torch
#   (e561465d0b9bbf06188b7a5e2020dc7fd691f732), Apache-2.0; changed: the online softmax over kernel.py's 64-wide
#   tiles, a -1e30 floor on the row max, P rounded to bf16 before P.V, IndexError for an index outside [-1, n), a bf16
#   output, an fp32 scale.
# See THIRD_PARTY_NOTICES.md.
"""Plain-torch CPU drop-in for kernel.py: the same names, parameters and defaults.

MODEL installs this module as `kernel` under DeepSeek's model.py, so it takes model.py's operand dtypes. The
rounding goes through the module `rounding` (rounding.fp8_e8m0(...)), so a wrapper installed there sees every call.
"""

import torch

from ttiom.ref import quant, rounding


def _scale_as(scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """fp32 scales in the dtype kernel.py stores: E8M0 as the exponent byte (TileKernels cast.py L302)."""
    if dtype == torch.float8_e8m0fnu:
        return (scale.view(torch.int32) >> 23).to(torch.uint8).view(torch.float8_e8m0fnu)
    return scale.to(dtype)


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
):
    """Block-wise FP8 with power-of-two scales (kernel.py L98-124). inplace=True writes the rounded values into x
    and returns x; otherwise returns (E4M3 codes as float8_e4m3fn, scales in scale_dtype)."""
    N = x.size(-1)
    assert N % block_size == 0
    if scale_fmt is None:
        raise NotImplementedError("act_quant without scale_fmt (unrounded scales) is not emulated; model.py passes it")
    y, scale, code = rounding.fp8_e8m0(x, block_size)
    if inplace:
        x.copy_(y)
        return x
    return code.view(torch.float8_e4m3fn), _scale_as(scale, scale_dtype)


def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    inplace: bool = False,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
):
    """Block-wise FP4 with E8M0 or E4M3 scales (kernel.py L184-204). inplace=True writes the rounded values into x
    and returns x; otherwise returns (codes packed low nibble first as float4_e2m1fn_x2, scales in scale_dtype)."""
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    N = x.size(-1)
    assert N % block_size == 0
    if scale_dtype == torch.float8_e4m3fn:
        y, scale, code = rounding.fp4_e4m3(x, block_size)
    else:
        y, scale, code = rounding.fp4_e8m0(x, block_size)
    if inplace:
        x.copy_(y)
        return x
    return quant.pack_fp4(code).view(torch.float4_e2m1fn_x2), _scale_as(scale, scale_dtype)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [..., K] times b [N, K] transposed, bf16 or fp32 -> bf16 [..., N]: both cast to fp32, a @ b.T in fp32,
    rounded once to bf16. REF and model.py under the shim compute the same bits for already dequantized weights."""
    k = a.size(-1)
    c = a.float().reshape(-1, k) @ b.float().T
    return c.bfloat16().view(*a.shape[:-1], b.size(0))


def fp8_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    block_size: int = 128,
) -> torch.Tensor:
    """C[..., N] = A[..., K] @ B[N, K]^T with A's scales per block_size along K and B's per block_size^2
    (kernel.py L277-307). Both are dequantized exactly, then multiplied by matmul. Scales are decoded by their own
    dtype (E8M0 or fp32); scale_dtype is kept for kernel.py's signature."""
    assert a.is_contiguous() and b.is_contiguous(), "Input tensors must be contiguous"
    assert a_s.is_contiguous() and b_s.is_contiguous(), "Scaling factor tensors must be contiguous"
    assert block_size in (32, 128)
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert K % block_size == 0
    assert a_s.numel() == M * (K // block_size)
    assert b_s.shape == ((N + block_size - 1) // block_size, K // block_size)
    a_deq = quant._dequant_fp8_float(a.view(M, K), a_s.view(M, -1), (1, block_size))
    b_deq = quant._dequant_fp8_float(b, b_s, (block_size, block_size))
    return matmul(a_deq, b_deq).view(*a.shape[:-1], N)


def fp4_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    act_block_size: int = 128,
) -> torch.Tensor:
    """C[..., N] = A_fp8[..., K] @ B_fp4[N, K]^T with A's scales per act_block_size along K and B's E8M0 scales per
    32 along K; B is [N, K/2] packed low nibble first (kernel.py L562-591). Dequantized exactly, then matmul."""
    assert a.is_contiguous() and b.is_contiguous(), "Input tensors must be contiguous"
    assert a_s.is_contiguous() and b_s.is_contiguous(), "Scaling factor tensors must be contiguous"
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert act_block_size in (32, 128)
    assert K % act_block_size == 0
    assert a_s.numel() == M * (K // act_block_size)
    assert b_s.shape == (N, K // 32)
    a_deq = quant._dequant_fp8_float(a.view(M, K), a_s.view(M, -1), (1, act_block_size))
    b_deq = quant._dequant_fp4_float(b, b_s)
    return matmul(a_deq, b_deq).view(*a.shape[:-1], N)


def sparse_attn(
    q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    """Attention of each query over its top-k KV positions, with a sink in the softmax denominator (kernel.py
    L310-403). q bf16 [b, m, h, d], kv bf16 [b, n, d], attn_sink fp32 [h], topk_idxs int32 [b, m, k] where -1 skips.
    Returns bf16 [b, m, h, d]; a row with no valid index gives zeros. Query rows are independent. Follows the
    kernel's online softmax over tiles of 64 indices, with P rounded to bf16 against the running maximum."""
    b, m, h, d = q.shape
    n = kv.shape[1]
    if ((topk_idxs < -1) | (topk_idxs >= n)).any():
        raise IndexError(f"topk_idxs must lie in [-1, {n})")
    block = 64
    # kernel.py L359-360: every tile is 64 wide, the slots past top-k are -1.
    topk_idxs = torch.cat([topk_idxs, topk_idxs.new_full((b, m, -topk_idxs.shape[-1] % block), -1)], dim=-1)
    q = q.float()
    kv = kv.float()

    mask = topk_idxs != -1
    safe_idxs = topk_idxs.masked_fill(~mask, 0).long()
    batch_idx = torch.arange(b, device=q.device).view(b, 1, 1)
    # kernel.py L361-362: a -1 slot reads zeros (masked_fill, so a non-finite kv[0] cannot leak in). In place on the
    # gather's own copy: a second [b, m, K, d] fp32 copy is ~1.3 GB at a query chunk of 1024.
    kv_gathered = kv[batch_idx, safe_idxs].masked_fill_(~mask.unsqueeze(-1), 0)  # [b, m, K, d]

    scale = torch.tensor(softmax_scale, dtype=torch.float32)
    # kernel.py L355: a finite floor on the max, so a row of only -1 gives exp(-inf) = 0, not NaN.
    scores_max = torch.full((b, m, h), -1e30, device=q.device)
    sum_exp = torch.zeros((b, m, h), device=q.device)
    acc = torch.zeros((b, m, h, d), device=q.device)
    for t in range(0, topk_idxs.shape[-1], block):
        kv_tile = kv_gathered[:, :, t : t + block]
        # One batched matmul per (b, m) of a fixed shape, so a row's result does not depend on m.
        scores = torch.einsum("bmhd,bmkd->bmhk", q, kv_tile)
        scores = scores.masked_fill(~mask[:, :, None, t : t + block], float("-inf")) * scale
        scores_max_prev = scores_max
        scores_max = torch.maximum(scores_max_prev, scores.amax(dim=-1))
        alpha = torch.exp(scores_max_prev - scores_max)
        p = torch.exp(scores - scores_max.unsqueeze(-1))
        sum_exp = sum_exp * alpha + p.sum(dim=-1)
        # kernel.py L377: P is rounded to bf16 before P.V; sum_exp sums the fp32 P.
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("bmhk,bmkd->bmhd", p.bfloat16().float(), kv_tile)
    sum_exp = sum_exp + torch.exp(attn_sink.float().view(1, 1, h) - scores_max)
    return (acc / sum_exp.unsqueeze(-1)).bfloat16()


def _sinkhorn_normalize(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    # TileKernels mhc.py L8-15 sinkhorn_normalize_ref.
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


def _split_mixes(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int, post_mult: float, eps: float):
    # TileKernels mhc.py L27-50 mhc_pre_split_mixes_ref, with pre and post as [b, s, hc].
    a, b = mixes.shape[:2]
    scale = torch.cat([scale[0].expand(hc), scale[1].expand(hc), scale[2].expand(hc * hc)])
    mixes = mixes * scale + base
    pre = mixes[:, :, :hc].sigmoid() + eps
    post = mixes[:, :, hc : 2 * hc].sigmoid() * post_mult
    comb = mixes[:, :, 2 * hc :].view(a, b, hc, hc)
    return pre, post, comb


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    """fp32 mixes [b, s, (2 + hc) * hc] -> (pre [b, s, hc], post [b, s, hc], comb [b, s, hc, hc]), in kernel.py
    L426-460's order: pre, post, comb; the row softmax + eps; the column normalization; then sinkhorn_iters - 1
    row/column passes."""
    pre, post, comb = _split_mixes(mixes, hc_scale, hc_base, hc_mult, 2.0, eps)
    return pre, post, _sinkhorn_normalize(comb, sinkhorn_iters, eps)
