# DeepSeek-V4.1-Flash-1017 engine for Tenstorrent Blackhole + Zen 5

## Two variants per Routed Expert

_Issue: 002-ENGINE_

Each Routed Expert has a Host Variant (ISTA's IQ2_XS GGUF quantization, computed by the CPU from RAM) and a Device Variant (bfp8_b or bfp4_b following ISTA's per-tensor allocation, converted from the original FP4). The device cannot compute ISTA's formats and RAM cannot hold device formats for every expert, so each side gets the best copy it can run.

## Device weights come from the original checkpoint

_Issue: 002-ENGINE_

All device weights are converted from the original FP8/FP4 checkpoint rather than from a quantized GGUF, and dense weights convert losslessly (FP8 → bf16, BF16 → bf16, F32 → fp32). Quality comes before memory bandwidth, since a second card is planned.

## Device Variants are frozen in a Device Pack

_Issue: 002-ENGINE_

Device Variants are converted once and stored as raw tile pages in a GGUF v3 Device Pack instead of being converted at load time. Frozen weights can later be improved by QAT without changing the engine, and an upload becomes a plain read.

## A non-resident expert runs on the CPU

_Issue: 002-ENGINE_

When a selected Routed Expert is not on the device, the CPU computes it from its Host Variant for that step while its Promotion runs in the background. A step never waits for a Promotion, so output depends on placement in normal use; Reproducible Mode fixes placement for tests.

## The engine is a JSONL process

_Issue: 002-ENGINE_

The C++ engine reads JSONL requests on stdin, writes results on stdout and diagnostics on stderr; HTTP serving lives in a separate Go server. This keeps networking and chat formatting out of the engine.

## Decode uses full 32-row tiles

_Issue: 002-ENGINE_

v1 decodes one token per step but keeps activations tilized at 32 rows with one row filled, accepting the wasted compute. The free rows are kept for speculative decoding and batching later.

## Built against the tt-metal integration branch

_Issue: 002-ENGINE_

ttiom builds against tt-metal's integration branch `ttiom/main` (upstream plus our fixes), updated from upstream from time to time. Each tt-metal fix is specified first, then lives on its own `ttiom/<slug>` branch; no patches are kept in ttiom.

## Teacher and device repeat the official activation rounding

_Issue: 002-ENGINE_

The Teacher and the device both repeat the activation rounding of DeepSeek's reference code: FP8 before FP8/FP4-weight matmuls, FP8 and FP4 KV, FP4 indexer q/k, FP8 attention output. Matching the original numerics comes before cleaner math, and inputs on the FP8 grid let FP8/FP4 matmuls run in LoFi.

## Device tests compare against the golden data; CPU REF is retained

_Issue: 002-ENGINE/REF/DOCS_

The golden data from DeepSeek's code on the RTX 5090 cannot change and cannot be regenerated after v1, while a CPU REF run takes hours, so device and host tests compare against the golden data and keep running without the GPU. CPU REF stays for what the data cannot hold: the ISTA weights, PRECISION's format emulation, and v2.

## tt-metal fixes stay on their own branches for upstream

_Issue: 002-ENGINE/TTMETAL-BRANCHES_

Each tt-metal fix is on its own `ttiom/<slug>` branch, cut from the upstream commit `ttiom/main` was last updated to, tested and merged into `ttiom/main` through a candidate branch, and kept until upstream merges it, so each fix can be submitted upstream on its own. Rejected: cutting from `ttiom/main` (drags the other fixes in), squashing or cherry-picking into `ttiom/main` (loses the link to the branch), and testing the fix branch alone (it lacks the other fixes ttiom relies on).
