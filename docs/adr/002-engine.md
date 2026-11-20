# DeepSeek-V4.1-Flash-1017 engine for Tenstorrent Blackhole + Zen 5

## Two variants per Routed Expert
_Amended by: docs/adr/004-iquants.md, "A Routed Expert's Device Variant also exists in Coded Form"_
_Amended by: docs/adr/retire-native.md, "Routed Experts' Device Variants exist only in Coded Form"_
_Amended by: docs/adr/005-ssd-streaming.md, "Host Variants always live in a Host Cache"_

_Issue: 002-ENGINE_

Each Routed Expert has a Host Variant (ISTA's IQ2_XS GGUF quantization, computed by the CPU from RAM) and a Device Variant (bfp8_b or bfp4_b following ISTA's per-tensor allocation, converted from the original FP4). The device cannot compute ISTA's formats and RAM cannot hold device formats for every expert, so each side gets the best copy it can run.

## Device weights come from the original checkpoint

_Issue: 002-ENGINE_

All device weights are converted from the original FP8/FP4 checkpoint rather than from a quantized GGUF, and dense weights convert losslessly (FP8 → bf16, BF16 → bf16, F32 → fp32). Quality comes before memory bandwidth, since a second card is planned.

## Device Variants are frozen in a Device Pack
_Amended by: docs/adr/004-iquants.md, "Coded Form Device Variants are frozen in a Coded Pack"_
_Amended by: docs/adr/retire-native.md, "The Device Pack holds no Routed Experts"_

_Issue: 002-ENGINE_

Device Variants are converted once and stored as raw tile pages in a GGUF v3 Device Pack instead of being converted at load time. Frozen weights can later be improved by QAT without changing the engine, and an upload becomes a plain read.

## A non-resident expert runs on the CPU

_Issue: 002-ENGINE_

When a selected Routed Expert is not on the device, the CPU computes it from its Host Variant for that step while its Promotion runs in the background. A step never waits for a Promotion, so output depends on placement in normal use; Reproducible Mode fixes placement for tests.

## The engine is a JSONL process
_Amended by: docs/adr/003-server.md, "HTTP serving lives in a separate C++ server process"_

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

## IQ2_XXS Device Variants stay bfp4_b
_Amended by: docs/adr/004-iquants.md, "Coded Form Routed Experts are lossless"_
_Superseded by: docs/adr/retire-native.md, "Routed Experts' Device Variants exist only in Coded Form"_

_Issue: 002-ENGINE/PRECISION-ADOPT_

PRECISION's decision rule would make every Device Variant bfp8_b, since bfp4_b is not free by KL. The user kept the Epic's rule instead: IQ2_XXS → bfp4_b; IQ2_XS, IQ2_S and IQ3_XXS → bfp8_b, all with face rows along K (tiles of W [N, K] as the checkpoint stores it). On the whole final table this costs ΔKL +0.0053 [+0.0030, +0.0078] (KL 0.0318, top-1 93.8 %, against 0.0265, 94.0 % for all-bfp8_b), and in return the Device Pack is ≈ 405.4 GB instead of 577.6 GB, and an all-bfp4_b Hot Expert takes 19.9 MB instead of 37.6 MB, so the Expert Cache holds more Hot Experts. Rejected: all-bfp8_b. Evidence: `002-ENGINE/PRECISION` `findings.md` § Q5 and § Final check.

## v1's KV cache is bf16 and skips the window-KV FP8 rounding

_Issue: 002-ENGINE/PRECISION-ADOPT_

v1 writes the window KV without its FP8 rounding (free: ΔKL −0.0015 [−0.0035, +0.0004], and no fidelity changes, since the compressed part already needs HiFi4), an exception to "Teacher and device repeat the official activation rounding", which otherwise stands. The compressed KV and the index keys are stored bf16, although bfp8_b measured free (exact for the index keys): `sparse_sdpa` reads only ROW_MAJOR bf16 or fp8 KV, the KV Group tensor holds the window rings and the compressed rows together, and the row writes are ROW_MAJOR page copies; bf16 costs 196.6 MB of Expert Cache, and the indexer's per-step TILE copy of the keys may still be bfp8_b, which is exact. Rejected: bfp8_b storage, which needs a `sparse_sdpa` change in tt-metal and a bfp row-write op (`002-ENGINE/PRECISION` `findings.md` § KV cache, § Q3, § Q4; `002-ENGINE/PRECISION-ADOPT/research/device-op-limits.md`).
