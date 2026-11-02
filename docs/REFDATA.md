# Golden reference data (refdata)

`$TTIOM_DATA_DIR/refdata/` holds the inputs and outputs of DeepSeek's own inference code (`inference/kernel.py` and `model.py`) run on the RTX 5090. It anchors REF, the CPU reference `ttiom.ref`: REF's kernels and model are measured against it (the REF Epic's tier 2 of "identical").

The RTX card leaves this machine after v1. From then on the data **cannot be regenerated**, and CPU REF plus these files stay the reference. The data is written once and made read-only; backing it up is the user's job.

## Layout

```
refdata/
  README.md          this document, as of the last capture
  SHA256SUMS         every file under refdata/ except itself, by relative path
  kernels/<set>/     manifest.json and <case>.safetensors: one kernel.py call per case
  model/prompts.json the golden prompts' ids (§ Prompts)
  model/small/<cfg>/ manifest.json, checkpoint/ and the prompts r0/, r1/ (§ Model sets)
  model/real/<set>/  manifest.json, ids.json, prefill/, decode/{kk}/, calls/ (§ Model sets)
```

- One safetensors file per case. Metadata (strings): `set`, `case`, `kernel`, `args` (JSON of the non-tensor arguments), `source` = `golden`, plus per-set keys.
- FP8 (E4M3), FP4 (packed `float4_e2m1fn_x2`, two values per byte, low nibble first, as torch stores them) and E8M0 tensors are stored as their raw bytes in U8; the metadata key `dtype.<tensor>` names the torch dtype. Other tensors keep their dtype.
- Inputs come from a CPU `torch.Generator` with one seed per case (from the case's name), then move to the GPU.
- Each set is written to `<set>.tmp/`, renamed, then made read-only (files 0444, directories 0555, nested ones too).
- `manifest.json`: `set`, `inputs` (the input tensor names; the rest are outputs), `cases` (name, kernel, args, tensor shapes and dtypes), `runs_bitwise_equal`, `provenance`, and for `sparse_attn` the `adaptations` and grouping `checks`.

### Provenance

`provenance` in every manifest (`scripts/golden env` prints it):

| Field | From |
|---|---|
| `upstream_sha256` | the pinned sha256 of `inference/{model,kernel,engram,convert}.py`, `inference/config.json`, `encoding/encoding.py`, `tokenizer.json` and the index in `$TTIOM_CHECKPOINT_DIR`; a capture refuses other files |
| `tilelang`, `torch`, `cuda_runtime`, `nvcc` | the golden venv and `$CUDA_HOME/bin/nvcc` |
| `gpu`, `compute_capability` | torch (sm_120 = `[12, 0]`; anything else is refused) |
| `nvidia_kernel_module`, `libcuda`, `libcuda_version` | `/proc/driver/nvidia/version` and the mapped `libcuda.so.1`; they differ while the machine awaits a reboot after a driver upgrade |
| `uv_lock_sha256`, `ttiom_commit`, `tools_golden_tree` | `tools/golden/uv.lock`, `git rev-parse HEAD` (`-dirty` with uncommitted changes), the git tree of `tools/golden` |
| `command`, `utc`, `deviations` | the run; a deviation is any change to upstream code that can change a value (none so far) |

## Reading it

Python, from the CPU project (no GPU needed):

```python
from ttiom.ref import golden

tensors, meta = golden.read(golden.refdata_dir() / "kernels/gemm/fp8_gemm_m77_n256_k5120.safetensors")
golden.manifest("kernels/gemm")["cases"]
golden.identical_fraction(a, b)   # bit-identical share, +0 == -0
golden.ulp_distance(a, b)         # bf16 only, elementwise int64 steps on ordered bits
golden.rel_l2(a, b), golden.max_abs(a, b)   # b is the golden tensor; float64
```

C++: `ttiom::test::RefDump` reads the model sets, which use the REF dump layout.

Integrity: `scripts/golden verify` (or `cd $TTIOM_DATA_DIR/refdata && sha256sum -c SHA256SUMS`) fails on a changed, missing or unlisted file, a leftover `*.tmp/`, or a writable set.

`python/tests/ref/test_golden_kernels.py` measures REF's kernels against the kernel sets: `uv run --project python pytest python/tests/ref/test_golden_kernels.py -s` prints the per-case table.

## Capturing (while the RTX 5090 exists)

The tool is `tools/golden/`, its own uv project (torch 2.11.0+cu130, tilelang 0.1.12, upstream's pin), run through `scripts/golden`. Its venv is `<main checkout>/.cswd/venv/golden` and tilelang's kernel cache `.cswd/venv/golden-cache`, never in the tree.

```sh
scripts/golden env                     # provenance JSON; checks CUDA and sm_120
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/golden kernels
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/golden kernels --check
scripts/golden prompts                 # model/prompts.json, CPU only, no locks (§ Prompts)
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 86400 scripts/golden small
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 86400 scripts/golden model --prompts s1
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 86400 scripts/golden model --prompts l1-inject --managed-memory
scripts/golden verify
```

- Take the `ram`, then the `gpu` lock (`.cswd/machine.md`), from a commit: a capture refuses uncommitted changes in `tools/golden/` and `python/src/ttiom/` (whose `ttiom.ref` gives the sites, shapes and weight loading).
- `kernels`, `small` and `model` skip sets that exist; `--force` replaces them (the old set stays until the new one is complete). `prompts` refuses to replace `model/prompts.json` (exit 1) unless given `--force`. Each run copies this document to `refdata/README.md`.
- `kernels` runs every case twice and fails on a rerun mismatch or a NaN output. `--check` reruns the stored inputs in a new process and compares bitwise with the stored outputs; it writes nothing.
- A tilelang failure or a kernel race is never patched or worked around by switching versions: it is the user's decision.
- `scripts/golden` exports `TTIOM_GOLDEN_TREE`: the shared venv's editable install follows the last `uv run --project <tree>/tools/golden`, and `ttiom_golden` refuses to import from another tree than the one named. Run every capture of a Worktree through that Worktree's `scripts/golden`.
- The `tools/golden` unit tests need no GPU but need the CUDA venv, so they are not in the Quickcheck (`G` is the prefix below):
  `set -a; . .cswd/machine.env; set +a; G="env TTIOM_GOLDEN_TREE=$PWD UV_PROJECT_ENVIRONMENT=$PWD/.cswd/venv/golden TILELANG_CACHE_DIR=$PWD/.cswd/venv/golden-cache uv run --project tools/golden --locked"; $G pytest tools/golden/tests`
- The model tests run `model.py` in `python -I` subprocesses (`tools/golden/tests/runner.py`), with REF's CPU kernel shim, so the pytest process never mixes the shim with `kernel.py`.
- The GPU self-checks (§ Model sets) are marked `gpu` and deselected by default:
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 14400 $G pytest -m gpu tools/golden/tests/test_gpu_selfchecks.py -v`

## Kernel sets

All calls use model.py's conventions: `scale_fmt="ue8m0"`, `scale_dtype=float8_e8m0fnu`, block 32, bf16 default dtype.

### `kernels/rounding/`

`x` = `ttiom.ref.rounding.cases(variant, 2**20)`: REF's edge-case blocks, then 2^20 random values (2,048 rows), bf16 [N, 512].

| Case | Call | N |
|---|---|---|
| `fp8_e8m0_32` | `act_quant(x, 32, "ue8m0", float8_e8m0fnu)` | 2,077 |
| `fp4_e8m0_32` | `fp4_act_quant(x, 32)` | 2,096 |
| `fp4_e4m3_16` | `fp4_act_quant(x, 16, scale_dtype=float8_e4m3fn)` | 2,055 |

Saved: `x`, `y` (the in-place call), `scale` f32 (decoded from the out-of-place scale tensor), `code` u8 [N, 512] (E4M3 bytes, or E2M1 nibbles unpacked low nibble first). Metadata `variant`, `block`, `n_random`, `seed` as REF's `rounding` fixture. The capture checks that `y` equals code × scale.

### `kernels/gemm/`

`fp8_gemm` and `fp4_gemm`, M ∈ {1, 32, 77, 300}, (N, K) ∈ {(256, 5120), (5120, 2304)}; cases `<kernel>_m<M>_n<N>_k<K>`.

- `a`, `a_s`: `act_quant` of random bf16 rows with magnitudes log-uniform in [2^-4, 2^4] (computed with REF's bitwise-equal rounding).
- `b`: random finite E4M3 codes [N, K], or random FP4 bytes [N, K/2]; `b_s`: E8M0 in [2^-7, 2^2], per 32×32 block (FP8) or per 32 along K (FP4).
- `c`: bf16 [M, N].

### `kernels/sparse_attn/`

h = 64, d = 512, 16 queries, softmax scale 512^-0.5; `q`, `kv` bf16 standard normal, `attn_sink` f32 uniform in [−4, 4].

| Case | KV positions | top-k | −1 slots |
|---|---|---|---|
| `n900_topk640` | 900 | 640 | about 10 % of rows 2–15 |
| `n4096_topk640` | 4096 | 640 | rows 0–1 only |
| `n300_topk128` | 300 | 128 | rows 0–1 only |

`topk_idxs` int32 [1, 16, k]: unique indices per row in random order; row 0 is all −1, row 1 is valid only in slots 0–47 (before the kernel's 64-wide tile ends). `o` bf16 [1, 16, 64, 512].

`kernel.py`'s `sparse_attn` needs 141 KB of shared memory at h = 64 and sm_120 allows 99 KB, so it is called in 16-head groups (`ttiom_golden.sparse_attn_grouped`), an adaptation that changes no value. Each capture checks it bitwise and records it in `checks`: four direct 16-head calls equal the grouped result, and the first 8 heads alone (padded to 16 by `kernel.py`) equal heads 0–7.

### `kernels/sinkhorn/`

`rows1024`: `hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, 20, 1e-6)` (config.json), `mixes` f32 [1, 1024, 24] standard normal, `hc_scale` uniform in [0, 1), `hc_base` standard normal. Saved: `pre`, `post` [1, 1024, 4], `comb` [1, 1024, 4, 4], f32.

## Prompts

`model/prompts.json` holds the token ids of the golden prompts (the REF Epic's § Golden data) and of TEACHER's five quality segments. `scripts/golden prompts` builds it on the CPU (`ttiom_golden/prompts.py`) from a commit, like `kernels`. The file holds no time or commit, so a rerun with `--force` writes the same bytes.

| Prompt | Recipe | Ids |
|---|---|---|
| `s1`, `s2`, `m1`, `l1` | REF's parity prompts, `ttiom.ref.prompts.ids(name)` (the Epic's § Fixtures) | 200, 1,200, 17,000 for `s2`, `m1`, `l1` |
| `c1` | BOS plus the first 1,999 tokens of `$TTIOM_CHECKPOINT_DIR/inference/kernel.py` | 2,000 |
| `c2` | BOS plus the first 1,999 tokens of DeepGEMM's `csrc/apis/gemm.hpp` at `5081f851` (`/home/rlew/tt/src/ttiom.ref/DeepGEMM`) | 2,000 |
| `cs1`, `cs2` | `encode_messages(messages, thinking_mode="thinking")` of `tools/golden/prompts/cs{1,2}.json`, then tokenized | ≈ 4,000, ≈ 15,000 |
| `teacher-code`, `-docs`, `-english`, `-multilingual`, `-agent` | the first 1,000 ids of Strata's `data/quant_quality/v1/<segment>.txt` at `46c152a1` (`/home/rlew/tt/src/ttiom.ref/Strata`), **no BOS** | 1,000 |

- Tokens come from HF `tokenizers` on the checkpoint's `tokenizer.json`, with no special tokens added; BOS is id 0.
- The DeepGEMM and Strata checkouts are pinned by their HEAD and each file's sha256; the command refuses others.
- `cs1.json` and `cs2.json` are coding-agent sessions in `encoding.py`'s test-case format (`{thinking_mode, tools, messages}`), with the tools `read_file`, `run_command` and `apply_patch`. `source` records the ttiom commit whose files the `read_file` results show, and in `modified` the files the scenario changed. Command outputs are real runs on that commit. Each session ends after a tool result, where the assistant continues.
- Each entry is `{ids, source_files, n_tokens, logits_only}`, in the table's order. `source_files` maps each source to its sha256: `$TTIOM_CHECKPOINT_DIR/<path>`, `DeepGEMM@<sha>/<path>`, `Strata@<sha>/<path>`, or a repository path.
- `logits_only` is true for the Teacher segments only: their capture keeps the prefill logits, with no points and no decode.

```python
from ttiom_golden import prompts

prompts.load()          # {name: ids}, after checking the file's sha256 against SHA256SUMS
prompts.logits_only()   # the names flagged logits_only
```

## Model sets

DeepSeek's unmodified `model.py`, `engram.py` and `kernel.py` on the RTX 5090: the logits, the dump points `model.py` exposes, and kernel-call records. They are REF's model-level golden standard (GOLDEN-CHECK compares REF against them).

### Layout

Each set directory uses REF's dump layout (the REF Epic's § Dumps, `ttiom.ref.dump`): `prefill/L{ll}.safetensors`, `prefill/top.safetensors`, `decode/{kk}/L{ll}.safetensors`, `decode/{kk}/top.safetensors` and `ids.json` (`{"prompt": [...], "decode": [...]}`, `n_decode` + 1 greedy ids, ties to the lowest id). `ttiom.ref.golden.read`, `ttiom.ref.dump.read` and `RefDump` read the files.

- Tensors drop B (B = 1) and keep `model.py`'s dtypes and the shapes of `ttiom.ref.points`.
- Metadata: DUMP's nine keys (`fixture` = the set path, `prompt`, `phase`, `step`, `start_pos`, `first_pos`, `layer`, `rounding` = `official`, `commit`) plus `source` = `golden`.
- With `last_n` = N, the prefill keeps the last N rows of the positional points (`first_pos` = T − N) and the head computes only those N rows; `C`/`Ctot`/window/state points stay whole.
- Where a file's positional points keep different rows (a rule plan, below), `first_pos` is the earliest first row of the file, and each point that starts later adds `first_pos.<point>`. Rows are always the last ones of the call.
- `calls/prefill/L{ll}/NNNN-<kernel>.safetensors` and `calls/decode/{kk}/L{ll}/...`: one file per `kernel.py` call, numbered in call order per layer. Tensors: the arguments by parameter name (`a`, `a_s`, `x`, `q`, `kv`, `topk_idxs`, `mixes`, ...), the outputs `out` or `out.0`, `out.1`, ...; an in-place call (`inplace=True`) has `before.x` and `after.x`. Weight operands are not copied: the metadata `weights` (JSON) names their checkpoint tensors (`b` = `layers.2.attn.wq_a.weight`, `b_s` = `...scale`). More metadata: `kernel`, `call`, `module` (the running submodule, e.g. `layers.2.attn.wq_a`) and `args` (JSON of the other arguments). The `sparse_attn` record is the grouped call (below).
- `manifest.json`: `set` (its path), the prompt (`name`, `n_tokens`, `n_decode`, `logits_only`, `cut`), `points` (every point some file holds), `layers`, `last_n` (null for a rule plan), `logits_rows`, `absent` (requested points without a site, with the reason), `derived` (derived points and how), `calls`, `max_seq_len`, `adaptations`, `deviations` (none), `allocator`, `prompts_sha256`, `wall_seconds`, `peak_gpu_bytes` and `provenance`. A small config's manifest holds its `config` and one such entry per prompt.
- `select` in the manifest (`l1-inject`'s; the other sets' manifests lack it): `{"prefill" | "decode": {"L00" … "L39" | "top": {point: first_pos, or null for C, Ctot, window and state points}}}`, from the files written. `decode` is step 0's; every step holds the same points. A point a layer lacks is not listed.

### Prompts and points

`ttiom_golden.sets.PLAN`, keyed by set name, the REF Epic's § Golden data. A set's `Plan` is uniform (its points at every layer, all 40, with one `last_n`) or made of `Rule`s: points at given layers (top points take none) with the last N prefill rows or every position, in given phases; where rules overlap, the most rows win. `Plan.prompt` names the prompts.json entry when it differs from the set's name. `ttiom-golden model --prompts` takes set names.

| Prompt | Points | `last_n` | Decode | Call records |
|---|---|---|---|---|
| `s1` | `all` | | 4 | |
| `s2` | `all` | | 4 | layers 0, 2, 14, 20, 39; prefill and decode step 0 |
| `m1` | `core` | | 4 | |
| `l1` | `core` + `indexer.candidates` (layer 20 only) | 64 | 4 | |
| `c1` | `all` | | 32 | |
| `c2` | `core` | | 32 | |
| `cs1` | `all` | | 32 | as `s2` |
| `cs2` | `core` | 256 | 32 | |
| `l1-inject` (prompt `l1`) | rules, below | | 32 | |
| `teacher-*` (the `logits_only` entries) | `logits` only, no layer file | | 0 | |

- `l1-inject`: `l1`'s 17,000 ids again with points at every position for long-context per-layer and injected tests (GOLDEN-EXTRA), captured with `--managed-memory` as `l1` was, ≈ 45 GB. Its prefill:

  | Layers | Rows | Points |
  |---|---|---|
  | all 40 | every position | `routed.out` (derived), `router.picks`, `router.weights`, `attn.topk` |
  | 1, 14 | every position | `in`, `engram.in`, `engram.hash`, `engram.rows`, `engram.kv`, `engram.gate` |
  | 2, 3, 8, 14, 20, 21, 24, 39 | every position | every `all` point except `attn.q`, `attn.o`, `attn.o_a`, `routed.h`, `routed.each`; C-row and `cache.*` points whole |
  | all 40 | last 1,024 | `core` |
  | top | last 1,024 | `logits`, `argmax`, `final.x`, `final.norm`; `ids` and `embed` at every position |

  Each decode step holds `all` at every layer, with `routed.out` derived. The last 64 prefill rows, the logits and the first 4 decode steps equal `l1`'s bitwise (same ids, kernels, allocator and `max_seq_len`).
- The teacher sets hold only `manifest.json`, `ids.json` (`decode` = the argmax at the last position) and `prefill/top.safetensors` with `logits` [1000, 129280] f32: TEACHER's golden cross-check.
- `model/small/{noengram,engram}/`: `checkpoint/` (`ttiom.ref.testing.write_checkpoint(dir, config, seed=0)`; `noengram` is MODEL's acceptance config, `engram` adds Engram before layers 1 and 3), and prompts `r0`, `r1`: 300 ids, `torch.randint(0, vocab, (300,), generator=torch.Generator().manual_seed(i))`. Each is a prefill and 8 greedy decode steps, points `all`, every layer, call records in every layer and call.
- `ttiom-golden model` refuses to run unless every prompts.json entry is a set's prompt or flagged `logits_only`, and every set's prompt is in prompts.json. It also refuses, before it builds the model, a set whose estimated size (`sets.estimate_bytes`, from `ttiom.ref.points`) is over its plan's `budget`; only `l1-inject` has one, 60·10^9 bytes.

**Point map.** The sites are PORT-CHECKS's `ttiom.ref.testing.SITES` (module hooks, wrappers on the `kernel` functions `model.py` imported, a wrapper on `select_candidate_blocks`, and `torch.sigmoid` while `Engram.forward` runs). `ttiom_golden.capture.Capture` subclasses its `Recorder`, so the golden capture and REF's port-equivalence test record the same sites; a CPU test checks that the two give bitwise equal values.

**Absent points** (`testing.NO_SITE`), with no module, kernel or module-level-function boundary in `model.py`:

| Point | Why |
|---|---|
| `attn.stream` | `hc_post`'s result inside `Block.forward` (L988) |
| `router.scores` | the scores inside `Gate.forward` (L813-818) |
| `routed.out` | `y` inside `MoE.forward` before the shared expert is added (L902-905); derived in `l1-inject` (below) |
| `indexer.weights` | `weights_proj`'s output lacks the scale L556 applies inline |

**Derived `routed.out`** (`l1-inject` only, listed under `derived`): the fp32 sum of `routed.each` in ascending expert id of `router.picks`, from +0, as `MoE.forward`'s `y[idx] += …` (L896-901) adds them: the same IEEE adds, so it is exact on any device (`ttiom_golden.capture.routed_out`). The capture checks bf16(`routed.out` + `shared.out`) = `ffn.out` bitwise in every file that holds all three, before writing it; a test checks the derivation on all of `s2`.

Absent by layer: `indexer.score` and `indexer.candidates` exist only at the candidate source, layer 20, where `select_candidate_blocks` runs. The other index sources never call it, and layers 21–24 reuse layer 20's candidates, so the Epic's "`indexer.candidates` in layers 20–24" for `l1` is layer 20's file. A manifest's `absent` lists only the points with no site at all; its `points` and `layers` do not say which layers a point exists in (`ttiom.ref.points.layers` and the files do).

### Adaptations

Each manifest lists those it used. Only the head's can change a value, in the last bits; any other change to upstream code would be a deviation (none).

- `sparse_attn` runs in groups of 16 heads (`ttiom_golden.sparse_attn_grouped`, § Kernel sets), installed as `model.sparse_attn`.
- `l1-inject`'s head runs on its last 1,024 rows in 64-row chunks aligned to the end, so its last chunk is `l1`'s exact call (one 1,024-row call matched `l1`'s 64-row call in only ~7 % of the logits, GOLDEN-EXTRA's probe).
- The head runs with `full_logits=True`, on the last `logits_rows` positions when `last_n` is set: model.py's `full_logits` path, one fp32 `F.linear` over those rows. generate.py's head computes only the last row (M = 1), and cuBLAS's result for a row depends on M, so the prefill's last row of `logits` can differ from generate.py's in the last bits (about 95 % of the elements, by up to ~1e-5, in a probe at T = 16 to 1,000). `decode[0]` in `ids.json` is the argmax of this path, and the decode steps continue from it.
- The real model is layer-streamed (`ttiom_golden.stream.Streamed`): `Transformer.forward`'s loop, one `Block` at a time. All 40 Blocks and their caches live on the GPU; their parameters are placeholders until a call loads that layer's tensors (through convert.py's mapping with MP = 1, which renames nothing: `wo_a` dequantized as convert.py does, experts viewed as FP4) and frees them after it. Every call passes all layers in order (`shared_attn` hands data down).
- Routed Experts are loaded in a `Gate` hook, the picked ones only; `MoE.forward` skips the others.
- Engram rows are gathered on the host by byte range and dequantized by `ParallelEngramEmbedding.forward` itself, on a table of just those rows.
- `max_seq_len` = max(4,096, T + `n_decode` rounded up to 1,024): only cache sizes change. `temperature` = 0 (greedy).
- `NgramHashState` gets `ttiom.ref.tokenizer`'s adapter of HF `tokenizers` in place of transformers' `AutoTokenizer`.
- `--managed-memory`: torch allocates through `cudaMallocManaged` (`ttiom_golden.managed`, a pluggable allocator built with `nvcc`), so a prompt over the card's 32 GB spills to host RAM. Used only for the prompts whose manifests name it. `--cut` (the fallback) keeps the first 1,024·k ids that fit and records `cut`.

### Self-checks

`tools/golden/tests/test_gpu_selfchecks.py` (marked `gpu`, command in § Capturing), each model run in its own process:
- `small/engram`: the streamed driver equals `Transformer.forward` bitwise in every point and the logits, in the prefill and 2 decode steps; the gathered Engram rows equal the full table;
- determinism: `s1` with 4 decode steps, captured twice, gives identical files: every tensor's bytes and every metadata entry (safetensors writes metadata keys in a per-process hash order, so the files' bytes differ);
- managed memory: the `s2` prefill (with its call records) is identical in the same sense under both allocators.

The GPU-free tests check the same driver and capture on the CPU with REF's kernel shim, against `ttiom.ref.testing.DeepSeekReference.points(SITES)`.

`python/tests/ref/test_golden_model_format.py` checks the captured sets from their headers: metadata, required points, shapes, the teacher layout, `s2`'s argmax chain and stream continuity, and `l1-inject`'s table, rows and `first_pos`. Its tests marked `model` read `l1-inject`'s values (GBs): the derived `routed.out`, the equality with `l1`, the candidate filter beyond 16,384 positions and stream continuity at every position.
