# Golden reference data (refdata)

`$TTIOM_DATA_DIR/refdata/` holds the inputs and outputs of DeepSeek's own inference code (`inference/kernel.py` and `model.py`) run on the RTX 5090. It anchors REF, the CPU reference `ttiom.ref`: REF's kernels and model are measured against it (the REF Epic's tier 2 of "identical"). Normal testing compares against this data, not against CPU REF (§ Golden first).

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
  reports/ref-<c>/   manifest.json and <mode>-<prompt>.json: REF against the model sets at commit c (§ Accuracy assessment)
  traces/calibration/ NNNN.trace, NNNN.json, batches/, index.json, manifest.json: the Calibration Set's routing traces (§ Routing traces)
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

C++: `ttiom::test::RefDump` reads the model sets, which use the REF dump layout. `ttiom::test::dense` (`test/support/dense/`) reads them by absolute position, derives the points they lack and holds the metrics, the tie rule and REF's report numbers.

Integrity: `scripts/golden verify` (or `cd $TTIOM_DATA_DIR/refdata && sha256sum -c SHA256SUMS`) fails on a changed, missing or unlisted file, a leftover `*.tmp/`, or a writable set.

`python/tests/ref/test_golden_kernels.py` measures REF's kernels against the kernel sets: `uv run --project python pytest -m long python/tests/ref/test_golden_kernels.py -s` (it is `long`) prints the per-case table.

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
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 900 scripts/golden trace --batch FILE --out OUT.trace
flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 scripts/golden trace --prompt c1 --out OUT.trace
scripts/golden trace --finish STAGING --set traces/calibration   # CPU only, no locks (§ Routing traces)
scripts/golden verify
scripts/golden reports DIR             # DIR/*.json (REF's comparison reports) as reports/ref-<commit>/, CPU only
scripts/golden readme                  # refdata/README.md from docs/REFDATA.md, CPU only
```

- Take the `ram`, then the `gpu` lock (`.cswd/machine.md`), from a commit: a capture refuses uncommitted changes in `tools/golden/` and `python/src/ttiom/` (whose `ttiom.ref` gives the sites, shapes and weight loading).
- `kernels`, `small` and `model` skip sets that exist; `--force` replaces them (the old set stays until the new one is complete). `prompts` refuses to replace `model/prompts.json` (exit 1) unless given `--force`. Each run copies this document to `refdata/README.md`.
- `kernels` runs every case twice and fails on a rerun mismatch or a NaN output. `--check` reruns the stored inputs in a new process and compares bitwise with the stored outputs; it writes nothing.
- A tilelang failure or a kernel race is never patched or worked around by switching versions: it is the user's decision.
- `scripts/golden` exports `TTIOM_GOLDEN_TREE`: the shared venv's editable install follows the last `uv run --project <tree>/tools/golden`, and `ttiom_golden` refuses to import from another tree than the one named. Run every capture of a Worktree through that Worktree's `scripts/golden`.
- The `tools/golden` unit tests need no GPU but need the CUDA venv, so they are not in the Quickcheck (`G` is the prefix below):
  `set -a; . .cswd/machine.env; set +a; G="env TTIOM_GOLDEN_TREE=$PWD UV_PROJECT_ENVIRONMENT=$PWD/.cswd/venv/golden TILELANG_CACHE_DIR=$PWD/.cswd/venv/golden-cache uv run --project tools/golden --locked"; $G pytest tools/golden/tests`
- The model tests run `model.py` in `python -I` subprocesses (`tools/golden/tests/runner.py`), with REF's CPU kernel shim, so the pytest process never mixes the shim with `kernel.py`.
- The GPU self-checks (§ Model sets, § Routing traces) are marked `gpu` and deselected by default:
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 14400 $G pytest -m gpu tools/golden/tests/test_gpu_selfchecks.py -v`
  `flock -w 600 .cswd/locks/ram.lock flock -w 600 .cswd/locks/gpu.lock timeout 3600 $G pytest -m gpu tools/golden/tests/test_gpu_trace.py -v -s`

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
- The teacher sets hold only `manifest.json`, `ids.json` (`decode` = the argmax at the last position) and `prefill/top.safetensors` with `logits` [1000, 129280] f32: the source of the Teacher rows (`ttiom-quality teacher`).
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

Absent by layer: `indexer.score` and `indexer.candidates` exist only at the candidate source, layer 20, where `select_candidate_blocks` runs. The other index sources never call it, and layers 21–24 reuse layer 20's candidates, so the Epic's "`indexer.candidates` in layers 20–24" for `l1` is layer 20's file. A manifest's `absent` lists only the points with no site at all; its `points` and `layers` do not say which layers a point exists in (the files do; `ttiom.ref.points.layers` does too, except for `indexer.score`, which exists only at layer 20).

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

`tools/golden/tests/test_gpu_trace.py` (marked `gpu`, through `scripts/golden`, from a clean commit) checks the trace driver against these sets (§ Routing traces).

`python/tests/ref/test_golden_model_format.py` checks the captured sets from their headers: metadata, required points, shapes, the teacher layout, `s2`'s argmax chain and stream continuity, and `l1-inject`'s table, rows and `first_pos`. Its tests marked `model` read `l1-inject`'s values (GBs): the derived `routed.out`, the equality with `l1`, the candidate filter beyond 16,384 positions and stream continuity at every position.

## Routing traces

`ttiom-golden trace` records only the Gate's `router.picks` and `router.weights` of `model.py` layer-streamed, into routing traces (`docs/formats.md` § Routing trace), for the Usage Profile. `ttiom-ref profile trace --source golden` (PROFILE/PIPELINE) runs it once per batch, each under its own `ram` and `gpu` locks, and stages the run in `$TTIOM_DATA_DIR/staging/traces/calibration/`.

- `trace --batch FILE --out NNNN.trace [--layers N] [--managed-memory]`: the batch file is `{"batch", "layers", "documents": [{"session", "ids", "decode"}]}`. Its documents (several B = 1 prefills, teacher-forced; the `decode` spans only label records) run in one pass over the checkpoint. `layers`, when given, must equal `--layers` (default 40). Managed memory is used when the longest document has more than 12,288 tokens, or with `--managed-memory`.
- `trace --prompt NAME --out OUT.trace`: one golden prompt as session 0, prefill only.
- Writes `OUT.trace.tmp` (`ttiom.ref.traces.TraceWriter`, writer `ttiom-golden trace`), then the sidecar `OUT.json` (through `.tmp`), then renames the trace. A batch is complete when `OUT.trace` exists: an existing one is refused before CUDA is touched, and a leftover `.tmp` or a sidecar without its trace is replaced. Exit 1 on a refusal (also for a malformed batch or uncommitted changes, before any GPU work), 3 when the GPU runs out of memory, with nothing written.
- The sidecar: `batch` (null for `--prompt`), `layers`, `documents` (`session`, `tokens`), `tokens`, `wall_s` (from the process start to the trace written and hashed), `build_s` (to the model built), `load_s` (reading weights), `tokens_per_s`, `peak_gpu_bytes`, `allocator`, `max_seq_len`, `adaptations`, `trace_sha256`, `provenance`.
- `trace --finish STAGING --set traces/calibration` (CPU only) checks, before anything moves, that every `batches/NNNN.json` has its `NNNN.trace` and `NNNN.json` and nothing else is a trace or `*.tmp`; each `trace_sha256`; `layers` 40 (fast runs are never finished); one clean `ttiom_commit`, `uv_lock_sha256` and `upstream_sha256` for all; `index.json`; no existing set; STAGING outside `refdata/` on its filesystem. It writes `manifest.json` (`set`, the shared `provenance` with `utc_first` and `utc_last`, `layers`, per batch its file, sessions, tokens, `wall_s`, `build_s`, `peak_gpu_bytes` and `allocator`, total `tokens` and `wall_s`, `adaptations`, `index`), renames STAGING to `refdata/traces/calibration/` and makes it read-only (`store.adopt`). An interrupted finish completes on a rerun.

**Adaptations** of the trace driver (`ttiom_golden.trace`), on top of the model sets' (§ Model sets › Adaptations), none of which changes a value:
- layer-major: layer i runs for every document of the batch, then layer i + 1. Between layers each document keeps its `h`, `pre_mix`, Engram hashes and `model.py`'s `shared_attn` fields (`topk_idxs`, `candidates`, and copies of the source caches' rows that `compress_kv` and `index_k` alias), restored before its next layer;
- a layer's Routed Experts are loaded once per batch, the union of its documents' picks;
- the pass stops after the last layer's Gate: that layer's Routed Experts, the final norm and the head never run;
- `max_seq_len` from the longest document (cache sizes only).

`test_gpu_trace.py` checks `c1` alone, and one batch of `s2`, `c1`, the first 6,000 ids of `l1` and `m1` (`max_seq_len` 6,144), bitwise against their sets' `router.picks` and `router.weights`, and prints the sidecar's timings. It skips when `tools/golden/uv.lock` differs from the sets'. The GPU-free tests (`test_trace.py`) check the driver against `Streamed.forward` on the CPU with REF's kernel shim.

## Accuracy assessment

How a later Issue judges an implementation (a device path, a quantized format, a C++ port) against `refdata`. REF, CPU `ttiom.ref`, is itself measured against the same sets (§ Noise floor): an implementation is judged against REF's own gap to the GPU, not against zero.

### Which set answers which question

| Question | Set | How |
|---|---|---|
| Is one kernel right? | `kernels/*` | the case's inputs through the kernel; bitwise for the roundings, the bounds of `python/tests/ref/test_golden_kernels.py` for the others |
| Is one layer right? | `model/real/s2`, `cs1` (every point, every layer), `small/*` | `per-layer` (each layer on the golden input) or `chain` (each point on the golden value of the previous one) |
| Is a kernel inside a layer right? | the call records of `s2`, `cs1` (layers 0, 2, 14, 20, 39; prefill and decode step 0) and `small/*` (every call) | `replay_calls` |
| Is the model right end to end? | `s1`, `s2`, `c1`, `c2`, `cs1`, `cs2` | `forced`: KL and top-1 of the logits with the golden top-k choices; `free` for the drift |
| Long-context coding | `cs1` (3,800 ids), `cs2` (15,217 ids, `core` points of the last 256 rows), `c1`, `c2` (code, 2,000 ids, 32 decode steps) | `forced` |
| Long prompts | `m1`, `l1` (`core`, `l1`: last 64 rows), `l1-inject` (17,000 ids, every position at layers 2, 3, 8, 14, 20, 21, 24 and 39) | device runs; `per-layer` and injected tests on `l1-inject` (GOLDEN-EXTRA). REF needs hours of CPU for them |
| The Teacher's quality segments | `teacher-*` (prefill logits only) | `ttiom-quality teacher` writes the Teacher rows from them into `$TTIOM_DATA_DIR/teacher/` |

### The modes

The comparison hook is registered before any forcing, so every mode measures the implementation's own value at each point, then hands on what the mode says. Decode always feeds the golden ids (`ids.json`'s `decode`).

| Mode | Replaced by the golden value | Measures |
|---|---|---|
| `free` | nothing | the drift of a free run |
| `forced` | `attn.topk`, `router.picks` | the arithmetic of the whole model on the GPU's discrete choices |
| `per-layer` | `forced` plus each layer's input: `in` (at Engram layers `engram.in`, the Engram step's input), `attn.pre_mix` (the previous Block's ffn pre mix, half of a layer's input), and at each KV source `cache.compress_kv` and `cache.index_k`, after that layer: the source runs on its own compressor, the later layers on the golden shared KV | one layer on the golden input |
| `chain` | every captured point, after its comparison | the ops between two captured points |

Why `forced` and `free` cannot have tight bounds: every FP8/FP4 activation rounding turns a last-bit difference into a whole code step near a rounding boundary, and the differences grow layer by layer. REF against REF with one fp32 summation-order change in its GEMM gives the same size of gap as REF against the GPU (planning probes of GOLDEN-CHECK). Only `chain` and `per-layer` isolate an implementation's error from this amplification.

### The tools

```python
from ttiom.ref import golden

info = golden.golden_prompt("cs1")                 # or "small/engram/r0": ids, decode, n_tokens, last_n, points, path
golden.load("cs1", "decode", 20, step=3)           # one dump file as {point: tensor}; layer "top" for the head
golden.kl(golden_logits, other_logits)             # per position, float64, KL(golden || other)
golden.top1_agreement(a, b)
golden.topk_sets_equal_modulo_ties(golden_idx, other_idx, other_scores)
forcing = golden.TeacherForcing(model, "cs1", points=("attn.topk", "router.picks"), inputs=False); ...; forcing.close()
report = golden.compare(model, "cs1", "forced")    # the JSON report; golden.failures(report), golden.BOUNDS
golden.replay_calls("s2", "prefill", 14)           # the layer's kernel-call records rerun through ttiom.ref.kernels
```

- `ttiom-ref golden-compare --prompt P --mode M [--decode N] [--json OUT]` runs `compare` on REF and prints the summary and the first failure (exit 1). A small prompt runs on its set's own `checkpoint/`.
- `compare` takes any object with REF's `Model` hook interface (`add_hook`, `prefill`, `decode`, `args`, `source`). A device path that cannot run hooks compares through its own dumps: C++ reads the same files with `ttiom::test::RefDump`, and the metrics are the ones above.
- A report holds per position the KL and top-1; per (phase/step, layer, point) the rel. L2, max abs and identical fraction of float points (over the entries finite in both, with `nonfinite_equal`), the equality of `ids`, `engram.hash` and `argmax`, and for the set points `rows`, `unequal`, `untied` and the `gaps` of the untied rows; `sets` sums them per layer; `missing` lists golden points the model never fired.
- Under `last_n` (`cs2`, `l1`) only the stored rows are compared and forced; the logits are compared on `logits_rows` and the decode steps.

### Top-k choices: sets modulo ties

`attn.topk`, `router.picks` and `indexer.candidates` are choices, compared as sets of valid indices (−1 dropped): two rows agree when the sets are equal, or have the same size k and every index in their symmetric difference scores exactly the k-th largest score. The order inside a row is not compared, but forcing hands on the golden order, since `sparse_attn`'s online softmax depends on it.

The scores are the model's own, as the choice saw them: `router.scores` + `ffn.gate.bias` for `router.picks` (golden has no `router.scores`); for `attn.topk`, the window columns must be equal and the compressed ones, minus the window offset (T in the prefill, `window_size` in decode), are judged on the `indexer.score` of the layer's index source; for `indexer.candidates`, the block maxima of `indexer.score` with the query's newest block pinned, as `select_candidate_blocks` ranks them. `gaps` tells how far from a tie an untied row is: the largest |score − k-th score| of a differing index, relative to the row's largest |score|.

Ties are exact for `router.picks` and `indexer.candidates`, and for `attn.topk` where its index source's scores are the forced golden ones (layer 20, the only layer with a golden `indexer.score`, in `chain`). Elsewhere (layers 2, 8, 14, 24, 28, 32, 36 and the layers that reuse them, and layer 20 when not forced) the model's own bf16 scores decide, and they differ from the GPU's by about 3e-3 (rel. L2): there a differing `attn.topk` index ties when its score is within `golden.TIE_TOL` = 1e-2 of the row's largest |score| from the k-th score (`tie_tol` in the report; user's decision of 2026-11-02). Measured on the small sets in `chain`, the gaps of the rows exact ties do not explain are at most 4.4e-3.

### Noise floor

REF's measured gap to the GPU, `reports/ref-0ebe2be93af7ceb32af461234dfa48ce35aa7a24/` (REF's `python/src/ttiom/ref` tree `721551cd`, the manifest's `ref_tree`; CPU torch 2.15.0, official rounding; one JSON per run, with every point, layer and position). Bounds are the user's decisions of 2026-11-02 (`golden.bound`: `BOUNDS`, less `REPORTED_ONLY`); runs without a bound are measurements only. The coding sessions' `forced` runs are reported only: their gap is far over the short prompts' bound with every layer within its own (below). The run commit is kept by the git tag `refdata/reports-0ebe2be`. Each report's `bound` and `failures`, and the manifest's per-run `bound` and `pass` (null for a run that is reported only), come from `ttiom.ref.golden` at the manifest's `bounds_tree` (`4aec6757`), which re-evaluated the stored reports without a rerun; where the run commit's own bounds judged otherwise (`per-layer` `cs1`, L14 `out` over 5e-3, with that layer's call replay; `forced` `cs1` and `cs2`), the report keeps that verdict as `failures_at_run`.

End to end, real model (KL(golden‖REF) and top-1 over every position with golden logits; the decode steps are fed the golden ids):

| Mode | Prompt | Positions | Mean KL, prefill / decode | Max KL | Top-1, prefill / decode | Bound: mean KL ≤ 0.05, top-1 ≥ 85 % | Wall | Peak RssAnon |
|---|---|---|---|---|---|---|---|---|
| `forced` | `s1` | 16 + 4 | 1.3e-2 / 2.8e-2 | 0.10 | 93.8 % / 100 % | met | 316 s | 18.8 GB |
| `forced` | `s2` | 200 + 4 | 6.2e-3 / 1.9e-2 | 0.12 | 97.0 % / 100 % | met | 935 s | 30.9 GB |
| `forced` | `c1` | 2,000 + 32 | 4.2e-3 / 8.4e-5 | 0.60 | 98.8 % / 100 % | met | 2,475 s | 35.6 GB |
| `forced` | `c2` | 2,000 + 32 | 6.7e-3 / 6.9e-6 | 0.95 | 98.6 % / 100 % | met | 2,349 s | 28.0 GB |
| `forced` | `cs1` | 3,800 + 32 | 0.32 / 5.3e-3 | 17 | 83.4 % / 96.9 % | reported only (0.32, 83.5 %) | 3,055 s | 35.9 GB |
| `forced` | `cs2` | 256 + 32 | 1.3 / 4.1e-3 | 13 | 58.2 % / 96.9 % | reported only (1.18, 62.5 %) | 3,003 s | 34.5 GB |
| `free` | `s2` | 200 + 4 | 1.8e-2 / 7.5e-3 | 0.45 | 96.0 % / 100 % | — | 930 s | 25.7 GB |
| `free` | `cs1` | 3,800 + 32 | 0.81 / 1.1e-2 | 20 | 73.9 % / 96.9 % | — | 3,073 s | 37.0 GB |
| self-gap: REF against REF′ (GEMM K summed in two fp32 halves), both `forced` | `cs1` | 3,800 | 0.32 (median 2.2e-2) | 11.5 | 82.9 % | reported only: noise | 1,890 s + 1,887 s | 23.1 GB |

- The coding sessions' prefills are far from the GPU although every layer is close (below). The gap is spread over the whole prefill (`cs1`: median KL 2.4e-2, 332 of 3,800 positions over 1), not at a few positions, and the hidden states are no further from golden than in decode, where KL stays at 5e-3 (`out` rel. L2 about 0.1 from layer 12 on, in both). The self-gap row settles it: a last-bit change in REF's own GEMMs moves `cs1`'s forced logits as far from REF (mean KL 0.317, median 2.2e-2, 330 positions over 1, top-1 82.9 %) as REF is from the GPU (0.319, 2.4e-2, 332, 83.4 %), so the gap is noise that this prompt amplifies, not a defect (GOLDEN-CHECK `research/cs1-self-gap.md`). `cs2` also keeps REF's own top-k in its first 14,961 rows (only the last 256 have golden choices), so the attention of the compared rows sees a drifted cache.
- `forced` `out` grows from 2–6e-3 at layer 0 to 0.3 at layer 39 on every real prompt (0.5 for `cs2`).

One layer at a time, prefill (`per-layer`: bound `out` ≤ 1e-2, other points ≤ 5e-2; `chain`: every point ≤ 5e-3, sets modulo ties):

| Mode | Prompt | `out`, max (layer) | Worst other points | Logits | Bound |
|---|---|---|---|---|---|
| `per-layer` | `s2` | 2.0e-3 (L0) | `shared.out` 3.7e-2, `attn.out` 3.6e-2 (L20) | mean KL 1.2e-5, top-1 99.5 % | met |
| `per-layer` | `cs1` | 5.6e-3 (L14); L0–L13 2.4–5.0e-3, L15–L39 ≤ 2.4e-3 | `shared.out` 4.2e-2, `attn.out` 3.9e-2 (L20) | mean KL 2.9e-4, top-1 99.4 % | met |
| `chain` | `s2` | 0 | `attn.latent` 2.3e-3 (L20), `indexer.score` 2.1e-3 (L20) | mean KL 1e-11 | met |
| `chain` | `cs1` | 0 | `attn.latent` 2.3e-3 (L20), `indexer.k` 1.1e-3 (L2) | mean KL 4e-12 | met |

- Within a layer the gap grows at each activation rounding: `cs1` L14, from inputs 3e-6 away, `attn.o` 5.8e-4, FP8, `attn.o_a` 4.4e-3, FP8, `attn.out` 1.0e-2, and `shared.out` 2.6e-2. The kernel-call records of L14 (and of L20 and L39 of `s2`) replay within the kernel sets' bounds (worst rel. L2 9.2e-5, `act_quant` bitwise): the gap is not inside a kernel.
- Layer 20 is the noisiest point source: its compressor (ratio 1) is a bf16 `F.linear`, `attn.latent` differs by 2.3e-3, and FP4 rounding makes `attn.compress_kv` 2.0e-2. Layers 21–39 attend over it, which is why `per-layer` forces the shared KV.

Top-k choices, REF's own against golden (rows whose sets differ / of those, not explained by ties):

| Run | `attn.topk` | `router.picks` | `indexer.candidates` |
|---|---|---|---|
| `chain` `s2` / `cs1` | 0 / 0; 70,402 / 0 of 152,000 (all within `TIE_TOL`) | 7 / 0; 14 / 0 | 0 |
| `per-layer` `s2` / `cs1` | 0; 77,038 / 7,020 of 152,000 | 39 / 33 of 8,000; 1,521 / 1,509 of 152,000 | 0 |
| `forced` `s1`, `s2` | 0 | 21 %, 22 % of the rows | 0 |
| `forced` `c1`, `c2`, `cs1` | 59 %, 59 %, 76 % of the rows | 30 %, 29 %, 45 % | 0 |

Small configs (`model/small`, 5 layers with random weights, prefill of 300 and 8 decode steps; each run takes 3–6 s):

| Prompt | `chain`: worst point | `chain`: sets | `forced`: mean KL, top-1 | `free`: mean KL, top-1 |
|---|---|---|---|---|
| `noengram/r0` | `indexer.score` 3.3e-3 | `attn.topk` 59 differing rows, all ties | 2.9e-3, 79.2 % | 3.7e-2, 66.2 % |
| `noengram/r1` | `indexer.score` 3.4e-3 | 52, all ties | 2.4e-3, 85.1 % | 2.8e-2, 73.7 % |
| `engram/r0` | `indexer.score` 3.4e-3 | 59, all ties | 2.9e-3, 78.6 % | 3.3e-2, 70.8 % |
| `engram/r1` | `indexer.score` 3.4e-3 | 61, all ties | 2.3e-3, 84.4 % | 3.3e-2, 68.8 % |

The random-weight configs amplify a last-bit difference about ×10 per layer, so their `forced` and `free` numbers say little about the real model; their `chain` runs (`python/tests/ref/test_golden_small.py`, `long`: `ctest --test-dir build -R '^pytest_long$'`) are exact except for the bf16 score points.

### Adding a golden set (while the RTX 5090 exists)

- Add the prompt to `model/prompts.json` (`tools/golden/src/ttiom_golden/prompts.py`, `scripts/golden prompts --force`) and its plan to `ttiom_golden.sets.PLAN`, commit, then `scripts/golden model --prompts <name>` under the `ram` and `gpu` locks (§ Capturing). Existing sets are skipped; the capture writes `<set>.tmp/`, renames it, makes it read-only and adds its files to `SHA256SUMS`. `scripts/golden verify` checks the whole tree.
- Budget: 500 GB for `refdata/`; 184 GB are in use with `l1-inject` and the reports. `du -sb $TTIOM_DATA_DIR/refdata` is the current use. An `all`-points set costs 15–20 MB per prompt id over 40 layers (`cs1`: 74 GB for 3,800 ids and 32 decode steps), a `core` set about a third of that (`c2`: 9 GB for 2,000 ids).
- A new REF comparison: run `compare` (or `python/tests/ref/test_golden_real.py`) from a clean commit, then `scripts/golden reports <dir>` publishes it as a new `reports/ref-<commit>/`; earlier reports stay.

### After v1, when the RTX card is gone

Everything here keeps working on the CPU: reading the sets, the metrics, `compare`, `replay_calls`, the reports and `verify`. Only new captures (`kernels`, `small`, `model`, `--check`, the GPU self-checks) need the card. The sets cannot be regenerated: back them up.

## Golden first

A CPU REF run of the real model takes hours, and this data cannot change, so tests compare against the golden sets:

- Device and host tests read the golden sets: `ttiom.ref.golden` in Python, `ttiom::test::RefDump` in C++.
- A test runs CPU REF only for what the data cannot hold: other weights (REF-ISTA's ISTA weights), PRECISION's format emulation, and work after v1.
- CPU REF's fixtures `fast`, `full` and `long` are not rebuilt for v1; `ttiom-ref fixtures` stays as the path for v2. `rounding` is rebuilt alone, in seconds, when ROUNDING extends it.
- REF on ISTA's IQ2_XS GGUF (`--source ista`, `ttiom.ref.ista`) builds `$TTIOM_DATA_DIR/ref/ista/`: `ista-rows` (REF-ISTA's Teacher rows in both roundings, their KL to the Teacher, and llama.cpp KL base files; `ttiom-ref ista-crosscheck` adds `crosscheck.json`, llama-perplexity on the same weights, on ISTA's llama.cpp-layout copy, given as `--model`) and `ista-experts` (the Host Variant expert FFNs on the golden `ffn.x` and router picks, plain and with Q8_K activations, for HOSTEXP and MOE). Both take hours; any change under `python/src/ttiom/ref/` makes them stale.

### Which set tests which part

| Part | Golden source |
|---|---|
| rounding | `kernels/rounding` and the `calls/` records |
| GEMMs | `kernels/gemm` and `calls/` |
| `sparse_attn` | `kernels/sparse_attn` and `calls/` |
| Sinkhorn and mixes | `kernels/sinkhorn` and the mix points |
| attention, compressor, indexer, router, Shared and Routed Experts, Engram, caches, head | the `all` sets `s1`, `s2`, `c1`, `cs1` |
| chained end-to-end runs | every prompt |
| long context | `l1-inject`, `l1`, `cs2` |
| Teacher | `teacher-*` |

The sets are described in § Kernel sets and § Model sets.

### Points the sets lack

- `routed.out`: the fp32 sum of `routed.each` in ascending expert id, from +0, bitwise on any device (§ Model sets, "Derived `routed.out`").
- `attn.stream`: `hc_post(attn.out, in, attn.mix.post, attn.mix.comb)` in bf16 (`ttiom.ref.model.hc_post`, `Block.hc_post` L971-975); `in` is the stream after the Engram step at Engram layers.
- `router.scores`, and `indexer.score` outside layer 20: the tie rule takes the scores of the implementation under test (§ Top-k choices).

The full list of absent points is § Model sets, "Absent points".

### Device bounds

A device bound is set by REF's measured gap to the GPU, never against zero. REF's number for the same prompt, mode and phase comes from `refdata/reports/` (§ Noise floor), and a device test prints it beside the device's.

- Per layer, with the golden inputs fed (`per-layer`'s forcing, § The modes): block `out` rel. L2 ≤ 8.8e-2 (user, 2026-11-06: 1.25 × the worst a run measures, rounded up): the worst is 7.03e-2, `l1-inject` L39 decode at ~17,000 positions (DENSE/STACK; its Shared Expert output is 1.3e-1 there); on `s2` and `c1` the worst is 4.35e-2 (`c1` L15 decode), and the block's `out` follows the device's streams after the attention's `hc_post` (ATTN: 2.85e-2 at `s2` L0 decode). REF itself meets 1e-2 (REF's worst: 5.6e-3, `cs1` L14).
- Chained end to end (`forced`), on the same prompt and phase as REF's number:
  - mean KL ≤ max(0.05, 2 × REF's mean KL);
  - top-1 disagreement ≤ max(15 %, 2 × REF's disagreement), i.e. top-1 ≥ min(85 %, 1 − 2 × (1 − REF's top-1)).

The top-1 floors this gives for the prefill (§ Noise floor):

| Prompt | REF's top-1 | Device floor |
|---|---|---|
| `s1`, `s2`, `c1`, `c2` | 93.8–98.8 % | 85 % |
| `cs1` | 83.4 % | 66.8 % |
| `cs2` | 58.2 % | 16.4 % |

In decode every prompt's REF top-1 is ≥ 96.9 %, so the floor is 85 %. On the coding sessions the chained bounds catch only gross bugs; the per-layer bound is the precise check.
