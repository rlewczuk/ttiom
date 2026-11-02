# Golden reference data (refdata)

`$TTIOM_DATA_DIR/refdata/` holds the inputs and outputs of DeepSeek's own inference code (`inference/kernel.py`, later `model.py`) run on the RTX 5090. It anchors REF, the CPU reference `ttiom.ref`: REF's kernels and model are measured against it (the REF Epic's tier 2 of "identical").

The RTX card leaves this machine after v1. From then on the data **cannot be regenerated**, and CPU REF plus these files stay the reference. The data is written once and made read-only; backing it up is the user's job.

## Layout

```
refdata/
  README.md          this document, as of the last capture
  SHA256SUMS         every file under refdata/ except itself, by relative path
  kernels/<set>/     manifest.json and <case>.safetensors: one kernel.py call per case
  model/prompts.json the golden prompts' ids (§ Prompts)
```

GOLDEN-MODEL adds the model sets under `model/`.

- One safetensors file per case. Metadata (strings): `set`, `case`, `kernel`, `args` (JSON of the non-tensor arguments), `source` = `golden`, plus per-set keys.
- FP8 (E4M3), FP4 (packed `float4_e2m1fn_x2`, two values per byte, low nibble first, as torch stores them) and E8M0 tensors are stored as their raw bytes in U8; the metadata key `dtype.<tensor>` names the torch dtype. Other tensors keep their dtype.
- Inputs come from a CPU `torch.Generator` with one seed per case (from the case's name), then move to the GPU.
- Each set is written to `<set>.tmp/`, renamed, then made read-only (files 0444, directories 0555).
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
scripts/golden verify
```

- Take the `ram`, then the `gpu` lock (`.cswd/machine.md`), from a commit: a capture refuses uncommitted changes in `tools/golden/`.
- `kernels` skips sets that exist; `--force` replaces them. `prompts` refuses to replace `model/prompts.json` (exit 1) unless given `--force`. Each run copies this document to `refdata/README.md`.
- `kernels` runs every case twice and fails on a rerun mismatch or a NaN output. `--check` reruns the stored inputs in a new process and compares bitwise with the stored outputs; it writes nothing.
- A tilelang failure or a kernel race is never patched or worked around by switching versions: it is the user's decision.
- The `tools/golden` unit tests need no GPU but need the CUDA venv, so they are not in the Quickcheck:
  `set -a; . .cswd/machine.env; set +a; UV_PROJECT_ENVIRONMENT=$PWD/.cswd/venv/golden uv run --project tools/golden --locked pytest tools/golden/tests`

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
