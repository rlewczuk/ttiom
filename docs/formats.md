# Model Directory file formats

The byte-level formats of everything in a Model Directory, and of the routing trace. A writer and a reader that both follow this document need no further agreement.

- Terms are those of `GLOSSARY.md`. "Pack" below is short for Device Pack; the Coded Pack is always named in full.
- Every size and offset here follows from the checkpoint's safetensors headers, the GGUF metadata of ISTA's IQ2_XS shards and ISTA's IQ2_XS allocation file (`tensor-allocation/…IQ2_XS.rco-allocation.txt`). None needs a payload read.
- Each decision gives its reason and the alternative it rejected.
- Numbers use `,` as the thousands separator. Byte ranges are half-open: `[a, b)`.
- Issue files are cited by their path under `.cswd/issues/002-ENGINE/`, the git-ignored work tracker: `spec.md` and `plan.md` are the Epic's, `PRECISION/spec.md` is a Sub-issue's.

## Writers and readers

| Format | Writers | Readers |
|---|---|---|
| Device Pack | CONVERT | LOADER, CONVERT (`verify`) |
| Coded Pack | CONVERT (`coded-pack`) | LOADER, CONVERT (`verify`) |
| Engram File | CONVERT | LOADER, CONVERT (`verify`) |
| ISTA shards (copied unchanged) | CONVERT (byte copy) | LOADER, CONVERT (`verify`) |
| Usage Profile, shipped | PROFILE; CONVERT (`strata-profile` converts Strata's profile, for comparison; and the copy into the Model Directory) | POLICY, PROFILE (`compare`); LOADER (`ModelDir::open`) and CONVERT (`verify`) for the checks of § Manifest |
| Usage Profile, `usage-profile.learned` | POLICY (`UsageProfile::save`, run by the engine) | POLICY |
| Manifest | CONVERT | LOADER, CONVERT (`verify`) |
| Routing trace | PROFILE (REF traces), POLICY (`TraceRecorder`, run by the engine) | POLICY (`TraceReader`), PROFILE (`ttiom.ref.traces`), PLACEMENT |

Every Issue above is under `002-ENGINE/`. The readers are those of FORMAT's row in `plan.md` § Interfaces: CONVERT, LOADER, PROFILE, POLICY and PLACEMENT. CACHE, DENSE, ENGRAM, HOSTEXP, TOKENIZER and ENGINE never parse these files: they read them through LOADER's readers (`DevicePack`, `CodedPack`, `EngramFile`, `IstaGguf`, `ModelDir`) or through POLICY's `UsageProfile` and `TraceRecorder`.

## Common rules

### Magic and version

| Format | Magic | Version |
|---|---|---|
| Device Pack | GGUF, `general.architecture` = `ttiom-pack` | keys `ttiom-pack.version_major` = 1, `ttiom-pack.version_minor` = 0 (u32) |
| Coded Pack | GGUF, `general.architecture` = `ttiom-coded` | keys `ttiom-coded.version_major` = 1, `ttiom-coded.version_minor` = 0 (u32) |
| Engram File | GGUF, `general.architecture` = `ttiom-engram` | keys `ttiom-engram.version_major` = 1, `ttiom-engram.version_minor` = 0 (u32) |
| Usage Profile | bytes 0–7 = ASCII `TTIOM-UP` | u16 major at byte 8 = 1, u16 minor at byte 10 = 0 |
| Manifest | `"format": "ttiom-manifest"` | `"version": [1, 0]`, or `[1, 1]` when it lists the Coded Pack (§ Manifest) |
| Routing trace | bytes 0–7 = ASCII `TTIOM-RT` | u16 major at byte 8 = 2, u16 minor at byte 10 = 0 (REF traces: 1.0, § Step record) |

- **Readers** reject a file whose magic or `general.architecture` differs, or whose major version they do not know. They accept any minor version of a major they know, and ignore what they do not understand: unknown GGUF keys, unknown JSON fields, unknown trace record types (skipped by their size), and header bytes beyond the fields they know (every binary header states its own length).
- **Writers** raise the minor version for additions an older reader can safely ignore. Anything else raises the major version: a field that changes meaning, moves or disappears, a new enumeration value a reader must understand, or a different data offset D.
- The ISTA shards are not ttiom formats, and only shard 1 has `general.architecture`. Shards 2–4 hold no key but `split.no`, `split.count` and `split.tensors.count`. LOADER therefore checks `general.architecture` = `deepseek41` in shard 1 (`split.no` 0) only, and in every shard `split.count` = 4, `split.no` matching its name (0–3) and `split.tensors.count` = 1,008 (quick check step 4).

**Decision:** the GGUF magic is a ttiom-owned `general.architecture`, never `deepseek41` or `deepseek41-engram`. *Why:* llama.cpp must not mistake a Pack for a model it can load, and ISTA's own Engram GGUF already uses `deepseek41-engram` for a different layout (IQ4_NL rows). *Rejected:* a separate magic key beside `deepseek41`, which llama.cpp would still try to load.

### Byte order and GGUF rules

- Little-endian everywhere: GGUF fields, payloads, binary headers, counts and trace records. JSON is UTF-8 text.
- GGUF files are version 3, written with gguf-py's `GGUFWriter` (the pinned `gguf` package of `python/pyproject.toml`). They must open with gguf-py's `GGUFReader` and with llama.cpp's `gguf.cpp`.
- Tensor names are at most 63 bytes (`GGML_MAX_NAME` 64, checked at `gguf.cpp` L657). The longest name in this document has 42 bytes.
- Payloads written by ttiom are `I8` tensors (ggml type 24) with a 2-D shape `[pages, page_bytes]` in gguf-py's order (GGUF `ne` = `[page_bytes, pages]`). Integer tables keep their integer types.
- `general.alignment` is 4096 in every ttiom GGUF file. It must be a u32 power of two (`gguf.cpp` L622-633).
- The data section starts at the header end rounded up to the alignment (`gguf.cpp` L781). Tensor infos must be listed in data order, each offset being the sum of the earlier tensors' sizes padded to the alignment (`gguf.cpp` L795-797). So the tensor-info order is the file order, and every tensor starts on a 4 KiB boundary of the file.
- A file ends with the padding of its last tensor: gguf.cpp sums padded sizes, and gguf-py writes that padding.
- **Fixed data offset D.** Each ttiom GGUF has a filler key `<arch>.header_pad`: the last key-value pair, a STRING of spaces. Its length makes the header (magic, counts, key-value pairs and tensor infos) exactly D bytes, so the data section starts at D. D is 16 MiB (16,777,216) for the Pack and the Coded Pack, and 64 KiB (65,536) for the Engram File. A writer whose header does not fit stops; a different D is a major version.
- **Patching in place.** Values known only after the payloads are written (the per-tensor checksums) are fixed-width arrays. The writer writes them as zeros with the rest of the header, then overwrites their bytes when the payloads are done. The header length never changes.

**Decision:** fix D with a filler key. *Why:* payload offsets then follow from formulas alone (example 1), two builds whose string keys differ in length (converter version, configs) put every tensor at the same offset, and the header can be written before any payload. *Rejected:* D = header end rounded up, which moves every payload whenever a key or a name changes; and an `ARRAY[UINT8]` filler, which gguf-py's reader parses one element at a time. With the string filler it parses the real Pack header (46,964 tensors) in 5.4 s.

### Checksum

One checksum serves every file, tensor and journal entry: **pieced XXH3-128**.

- XXH3-128 from xxHash 0.8, seed 0, default secret.
- Pieces of P = 2^28 B (256 MiB). For bytes `b` of length n:
  - n ≤ P: `cs(b) = XXH3_128(b)`, the plain hash;
  - n > P: `cs(b) = XXH3_128(d_0 ‖ d_1 ‖ … ‖ d_{m−1})`, where m = ⌈n / P⌉ and `d_i` is the 16-byte canonical digest of `XXH3_128(b[i·P, min((i+1)·P, n)))`.
- The canonical digest is the 128-bit value in big-endian order: the high 64 bits, then the low 64 bits, each big-endian (xxHash's `XXH128_canonicalFromHash`).
  - **Hex form** (JSON): the canonical digest as 32 lowercase hex digits. It equals python-xxhash's `xxh3_128_hexdigest()` for a single piece.
  - **In GGUF arrays**: two UINT64 per digest, low 64 bits first (the field order of `XXH128_hash_t`). For the pair `(lo, hi)` the hex form is `f"{hi:016x}{lo:016x}"`.
- Test vectors:

  | Input | `cs` (hex form) |
  |---|---|
  | empty | `99aa06d3014798d86001c324468d497f` |
  | ASCII `ttiom` | `cd64e49d26e81f0e365ce8d3160d61be` |
  | 2^28 zero bytes (one piece) | `e7e6e2cfd0fb193c998e510addb2da2d` |
  | 2^28 + 1 zero bytes (two pieces) | `ab48184653c398f724ecb9e333a6902c` (plain XXH3-128 would give `a7a8d73162281c201956d5596cbab075`) |

- Implementations:
  - Python: PyPI `xxhash` (python-xxhash, BSD-2-Clause; bundles libxxhash 0.8.3), pinned as `xxhash==4.0.2` in `python/pyproject.toml`. `xxhash.xxh3_128_digest` gives the canonical digest.
  - C++: `xxhash.h` of xxHash v0.8.3 (Yann Collet, BSD-2-Clause), vendored as a single header (`XXH_INLINE_ALL`) and listed in `THIRD_PARTY_NOTICES.md`. `XXH3_128bits`, the streaming `XXH3_128bits_reset`/`_update`/`_digest`, and `XXH128_canonicalFromHash`.
  - BSD-2-Clause is compatible with Apache-2.0.
- One core hashes 14 GB/s (python-xxhash on this machine, 1 GiB in memory), about twice what an NVMe SSD reads. A full check is therefore I/O-bound, as long as enough pieces or tensors are hashed in parallel.

**Decision:** XXH3-128, as the Spec proposed. *Why:* the fastest widely used hash, a single-header C implementation and a maintained Python binding, both BSD-2-Clause. The checks detect corruption, not tampering, so a non-cryptographic hash is enough, and 128 bits make an accidental match across 46,964 tensors negligible. *Rejected:* SHA-256 (2.8 GB/s per core with SHA-NI, measured the same way, so the full check needs several cores just to hash); CRC32C (32 bits); BLAKE3 (tree-parallel by design, but a larger C++ dependency for no gain here).

**Decision:** hash in 256 MiB pieces. *Why:* a 105 GB Engram table, a 39 GB ISTA shard or the 1.3 GB head can then be hashed by many threads at once, and anything up to 256 MiB, every Routed Expert matrix included, keeps the plain hash. *Rejected:* plain XXH3-128 of whole files and tensors, which turns each large item into one sequential stream; per-file chunk lists in the manifest, which are larger and still need a rule for the root.

## Model Directory

One flat directory per model, default `/v/data1/models/ds-41-flash-1017/` (`TTIOM_MODEL_DIR`). A complete one holds these files, `coded-pack.gguf` being optional:

| File | Role | Written by | In the manifest |
|---|---|---|---|
| `manifest.json` | the manifest: file list, sizes, checksums, sources, versions | CONVERT, last | — |
| `device-pack.gguf` | the Device Pack: every Device Variant in Native Form, the dense device weights, the CPU-side embedding, the hyperparameters | CONVERT | yes; the checksum covers the header |
| `coded-pack.gguf` | the Coded Pack: the Routed Experts in Coded Form; optional, needed only with `cache.expert_form` = `coded` | CONVERT (`coded-pack`, added to an existing directory) | yes when present; the checksum covers the header |
| `engram.gguf` | the Engram File: Engram rows and hash tables | CONVERT | yes; the checksum covers the header |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf` | ISTA shard 1: Host Variants of layers 0–10, the tokenizer, the Engram hash tables | CONVERT (byte copy) | yes; whole file |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00004.gguf` | ISTA shard 2: Host Variants of layers 11–20, layer 21's gate and down | CONVERT (byte copy) | yes; whole file |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00004.gguf` | ISTA shard 3: layer 21's up, layers 22–30, layer 31's gate and down | CONVERT (byte copy) | yes; whole file |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf` | ISTA shard 4: layer 31's up, layers 32–39, ISTA's dense tensors | CONVERT (byte copy) | yes; whole file |
| `usage-profile.shipped` | the shipped Usage Profile | CONVERT (copy of PROFILE's committed file) | yes; whole file |
| `usage-profile.learned` | the engine's learned counts (`plan.md` decision 6) | the engine (POLICY) | no |
| `usage-profile.learned.tmp` | the temporary of an atomic save | the engine (POLICY) | no |
| `.ttiom-*` | tool state, e.g. `.ttiom-convert.journal`, `.ttiom-coded-pack.journal` | tools | no |

- The names are fixed; readers open files by these names.
- The ISTA shards keep their original names and bytes.
- A directory without `manifest.json` is incomplete. CONVERT writes it last, atomically (written to `.ttiom-manifest.json.tmp`, full-checked as § Full check says, synced, renamed), so a crashed or failed build is never mistaken for a finished one.
- **Reserved prefix `.ttiom-`.** Files whose names start with `.ttiom-` belong to tools: CONVERT's journal and temporaries, or a future tool's state. No format file will ever use the prefix. The engine, both checks and the manifest ignore these files. They are hidden from `ls`.
- Any other file the manifest does not list is ignored too.
- **Hyperparameters** come from the Device Pack: the checkpoint's `config.json` and `inference/config.json`, stored verbatim as the string keys `ttiom-pack.config.hf` and `ttiom-pack.config.inference`. The engine parses the second with nlohmann json; its field names are those of `inference/model.py`'s `ModelArgs`.
- **Tokenizer:** the metadata of ISTA shard 1 (`tokenizer.ggml.*`, pre-tokenizer `joyai-llm`; `plan.md` decision 9).
- **The CPU-side embedding** is the Pack tensor `embed.weight`: bf16, row-major, `[129280, 5120]`, the last tensor of the Pack.

**Decision:** keep the embedding inside the Device Pack. *Why:* LOADER already returns it as a `PackTensor` (`ModelDir::embedding()`), it gets the Pack's per-tensor checksum and journal entry for free, and the engine opens the Pack at startup anyway. *Rejected:* a separate `embed.gguf`, one more GGUF to write, list and check, for nothing gained.

**Decision:** the hyperparameters are verbatim JSON strings, as the Spec proposed. *Why:* nothing is lost or renamed in translation, and the engine and Python tools parse the same text. *Rejected:* one GGUF key per hyperparameter, a second naming scheme that CONVERT would have to keep in step with `ModelArgs`.

### Total size

| File | Bytes |
|---|---|
| `device-pack.gguf` | 422,201,688,064 |
| `coded-pack.gguf` (optional) | 288,794,607,616 |
| `engram.gguf` | 209,722,044,416 |
| the 4 ISTA shards | 155,225,835,328 (39,535,788,064 + 39,494,617,536 + 39,423,838,496 + 36,771,591,232) |
| `usage-profile.shipped` | 123,008 |
| `manifest.json` | about 10 KB |
| **Model Directory** | **787,149,690,816 + the manifest ≈ 787.15 GB (733.1 GiB)** without the Coded Pack; 1,075,944,298,432 + the manifest ≈ 1,075.94 GB (1,002.1 GiB) with it |

The engine adds `usage-profile.learned` (123,008 B). The Device Pack, Coded Pack and Engram File sizes are derived in their sections; the Pack's dense part uses the Epic's starting format table, which stands after PRECISION.

## Device Pack

`device-pack.gguf` is one GGUF v3 file. It holds:

- the Native Form Device Variants of the 15,360 Routed Experts;
- the dense device weights of layers 0–39, `head` and `norm`, including Engram's `wkv`, `q_weight` and `k_weight`;
- the CPU-side `embed.weight`;
- the hyperparameters, as string keys.

**Decision:** one file, not a `split.*` set. *Why:*
- ext4 on `/v/data1` allows 16 TiB per file, and the Pack is 422 GB.
- One header and one offset formula cover every tensor.
- Resumable writing needs no file boundaries: CONVERT's journal records finished tensors, and payloads go to planned offsets.
- The full check is parallel per tensor, so its time does not depend on the number of files.

*Rejected:* gguf's `split.*` set. A region could straddle two files, and every offset would depend on where the splits fall. LOADER's `FileRange` already carries a file index, so a later major version could still split.

### File layout

| Bytes | Contents |
|---|---|
| [0, 16,777,216) | header: 20 key-value pairs and 46,964 tensor infos, filled to D |
| [16,777,216, 405,438,201,856) | 15,360 expert regions, in (layer, expert) order |
| [405,438,201,856, 420,877,860,864) | 883 dense device tensors, layer by layer, then `head.weight` and `norm.weight` |
| [420,877,860,864, 422,201,688,064) | `embed.weight` |

The header without the filler measures 9,337,377 B (written by gguf-py with the real keys and names); the filler takes the other 7,439,798 B, 44 % headroom. Both gguf-py's reader and gguf.cpp parse this header and report the data section at 16,777,216.

### Keys

| Key | Type | Value |
|---|---|---|
| `general.architecture` | STRING | `ttiom-pack` |
| `general.alignment` | UINT32 | 4096 |
| `general.name` | STRING | `DeepSeek-V4.1-Flash-1017` |
| `ttiom-pack.version_major` | UINT32 | 1 |
| `ttiom-pack.version_minor` | UINT32 | 0 |
| `ttiom-pack.converter` | STRING | the converter's version, `ttiom-convert <version>+g<commit>` |
| `ttiom-pack.config.hf` | STRING | the checkpoint's `config.json`, verbatim |
| `ttiom-pack.config.inference` | STRING | the checkpoint's `inference/config.json`, verbatim |
| `ttiom-pack.expert.layers` | UINT32 | 40, the layers with Routed Experts |
| `ttiom-pack.expert.count` | UINT32 | 384, Routed Experts per layer |
| `ttiom-pack.source.files` | ARRAY[STRING], 48 | the checkpoint shards `model-00001-of-00048.safetensors` … `model-00048-of-00048.safetensors`, in order |
| `ttiom-pack.tensor.format` | ARRAY[UINT8], n | Tensix format: 0 = bf16, 1 = fp32, 2 = bfp8_b, 3 = bfp4_b |
| `ttiom-pack.tensor.orientation` | ARRAY[UINT8], n | 0 = `nk`, 1 = `kn` (§ Layout) |
| `ttiom-pack.tensor.tile` | ARRAY[UINT8], 4n | tile height, tile width, face height, face width: `32, 32, 16, 16`, or `0, 0, 0, 0` for row-major |
| `ttiom-pack.tensor.shape` | ARRAY[UINT32], 3n | logical stored shape `B, R, C` |
| `ttiom-pack.tensor.padded_shape` | ARRAY[UINT32], 3n | padded stored shape |
| `ttiom-pack.tensor.source` | ARRAY[STRING], n | the source checkpoint tensors, comma-separated: the weight, then its scale if any |
| `ttiom-pack.tensor.source_file` | ARRAY[UINT16], n | index into `ttiom-pack.source.files` |
| `ttiom-pack.tensor.checksum` | ARRAY[UINT64], 2n | pieced XXH3-128 of each payload, `lo, hi`; zeros until the build finishes |
| `ttiom-pack.header_pad` | STRING | spaces; the last key |

- n = 46,964, the number of tensors. Element i of every per-tensor array describes tensor info i. A reader checks that each array has its stated length.
- A payload's checksum covers exactly its bytes, as given by its GGUF shape; the alignment padding after it is not part of it.
- LOADER's `PackTensor` is one element of these arrays: `format`, `shape` and `padded_shape`, `layout` (orientation and tile), `source` (with its file) and `checksum`. The converter version is per file.

**Decision:** per-tensor metadata in parallel key arrays. *Why:*
- The checksum array has a size fixed at plan time, so it is patched in place after the payloads are written (CONVERT writes the header and tensor infos before any payload).
- LOADER's `gguf::Reader` reads key arrays and never payloads.
- The arrays take 5.8 MB of the 9.3 MB header, 3.6 MB of it the source names; the tensor infos take 3.5 MB.

*Rejected:*
- one key per tensor and field: about 330,000 keys with 40–60-byte names;
- an index tensor written last: the header-only `gguf::Reader` could not read it, and LOADER would need a payload read at open.

**Decision:** the converter version is one key per file. *Why:* CONVERT refuses to resume across a plan change, the converter version included, so every tensor of a Pack comes from one converter. *Rejected:* a per-tensor array of 46,964 equal strings.

### Tensor order and names

The tensor-info order is the file order:

1. **Expert matrices**: for L = 0…39, for E = 0…383, three tensors: `layers.L.ffn.experts.E.w1.weight` (gate), `layers.L.ffn.experts.E.w3.weight` (up), `layers.L.ffn.experts.E.w2.weight` (down). Tensor i < 46,080 is matrix i mod 3 (0 gate, 1 up, 2 down) of expert ⌊i / 3⌋ mod 384 of layer ⌊i / 1152⌋.
2. **Dense tensors** of layers 0–39: layer by layer, and inside a layer in bytewise order of their names.
3. `head.weight`, then `norm.weight`.
4. `embed.weight`.

A tensor is named after the checkpoint tensor it comes from: the `.weight` name, or the plain name for tensors without one (`layers.L.attn.attn_sink`, `layers.L.hc_attn_fn`). Scales are folded into their weights and have no tensor of their own.

**Decision:** expert regions first. *Why:* their offsets then depend on neither the dense tensors nor PRECISION's dense formats, and example 1 follows from the expert sizes alone. *Rejected:* checkpoint order, which puts every expert's offset behind the dense tensors of all earlier layers.

**Decision:** three tensors per Routed Expert, adjacent: the Spec's region per expert, built from the checkpoint names. *Why:*
- Each matrix keeps its own format and checksum. ISTA mixes types inside one expert: layer 39 has bfp4_b gate and up but a bfp8_b down.
- Adjacent tensors make the expert one contiguous range (LOADER's `PackExpert`, CACHE's single read).

*Rejected:*
- one tensor per expert, which has one format field for three formats;
- ISTA's stacking, one tensor per (layer, matrix), which puts an expert's matrices gigabytes apart: three reads instead of one.

### Mapping from the checkpoint

Rules:
- Every row goes to `device-pack.gguf`, under the name of its first column with L (and E) filled in.
- Formats are the Epic's starting table (`spec.md` § Weights and precision):
  - FP8 E4M3 with E8M0 32×32 block scales → bf16, exact, with the scale folded in;
  - BF16 → bf16;
  - F32 → fp32;
  - Routed Experts: by the type of ISTA's stacked tensor `blk.L.ffn_{gate,up,down}_exps.weight`. IQ2_XXS → bfp4_b; IQ2_XS, IQ2_S and IQ3_XXS → bfp8_b.

  Every class stands after PRECISION (`PRECISION/findings.md` § Final table; the Routed Experts by the user's decision, `docs/adr/002-engine.md`, "IQ2_XXS Device Variants stay bfp4_b"). The per-tensor keys record what was written, so a later change needs no format change.
- Orientation: the Routed Experts' is `nk` (PRECISION: face rows along K, `PRECISION/findings.md` § Device Variant rule), the dense matrices' from CONVERT (`kn`), and tensors that are no matmul weight keep the checkpoint's (`nk`).
- Shapes below are the stored matrix `[R, C]`, or `[B, R, C]` when B > 1. "Bytes each" is the payload rounded up to 4096; in v1 every payload already is a multiple of 4096.
- Every Pack tensor is GGUF type `I8`. Its shape, in gguf-py's order, is `[tiles, tile bytes]`, or `[rows, row bytes]` for row-major `embed.weight`.

| Checkpoint tensor | Checkpoint dtype and shape | Layers | Format | Layout | Stored shape | Padded | Bytes each | GGUF I8 shape |
|---|---|---|---|---|---|---|---|---|
| `layers.L.ffn.experts.E.w1.weight` + `.scale` (gate) | I8 [2304, 2560] = FP4 [2304, 5120], E8M0 [2304, 160] | 0–39, E 0–383 | bfp4_b or bfp8_b, per ISTA's type | tile, nk | [2304, 5120] | same | 6,635,520 or 12,533,760 | [11,520, 576] or [11,520, 1088] |
| `layers.L.ffn.experts.E.w3.weight` + `.scale` (up) | as w1 | 0–39, E 0–383 | as w1 | tile, nk | as w1 | same | as w1 | as w1 |
| `layers.L.ffn.experts.E.w2.weight` + `.scale` (down) | I8 [5120, 1152] = FP4 [5120, 2304], E8M0 [5120, 72] | 0–39, E 0–383 | bfp4_b or bfp8_b, per ISTA's type | tile, nk | [5120, 2304] | same | 6,635,520 or 12,533,760 | [11,520, 576] or [11,520, 1088] |
| `layers.L.attn.attn_sink` | F32 [64] | 0–39 | fp32 | tile, nk | [1, 64] | [32, 64] | 8,192 | [2, 4096] |
| `layers.L.attn.kv_norm.weight` | BF16 [512] | 0–39 | bf16 | tile, nk | [1, 512] | [32, 512] | 32,768 | [16, 2048] |
| `layers.L.attn.q_norm.weight` | BF16 [1280] | 0–39 | bf16 | tile, nk | [1, 1280] | [32, 1280] | 81,920 | [40, 2048] |
| `layers.L.attn.wkv.weight` + `.scale` | F8_E4M3 [512, 5120] | 0–39 | bf16 | tile, kn | [5120, 512] | [5120, 512] | 5,242,880 | [2560, 2048] |
| `layers.L.attn.wo_a.weight` + `.scale` | F8_E4M3 [8192, 4096] | 0–39 | bf16 | tile, kn | [8, 4096, 1024] | [8, 4096, 1024] | 67,108,864 | [32,768, 2048] |
| `layers.L.attn.wo_b.weight` + `.scale` | F8_E4M3 [5120, 8192] | 0–39 | bf16 | tile, kn | [8192, 5120] | [8192, 5120] | 83,886,080 | [40,960, 2048] |
| `layers.L.attn.wq_a.weight` + `.scale` | F8_E4M3 [1280, 5120] | 0–39 | bf16 | tile, kn | [5120, 1280] | [5120, 1280] | 13,107,200 | [6400, 2048] |
| `layers.L.attn.wq_b.weight` + `.scale` | F8_E4M3 [32,768, 1280] | 0–39 | bf16 | tile, kn | [1280, 32,768] | [1280, 32,768] | 83,886,080 | [40,960, 2048] |
| `layers.L.attn_norm.weight` | BF16 [5120] | 0–39 | bf16 | tile, nk | [1, 5120] | [32, 5120] | 327,680 | [160, 2048] |
| `layers.L.ffn.gate.bias` | F32 [384] | 0–39 | fp32 | tile, nk | [1, 384] | [32, 384] | 49,152 | [12, 4096] |
| `layers.L.ffn.gate.weight` | BF16 [384, 5120] | 0–39 | bf16 | tile, kn | [5120, 384] | [5120, 384] | 3,932,160 | [1920, 2048] |
| `layers.L.ffn.shared_experts.w1.weight` + `.scale` | F8_E4M3 [2304, 5120] | 0–39 | bf16 | tile, kn | [5120, 2304] | [5120, 2304] | 23,592,960 | [11,520, 2048] |
| `layers.L.ffn.shared_experts.w2.weight` + `.scale` | F8_E4M3 [5120, 2304] | 0–39 | bf16 | tile, kn | [2304, 5120] | [2304, 5120] | 23,592,960 | [11,520, 2048] |
| `layers.L.ffn.shared_experts.w3.weight` + `.scale` | F8_E4M3 [2304, 5120] | 0–39 | bf16 | tile, kn | [5120, 2304] | [5120, 2304] | 23,592,960 | [11,520, 2048] |
| `layers.L.ffn_norm.weight` | BF16 [5120] | 0–39 | bf16 | tile, nk | [1, 5120] | [32, 5120] | 327,680 | [160, 2048] |
| `layers.L.hc_attn_base`, `layers.L.hc_ffn_base` | F32 [24] | 0–39 | fp32 | tile, nk | [1, 24] | [32, 32] | 4,096 | [1, 4096] |
| `layers.L.hc_attn_fn`, `layers.L.hc_ffn_fn` | F32 [24, 20,480] | 0–39 | fp32 | tile, kn | [20,480, 24] | [20,480, 32] | 2,621,440 | [640, 4096] |
| `layers.L.hc_attn_scale`, `layers.L.hc_ffn_scale` | F32 [3] | 0–39 | fp32 | tile, nk | [1, 3] | [32, 32] | 4,096 | [1, 4096] |
| `layers.L.attn.compressor.norm.weight` | BF16 [512] | 2, 8, 14, 20 | bf16 | tile, nk | [1, 512] | [32, 512] | 32,768 | [16, 2048] |
| `layers.L.attn.compressor.wgate.weight` | BF16 [512, 5120] | 2, 8, 14 | bf16 | tile, kn | [5120, 512] | [5120, 512] | 5,242,880 | [2560, 2048] |
| `layers.L.attn.compressor.wkv.weight` | BF16 [512, 5120] | 2, 8, 14, 20 | bf16 | tile, kn | [5120, 512] | [5120, 512] | 5,242,880 | [2560, 2048] |
| `layers.L.attn.indexer.k_norm.weight` | BF16 [128] | 2, 8, 14, 20 | bf16 | tile, nk | [1, 128] | [32, 128] | 8,192 | [4, 2048] |
| `layers.L.attn.indexer.weights_proj.weight` | BF16 [32, 5120] | 2, 8, 14, 20, 24, 28, 32, 36 | bf16 | tile, kn | [5120, 32] | [5120, 32] | 327,680 | [160, 2048] |
| `layers.L.attn.indexer.wk.weight` | BF16 [128, 512] | 2, 8, 14, 20 | bf16 | tile, kn | [512, 128] | [512, 128] | 131,072 | [64, 2048] |
| `layers.L.attn.indexer.wq_b.weight` + `.scale` | F8_E4M3 [4096, 1280] | 2, 8, 14, 20, 24, 28, 32, 36 | bf16 | tile, kn | [1280, 4096] | [1280, 4096] | 10,485,760 | [5120, 2048] |
| `layers.L.engram.wkv.weight` + `.scale` | F8_E4M3 [25,600, 6144] | 1, 14 | bf16 | tile, kn | [6144, 25,600] | [6144, 25,600] | 314,572,800 | [153,600, 2048] |
| `layers.L.engram.q_weight` | BF16 [4, 5120] | 1, 14 | bf16 | tile, nk | [4, 5120] | [32, 5120] | 327,680 | [160, 2048] |
| `layers.L.engram.k_weight` | BF16 [4, 5120] | 1, 14 | bf16 | tile, nk | [4, 5120] | [32, 5120] | 327,680 | [160, 2048] |
| `head.weight` | BF16 [129,280, 5120] | — | bf16 | tile, kn | [5120, 129,280] | [5120, 129,280] | 1,323,827,200 | [646,400, 2048] |
| `norm.weight` | BF16 [5120] | — | bf16 | tile, nk | [1, 5120] | [32, 5120] | 327,680 | [160, 2048] |
| `embed.weight` | BF16 [129,280, 5120] | — | bf16 | row-major, nk | [129,280, 5120] | [129,280, 5120] | 1,323,827,200 | [129,280, 10,240] |

Layer 20 has no `compressor.wgate` (compress ratio 1). Layers 24, 28, 32 and 36 have only the indexer's `wq_b` and `weights_proj`. A layer has 21 to 31 dense tensors.

Checkpoint tensors that are not in the Pack:

| Checkpoint tensors | Count | Where they go |
|---|---|---|
| `layers.{1,14}.engram.embed.weight` + `.scale` | 4 | the Engram File's row tables |
| `mtp.*` | 2,401 | excluded: the Drafter |
| `vision.*` | 259 | excluded: vision encoder (the Spec's list leaves it out; it follows from "text only") |
| `aligner.*` | 4 | excluded: vision |
| `image_start`, `image_end`, `image_newline` | 3 | excluded: vision |
| `layers.L.ffn.gate.bias_vl` | 40 | excluded: the router bias for image tokens |

The checkpoint's 96,085 tensors are thus 46,964 Pack tensors, 46,410 scales folded into them (46,080 expert, 330 dense), 4 Engram row tensors and 2,707 excluded tensors.

### Layout

- **Stored matrix.** A tensor is B matrices of R × C, its stored shape `[B, R, C]`. B = 1 except for `wo_a`.
- **Orientation:**
  - `nk`: the checkpoint's order. For a linear weight the rows are the N output features and the columns the K inputs.
  - `kn`: the checkpoint's last two dimensions swapped, `[K, N]`, the weight operand of `ttnn::linear`.
- **Tile layout** (`tile` = 32, 32, 16, 16):
  - each matrix is padded with zeros to whole 32 × 32 tiles: `[B, ⌈R/32⌉·32, ⌈C/32⌉·32]`;
  - its tiles are in logical order, row-major over the tile grid;
  - the B matrices follow each other.

  With Rt = ⌈R/32⌉, Ct = ⌈C/32⌉ and tile size tb, tile (tr, tc) of matrix b sits at payload offset `(b·Rt·Ct + tr·Ct + tc)·tb`.
- **Row-major layout** (`tile` = 0, 0, 0, 0; only `embed.weight` in v1): element (r, c) at `(r·C + c)·element_bytes`, no padding.
- Padding values are +0.
- Tile rows [a, b) of a matrix are the contiguous bytes `[a·Ct·tb, b·Ct·tb)`, which is how a multi-card split cuts a matrix. In `nk` that splits N (column-parallel), in `kn` it splits K (row-parallel).

**Decision:** record the orientation per tensor. *Why:* PRECISION owns the Device Variants' orientation (face rows along K or along N, `PRECISION/spec.md` question 5) and CONVERT the dense one; either can change without a format change. *Rejected:* one orientation fixed by the format, which would decide PRECISION's question here.

### Tile byte layout

Element (r, c) of a padded stored matrix:

- tile t = ⌊r/32⌋·Ct + ⌊c/32⌋, with i = r mod 32 and j = c mod 32 inside it;
- face f = 2·⌊i/16⌋ + ⌊j/16⌋: 0 top left, 1 top right, 2 bottom left, 3 bottom right;
- face row fr = i mod 16, face column fc = j mod 16;
- index inside the tile m = 256·f + 16·fr + fc.

This is tt-metal's `TILED_NFACES` order: row-major tiles, row-major faces inside a tile (`tilize_utils.hpp` L21).

| Format | Tile bytes | Bytes of element (r, c), offsets from the matrix start |
|---|---|---|
| bf16 | 2048 | `t·2048 + 2m`, 2 bytes: bf16, the upper half of the fp32 |
| fp32 | 4096 | `t·4096 + 4m`, 4 bytes: IEEE fp32 |
| bfp8_b | 1088 | shared exponent at `t·1088 + 16f + fr`; mantissa byte at `t·1088 + 64 + m` |
| bfp4_b | 576 | shared exponent at `t·576 + 16f + fr`; mantissa at `t·576 + 64 + ⌊m/2⌋`, low nibble for even m, high nibble for odd m |

- **bfp tiles** start with 64 shared exponents, one per face row: face 0 rows 0–15, then faces 1, 2 and 3. The mantissas follow in m order.
  - In `pack_as_bfp_tiles` (`tt_metal/impl/data_format/blockfloat_common.cpp` L346-474), `get_exp_dword` packs four exponents per u32 with the first in the low byte.
  - `create_packed_bfp_packed_as_u32` packs four (bfp8_b) or eight (bfp4_b) mantissas per u32 with the first in the lowest bits.
  - Stored little-endian, those u32 give the byte and nibble order above.
- **Mantissa encoding**, with W = 7 for bfp8_b and 3 for bfp4_b: bit W is the sign s, bits 0…W−1 the magnitude q including the hidden bit.
  - Value = (−1)^s · q · 2^(e − 127 − (W − 1)), where e is the face row's exponent byte, biased like fp32 (the `_b` formats, `is_exp_a = false`).
  - The exponent byte is the largest fp32 exponent of the face row's 16 values. Rounding is to nearest even, saturating at the largest magnitude.
  - CONVERT reproduces `convert_u32_to_bfp` (L239-334) bit for bit (`plan.md` decision 10).
- **Sizes**: `Tile::get_tile_size` (`tile.cpp` L136): 64 exponent bytes (already a multiple of Blackhole's 16-byte L1 alignment) + 1024 or 512 mantissa bytes.
- **Example**: element (40, 50) of the gate matrix of example 1 (bfp4_b, `nk` [2304, 5120], Ct = 160).
  - t = 1·160 + 1 = 161, i = 8, j = 18, f = 1, fr = 8, fc = 2, m = 386.
  - Exponent at byte 161·576 + 24 = 92,760 of the matrix; mantissa in the low nibble of byte 161·576 + 64 + 193 = 92,993.
- **−0 is stored as +0** in every format.
  - bfp: the packer clears the sign of a zero mantissa (`blockfloat_common.cpp` L328-331), which also covers values that round to 0.
  - bf16 and fp32: the writer turns `0x8000` into `0x0000` and `0x80000000` into `0`.
  - *Why:* one zero keeps CONVERT's output byte-reproducible and equal to the packer's, and both zeros compute the same.
- A non-finite value stops the writer.

### Small and odd tensors

- **1-D tensors** (norm weights, `attn_sink`, `ffn.gate.bias`, `hc_*_base`, `hc_*_scale`) are a `[1, n]` matrix in tile layout: padded `[32, ⌈n/32⌉·32]`, row 0 holds the values, the rest is zero, orientation `nk`.
  - ttnn's norms accept a TILE gamma whose padded height is one tile (`layernorm_device_operation.cpp` L115-141).
  - ttnn's binary ops broadcast a `[1, n]` TILE operand along rows.
- **`hc_attn_fn`, `hc_ffn_fn`** [24, 20480] fp32 are matmul weights with N = 24: stored `kn` as [20480, 24], N padded to 32.
- **`attn.wo_a`** [8192, 4096] is 8 groups of 4096 → 1024: group g is checkpoint rows [1024·g, 1024·(g+1)) (`inference/model.py` L788-789 views it as `[8, 1024, 4096]` and multiplies per group).
  - It is stored 3-D, B = 8: matrix g is group g, [4096, 1024] in `kn` or [1024, 4096] in `nk`, each with its tiles in logical order.
- **`engram.q_weight`, `engram.k_weight`** [4, 5120] are elementwise weights, one row per hyper-connection copy. They stay `nk`: [4, 5120], padded to [32, 5120].
- **Gate and up fused** (an option of ARCH's slot layout):
  - In `nk`, an expert's gate pages followed by its up pages are exactly the pages of the `[2N, K]` = [4608, 5120] matrix in logical order: both are whole tile rows, and they are adjacent.
  - In `kn` the same bytes form `[2K, N]`, not `[K, 2N]`. A fused `[K, 2N]` operand needs interleaved tile rows, which the Pack does not store. It would be built on the device or in a later major version.

**Decision:** tile layout for every device tensor, 1-D ones included. *Why:*
- One layout for every device tensor: one packer path in CONVERT, one upload path in DENSE.
- It costs 33,184,320 B of device memory over all 1-D tensors (1,058,240 B of values → 34,242,560 B), about one or two Expert Cache slots.

*Rejected:* row-major `[n/32, 32]` for norm weights, the other gamma form ttnn accepts. It saves those 33 MB but adds a second layout to CONVERT, LOADER's fixtures and DENSE. The layout fields already describe row-major, so switching a class later needs a reconversion, not a format change.

**Decision:** `wo_a` is stored 3-D. *Why:* each group is a separate weight of a batched matmul. In `kn` a 2-D [4096, 8192] would interleave the groups by columns. *Rejected:* a 2-D [8192, 4096] with an implied group split: byte-identical to the 3-D form in `nk`, but wrong in `kn`.

### Expert regions and example 1

- Each Routed Expert's three matrices are 11,520 tiles each in either orientation: [5120, 2304] is 160 × 72 tiles, [2304, 5120] is 72 × 160.
  - bfp4_b: 6,635,520 B = 1,620 × 4096.
  - bfp8_b: 12,533,760 B = 3,060 × 4096.
- Both sizes are multiples of 4096, so regions have no padding inside or between them.
- Region size of layer l: R(l) = size(gate) + size(up) + size(down). In general each term is rounded up to 4096.

| Layers | gate, up | down | R(l) |
|---|---|---|---|
| 0–7, 13, 15, 19, 20, 33, 35, 36, 37 (16 layers) | bfp4_b | bfp4_b | 19,906,560 |
| 8, 10, 11, 14, 16, 18, 21, 22, 28, 29, 32, 34, 39 (13) | bfp4_b | bfp8_b | 25,804,800 |
| 30, 31 (2) | bfp8_b | bfp4_b | 31,703,040 |
| 9, 12, 17, 23, 24, 25, 26, 27, 38 (9) | bfp8_b | bfp8_b | 37,601,280 |

Gate and up have the same ISTA type in every layer. Σ_l R(l) = 1,055,784,960 B.

**Offset formula.** Expert E of layer L starts at

off(L, E) = D + Σ_{l<L} 384·R(l) + E·R(L)

Its gate is at off(L, E), its up at off + size(gate), its down at off + size(gate) + size(up). The GGUF tensor-info offsets are these minus D.

**Device Variants in total:** 384·Σ_l R(l) = 405,421,424,640 B. The IQ2_XS allocation has 76 (layer, matrix) pairs of IQ2_XXS, which become bfp4_b, and 44 of IQ2_XS, IQ2_S or IQ3_XXS (27 + 16 + 1), which become bfp8_b. Each pair is 384 experts × 11,520 tiles: 384 × (76 × 6,635,520 + 44 × 12,533,760) = 405,421,424,640.

**Example 1:** expert 383 of layer 39.
- Layer 39: gate and up IQ2_XXS → bfp4_b, down IQ2_S → bfp8_b, so R(39) = 25,804,800.
- Σ_{l<39} 384·R(l) = 405,421,424,640 − 384 × 25,804,800 = 395,512,381,440.
- E·R(39) = 383 × 25,804,800 = 9,883,238,400.
- off(39, 383) = 16,777,216 + 395,512,381,440 + 9,883,238,400 = 405,412,397,056.

| Matrix | Tensor | Format | Bytes of the file | Tensor-info offset |
|---|---|---|---|---|
| gate | `layers.39.ffn.experts.383.w1.weight` | bfp4_b | [405,412,397,056, 405,419,032,576) | 405,395,619,840 |
| up | `layers.39.ffn.experts.383.w3.weight` | bfp4_b | [405,419,032,576, 405,425,668,096) | 405,402,255,360 |
| down | `layers.39.ffn.experts.383.w2.weight` | bfp8_b | [405,425,668,096, 405,438,201,856) | 405,408,890,880 |

- The region ends at D + 405,421,424,640 = 405,438,201,856, where the dense tensors begin: it is the last region.
- Every boundary is a multiple of 4096.
- The byte ranges hold in either orientation: each matrix is 11,520 tiles.

### Sizes

Every tile tensor takes `pad4096(B · Rt · Ct · tb)` bytes of the file, with tb = 2048 (bf16), 4096 (fp32), 1088 (bfp8_b) or 576 (bfp4_b). The table above gives the result per class.

| Part | Bytes |
|---|---|
| header, D | 16,777,216 |
| Device Variants, 46,080 matrices | 405,421,424,640 |
| dense device tensors, 883 | 15,439,659,008 |
| `embed.weight` | 1,323,827,200 |
| **Device Pack** | **422,201,688,064** |

The dense values themselves are 15,352,899,008 B, the ≈ 15.35 GB of `ARCH/research/arch-planning-facts.md` § 6. The 86,760,000 B more come from padding: the 1-D tensors' tile rows (33,184,320 B), `hc_*_fn`'s N padded from 24 to 32 (52,428,800 B), and Engram's `q_weight` and `k_weight` padded from 4 rows to 32 (1,146,880 B).

## Coded Pack

`coded-pack.gguf` is one GGUF v3 file holding the 15,360 Routed Experts in Coded Form, and nothing else. Each matrix is the checkpoint's FP4 codes (`.weight`, E2M1) and E8M0 scales (`.scale`), rearranged into 1,088-B pages that `ttiom::ops::mxfp4_matmul` decodes while it computes (`docs/architecture.md` § 5.5).

- Dense weights, the embedding and the hyperparameters come from the Device Pack in both modes. The Device Pack is unchanged, its expert regions included.
- The file is optional. The engine needs it only with `cache.expert_form` = `coded` (`docs/architecture.md` § 5.4), and a Model Directory without it is complete.
- It follows the Device Pack's conventions: § Common rules, the fixed data offset D, per-tensor key arrays and the manifest's header checksum.
- The Epic fixed its content and its separation from the Device Pack (`.cswd/issues/004-IQUANTS/spec.md` § Stage 2). A converter step adds it to an existing Model Directory without rewriting the other files (§ Manifest).

### File layout

| Bytes | Contents |
|---|---|
| [0, 16,777,216) | header: 16 key-value pairs and 46,080 tensor infos, filled to D |
| [16,777,216, 288,794,607,616) | 15,360 expert regions of 18,800,640 B, in (layer, expert) order |

The header without the filler is an estimate of ≈ 8.2 MB, made without writing one:
- the tensor infos take ≈ 3.4 MB, ≈ 75 B each;
- `tensor.source` takes ≈ 3.5 MB, ≈ 77 B per tensor;
- the other per-tensor arrays take 1.2 MB;
- the config strings and the rest take a few KB.

The filler takes the other ≈ 8.6 MB, ≈ 50 % headroom.

**Decision:** D = 16 MiB, the Device Pack's. *Why:*
- The header fits with ≈ 50 % headroom.
- Payload offsets follow from the formula alone.
- LOADER's and CONVERT's readers share the Pack's constant.

*Rejected:*
- D = the header end rounded up, which moves every payload when a key or a name changes (§ Byte order and GGUF rules);
- a smaller D, which saves at most 8 MiB of 289 GB.

### Keys

| Key | Type | Value |
|---|---|---|
| `general.architecture` | STRING | `ttiom-coded` |
| `general.alignment` | UINT32 | 4096 |
| `general.name` | STRING | `DeepSeek-V4.1-Flash-1017`, as the Device Pack's |
| `ttiom-coded.version_major` | UINT32 | 1 |
| `ttiom-coded.version_minor` | UINT32 | 0 |
| `ttiom-coded.converter` | STRING | the converter's version, `ttiom-convert <version>+g<commit>` |
| `ttiom-coded.config.hf` | STRING | the checkpoint's `config.json`, verbatim |
| `ttiom-coded.config.inference` | STRING | the checkpoint's `inference/config.json`, verbatim |
| `ttiom-coded.expert.layers` | UINT32 | 40 |
| `ttiom-coded.expert.count` | UINT32 | 384 |
| `ttiom-coded.source.files` | ARRAY[STRING], 48 | the checkpoint shards, as the Device Pack's `source.files` |
| `ttiom-coded.tensor.shape` | ARRAY[UINT32], 2n | the logical matrix W `[N, K]` (`nk`): `2304, 5120` for gate and up, `5120, 2304` for down |
| `ttiom-coded.tensor.source` | ARRAY[STRING], n | the source checkpoint tensors, comma-separated: the `.weight`, then its `.scale` |
| `ttiom-coded.tensor.source_file` | ARRAY[UINT16], n | index into `ttiom-coded.source.files` |
| `ttiom-coded.tensor.checksum` | ARRAY[UINT64], 2n | pieced XXH3-128 of each payload, `lo, hi`; zeros until the build finishes, then patched in place (§ Checksum, § Byte order and GGUF rules) |
| `ttiom-coded.header_pad` | STRING | spaces; the last key |

- n = 46,080. Element i of every per-tensor array describes tensor info i. A reader checks each array's length.
- A payload's checksum covers exactly its bytes. The manifest's checksum covers the header, bytes [0, D), and so every payload through the checksum array (§ Manifest).

**Decision:** the Device Pack's keys, without `tensor.format`, `tensor.orientation`, `tensor.tile` and `tensor.padded_shape`. *Why:*
- The file has one form: the pages of § Page layout, of W in `nk`, with E8M0 blocks of 32 along K. The major version fixes it.
- `tensor.shape` stays. A reader needs N and K to check each tensor's size and to find Ct for the page order, and the small test fixtures use other shapes.

*Rejected:* a per-tensor form code. It would be an enumeration with one value, and a second form changes the page layout, which is a major version anyway.

**Decision:** a reader checks that the Coded Pack belongs to the Device Pack's model (quick check step 3). The check:
- `general.name` is equal in both files;
- `config.hf` and `config.inference` are byte-equal to the Device Pack's;
- `expert.layers` and `expert.count` are equal to the Device Pack's;
- every source of the Coded Pack's manifest entry (name, size) appears among the Device Pack's sources with the same size.

*Why:* it catches a Coded Pack of another model, another checkpoint revision or another shard set, for the cost of a few header reads. It does not catch a checkpoint of the same shapes and sizes with other values: neither file hashes the checkpoint (§ Manifest, Sources).

*Rejected:* the Device Pack's header checksum stored in the Coded Pack. A Device Pack rebuild, for example by a new converter, would then orphan a valid Coded Pack.

### Tensor order and names

The tensor-info order is the file order. For L = 0…39 and E = 0…383 there are three tensors, named as the Device Pack's expert tensors:
- `layers.L.ffn.experts.E.w1.weight` (gate);
- `layers.L.ffn.experts.E.w3.weight` (up);
- `layers.L.ffn.experts.E.w2.weight` (down).

Tensor i is matrix i mod 3 (0 gate, 1 up, 2 down) of expert ⌊i / 3⌋ mod 384 of layer ⌊i / 1152⌋.

Each tensor is GGUF type `I8` of shape `[P, 1088]` in gguf-py's order (GGUF `ne` = `[1088, P]`). P = N·K / 2048 is the matrix's page count: **`[5760, 1088]`** for every gate, up and down matrix of the model.

**Decision:** the Device Pack's names and order. *Why:*
- An expert is one contiguous range, so a Promotion is one read, as with the Device Pack (CACHE's single read).
- The same index formula applies.
- A tensor name means the same matrix in both packs.

*Rejected:* one tensor per (layer, matrix), which puts an expert's matrices gigabytes apart. A Promotion would then need three reads.

### Page layout

This is the bfp4_b carrier of `.cswd/issues/004-IQUANTS/MXFP4-PROBE/findings.md` § Tile layout, copied here in full.

**The tile grid.** Matrix W `[N, K]` is the checkpoint's orientation (`nk`): rows are the N outputs, and scale blocks of 32 run along K. N must be a multiple of 32 and K a multiple of 64.
- It has Rt × Ct tiles of 32 × 32, with Rt = N / 32 and Ct = K / 32: 72 × 160 for gate and up, 160 × 72 for down.
- Tiles are numbered row-major over the grid. Tile (tr, tc) holds W[32tr + i, 32tc + j] for i, j = 0…31.
- Inside a tile, face f, face row fr, face column fc and the index m = 256f + 16fr + fc are as in § Tile byte layout.

**Pages.** Page p, for 0 ≤ p < Rt·Ct / 2, is payload bytes [1088p, 1088(p + 1)).
- It holds tiles A = 2p and B = 2p + 1: A = (tr, tc) and B = (tr, tc + 1), with tr = ⌊2p / Ct⌋ and tc = 2p mod Ct.
- Ct is even, so a page never crosses a tile row.

| Bytes of the page | Content |
|---|---|
| 0–511 | A's codes in bfp4_b mantissa order: byte 128f + 8fr + b (b = 0…7) holds tile elements m = 256f + 16fr + 2b (low nibble) and m + 1 (high nibble) |
| 512–543 | A's exponents: byte 512 + i holds e[i] = s + 1 for tile row i = 0…31, where s is the checkpoint scale byte `.scale[32tr + i, tc]` |
| 544–575 | B's exponents, the same way: byte 544 + i holds `.scale[32tr + i, tc + 1]` + 1 |
| 576–1087 | B's codes, as A's |

**Codes.** Code byte 128f + 8fr + b of tile (tr, tc) is checkpoint byte `.weight[32tr + 16⌊f/2⌋ + fr, 16tc + 8(f mod 2) + b]`, with each of its two nibbles mapped in place:

| Checkpoint nibble | Stored nibble |
|---|---|
| 5, 6 | 6, 5 (magnitudes 3.0 and 4.0 swap) |
| 13, 14 | 14, 13 (the same swap, negative sign) |
| 8 (−0) | 0 (+0) |
| any other | unchanged |

Each face row of 16 codes is therefore 8 consecutive checkpoint bytes, unchanged apart from the nibble mapping. The sign stays in bit 3, as in both bfp4_b and E2M1.

**Range.** The writer stops on a scale byte outside 3–252 and names the tensor. The decode is exact only inside that range. The checkpoint's 46,080 Routed Expert matrices have 117–127.

**The reader's exponent sections.** The reader (`mxfp4_matmul`'s reader kernel, or a host decode) turns each tile into a bfp4_b tile of § Tile byte layout:
- the 512 code bytes become its mantissas, unchanged;
- its 64 face-row exponents come from the tile's 32 e bytes: face 0 rows 0–15 = e[0…15], face 1 = e[0…15], face 2 = e[16…31], face 3 = e[16…31].

**Value.** Read that way, as bfp4_b (W = 3, e = s + 1), a stored magnitude q gives ±q · 2^(s − 128).
- That is the FP4 value ±v(c) · 2^(s − 127) of the checkpoint code c for q ∈ {0, 1, 2, 3, 4, 6}, which stand for 0, 0.5, 1, 1.5, 2 and 3.
- For q ∈ {5, 7}, which stand for 4 and 6, it gives 2.5 and 3.5 times 2^(s − 127). The decode corrects them by adding 0x600000 to the fp32 bits of the value, `v += 3·(v & 0x200000)`: mantissa bit 21 is set exactly for these two.
- −0 decodes as +0.

**Why the nibbles are remapped.** Both changes are forced:
- With the swap, the decode can tell from the mantissa alone which values need the correction.
- Blackhole's unpacker reads a bfp4_b mantissa with sign 1 and magnitude 0 as −inf (bf16 `0xFF80`). Before this mapping, that hit 691,866 values of `L0.E0.w1`, all of them −0 codes.

**Example:** element (40, 50) of a gate matrix (Ct = 160).
- It is in tile t = 1·160 + 1 = 161 = B of page 80, at i = 8, j = 18: f = 1, fr = 8, fc = 2, m = 386.
- Its code is the low nibble of B's code byte 128 + 64 + 1 = 193. That is page byte 576 + 193 = 769, byte 80·1088 + 769 = 87,809 of the matrix, and it holds the mapped low nibble of `.weight[40, 25]`.
- Its exponent is page byte 544 + 8 = 552 (byte 87,592 of the matrix): `.scale[40, 1]` + 1.

**Decision:** the bfp4_b carrier, as the Epic's gate chose it (`.cswd/issues/004-IQUANTS/spec.md` § Gate). This document does not reopen it. *Why:*
- It is lossless: MXFP4-PROBE read 12 whole matrices back from the card bit for bit.
- It has exactly the checkpoint's bytes: 0 % padding.
- A page is one NoC read, and every page is 1,088 = 17 × 64 B, so it starts on a DRAM-aligned boundary.

*Rejected:* the c576 form, the bfp4_b tiles themselves. It needs no reader work, but each 544-B tile pads to 576 B: 19,906,560 B per expert.

### Expert regions and example 2

Every matrix is 5,760 pages × 1,088 B = 6,266,880 B = 1,530 × 4096, so no expert region has padding inside or between its matrices.
- Expert E of layer L starts at off(L, E) = D + (384·L + E) · 18,800,640.
- Its gate is at off(L, E), its up at off + 6,266,880 and its down at off + 12,533,760.
- The GGUF tensor-info offsets are these minus D.
- In general, each matrix takes pad4096(P · 1088) bytes and the formula sums them.

**Example 2:** expert 383 of layer 39 is region 384·39 + 383 = 15,359.
- off(39, 383) = 16,777,216 + 15,359 × 18,800,640 = 16,777,216 + 288,759,029,760 = 288,775,806,976.

| Matrix | Tensor | Bytes of the file | Tensor-info offset |
|---|---|---|---|
| gate | `layers.39.ffn.experts.383.w1.weight` | [288,775,806,976, 288,782,073,856) | 288,759,029,760 |
| up | `layers.39.ffn.experts.383.w3.weight` | [288,782,073,856, 288,788,340,736) | 288,765,296,640 |
| down | `layers.39.ffn.experts.383.w2.weight` | [288,788,340,736, 288,794,607,616) | 288,771,563,520 |

It is the last region, and the file ends at its end.

### Sizes

| Part | Bytes |
|---|---|
| header, D | 16,777,216 |
| expert regions, 46,080 matrices | 288,777,830,400 = 15,360 × 18,800,640 |
| **Coded Pack** | **288,794,607,616** |

The regions are exactly the checkpoint's bytes of the experts' `.weight` (5,898,240 B per matrix) and `.scale` (368,640 B per matrix).

## Host Variants: the ISTA shards

- The 4 IQ2_XS shards are copied byte for byte under their original names. ttiom never rewrites them.
- They have no `general.alignment` key, so their alignment is GGUF's default of 32. Expert slices are therefore not 4 KiB-aligned; a direct read covers the enclosing aligned range (LOADER's `read_into`).
- Each layer has three stacked tensors, `blk.L.ffn_gate_exps.weight`, `blk.L.ffn_up_exps.weight` and `blk.L.ffn_down_exps.weight`. Their GGUF `ne` is `[K, N, 384]`: [5120, 2304, 384] for gate and up, [2304, 5120, 384] for down. Expert E is the E-th `[N, K]` slab.
- A layer's three tensors may sit in different shards (layers 21 and 31 do). LOADER finds each by name in the 4 headers.

**Slice formula.** For a stacked tensor of type T, with b values in s bytes per block:

| T | b | s |
|---|---|---|
| IQ2_XXS | 256 | 66 |
| IQ2_XS | 256 | 74 |
| IQ2_S | 256 | 82 |
| IQ3_XXS | 256 | 98 |

- row bytes = K / b · s;
- slice bytes = N · row bytes, and 384 slices make the tensor;
- A = the shard's data offset + the tensor info's offset, the tensor's absolute start (gguf-py's `ReaderTensor.data_offset` already is A);
- expert E is the bytes [A + E · slice, A + (E + 1) · slice) of the shard.

**Example 2:** the down slice of expert 383 of layer 39.
- `blk.39.ffn_down_exps.weight` is in shard 4 (`…-00004-of-00004.gguf`): IQ2_S, `ne` [2304, 5120, 384].
- Shard 4's data section starts at 56,384 and the tensor-info offset is 27,993,047,040, so A = 27,993,103,424.
- Row bytes = 2304 / 256 · 82 = 738; slice = 5120 · 738 = 3,778,560 B; 384 slices = 1,450,967,040 B, the tensor's size.
- Expert 383: [27,993,103,424 + 383 · 3,778,560, + 3,778,560) = **[29,440,291,904, 29,444,070,464)** of shard 4.
- 29,440,291,904 mod 4096 = 1,088, so a direct read covers [29,440,290,816, 29,444,071,424).
- The same expert's gate and up are IQ2_XXS (row 5120 / 256 · 66 = 1,320 B, slice 2304 · 1,320 = 3,041,280 B): gate [27,990,062,144, 27,993,103,424) and up [30,608,880,704, 30,611,921,984) of shard 4. ISTA stores layer 39's tensors in the order gate, down, up.

## Engram File

`engram.gguf` is one GGUF v3 file with the two Engram row tables, converted from the original FP8, and the hash tables that turn token ids into row ids.

### File layout

| Bytes | Contents |
|---|---|
| [0, 65,536) | header: 22 key-value pairs and 6 tensor infos, filled to D = 65,536 (about 1.9 KB before the filler) |
| [65,536, 104,859,353,088) | `layers.1.engram.rows` |
| [104,859,353,088, 209,721,511,936) | `layers.14.engram.rows` |
| [209,721,511,936, 209,722,032,128) | `engram_token_map.weight` (517,120 B, padded) |
| [209,722,032,128, 209,722,036,224) | `engram_primes.weight` (384 B, padded) |
| [209,722,036,224, 209,722,040,320) | `engram_offsets.weight` (384 B, padded) |
| [209,722,040,320, 209,722,044,416) | `engram_multipliers.weight` (64 B, padded) |

### Keys

| Key | Type | Value |
|---|---|---|
| `general.architecture` | STRING | `ttiom-engram` |
| `general.alignment` | UINT32 | 4096 |
| `general.name` | STRING | `DeepSeek-V4.1-Flash-1017` |
| `ttiom-engram.version_major`, `ttiom-engram.version_minor` | UINT32 | 1, 0 |
| `ttiom-engram.converter` | STRING | as in the Pack |
| `ttiom-engram.layer_ids` | ARRAY[INT32] | [1, 14]: table i serves layer `layer_ids[i]` |
| `ttiom-engram.num_embeddings` | ARRAY[INT32] | [384006168, 384016682], the rows per table |
| `ttiom-engram.n_heads` | UINT32 | 8 |
| `ttiom-engram.head_dim` | UINT32 | 256, the FP8 values per row |
| `ttiom-engram.max_ngram_size` | UINT32 | 4 |
| `ttiom-engram.vocab_size` | UINT32 | 16000000 |
| `ttiom-engram.compressed_vocab_size` | UINT32 | 99092 |
| `ttiom-engram.pad_token_id` | UINT32 | 2, a raw token id |
| `ttiom-engram.row_bytes` | UINT32 | 264 |
| `ttiom-engram.rows_per_block` | UINT32 | 15 |
| `ttiom-engram.block_bytes` | UINT32 | 4096 |
| `ttiom-engram.source.files` | ARRAY[STRING], 3 | `model-00047-of-00048.safetensors`, `model-00048-of-00048.safetensors`, `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf` |
| `ttiom-engram.tensor.source` | ARRAY[STRING], 6 | per tensor, as in the Pack; a hash table's source is the ISTA tensor it equals |
| `ttiom-engram.tensor.source_file` | ARRAY[UINT16], 6 | index into `ttiom-engram.source.files` |
| `ttiom-engram.tensor.checksum` | ARRAY[UINT64], 12 | pieced XXH3-128 per tensor, `lo, hi`; zeros until the build finishes |
| `ttiom-engram.header_pad` | STRING | spaces; the last key |

- The model keys have the values and types of ISTA shard 1's `deepseek41.engram.layer_ids`, `deepseek41.engram.num_embeddings` and `deepseek41.engram_*` keys, and of the checkpoint's `inference/config.json`. CONVERT compares them one to one.
- `row_bytes`, `rows_per_block` and `block_bytes` restate the row layout below. A v1 reader checks them and rejects other values.
- `pad_token_id` is the raw id, as in ISTA's `deepseek41.engram_pad_token_id` and `config.json`'s `engram_pad_id`. The hash pads with its compressed id, `token_map[pad_token_id]` (`inference/engram.py` L147), and LOADER's `EngramFile::pad_id()` returns that compressed id.

**Decision:** store the raw pad id. *Why:* the key then has the same value and meaning as ISTA's and the config's, and the compressed id follows from the token map in the same file. *Rejected:* storing the compressed id, which would give the key a meaning that differs from ISTA's key of the same name.

### Tensors

| # | Name | Type | GGUF `ne` | Bytes |
|---|---|---|---|---|
| 0 | `layers.1.engram.rows` | I8 | [4096, 25,600,412] | 104,859,287,552 |
| 1 | `layers.14.engram.rows` | I8 | [4096, 25,601,113] | 104,862,158,848 |
| 2 | `engram_token_map.weight` | I32 | [129280] | 517,120 |
| 3 | `engram_primes.weight` | I64 | [24, 2] | 384 |
| 4 | `engram_offsets.weight` | I64 | [24, 2] | 384 |
| 5 | `engram_multipliers.weight` | I64 | [4, 2] | 64 |

The hash tables have the names, types and shapes of ISTA shard 1's tensors (read from its metadata), and CONVERT writes them only if they equal ISTA's byte for byte (`plan.md` decision 8). In numpy order a `ne` [24, 2] table is `(2, 24)`, one row per table i. Their meaning, from `inference/engram.py`:

- `token_map[t]`: the compressed id (0…99,091) of token t.
- `primes[i][c]`, column c = 8 · (n − 2) + h for n-gram size n ∈ {2, 3, 4} and head h ∈ 0…7: the bucket modulus of that column.
- `offsets[i][c]` = Σ_{c' < c} `primes[i][c']`: the first row of column c's bucket range (L148-149).
- `multipliers[i][s]`, s = 0…3: the odd multiplier of the token s positions back.
- A lookup's row id is `hash % primes[i][c] + offsets[i][c]` (L160-184), so it lies in 0 … `num_embeddings[i]` − 1.

**Decision:** the row tables come first, the hash tables after them. *Why:* the row formula then starts at D with no further term, and the hash tables are read once, at open. *Rejected:* hash tables first, which adds their padded size (532,480 B) to every row offset.

### Rows and blocks

- A row is 264 B, copied unchanged and in checkpoint row order: row r of `layers.L.engram.embed.weight` (256 FP8 E4M3 bytes), then row r of `layers.L.engram.embed.scale` (8 E8M0 bytes, one per 32 values). ds4 reads the same row layout (`ds4_engram.c`).
- Block b of a table holds rows 15b … 15b + 14. Row r is in block ⌊r / 15⌋, slot r mod 15, at byte 264 · slot of the block.
- Bytes 3,960 – 4,095 of every block are zero, and so are the slots after a table's last row.
- A table is ⌈rows / 15⌉ blocks, ⌈rows / 15⌉ · 4096 bytes.

**Row offset formula:**

row_offset(i, r) = D + T_i + ⌊r / 15⌋ · 4096 + (r mod 15) · 264

with D = 65,536 and T_i table i's tensor-info offset: T_0 = 0 (layer 1) and T_1 = 104,859,287,552 (layer 14).

**No row crosses a 4 KiB boundary.**
- D and every tensor offset are multiples of 4096 (`general.alignment` 4096), so every block is one 4 KiB-aligned block of the file.
- A row occupies bytes [264 · s, 264 · s + 264) of its block, with s ≤ 14, so it lies inside [0, 3,960) ⊂ [0, 4,096).
- One aligned 4096-B direct read at D + T_i + ⌊r / 15⌋ · 4096 therefore serves any row, and so does any smaller aligned granularity that divides 4096.

**Decision:** 15 rows per 4 KiB block, as the Spec proposed. *Why:* one lookup row is one 4 KiB read, always, for 3.4 % more bytes (136 B of padding per block). *Rejected:* rows packed at a 264-B stride. They save 7 GB, but 1 row in 16 (6.25 %) crosses a 4 KiB boundary and costs an 8 KiB read, and LOADER would need a second path for it.

### Example 3

Row 384,006,167 of layer 1 (table 0), its last row:

- block ⌊384,006,167 / 15⌋ = 25,600,411, slot 384,006,167 − 15 · 25,600,411 = 2;
- table offset 25,600,411 · 4096 + 2 · 264 = 104,859,283,456 + 528 = 104,859,283,984;
- file offset 65,536 + 104,859,283,984 = **104,859,349,520**; the row is [104,859,349,520, 104,859,349,784);
- its block is [104,859,348,992, 104,859,353,088), one aligned 4 KiB read. It is the table's last block, holding rows 384,006,165 – 384,006,167 in slots 0 – 2, and it ends where layer 14's table begins.

### Sizes

| Table | Rows | Blocks | Table bytes | Rows alone (264 B each) |
|---|---|---|---|---|
| layer 1 | 384,006,168 | 25,600,412 | 104,859,287,552 | 101,377,628,352 |
| layer 14 | 384,016,682 | 25,601,113 | 104,862,158,848 | 101,380,404,048 |

The last block of layer 1's table holds 3 rows, that of layer 14's 2.

Engram File = 65,536 + Σ_i ⌈rows_i / 15⌉ · 4096 + pad4096(129,280 · 4) + 3 · 4096 = 65,536 + 209,721,446,400 + 520,192 + 12,288 = **209,722,044,416 B**.

## Usage Profile

The shipped profile (`usage-profile.shipped`) and the engine's `usage-profile.learned` share one format: a 128-byte header, then one count per (layer, expert).

| Offset | Type | Field | v1 value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `TTIOM-UP` |
| 8 | u16 | version major | 1 |
| 10 | u16 | version minor | 0 |
| 12 | u32 | header_bytes: where the counts start | 128 |
| 16 | u32 | layers | 40 |
| 20 | u32 | experts per layer | 384 |
| 24 | u32 | count type | 1 = u64 (the only value in v1) |
| 28 | u32 | picks per token, k | 6 |
| 32 | u64 | tokens counted | |
| 40 | char[56] | source, UTF-8, NUL-padded | e.g. the Calibration Set's name, `strata:data/dsv41/profile-2.25.bin`, or `learned` |
| 96 | char[32] | model name, UTF-8, NUL-padded | `DeepSeek-V4.1-Flash-1017` |
| 128 | u64[layers × experts] | counts, layer-major | |

- The count of expert e in layer l is the u64 at `header_bytes + 8 · (l · experts + e)`.
- The file size is exactly `header_bytes + 8 · layers · experts`: 123,008 B in v1.
- Rows 0–39 are the Backbone layers. The layer count leaves room for the Drafter: rows 40 and up would be its layers. v1 files have 40 rows. A reader for this model uses rows 0–39 and rejects files with fewer rows or other than 384 experts.
- Each layer sums to k · tokens: every counted token adds k picks in every layer. PROFILE and CONVERT's `strata-profile` check this when they write; readers do not rely on it.
- A newer minor version may enlarge the header; readers find the counts through `header_bytes`.
- The engine replaces `usage-profile.learned` atomically: it writes `usage-profile.learned.tmp`, syncs it and renames it (POLICY § UsageProfile).

**Decision:** u64 counts, as the Spec proposed. *Why:* learned counts grow without bound, and u32 would wrap after 4.3 billion picks of one expert. *Rejected:* u32, Strata's type, whose 61 KB saving does not matter.

**Decision:** a fixed binary header with fixed-length strings. *Why:* one struct read in C++, one `np.frombuffer` in Python, nothing to parse. *Rejected:* a JSON or GGUF header, which needs a parser for a 123 KB file.

**Example:** 2 layers × 4 experts, k = 2, 4 tokens, source `example`, model `example-2x4`, counts [[3, 0, 4, 1], [2, 2, 0, 4]], each layer summing to 2 · 4 = 8. The 192-byte file:

```
00000000  54 54 49 4f 4d 2d 55 50  01 00 00 00 80 00 00 00  |TTIOM-UP........|
00000010  02 00 00 00 04 00 00 00  01 00 00 00 02 00 00 00  |................|
00000020  04 00 00 00 00 00 00 00  65 78 61 6d 70 6c 65 00  |........example.|
00000030  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000040  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000050  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000060  65 78 61 6d 70 6c 65 2d  32 78 34 00 00 00 00 00  |example-2x4.....|
00000070  00 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000080  03 00 00 00 00 00 00 00  00 00 00 00 00 00 00 00  |................|
00000090  04 00 00 00 00 00 00 00  01 00 00 00 00 00 00 00  |................|
000000a0  02 00 00 00 00 00 00 00  02 00 00 00 00 00 00 00  |................|
000000b0  00 00 00 00 00 00 00 00  04 00 00 00 00 00 00 00  |................|
```

**Converting Strata's profile.** `/home/rlew/tt/src/ttiom.ref/Strata/data/dsv41/profile-2.25.bin` is 66,048 B of raw little-endian u32, 43 × 384, layer-major, with no header (`strata-engine-facts.md` § 2 under `research/`). CONVERT's `strata-profile`:

- keeps rows 0–39 as the counts, widened to u64;
- drops rows 40–42, the Drafter's, after checking that they are all zero;
- sets k = 6, and tokens = layer 0's sum / 6. Every Backbone row of `profile-2.25.bin` sums to 10,661,238, so tokens = 1,776,873;
- sets the source to `strata:data/dsv41/profile-2.25.bin` and the model to `DeepSeek-V4.1-Flash-1017`.

The result is 123,008 B. Layer 0 starts with the counts 44,694, 21,957, 108,759 and 10,136; the largest count is 863,873.

## Manifest

`manifest.json` lists every Model Directory file except itself, `usage-profile.learned` (and its `.tmp`) and the `.ttiom-` files. Example; the checksums and the creation time are made-up values of the right form:

```json
{
  "format": "ttiom-manifest",
  "version": [1, 0],
  "model": "DeepSeek-V4.1-Flash-1017",
  "created": "2026-11-20T14:03:07Z",
  "converter": "ttiom-convert 0.1.0+g2d49321",
  "checksum": {"algorithm": "xxh3-128", "piece_bytes": 268435456},
  "files": [
    {
      "name": "device-pack.gguf", "role": "device-pack", "format": "ttiom-pack", "version": [1, 0],
      "size": 422201688064, "checksum": "986e86cb0ab8ab67a26b7f62b1852f27",
      "covers": "header", "header_bytes": 16777216,
      "sources": [
        {"name": "model-00002-of-00048.safetensors", "size": 1323858272, "checksum": null},
        {"name": "model-00003-of-00048.safetensors", "size": 7389759032, "checksum": null}
      ]
    },
    {
      "name": "engram.gguf", "role": "engram", "format": "ttiom-engram", "version": [1, 0],
      "size": 209722044416, "checksum": "73f778aaf6fa5db8656abd72fb710734",
      "covers": "header", "header_bytes": 65536,
      "sources": [
        {"name": "model-00047-of-00048.safetensors", "size": 101535150936, "checksum": null},
        {"name": "model-00048-of-00048.safetensors", "size": 101537926640, "checksum": null},
        {"name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf", "size": 39535788064,
         "checksum": "db5b5fab8f4d3e27dda1494c73cf256d"}
      ]
    },
    {
      "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf", "role": "ista-shard",
      "format": "gguf", "version": [3, 0], "size": 39535788064,
      "checksum": "db5b5fab8f4d3e27dda1494c73cf256d", "covers": "file",
      "sources": [
        {"name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf", "size": 39535788064,
         "checksum": "db5b5fab8f4d3e27dda1494c73cf256d"}
      ]
    },
    {
      "name": "usage-profile.shipped", "role": "usage-profile", "format": "ttiom-usage-profile",
      "version": [1, 0], "size": 123008, "checksum": "4f5d0a3e6b1c2d7e8f90a1b2c3d4e5f6", "covers": "file",
      "sources": [{"name": "usage-profile.shipped", "size": 123008, "checksum": "4f5d0a3e6b1c2d7e8f90a1b2c3d4e5f6"}]
    }
  ]
}
```

The real manifest has 7 entries in `files` (the other three ISTA shards look like the first), and the Pack's `sources` lists the 44 checkpoint shards it reads: 2–43, 47 and 48. Written with an indent of 2, it is about 10 KB.

**The Coded Pack's entry.** With the Coded Pack, the manifest has 8 entries and `"version": [1, 1]`. The entry is shaped like the Device Pack's; its `sources` lists the checkpoint shards it reads:

```json
    {
      "name": "coded-pack.gguf", "role": "coded-pack", "format": "ttiom-coded", "version": [1, 0],
      "size": 288794607616, "checksum": "5b1f0c9e8d7a6b5c4d3e2f1a0b9c8d7e",
      "covers": "header", "header_bytes": 16777216,
      "sources": [
        {"name": "model-00002-of-00048.safetensors", "size": 1323858272, "checksum": null}
      ]
    }
```

| Field | Meaning |
|---|---|
| `format`, `version` | the manifest's magic and version |
| `model` | the model name, as in the Pack's, the Coded Pack's and the Engram File's `general.name` |
| `created` | UTC creation time, RFC 3339 |
| `converter` | the converter version, as in the GGUF files' `<arch>.converter` |
| `checksum.algorithm`, `checksum.piece_bytes` | `xxh3-128` pieced in 268,435,456-byte pieces (§ Checksum) |
| `files[].name`, `files[].role` | the file name (§ Model Directory) and its role: `device-pack`, `coded-pack`, `engram`, `ista-shard` or `usage-profile` |
| `files[].format`, `files[].version` | the file's format and its version: `ttiom-pack`, `ttiom-coded`, `ttiom-engram` and `ttiom-usage-profile` with their [major, minor], or `gguf` with [3, 0] for the ISTA shards |
| `files[].size` | the size in bytes |
| `files[].checksum`, `files[].covers` | the checksum's hex form, over the whole file (`file`) or over bytes [0, `header_bytes`) (`header`) |
| `files[].header_bytes` | for `covers: header`: the data offset D |
| `files[].sources[]` | the inputs the file was made from: file name, size, and checksum, or `null` where CONVERT did not compute it |

**What each checksum covers:**
- **The Device Pack, the Coded Pack and the Engram File:** the manifest's checksum covers the header, bytes [0, D). The header holds every tensor's payload checksum, so the manifest pins every payload through it.
  - Nothing covers the zero padding between tensors. In v1 every Pack and Coded Pack tensor is a multiple of 4096 B and has none; the Engram File's four hash tables leave 14,528 B of padding.
- **The ISTA shards and the shipped Usage Profile:** the whole file.
- **Sources:** CONVERT computes the checksum of each ISTA shard it copies, and the copy must match it. It also hashes the committed profile it copies. It does not hash the checkpoint shards: they are read by tensor ranges, never whole, and hashing the 44 it reads would add a 501 GB read.

**Decision:** the ttiom GGUF files are covered by their header plus their per-tensor checksums. *Why:*
- The full check hashes each payload exactly once, in parallel by tensor (or by 256 MiB piece within the 105 GB tables), and names the tensor that fails.
- CONVERT computes the payload checksums while it writes (they go into its journal too) and the manifest's 16 MiB header hash in milliseconds. A whole-file hash would cost a second full read of 632 GB.
- The quick check can afford to hash the headers.

*Rejected:* whole-file checksums for these two files, which need that second read. A full check would then either read the Pack twice or hash ranges that do not line up with tensors and so cannot name the bad one.

**Decision:** the Coded Pack's entry raises the manifest to version [1, 1], a minor version. *Why:* the entry is an optional addition, and a reader that does not know it can safely ignore it (§ Magic and version). Readers without the Coded Pack check an entry whose name they do not know only generically:
- LOADER (`read_entries`, `check_files`, `verify_full` in `src/loader/model_dir.cpp`) and `verify` (`_read_entries`, `_check_files`, `_items` in `python/src/ttiom/convert/verify.py`) parse its common fields: name, role, format, version, size, checksum, `covers` and `header_bytes`.
- Their quick check then requires a regular file of the listed size, at least `header_bytes` long.
- Their full check hashes its covered range, here the header, against the manifest's checksum.

Such a reader never opens the file, and needs nothing else. *Rejected:* a major version, which would make today's readers refuse a directory that their mode can use unchanged.

**Who writes which version:**
- The `coded-pack` step writes [1, 1] with the entry.
- `build` keeps writing [1, 0] without it. So a later `build` drops the entry. Rerunning `coded-pack` with its journal intact then only re-adds the entry, after the checks below.

**Adding the entry** (the `coded-pack` step, after the Coded Pack is complete):
1. Read `manifest.json`.
2. Add the Coded Pack's entry, or replace an existing one, and set `"version": [1, 1]`. Every other field and entry stays unchanged.
3. Write the result to `.ttiom-manifest.json.tmp`.
4. Against the temporary, run the full check of the Coded Pack (quick check step 3 for it, and every Coded Pack tensor's checksum) and the quick check of the whole directory.
5. If both pass: fsync the temporary, rename it to `manifest.json`, and fsync the directory.

The step writes only the Coded Pack, its journal `.ttiom-coded-pack.journal` and the manifest. The other files' bytes are untouched. Its `--restart` first rewrites a manifest that lists the Coded Pack without that entry (`"version": [1, 0]`, atomically as § Model Directory says), so a killed restart never leaves a manifest naming a missing file.

**Decision:** that check before the rename. *Why:* the step wrote only the Coded Pack, so only its payloads need hashing (289 GB). The quick check of the whole directory proves the rest of the new manifest still matches what is on disk. *Rejected:*
- a full check of the whole directory, a 787 GB re-read of files the step did not write;
- a separate manifest file for the Coded Pack, a second root of trust that the checks and LOADER would have to tie to the first.

### Quick check

At engine startup (`ModelDir::open`). It reads about 22 MB of headers (16 MiB of them the Pack's, 5.3 MB ISTA shard 1's), 16 MiB more with the Coded Pack, and no payload:

1. `manifest.json` parses, `format` is `ttiom-manifest`, and its major version is 1.
2. Every listed file exists as a regular file of the listed `size`.
3. The Device Pack, the Engram File and, when the manifest lists it, the Coded Pack (in both modes: the check does not know the mode, and the Coded Form mode also requires the entry, `docs/architecture.md` § 5.4):
   - hash bytes [0, D) and compare with the manifest;
   - parse the header: GGUF v3, the right `general.architecture` and a known major version (equal to the manifest's), `general.alignment` 4096, the data section at D, every tensor inside the file, every per-tensor array of the right length.
   - Pack: tensors 0–46,079 are the expert matrices in the order of § Tensor order; each (layer, matrix) has one format, one orientation and one shape over its 384 experts; `ttiom-pack.expert.layers` and `.count` are 40 and 384.
   - Coded Pack:
     - tensors 0–46,079 are the expert matrices in the order and with the names of § Coded Pack, Tensor order and names;
     - each tensor's I8 shape is `[N·K / 2048, 1088]` of its `tensor.shape` `[N, K]`;
     - each (layer, matrix) has one shape over its 384 experts;
     - `ttiom-coded.expert.layers` and `.count` equal the Pack's;
     - the same-model check of § Coded Pack, Keys passes.
   - Engram File: the 6 tensors of § Tensors with their names, types and shapes; `row_bytes`, `rows_per_block` and `block_bytes` are 264, 15 and 4096; each table has ⌈rows / 15⌉ · 4096 bytes.
4. Each ISTA shard's GGUF header parses as GGUF v3.
   - Every shard: `split.count` (UINT16) = 4, `split.no` (UINT16) matching its name (0 for `-00001-of-00004` … 3 for `-00004-of-00004`), `split.tensors.count` (INT32) = 1,008.
   - Shard 1 only: `general.architecture` = `deepseek41`. Shards 2–4 have no `general.architecture` and no `deepseek41.*` key.
   - The tensor counts of the 4 shards sum to 1,008. The 120 stacked expert tensors exist, each with the `ne` of § Host Variants and one of the four types of its slice-formula table.
   - The check does not compare these types with the Pack's formats. A later change of that rule needs no change here, since the Pack records what was written (§ Mapping from the checkpoint).
5. The shipped Usage Profile's header is valid: magic, major version, 40 layers, 384 experts, count type 1, and the size matches.

**Decision:** the quick check covers the Coded Pack whenever the manifest lists it, whatever the mode. *Why:* LOADER stays free of the mode, a damaged listed file is found at the next startup in either mode, and the cost is one 16 MiB header read. *Rejected:* checking it only in the Coded Form mode, which needs a mode argument in `ModelDir::open`.

### Full check

`ttiom-convert verify` and LOADER's `ModelDir::verify_full` run it against `manifest.json`. CONVERT also runs it at the end of every build, against the manifest it is about to write: it writes `.ttiom-manifest.json.tmp`, runs the full check with that file in place of `manifest.json`, and renames it to `manifest.json` only if the check passes. The `coded-pack` step runs a narrower check before its rename (§ Manifest, Adding the entry).

1. The quick check.
2. Every tensor of the Device Pack, the Engram File and, when the manifest lists it, the Coded Pack: its pieced XXH3-128 equals its entry in the header's checksum array.
3. Every `covers: file` entry (the ISTA shards and the shipped profile): the file's pieced XXH3-128 equals the manifest's checksum.

- The work is split into tasks of one tensor, or one 256 MiB piece of a larger tensor or file, run by `threads` workers with direct reads. Piece digests are combined by the pieced definition.
- It reads 787 GB once, 1,076 GB with the Coded Pack, so its time is the SSD's read time.
- It stops at the first mismatch and names the file, and for the ttiom GGUF files the tensor.
- It never looks at `usage-profile.learned` or the `.ttiom-` files.

## Routing trace

A routing trace records, per step and layer, what the Placement Policy observed, and every Placement Policy tick with its decisions and the Promotions that finished. POLICY's `TraceRecorder` writes it from the engine (`placement.trace`), PROFILE writes REF traces from the Calibration Set, and POLICY's `TraceReader`, PROFILE's `ttiom.ref.traces` and PLACEMENT read it.

- **Binary and append-only.** A writer creates the file (replacing any old one), writes the header, then appends one record per call in call order and never seeks back.
- **Records** start with `u32 size` (the whole record in bytes, a multiple of 8) and `u16 type`. Readers skip unknown types by their size. With the 128-byte header, every record starts 8-byte aligned.
- **Valid records.** A reader stops (or rejects the file) at the first record whose `size`:
  - is below 8 or not a multiple of 8;
  - runs past the end of the file;
  - or, for a known type, is smaller than the type's fixed part plus the arrays its counts give (40 + 6n, plus n with `on_device`, for a step record, and with flag bit 2 that rounded up to 8 plus 13T; 40 + 32 · n_results + 24 · n_hints + 12 · n_promote + 4 · (n_evict + n_prefetch + n_cancel) for a tick).
- **Crash-safe.** A crash leaves a valid prefix. A truncated last record, a zero-filled tail (`size` 0) and a corrupt `size` all end the trace there. A reader never loops on `size` 0 and never reads past a record.
- Readable with numpy (`np.frombuffer`, below) and from C++ by copying each fixed part into a packed struct.

### File header (128 B)

| Offset | Type | Field | Value |
|---|---|---|---|
| 0 | u8[8] | magic | ASCII `TTIOM-RT` |
| 8 | u16 | version major | engine: 2; REF: 1 |
| 10 | u16 | version minor | 0 |
| 12 | u32 | header_bytes: where the records start | 128 |
| 16 | u64 | start_unix_ns: wall-clock time at open, nanoseconds since the Unix epoch, UTC; 0 = not recorded | engine: the time; REF: 0 |
| 24 | u16 | layers | 40 |
| 26 | u16 | experts per layer | 384 |
| 28 | u32 | reserved | 0 |
| 32 | char[32] | model, UTF-8, NUL-padded | `DeepSeek-V4.1-Flash-1017` |
| 64 | char[64] | writer, UTF-8, NUL-padded | e.g. `ttiom 0.1.0 placement.policy=strata`, `ttiom.ref calibration` |

**Decision:** REF traces write `start_unix_ns` = 0. *Why:* a REF trace then depends only on its inputs, so a rerun, or a run restarted after a kill, gives a byte-identical file, as PROFILE's proposed restart criterion asks (`PROFILE/spec.md` open question 2). `t_ns` counts from the open, so it never needs the wall-clock time. *Rejected:* the wall-clock time in every header, which makes two runs over the same input differ in 8 bytes; and no time at all, which loses when an engine trace was taken.

### Step record (type 1)

One per `TraceRecorder::step(LayerStep, LayerTiming)`, that is one per step and layer. It mirrors POLICY's `LayerStep` and `LayerTiming` field for field; n = T · k. The scalars (phase, pos, session) are row 0's; a step whose rows are not uniform (several request numbers or phases, or positions other than pos + i; `docs/architecture.md` § 8.2.6) adds the per-row arrays.

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size = 40 + 6n, plus n if `on_device` is present, rounded up to 8; with flag bit 2, plus 13T, rounded up to 8 |
| 4 | u16 | type = 1 |
| 6 | u8 | phase: 0 prefill, 1 decode, 2 score (POLICY's `Phase`; `plan.md` decision 5) |
| 7 | u8 | flags: bit 0 = `on_device` present, bit 1 = timings present, bit 2 = per-row arrays present (2.0) |
| 8 | u64 | pos: position of the step's first token |
| 16 | u32 | session: the engine's request sequence number; REF traces: the document index |
| 20 | u32 | tokens T: 1 per decode step, ≤ 16 per score window, the chunk length in prefill; up to 32 in a step of several Sessions |
| 24 | u16 | layer, 0–39 |
| 26 | u16 | k: picks per token, 6 |
| 28 | f32 | cpu_ms |
| 32 | f32 | device_ms |
| 36 | f32 | layer_ms |
| 40 | f32[T][k] | weights: the gate weights as applied |
| 40 + 4n | i16[T][k] | experts: the picks, tokens in order, each in router order |
| 40 + 6n | u8[T][k] | on_device: 1 = ran from the Expert Cache, 0 = ran on the CPU; only if flag bit 0 |
| … | | zero padding to a multiple of 8 |
| A = that offset | u64[T] | pos: each row's position in its request; only if flag bit 2 |
| A + 8T | u32[T] | session: each row's request sequence number; only if flag bit 2 |
| A + 12T | u8[T] | phase: each row's phase; only if flag bit 2 |
| … | | zero padding to a multiple of 8 |

Without flag bit 2, every row has the scalar session and phase and sits at pos + i (every 1.x record, every REF record, and every one-session engine record).

Together these are the fields of `spec.md` § Memory and placement: session, phase, token position or chunk start and length, layer, picked experts per row, gate weights, residency per pick, and the CPU, device and whole-layer timings.

**"Empty" for REF traces.** REF has no residency and no timings, so its records have flags = 0:
- with bit 0 clear, the `on_device` array is absent and the record is n bytes shorter;
- with bit 1 clear, the three timing fields hold a quiet NaN (`0x7FC00000`), and readers ignore them.

Flag bits 3–7 are 0. A minor version may use them for data appended after the arrays, which older readers skip through `size`.

**Decision:** the per-row arrays raise the major version to 2. *Why:* a 1.x reader would read every row of a mixed record as row 0's session and phase, so the scalars would change meaning for it (§ Magic and version), and a replay needs the per-row phases (StrataPolicy treats a prefill run apart from decode rows). Readers of 2.0 read 1.x files as 2.0 without flag bit 2. REF's `TraceWriter` keeps writing 1.0, so REF reruns stay byte-identical to the Calibration Set's files. *Rejected:* a minor version with bit 2 data appended, which a 1.x reader would misread silently.

**Decision:** "empty" means absent, signalled per record. *Why:*
- A sentinel byte per pick would add 240 B per token to REF traces, about 430 MB per Calibration Set of bytes that carry nothing, and invites being read as data.
- The timings keep their 12 bytes, so the fixed part has one layout.
- The flags byte costs nothing (it fills alignment), and one reader handles engine and REF records alike.

*Rejected:* sentinel values (0xFF residency, NaN timings) in every record; a per-file flag, which saves nothing and stops a tool from merging traces.

### Tick record (type 2)

One per `TraceRecorder::tick(Tick, Decisions, session)`. It mirrors POLICY's `Tick` (phase, tokens, results, hints) and `Decisions` (promote, evict, prefetch, cancel), and adds the tick's time and session.

| Offset | Type | Field |
|---|---|---|
| 0 | u32 | size |
| 4 | u16 | type = 2 |
| 6 | u8 | phase (`Tick.phase`) |
| 7 | u8 | reserved, 0 |
| 8 | u64 | t_ns: nanoseconds from opening the trace to the tick (steady clock) |
| 16 | u32 | session: the request number the tick belongs to: a decode or score step's tick, its first decode or score row's; a prompt's tick (`end_prompt`), that prompt's |
| 20 | u32 | tokens (`Tick.tokens`) |
| 24 | u16 | n_results |
| 26 | u16 | n_promote |
| 28 | u16 | n_evict |
| 30 | u16 | n_prefetch |
| 32 | u16 | n_cancel |
| 34 | u16 | n_hints |
| 36 | u32 | reserved, 0 |
| 40 | Result[n_results] | 32 B each |
| | Hint[n_hints] | 24 B each |
| | Promotion[n_promote] | 12 B each |
| | Eviction[n_evict] | 4 B each |
| | Prefetch[n_prefetch] | 4 B each |
| | u32[n_cancel] | the withdrawn Promotion ids |
| … | | zero padding to a multiple of 8 |

| Element | Layout (offset: type field) |
|---|---|
| Result | 0: u64 bytes, 8: u32 id, 12: f32 queue_ms, 16: f32 read_ms, 20: f32 upload_ms, 24: u8 status (0 done, 1 failed, 2 cancelled), 25–31: zero |
| Hint | 0: u64 use_pos, 8: f32 confidence, 12: u16 layer, 14: i16 expert, 16: u8 origin, 17–23: zero |
| Promotion | 0: u32 id, 4: u16 layer, 6: i16 expert, 8: i16 replaces (−1 = none), 10–11: zero |
| Eviction, Prefetch | 0: u16 layer, 2: i16 expert |

- The Results are the outcomes of finished Promotions with their transfer costs: bytes moved, and time queued, reading and uploading. They are recorded at the tick that received them.
- Records keep POLICY's call order: the step records of a step's 40 layers, then the tick that follows the step. A tick follows every step with at least one decode or score row, and one tick follows each whole prompt, never one between prefill chunks (POLICY § Policy contract, `docs/architecture.md` § 8.2.6).
- That order is the replay contract of `research/expert-placement-policies.md` § 5: causal events in engine order, the residency each pick actually had, and each Promotion's measured cost and the tick at which it landed. PLACEMENT can replay other policies without a format change.

**Decision:** one record per (step, layer), mirroring `LayerStep` and `LayerTiming`. *Why:* `TraceRecorder::step` writes what it is given and keeps no state, a reader sees exactly what `observe()` saw, and the size stays under 4 KiB per decoded token. *Rejected:* a per-step record holding session, phase and position for its 40 layer records. It saves 640 B per decoded token but makes records depend on each other; it is the fallback if the budget is ever exceeded.

**Decision:** binary records framed by size and type. *Why:* append-only and crash-tolerant, read by numpy and plain C++, extensible by new record types. *Rejected:* JSONL, several times larger and slow to parse for 1.8 M tokens × 40 layers; Strata's `DS4_TRACE` records, which have no session, phase, weights, residency or timings.

### Size per decoded token

With StrataPolicy and its default constants:

| Part | Bytes |
|---|---|
| step record, T = 1, k = 6, both flags: 40 + 24 + 12 + 6 = 82, rounded to 88 | 88 |
| × 40 layers | 3,520 |
| tick record: 40, plus 32 per Result and 12 per Promotion | 40 – 1,448 |
| **per decoded token** | **3,560 – 4,968**; ≤ 4,096 with at most 12 Results and Promotions in its tick |

- StrataPolicy has at most `placement.strata.max_inflight` = 32 Promotions in flight, so a tick carries at most 32 Results and 32 Promotions: 40 + 32 · 32 + 32 · 12 = 1,448. Such ticks are rare: a speed run's 256 decode tokens decide about 2.7 swaps each, and its trace is ≈ 14.7 MB with the 8,192-token prompt. It emits no Evictions, prefetches, cancellations or hints.
- A token without swaps costs 3,560 B; one with one Result and one Promotion costs 3,608 B.
- Score windows (T = 16): 712 B per step record, at most 1,805 B per token.
- A 32-row step of 32 decode rows (32 Sessions, flag bit 2): 1,384 + 416 = 1,800 B per step record, 72,000 B per step, ≈ 2,250 B per token plus the tick.
- REF traces: 40 + 36 · T bytes per layer record, about 1,440 B per token, so about 2.6 GB for a 1.8 M-token Calibration Set.
- One exception: the ticks right after startup carry the Results of the initial background load, one per loaded expert, 32 B each.

### Python reading example

`read_trace(path)` yields `("step", header, experts, weights, on_device, rows)` and `("tick", header, results, promotions)` in file order, and stops at the first record that is not valid (§ Routing trace).

- `header` is the record's fixed part as a dict of Python ints and floats. Offsets and sizes computed from its counts therefore never overflow. Under NumPy 2, a NumPy `uint16` count combined with a Python int stays a `uint16`, which wraps or raises `OverflowError` past 65,535.
- `on_device` is `None` when absent; `rows` is `None` without flag bit 2, else a structured array of (pos, session, phase), one entry per row.
- A tick's Hints sit between its Results and its Promotions; its Evictions, prefetches and cancellations follow the Promotions, as tabled above.

```python
import numpy as np
u = lambda b, o, n: int.from_bytes(b[o:o + n], "little")
dt = lambda names, formats, **kw: np.dtype({"names": names.split(), "formats": formats.split(), **kw})
STEP = dt("size type phase flags pos session tokens layer k   cpu_ms device_ms layer_ms",
          "<u4  <u2  u1    u1    <u8 <u4     <u4    <u2   <u2 <f4    <f4       <f4")
TICK = dt("size type phase _r t_ns session tokens n_results n_promote n_evict n_prefetch n_cancel n_hints",
          "<u4  <u2  u1    u1 <u8  <u4     <u4    <u2       <u2       <u2     <u2        <u2      <u2")
RESULT = dt("bytes id queue_ms read_ms upload_ms status", "<u8 <u4 <f4 <f4 <f4 u1", itemsize=32)
PROMOTION = dt("id layer expert replaces", "<u4 <u2 <i2 <i2", itemsize=12)
ROW = dt("pos session phase", "<u8 <u4 u1")
fixed = lambda b, t, o: dict(zip(t.names, np.frombuffer(b, t, 1, o)[0].item()))  # Python ints and floats
def read_trace(path):
    b = open(path, "rb").read()
    assert b[:8] == b"TTIOM-RT" and (major := u(b, 8, 2)) in (1, 2), "not a 1.x or 2.x routing trace"
    off = u(b, 12, 4)
    while off + 8 <= len(b) and 8 <= (size := u(b, off, 4)) <= len(b) - off and size % 8 == 0:
        if u(b, off + 4, 2) in (1, 2) and size < 40: break  # fixed part past the record: corrupt
        if u(b, off + 4, 2) == 1:
            h = fixed(b, STEP, off)
            n, k = h["tokens"] * h["k"], h["k"]
            end, t = 40 + 6 * n + n * (h["flags"] & 1), h["tokens"]
            a, per_row = (end + 7) // 8 * 8, major >= 2 and h["flags"] & 4  # A: the per-row arrays
            if size < end or (per_row and size < a + 13 * t): break  # arrays past the record: corrupt
            w = np.frombuffer(b, "<f4", n, off + 40).reshape(-1, k)
            e = np.frombuffer(b, "<i2", n, off + 40 + 4 * n).reshape(-1, k)
            on = np.frombuffer(b, "u1", n, off + 40 + 6 * n).reshape(-1, k) if h["flags"] & 1 else None
            rows = None
            if per_row:
                rows = np.empty(t, ROW)
                for name, f, at in (("pos", "<u8", 0), ("session", "<u4", 8 * t), ("phase", "u1", 12 * t)):
                    rows[name] = np.frombuffer(b, f, t, off + a + at)
            yield "step", h, e, w, on, rows
        elif u(b, off + 4, 2) == 2:
            h = fixed(b, TICK, off)
            pro = off + 40 + 32 * h["n_results"] + 24 * h["n_hints"]  # Promotions follow Results and Hints
            if off + size < pro + 12 * h["n_promote"] + 4 * (h["n_evict"] + h["n_prefetch"] + h["n_cancel"]): break
            res = np.frombuffer(b, RESULT, h["n_results"], off + 40)
            yield "tick", h, res, np.frombuffer(b, PROMOTION, h["n_promote"], pro)
        off += size  # unknown record types are skipped
```
