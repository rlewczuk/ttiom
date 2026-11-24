# Third-party notices

ttiom copies some files from other projects and links against others. Each
section below names the component, the files taken from it, the upstream URL,
the commit and the changes, and the license that applies. Copied files also
name their source and commit in a header comment.

## tt-metal

https://github.com/tenstorrent/tt-metal

- `.clang-format` is copied from tt-metal's `.clang-format` at commit
  `962a1f71e69d4c9a67947f5932b4158a9bc6c134`. Its content is unchanged; only a
  comment line naming the source and the commit is added at the top.
- `test/support/ref_dump.hpp` adapts tt-train's
  `tt-train/sources/ttml/serialization/safetensors.cpp` at the same commit:
  the safetensors header parse and range checks of `visit_safetensors_file`,
  `le64`, and the BF16 widening of `bytes_to_float_vec`. They are turned into a
  class that keeps the file mapped, with `fmt` and `ttsl::make_cleanup`
  replaced by the standard library and RAII, and with size, dtype, alignment
  and metadata checks added.
- TT-Metalium and TTNN, the libraries ttiom builds against, are linked, not
  vendored: ttiom uses the installed tt-metal packages, and no other tt-metal
  source is committed to this repository.

tt-metal is licensed under the Apache License 2.0. This repository's `LICENSE`
contains the applicable Apache 2.0 text. tt-metal's `NOTICE` carries this
attribution:

> tt-metal
> Copyright 2026 Tenstorrent USA, Inc.

## DeepSeek

https://huggingface.co/deepseek-ai

DeepSeek-V4.1-Flash-1017's `inference/` and `encoding/` code ships with the
checkpoint (Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1017`) and has no git
commit, so each file is named by its sha256. ttiom ports the `inference/` files
to plain CPU torch, naming the parts copied unchanged, copies the `encoding/`
files and ports `encoding/encoding.py`'s rendering (and follows its parser) in C++, as listed below.

- `inference/kernel.py` (sha256
  `1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455`) →
  `python/src/ttiom/ref/rounding.py` and `python/src/ttiom/ref/kernels.py`: the
  activation rounding (the scale bit tricks, floors and clamps of `act_quant`
  and `fp4_act_quant`) and the host wrappers of its kernels (names, parameters,
  asserts and shapes), with the tilelang kernels replaced by torch code; and
  `test/support/devexp/act_quant.cpp`: the same `act_quant` rounding in C++.
- `inference/convert.py` (sha256
  `035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76`) →
  `python/src/ttiom/ref/quant.py`: the FP4 table and the low-nibble-first
  unpacking.
- `inference/engram.py` (sha256
  `11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897`) →
  `python/src/ttiom/ref/engram.py`: `find_next_prime`,
  `build_compressed_token_map`, `compute_hash_multipliers` and `EngramLayout`,
  copied unchanged; `NgramHashState`, ported over a growing call history and
  without the token mask.
- `inference/model.py` (sha256
  `e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d`):
  - → `python/src/ttiom/ref/weights.py`: `ModelArgs`, copied whole;
  - → `python/src/ttiom/ref/model.py`: the port of its classes and functions
    (the attention with its compressor and indexer, the MoE, the blocks and the
    head);
  - → `python/src/ttiom/ref/engram.py`: `Engram` and `ParallelEngramEmbedding`
    (L296-365).

- `encoding/tests/test_output_1.txt` … `test_output_5.txt` →
  `test/data/tokenizer/cases.jsonl`: the five chat-format examples, unchanged,
  as the tokenizer's test texts. Their sha256, in order:
  `91f79aa955717b414a82aabfb38bcd83ab5a998bd47db89d2a26338e8d3de550`,
  `9fa162587b73ab9b315be5c88d433f9e0e681b4b36926952f289099ed9bc1dab`,
  `cf2b801d0738c88abb691bf4a096000c0e0737faab8a54a4ba5243c5513a3711`,
  `94433b68370dcc69fa61efc5011b5d0e28685e4716fee1ee77fbbfc0c9935b54`,
  `4d673091746553d1cb2e40a3fc01dc09a7c53c40627096a3e49c97a269a81f64`.
  The same five files, with `encoding/tests/test_input_1.json` …
  `test_input_5.json` (sha256, in order:
  `6a5a86694e47169c8f0c9243a7e24cc5db05447be0d3d3a9891034e913c518de`,
  `fd985cda88e8640b8e2404d8e659f7006cad204eb41f73c9e6662b1f218c01aa`,
  `4207613f15c79b95ad92074bdb8b2b81c5ce9cfdf15b7a67f58ded6bb3ec4fa5`,
  `4c3890a7bc042ec6396d98d024a39a73cdcffbe1d0253e852da0c35e65296f3e`,
  `88289b0aac8d650aa55c4ffeb392818fff3a0ac83c2293ddfd90546804d5e5c4`), are
  also copied unchanged → `python/tests/client/encoding/`, as the fixtures of
  the copied `test_encoding.py`.
- `encoding/encoding.py` (sha256
  `13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2`) →
  `python/src/ttiom/client/encoding.py`: unchanged, with a header added; and
  `src/chat/template.cpp`: a C++ port of its rendering (`encode_messages` and
  the functions it calls, without `context` and the parsers), with
  `src/chat/python_json.cpp` its `to_json` (Python's `json.dumps`); and
  `src/chat/output_parser.cpp`, an incremental parser written to its
  `parse_tool_calls` / `decode_dsml_to_arguments` grammar and arguments format.
- `encoding/test_encoding.py` (sha256
  `288b79c9ea7d018ae03b0dd3e54a8220cc3a2df1ff97f59907e75ed8112765d6`) →
  `python/tests/client/encoding/test_encoding.py`: a header added, its two
  imports of `encoding` changed to `ttiom.client.encoding`, and its two path
  constants changed to the copy's own directory (`ENCODING_FIXTURES_DIR`) and
  its `examples/` subdirectory (`INFERENCE_EXAMPLES_DIR`); nothing else.
- `inference/examples/example.txt` (sha256
  `8456a2f1d5a15b7aa1f697567e34f79af0522fb694df7ac789dae9853fff165d`) and
  `inference/examples/example_harmony.json` (sha256
  `44ae84a3cbd360b1b8d303ed4006756afb77e5d014c4abb7c61ff9b9a094f6ea`) →
  `python/tests/client/encoding/examples/`: unchanged, read by the copied
  `test_encoding.py`.

The checkpoint's `LICENSE`:

```text
MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## TileKernels

https://github.com/deepseek-ai/TileKernels

Pure-torch references of DeepSeek's tilelang kernels, at commit
`c1cf914a82e6901c679445f872051ce44ac2cc63`. Pieces are adapted, not copied as
files:

- `tile_kernels/torch/cast.py` → `python/src/ttiom/ref/rounding.py`:
  `convert_to_e2m1_bits` unchanged; the clamp before the E4M3 cast and the E8M0
  byte as the fp32 exponent field, applied to `kernel.py`'s scales.
- `tile_kernels/torch/cast.py` → `python/src/ttiom/ref/quant.py`: the FP4
  nibble packing, and `cast_back`'s block dequantization extended to any
  leading dimensions, with E8M0 scales decoded as 2^(e − 127).
- `tile_kernels/torch/mhc.py` → `python/src/ttiom/ref/kernels.py`:
  `sinkhorn_normalize_ref` and `mhc_pre_split_mixes_ref`, composed into
  `hc_split_sinkhorn` with pre and post as `[b, s, hc]`.

TileKernels' `LICENSE`:

```text
MIT License

Copyright (c) 2026 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## miles

https://github.com/yueming-yuan/miles

- `miles_plugins/models/deepseek_v4/ops/attention_core.py` `sparse_attn_torch`,
  branch `deepseek-v4` at commit `e561465d0b9bbf06188b7a5e2020dc7fd691f732` →
  `sparse_attn` in `python/src/ttiom/ref/kernels.py`. Changed: the online
  softmax over kernel.py's 64-wide tiles, a −1e30 floor on the row maximum (a
  row with no valid index gives zeros), P rounded to bf16 before P·V,
  `IndexError` for an index outside [−1, n) instead of an assert, a bf16
  output, and the softmax scale as an fp32 tensor.

miles is licensed under the Apache License 2.0, "Copyright 2025 Zhipu AI". This
repository's `LICENSE` contains the applicable Apache 2.0 text. miles has no
`NOTICE` file at that commit.

## colibri

https://github.com/JustVugg/colibri

- `c/tools/qwenimage_ref.py` `rss_gb`, at commit
  `e0db083cdc9e563e0766cc6fc661ef23c32298e0` → `_PeakRssAnon` in
  `python/tests/ref/test_engram.py`: `RssAnon` read from `/proc/self/status`,
  changed to a thread that keeps the peak, sampled every 0.1 s.

colibri is licensed under the Apache License 2.0. This repository's `LICENSE`
contains the applicable Apache 2.0 text. colibri's `NOTICE` carries this
attribution:

> colibri
> Copyright 2026 Vincenzo Fornaro

## Strata

https://github.com/Niko1221/Strata

- `data/teacher/{code,docs,english,multilingual,agent}.txt` are copied from
  Strata's `data/quant_quality/v1/` at commit
  `46c152a1310f77cd2f0ce2c7cd213962df14fe83`, unchanged: the Teacher's
  quality texts. Strata's `set.ids.json` (Qwen ids) is not copied.
  `test/data/tokenizer/cases.jsonl` holds them again, as tokenizer test texts.
- `ttiom-ref profile compare` reads Strata's `data/dsv41/profile-2.25.bin`
  (sha256
  `c8de062c5f3c71725ecf5328bd4ee02c71dca88478bf7f6b0f2ec258567ac6b6`) at the
  same commit, to compare the committed Usage Profile with it, and
  `ttiom-convert strata-profile` can convert it to the Usage Profile format.
  Nothing of it is committed: `data/usage-profile/usage-profile.shipped` is
  counted from ttiom's own calibration traces.
- `python/tests/oracle/strata_quant_quality.py` is `TOPK`, `read_run` and
  `compare` of `tools/quant_quality.py` at the same commit, unchanged apart
  from a header naming the source and the imports they need. It is the test
  oracle of `ttiom.quality`.
- `ttiom.quality` reimplements Strata's quality row format (the row writer of
  `src/dsv41/ds4_main.cpp` and its `.seg.json`), the ids file format and
  `compare` (`tools/quant_quality.py`).
- `src/placement/strata_policy.cpp` ports Strata's DeepSeek-V4.1 Expert Cache
  policy from `src/dsv41/ds4_model.cu` at the same commit: the initial
  placement of `place_experts` (L4452-4538) and the Expert Cache part of
  `cache_tick_swaps` (L7000-7107), with the heat updates of L7264-7281,
  L8176-8184 and L10196-10204 and the constants of L1108-1114.
  `test/placement/strata_oracle.py` transcribes the same lines in numpy as the
  port's test oracle.
- `src/host/iq_avx512.cpp` adapts the exact AVX-512 i-quant rows of
  `src/kernels/cpu/iq_avx512.cpp` at the same commit: the IQ2_XXS, IQ2_XS,
  IQ2_S and IQ3_XXS decoders (L53-160), the popcount sign masks (L296-350) and
  `fold256`, `hsum8_ggml` and `row_dot_x` (L353-420), with scalar grid lookups,
  a constant prefetch distance and ttiom's entry point; its header lists the
  changes. No other Strata code is copied.

Strata is licensed under the MIT License:

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## llama.cpp

https://github.com/ggml-org/llama.cpp

- `src/loader/gguf.cpp` ports `ggml/src/gguf.cpp` at commit
  `8642541b255bfb5dc39cd351a178be09013a55d6`: the GGUF type sizes (L94) and
  `gguf_reader` with `gguf_init_from_file_impl` (L232-800). Changed: it
  throws `gguf::Error` instead of logging and returning null, reads the header
  through a 1 MiB `pread` window, checks every count and string length
  against the bytes left before allocating, accepts only GGUF version 3 and the
  tensor types of `gguf::Type`, checks that every tensor lies inside the file,
  and keeps the key-value pairs and tensor infos but no payloads.
- `src/tokenizer/` copies the tokenizer code at the same commit, each file
  with a header naming its source and changes; all are in namespace
  `ttiom::tokenizer_detail`:
  - `unicode.h` and `unicode.cpp` from `src/unicode.{h,cpp}`: UTF-8 and
    codepoint helpers, the category flags and GPT-2's byte map. Removed: every
    custom splitter, the `std::regex`/`std::wregex` fallback, NFD/NFC, the case
    maps and the UTF-16 helpers; surrogates are rejected. New: the JoyAI
    splitter `split_joyai`, in the style of `unicode_regex_split_custom_qwen35`,
    with the classes Oniguruma (HF) gives the codepoints listed in the
    generated `unicode-overrides.inc`.
  - `unicode-data.h` and `unicode-data.cpp` from `src/unicode-data.{h,cpp}`
    (generated by its `scripts/gen-unicode-data.py`): the flag ranges and the
    whitespace set only.
  - `bpe.hpp` and `bpe.cpp` from `src/llama-vocab.cpp`: `llm_symbol`,
    `llm_bigram_bpe`, `llama_priority_queue` (L242-280), the merge loop of
    `llm_tokenizer_bpe_session` (L603-853) and `tokenizer_st_partition`
    (L3632-3749), over a small `Vocab` struct instead of `llama_vocab`, for the
    JoyAI pre-tokenizer only, without LSTRIP/RSTRIP, and with the partition's
    quadratic `std::next` replaced by tracking the previous fragment.
- `src/host/ggml/` copies ggml's IQ CPU kernels at the same commit, for the
  Host Variants; each file has a header naming its source lines and changes,
  and the code keeps its upstream form (formatting disabled, and each file
  wrapped in `NOLINTBEGIN`/`NOLINTEND` for clang-tidy):
  - `ggml-common.h` from `ggml/src/ggml-common.h`, and `tiled-kernel.h` and
    `tiled-kernel.cpp` from `ggml/src/ggml-cpu/tiled/`, whole; `tiled-kernel.cpp`
    includes `ggml-shim.h` instead of `ggml.h`.
  - `iq_vec_dot.c`: `ggml_vec_dot_{iq2_xxs,iq2_xs,iq2_s,iq3_xxs}_q8_K` with
    `keven_signs_q2xs` and the helpers they use, from
    `ggml/src/ggml-cpu/arch/x86/quants.c`, and `nearest_int` with
    `quantize_row_q8_K_ref` from `ggml/src/ggml-quants.c`, unchanged; only the
    includes and the helpers' `#if` guards differ. `iq_vec_dot.h` declares them
    for C++.
  - `tiled.cpp` and `tiled.h` from `ggml/src/ggml-cpu/tiled/tiled.{cpp,h}`: the
    four IQ unpackers (IQ3_XXS reading its unaligned scale word with `memcpy`),
    the Q8_K activation unpack, the narrow K extent and the scatter store; the
    MoE gemm window rewritten over a weights pointer, row stride, output
    column range and row pointers, with an accumulating store, behind a new
    entry `tiled_mmid_window`. The other types,
    the `MUL_MAT` driver, the environment switches and the ggml tensor glue are
    removed.
  - `ggml-shim.h`: `GGML_RESTRICT`, `GGML_UNUSED`, `GGML_ASSERT`, `MIN` and the
    FP16 to FP32 conversion of `ggml.h`, `ggml-impl.h` and
    `ggml-cpu/simd-mappings.h`, rewritten.
- `test/host/ggml/ref_dequant.c` copies `dequantize_row_{iq2_xxs,iq2_xs,iq2_s,iq3_xxs}`
  from `ggml/src/ggml-quants.c` at the same commit, unchanged, as the test
  oracle's weights; `test/host/ggml/ref_dequant.h` declares them from
  `ggml/src/ggml-quants.h`, with C linkage and void pointers for the blocks.
- `test/host/ggml/ref_mxfp4.c` copies `quantize_row_q8_0_ref` from
  `ggml/src/ggml-quants.c` and `ggml_vec_dot_mxfp4_q8_0_generic` from
  `ggml/src/ggml-cpu/quants.c` at the same commit, unchanged, as the reference
  of the MXFP4 kernel's ggml check, with the helpers they use from `ggml.h`,
  `ggml-impl.h` (the fp32 to fp16 and E8M0 conversions) and `quants.c`; only the
  includes differ, and its header names the source lines. `ref_mxfp4.h`
  declares them with C linkage and void pointers for the blocks.
- `ggml/src/ggml-quants.c` `quantize_row_q8_K_ref` and `nearest_int`, at the
  same commit → `quantize_q8_k` in `python/src/ttiom/ref/ista.py`: ported to
  torch over blocks of 256 values in float32, without `bsums`.
- `conversion/deepseek.py` `_map_dsv4_tensor_name`, at the same commit →
  `NAME_MAP` in `python/src/ttiom/ref/ista.py`: the tensor names, inverted into
  a table from GGUF name to checkpoint name.
- `tools/perplexity/perplexity.cpp`, at the same commit: the `log_softmax`
  encoding and the `--kl-divergence-base` file layout → `write_kld_base` in
  `python/src/ttiom/ref/ista_fixtures.py`, ported to torch; the format of its
  KL summary → `parse_kld` there. `ttiom-ref ista-crosscheck` calls a
  `llama-perplexity` binary given on its command line; no llama.cpp binary or
  build is committed.
- gguf-py at the same commit (`gguf-py/`, package `gguf` 0.19.0) is a Python
  dependency pinned in `python/pyproject.toml`, not vendored.

llama.cpp's `LICENSE`:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ds4

https://github.com/antirez/ds4

- `src/loader/io.cpp` (`io::DirectReader`) follows `ds4_cuda.cu` at commit
  `ee7e8405232c8971000cc7ba2b945b00bf6d20d3`: the second, `O_DIRECT` fd opened
  through `/proc/self/fd` with the alignment from `st_blksize` (at least 512)
  (L4675-4700), and `cuda_pread_full` with `cuda_model_stage_read_from`
  (L2265-2290): reads rounded out to the alignment, partial and `EINTR` reads
  retried, a range reaching past the file end read buffered, and a fallback to
  buffered reads on `EINVAL`, `EFAULT`, `ENOTSUP` or `EOPNOTSUPP`. Changed:
  C++ with exceptions; reads go into a caller's `AlignedBuffer` or any span
  instead of a CUDA staging buffer; the fallback clears an atomic flag and
  leaves the direct fd open until the reader is destroyed, so concurrent reads
  never see a reused fd.

ds4's `LICENSE`:

```text
MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## deepseek-recipe

https://github.com/deepseek-ai/deepseek-recipe

- `src/protocol/openai/responses/request/tools.rs` lines 369-400
  (`apply_patch_tool`, for `ModelVersion::DeepseekV41Flash`), at commit
  `935817c66f5d6e64838f419692545f06787e485f` → `apply_patch_description` and
  `apply_patch_parameters` in `src/server/generation.cpp`: the fixed
  description and one-parameter `input` schema of Codex's `apply_patch` tool,
  copied unchanged (the Rust line continuations decoded) as C++ string
  literals.

deepseek-recipe's `LICENSE`:

```text
MIT License

Copyright (c) 2026 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## xxHash

https://github.com/Cyan4973/xxHash

- `third_party/xxhash/xxhash.h` is xxHash's `xxhash.h` at tag v0.8.3 (commit
  `e626a72bc2321cd320e953a0ccf1584cad60f363`), downloaded from
  `https://raw.githubusercontent.com/Cyan4973/xxHash/v0.8.3/xxhash.h`. Its
  content is unchanged; only a comment line naming the source, the tag and the
  commit is added at the top. Without that line the file has the sha256
  `17973c0dc49d9854ca26caa191f0e12f7a424b68858d9a78de3860d959d85e4b`.
  `src/loader/checksum.cpp` includes it with `XXH_INLINE_ALL`.

xxHash's `xxhash.h` is licensed under the BSD 2-Clause License, as stated in
its header:

```text
xxHash - Extremely Fast Hash algorithm
Header File
Copyright (C) 2012-2023 Yann Collet

BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
     copyright notice, this list of conditions and the following disclaimer
     in the documentation and/or other materials provided with the
     distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Pride and Prejudice

https://www.gutenberg.org/ebooks/1342 (text file:
https://www.gutenberg.org/cache/epub/1342/pg1342.txt)

- `test/data/engine/passage.txt` is Chapter 1 of Jane Austen, *Pride and
  Prejudice* (1813), as in Project Gutenberg eBook #1342, downloaded on
  2026-11-08. It is 1,063 tokens by ISTA shard 1's tokenizer (BOS not counted).
  Changes: Chapter 1 only (the whole chapter, every paragraph), without the
  eBook's header, footer, chapter heading and illustration captions; each
  paragraph unwrapped to one line, paragraphs separated by one blank line, LF
  line ends; the underscores marking italics removed.

The work is in the public domain.

## Three Men in a Boat

https://www.gutenberg.org/ebooks/308 (text file:
https://www.gutenberg.org/cache/epub/308/pg308.txt)

- The prose of `python/src/ttiom/eval/data/speed-prompt.txt` is Chapters II
  and XVI of Jerome K. Jerome, *Three Men in a Boat (to Say Nothing of the
  Dog)* (1889), as in Project Gutenberg eBook #308, downloaded on 2026-11-08.
  Changes: those two chapters only (each whole, with its heading and synopsis),
  without the eBook's header and footer; each paragraph unwrapped to one line,
  paragraphs separated by one blank line, LF line ends. The underscores marking
  italics are kept. The rest of the file is ttiom's own code
  (`src/engine/generate.cpp`, `score.cpp`, `watchdog.cpp`).
- The prose of `python/src/ttiom/eval/data/speed-prompt-32k.txt` is Chapters
  I to V of the same eBook, downloaded on 2026-11-24 (from the Project
  Gutenberg mirror https://gutenberg.pglaf.org/cache/epub/308/pg308.txt).
  Changes: as above, those five chapters only, each followed by one of
  ttiom's own code files (`src/engine/fake_backend.cpp`,
  `src/cache/expert_cache.cpp`, `src/host/thread_pool.cpp`,
  `src/engine/memory_ledger.cpp`) except the last; the 32,768-id prompt is cut
  inside Chapter V.

The work is in the public domain.
