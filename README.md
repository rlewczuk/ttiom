# ttiom

ttiom is an inference engine for DeepSeek-V4.1-Flash-1017 on a PC with one 32 GB Tenstorrent Blackhole card (p150a) and a Zen 5 CPU. It serves one user at a time, or up to 32 concurrent requests.

The model's Routed Experts don't fit on the card: an Expert Cache in device memory holds the Hot Experts, the CPU computes the rest from copies in RAM, and those that don't fit in RAM are read from the SSD on demand.

- `build/ttiom` is the engine process: requests as JSON lines on stdin, tokens on stdout (`docs/ENGINE-JSONL.md`).
- `build/ttiom-server` runs the engine and serves it through the OpenAI Chat Completions, Responses and Models APIs (`docs/SERVER.md`).

Status: early development. Terms are in `GLOSSARY.md`.

## Requirements

- Linux (developed on Ubuntu 24.04) with one Tenstorrent Blackhole card and its driver and firmware.
- A CPU with AVX-512 (F, BW, DQ, VL, VNNI, BF16), e.g. Zen 5.
- RAM: 128 GB or more. 64 GB is slow and no target configuration (§ Sizing).
- Disk: ≈ 820 GB on an NVMe SSD for the Model Directory, plus ≈ 665 GB for the downloads, which can be on another drive and are not needed after the conversion.
- CMake ≥ 3.22, Ninja, a C++20 compiler, and the development packages of nlohmann-json (≥ 3.11), OpenSSL (≥ 3.0), zlib and doctest (Ubuntu: `sudo apt install nlohmann-json3-dev libssl-dev zlib1g-dev doctest-dev`).
- [uv](https://docs.astral.sh/uv/), for the conversion tool.
- The tt-metal packages (below).

## Installing tt-metal

ttiom needs fixes that are not in upstream tt-metal yet. Build tt-metal from the branch [`ttiom/main`](https://github.com/rlewczuk/tt-metal/tree/ttiom/main) of the fork. **This is temporary**, until the changes land in [upstream tt-metal](https://github.com/tenstorrent/tt-metal).

1. Install the driver and firmware as tt-metal's `INSTALLING.md` says.
2. Fetch, and build the packages:

   ```sh
   git clone --recurse-submodules -b ttiom/main https://github.com/rlewczuk/tt-metal.git
   cd tt-metal
   sudo ./install_dependencies.sh
   ./build_metal.sh --build-type RelWithDebInfo --build-packages
   ```

3. Install them (the build directory is `build_RelWithDebInfo`, with `build` a link to it):

   ```sh
   sudo apt install ./build/*.deb
   ```

ttiom builds against the installed packages, never against a source tree; CMake finds them without a prefix path. To update, pull `ttiom/main` with its submodules, rebuild and reinstall the packages, then rebuild ttiom.

## Quick start

1. Install tt-metal (above) and build ttiom:

   ```sh
   cmake --preset default
   cmake --build --preset default --target ttiom ttiom-server
   ```

2. Prepare the model files (§ Preparing the model files).
3. Raise the locked-memory limit to the size of your RAM (`docs/SETUP.md` § Locked-memory limit). The engine locks its expert copies in RAM, and a distribution's default limit of a few MiB makes it fail at startup.
4. Calibrate the SSD, once, on an idle machine (≈ 80 s per drive):

   ```sh
   export TTIOM_MODEL_DIR=<model-dir>
   build/ttiom --calibrate-reader
   ```

5. Start the server and send a request:

   ```sh
   build/ttiom-server                      # 127.0.0.1:8080
   curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "Hello"}]}'
   ```

The engine is ready in ≈ 17 s (longer when tt-metal compiles its kernels for the first time) and then loads the expert copies in the background, so it is slower at first.

Only one engine process may use the card. If other programs or people share it, run the engine through `scripts/device-run --device --ram -- build/ttiom …`, which takes a lock and resets the device after a failure (`docs/DEVEL.md` § Shared machine); `docs/SERVER.md` § On this machine shows the server's config for that. To let the server reset the card itself, set `engine.reset_command` (`docs/SERVER.md` § Production). To try the server without a card or model, add `--set 'engine.command=["build/ttiom","--fake-backend"]'`.

## Preparing the model files

1. **Download** two Hugging Face repositories:
   - [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), the original checkpoint (≈ 510 GB, everything);
   - [`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF), only its four IQ2_XS shards (≈ 155 GB).

   ```sh
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir <checkpoint-dir>
   hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF --include "*IQ2_XS*" --local-dir <ista-dir>
   ```

2. **Convert** them into the Model Directory:

   ```sh
   uv run --project python ttiom-convert build \
     --checkpoint-dir <checkpoint-dir> --ista-dir <ista-dir> --model-dir <model-dir>
   uv run --project python ttiom-convert verify --model-dir <model-dir>    # optional, ≈ 11 min
   ```

   - **Time:** plan for several hours; it is mostly disk I/O. `--jobs N` sets the worker processes (default 8, ≈ 5 GB of RAM in all).
   - **Disk:** 820 GB; the build checks for room before it writes anything.
   - **Resuming:** after a crash or a kill, run the same command again. It refuses if a source or the converter changed since it started; `--restart` deletes the outputs and starts afresh.
   - **Done:** `manifest.json` is written last, after the build's own check. A directory without it is incomplete. A rerun of a complete directory prints `up to date`.
   - A directory made before the Host Pack existed gets it with `ttiom-convert host-pack`.

The Model Directory holds the device weights, the expert packs for both Host Forms, the Engram tables, the tokenizer's source and a Usage Profile (`docs/formats.md`). The engine adds `usage-profile.learned`, the expert usage it learns from your requests.

## Configuration

Both programs take `--config FILE` (one JSON object, prefixes as nested objects) and `--set KEY=VALUE` (repeatable, wins over the file); `--print-config` shows every key with its value and where it came from. Every key: `docs/engine.md` § Configuration keys (engine), `docs/SERVER.md` § Configuration (server).

```json
{"context_length": 32768, "memory": {"cap_mib": "auto"}, "log": {"level": "info"}}
```

```sh
build/ttiom --model-dir <model-dir> --config engine.json --set host.form=iq2_xs < requests.jsonl
build/ttiom-server --config server.json --set 'engine.set=["host.form=iq2_xs","sessions=2"]'
```

The engine's flags: `--model-dir DIR`, `--config FILE`, `--set KEY=VALUE`, `--print-config`, `--calibrate-reader`, `--fake-backend`, `--version`, `--help`. The server's engine takes its keys from `engine.set` and `engine.config`.

The engine keys to know:

| Key | Default | Meaning |
|---|---|---|
| `host.form` | by hardware | form of the expert copies in RAM: `mxfp4` (lossless, 289 GB in all) or `iq2_xs` (smaller and faster, lossy, 149 GB) |
| `memory.cap_mib` | `"auto"` | all host RAM the engine uses; auto = min(locked-memory limit, available RAM − 8 GiB) |
| `memory.lock_host_variants` | `true` | lock the expert copies in RAM; `false` allows a cap above the locked-memory limit |
| `cache.budget_mib` | `"auto"` | device memory of the Expert Cache; auto = what the weights and the KV leave; 0 = all experts on the CPU |
| `context_length` | 131072 | tokens per Session (also the maximum) |
| `sessions` | 1 | concurrent requests, up to 32 |
| `prefill.sweep_tokens` | by hardware | prompt tokens processed per SSD pass (§ Sizing) |
| `prompt_cache.host.mib` | `"auto"` | RAM of the Prompt Cache; 0 turns the cache off |
| `prompt_cache.ssd.dirs` | `[]` | SSD directories of the Prompt Cache, with limits (`docs/PROMPT-CACHE.md`) |
| `reader.replica_dirs` | `[]` | copies of the expert packs on other drives, read in parallel |
| `reproducible` | `false` | greedy and repeatable: the same request gives the same tokens |

The defaults marked "by hardware" depend on the CPU cores and the memory cap (`docs/engine.md` § Hardware defaults).

### Path options

Machine paths are environment variables, which the tools and scripts read:

| Variable | Holds |
|---|---|
| `TTIOM_MODEL_DIR` | the Model Directory |
| `TTIOM_CHECKPOINT_DIR` | the original checkpoint (the conversion only) |
| `TTIOM_ISTA_DIR` | the ISTA IQ2_XS shards (the conversion only) |
| `TTIOM_LOCK_DIR` | the lock files of `scripts/device-run` |
| `TTIOM_DEVICE_RESET` | the device reset command of `scripts/device-run` |

tt-metal's variable `TT_METAL_RUNTIME_ROOT` overrides the runtime root, which is otherwise found from the packages. The development variables, and the CMake options of the same names, are in `docs/DEVEL.md` § Path options.

## Sizing

**RAM.** The engine takes one cap (`memory.cap_mib`), sets aside ≈ 6–8 GB of fixed buffers (Engram's page cache, prompt buffers, 1 GiB for the Prompt Cache) and gives the rest to the Host Cache, the expert copies. Experts that don't fit are read from the SSD for each use, so RAM buys decode speed. All of them need a cap of ≈ 276 GiB in MXFP4 and ≈ 150 GiB in IQ2_XS.

| RAM | auto cap (idle machine) | experts in RAM, MXFP4 | experts in RAM, IQ2_XS | suggested |
|--:|--:|--:|--:|:--|
| 64 GB | ≈ 50 GiB | ≈ 16 % | ≈ 31 % | not a target: `host.form=iq2_xs`; keep the default `sessions` and a small `context_length` |
| 128 GB | ≈ 110 GiB | ≈ 38 % | ≈ 74 % | the default (MXFP4); for speed over quality `host.form=iq2_xs`. Add Replicas |
| 192 GB | ≈ 170 GiB | ≈ 61 % | 100 % | the defaults; `host.form=iq2_xs` gives ≈ 2.6× the decode speed |
| 256 GB | ≈ 234 GiB | ≈ 84 % | 100 % | `host.form=mxfp4`, raise the locked-memory limit to match |

The residency figures and the 64, 128 and 256 GB caps are calculated; only 64, 128, 160 and 173 GiB caps were measured, on one 186 GiB machine (`docs/BENCHMARKS.md`). A machine's RAM size is larger than its cap, so 128 GB and 64 GB machines perform below the figures for those caps.

- **Locked-memory limit:** the cap can't exceed it under "auto". Set it to your RAM size (`docs/SETUP.md`), or set `memory.cap_mib` and `memory.lock_host_variants=false`. Leave RAM for the rest of the system: "auto" keeps 8 GiB free.
- **Host Form:** MXFP4 keeps the model lossless, IQ2_XS costs quality (KL ≈ 0.08–0.09 against ≈ 0.025) and decodes ≈ 2.6–3× faster. `docs/EXPERT-PLACEMENT.md` § 2 explains the trade.
- **SSD:** use a fast NVMe for the Model Directory. Copying `coded-pack.gguf` (MXFP4) or `host-pack.gguf` (IQ2_XS) to other drives and naming them in `reader.replica_dirs` raised MXFP4 from 2.9 to 4.9 tok/s at a 128 GiB cap with three Replicas. Calibrate again after changing drives.
- **Prompt length:** for long prompts with MXFP4, `prefill.sweep_tokens=auto` (32,768 rows) raises prefill from ≈ 81 to ≈ 201 tok/s, at up to 8 % of decode speed.
- **Prompt Cache:** the host Tier is RAM: 1 GiB holds ≈ 3 entries of 100,000 tokens, and each GiB taken from the Host Cache costs ≈ 1 % of decode speed (at a 150 GiB cap; more at smaller ones). Where IQ2_XS leaves RAM over, "auto" uses that. Give it an SSD directory too, on a drive that holds no expert pack (`docs/PROMPT-CACHE.md`).
- **Device memory:** the KV of `sessions` × `context_length` is taken from the Expert Cache. One Session of 131,072 tokens costs ≈ 0.5 GB of it. 8 Sessions × 16,384 and 32 × 4,096 are tested. With several Sessions, `prefill.shared_chunk_tokens=512` keeps a running request's wait for another's prompt short.

`docs/EXPERT-PLACEMENT.md` explains how the experts move between the card, RAM and SSD.

## Benchmarks

On a Ryzen 9 9950X with 186 GiB of RAM and one SSD, a 16-core run at a 160 GiB cap decodes at ≈ 3.7 tok/s in MXFP4 (lossless) and ≈ 9.9 tok/s in IQ2_XS. The results for other caps, long prompts, concurrent requests and the Prompt Cache, and how to measure, are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Documentation

- Running: `docs/SERVER.md`, `docs/engine.md`, `docs/PROMPT-CACHE.md`, `docs/EXPERT-PLACEMENT.md`, `docs/SETUP.md`, `docs/BENCHMARKS.md`
- Developing: `docs/DEVEL.md`, `docs/TESTING_MANUAL.md`, `docs/architecture.md`, `docs/formats.md`, `docs/DEBUGGING.md`, `docs/PERF.md`

## License

Apache License 2.0: `LICENSE` and `NOTICE`. Copied and linked third-party code, with its licenses: `THIRD_PARTY_NOTICES.md`.
