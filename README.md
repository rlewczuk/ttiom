# ttiom

ttiom is an inference engine for DeepSeek-V4.1-Flash-1017 on a PC with one 32 GB Tenstorrent Blackhole card (p150a) and a Zen 5 CPU, for one user at a time. The model's Routed Experts don't fit on the card: an Expert Cache in device memory holds the Hot Experts, and the CPU computes the rest from low-bit copies held in RAM.

Status: early development. `build/ttiom` is the JSONL engine process (`docs/engine.md`); it serves requests on the device from the Model Directory, or with `--fake-backend` without either. The rest is the build, the model's components and their tests, and the tooling for the shared machine. Terms are defined in `GLOSSARY.md` and decisions in `docs/adr/`.

## Requirements

- Linux with one Tenstorrent Blackhole card and its driver.
- CMake ≥ 3.22, Ninja and a C++20 compiler.
- `doctest-dev` (Ubuntu: `sudo apt install doctest-dev`).
- [uv](https://docs.astral.sh/uv/), for `python/`, the Python tests and the style tools.
- The tt-metal packages (§ Installing tt-metal).

## Installing tt-metal

ttiom builds against the installed tt-metal `.deb` packages (TT-Metalium and TTNN), never against a source tree. CMake finds them with no prefix path. They are Debug builds of the branch `ttiom/main` of a tt-metal source checkout, created at upstream `7c718fa4f43`.

In the tt-metal checkout:

```sh
git checkout ttiom/main
./build_metal.sh --debug --build-packages
sudo apt install ./build_Debug/*.deb
```

Then set, e.g. in the shell profile:

```sh
export TT_METAL_HOME=/usr/libexec/tt-metalium
export TT_METAL_SRC=<tt-metal checkout>
```

- The runtime finds its root from the package itself; `TT_METAL_RUNTIME_ROOT` overrides it. `TT_METAL_HOME` only sets the profiler's default output directory, which is not writable there, so profiling sets `TT_METAL_PROFILER_DIR` (`docs/DEBUGGING.md`).
- `TT_METAL_SRC` is the reference for how tt-metal behaves, and holds the package builds, `tools/tt-triage.py` and `python_env`.
- An op or header that is in the source but missing from the packages is added to them by a tt-metal change (§ tt-metal changes).

## Building ttiom

With the presets of `CMakePresets.json` (Ninja, RelWithDebInfo, tests on, in `build/`):

```sh
cmake --preset default
cmake --build --preset default
```

With plain commands:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON
cmake --build build
```

This builds the library `libttiom`, the engine `build/ttiom` (protocol and exit codes: `docs/ENGINE-JSONL.md`; config keys: `docs/engine.md`) and the tests in `build/test/`. Anything that opens the device runs through `scripts/device-run` (§ Shared machine).

## Path options

Machine-specific paths are CMake cache options and environment variables of the same names; `TTIOM_TMP_DIR` is an environment variable only. Nothing machine-specific is committed.

| Name | Holds | CMake type |
|---|---|---|
| `TTIOM_MODEL_DIR` | the Model Directory | PATH |
| `TTIOM_DATA_DIR` | large fixtures and outputs; their owners make the subdirectories (`ref/`, `refdata/` (the golden data, write-once), `teacher/`, `traces/`) | PATH |
| `TTIOM_LOCK_DIR` | `device.lock` and `ram.lock` (§ Shared machine) | PATH |
| `TTIOM_DEVICE_RESET` | the device reset command | FILEPATH |
| `TTIOM_CHECKPOINT_DIR` | the original checkpoint; development only | PATH |
| `TTIOM_ISTA_DIR` | the ISTA GSQ-RCO GGUF; development only | PATH |
| `TTIOM_OPENRESPONSES_DIR` | the Open Responses checkout, for the opt-in OR compliance test (`server_or_compliance`) | PATH |
| `TTIOM_BUN` | bun, for the opt-in OR compliance test | FILEPATH |
| `TTIOM_TMP_DIR` | temp files of the tests and tools; when set, the scripts create `$TTIOM_TMP_DIR/<checkout dir name>` and export it as `TMPDIR` (and as OpenMPI's `OMPI_MCA_btl_sm_backing_directory`), and the pytest conftests apply it, so pytest's `tmp_path` lands there; `scripts/clean-tmp` removes it (`docs/TESTING_MANUAL.md` § Test temp files) | none (environment only) |
| `TTIOM_TEST_TMP_DIR` | tmpfs temp files of the ctest `pytest_host*` entries only (they set `TTIOM_TMP_FAST=1`): `$TTIOM_TEST_TMP_DIR/<checkout dir name>` instead of `TTIOM_TMP_DIR`'s; it takes RAM, and `scripts/clean-tmp` removes it too | none (environment only) |

The machine's values live in `.cswd/machine.env` (git-ignored), as `NAME=value` lines; `TTIOM_ENV=<file>` names another file. `scripts/quickcheck`, `scripts/fullcheck` and `scripts/device-run` load it, and variables already in the environment win. For your own shell, load the file or export the values:

```sh
set -a; . .cswd/machine.env; set +a
export TTIOM_MODEL_DIR=<model-dir> TTIOM_LOCK_DIR=<lock-dir> TTIOM_DEVICE_RESET=<reset-command>
```

A git-ignored `CMakeUserPresets.json` can set the cache options too, e.g. for an IDE; configure it with `cmake --preset local`:

```json
{
  "version": 3,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "default",
      "cacheVariables": {
        "TTIOM_MODEL_DIR": "<model-dir>",
        "TTIOM_LOCK_DIR": "<lock-dir>",
        "TTIOM_DEVICE_RESET": "<reset-command>"
      }
    }
  ]
}
```

Which value wins:
- The cache options default to empty and are never filled from the environment; only a preset or `-D` sets them.
- A non-empty cache value reaches every ctest test and wins over ctest's environment. An empty one adds nothing, so the test sees the environment.
- The Python tools (`ttiom.paths`) read only the environment. No value is compiled into a binary.
- `TTIOM_TMP_DIR`, when non-empty, wins over an inherited `TMPDIR` (as `$TTIOM_TMP_DIR/<checkout dir name>`); set it empty in the environment to keep `TMPDIR` as it is.

A test that needs an unset option is skipped with a message naming it, never failed: `NEEDS` in `ttiom_add_test()`, the marker `needs` in pytest. Code that requires a value (`ttiom.paths.require()`, `ttiom::test::require_path()`) fails with `<NAME> is not set; see README "Path options"`.

## Shared machine

The device and most of the RAM are shared by everyone on the machine: people, agents and the test scripts. `scripts/device-run` runs a job under their locks with a time limit, and resets the device after a failed device job. Anything that opens the device runs through it:

```sh
scripts/device-run --device --timeout 300 -- build/test/test_add
```

Usage: `scripts/device-run [--device] [--ram] [--timeout S] [--wait S] -- CMD [ARGS...]` (`--help` for the details).

- **Locks:** `--device` takes `$TTIOM_LOCK_DIR/device.lock`; `--ram`, for jobs using more than ~16 GB of RAM, takes `$TTIOM_LOCK_DIR/ram.lock`. Both are exclusive `flock` locks, taken in that order, each waited for at most `--wait` seconds (default 600). The job sees the held locks in `TTIOM_LOCKS_HELD` (e.g. `device,ram`), and a device-run inside it does not take them again. The locks are free once device-run exits.
- **Timeout:** after `--timeout` seconds (default 3600) the job's process group gets SIGTERM, then SIGKILL after `$TTIOM_KILL_GRACE` seconds (default 30). SIGTERM, SIGINT or SIGHUP to device-run stops the job the same way. A timer killed before the limit is restarted for the time left.
- **Reset:** after a `--device` job ends with any non-zero status, device-run runs `$TTIOM_DEVICE_RESET` (limit 300 s; a reset takes ~41 s) while still holding `device.lock`. It cannot tell a hang from other failures, so every failure gets a reset; it never resets otherwise. Only the device-run that took the lock resets. A reset by hand, after a hung job outside device-run has been killed: `scripts/device-run --device --timeout 300 -- "$TTIOM_DEVICE_RESET"`.
- **Output:** stdout is the job's alone. device-run's own messages go to stderr, prefixed `device-run:`.

| Exit | Meaning |
|---|---|
| the job's status | the job ended by itself |
| 124 | the timeout stopped the job |
| 137 | the job ignored SIGTERM and was killed |
| 128+N | device-run got signal N |
| 64 | usage error, `TTIOM_LOCK_DIR` (for a lock) or `TTIOM_DEVICE_RESET` (for `--device`) is unset, or `TTIOM_TMP_DIR` cannot be created |
| 70 | the device reset failed: the device may be unusable |
| 75 | a lock stayed busy for `--wait` seconds; the job did not run |
| 127 | the command cannot be run; no lock was taken and no reset run |

## Building the Model Directory

`ttiom-convert build` writes the Model Directory (`docs/formats.md` § Model Directory) from two inputs:
- the original checkpoint, `TTIOM_CHECKPOINT_DIR` (`--checkpoint-dir`): the source of the Coded Pack (`coded-pack.gguf`, the Routed Experts in Coded Form, which the engine runs), the dense device weights, the embedding and the Engram rows;
- ISTA's 4 IQ2_XS shards, `TTIOM_ISTA_DIR` (`--ista-dir`): copied byte for byte into the directory, where they are the converter's input for the Host Pack (`host-pack.gguf`, one IQ2_XS record per Routed Expert, the IQ2_XS Host Form's source) and the Engram hash tables, and the tokenizer's source.

It also copies the committed Usage Profile, `data/usage-profile/usage-profile.shipped`, into the directory. The output is `TTIOM_MODEL_DIR` (`--model-dir`), and the manifest names the converter's commit. Last, `build` runs `ttiom-convert host-pack`, which cuts the Host Pack from the directory's own shards and adds it to the manifest (`docs/formats.md` § Manifest, Adding the Host Pack); run alone, it adds the Host Pack to a directory built before it.

```sh
set -a; . .cswd/machine.env; set +a
uv run --project python ttiom-convert build            # --jobs N: worker processes, default 8
uv run --project python ttiom-convert host-pack        # only the Host Pack (--jobs, --restart as build's)
uv run --project python ttiom-convert verify           # the full check (docs/formats.md § Full check)
```

- **Disk:** the directory takes ≈ 819.63 GB (763.3 GiB) on its disk, the Coded Pack ≈ 289 GB and the Host Pack ≈ 149 GB of it (670.52 GB without the Host Pack). Before writing anything, the build checks that the disk has room for what is still missing, and refuses otherwise. Nothing large is written elsewhere.
- **Resuming:** a journal (`.ttiom-convert.journal`) records each finished tensor and copy. A rerun after a crash or kill re-hashes the last `--jobs` finished items (and redoes any that differ), skips the rest and converts only what is left. It refuses (and changes nothing) when a source, the Usage Profile or the converter's commit changed since the journal was started. `--restart` deletes the outputs and the journal and builds afresh, which is also how a refused or damaged directory is rebuilt. `host-pack` keeps its own journal, `.ttiom-host-pack.journal`, with the same rules; its `--restart` deletes only `host-pack.gguf` and that journal (and first the manifest's Host Pack entry).
- **Done:** `manifest.json` is written last, after the build's own full check. A directory without it is incomplete. A rerun of a complete directory prints `up to date`.
- **Progress** goes to stderr every 10 s (items per kind, GB written, ETA, RSS), and the summary goes to stdout. Early ETAs run high, because the longest items (the Engram tables and the shard copies) start first and only count once they finish.

Measured on this machine (`002-ENGINE/CONVERT/REAL-BUILD`, `--jobs 8`), before `build` wrote the Coded Pack:
- The build took 5,898 s (1 h 38 min) in all. Run 1 ran 3,331 s at a 1-minute load of 9–30 (other agents) until it was killed with 40 % of the Device Variants done. The resumed run 2 took 2,567 s at load 0.5–12, including 560 s of the build's own check.
- Peak RSS was 5.2–5.4 GB (anonymous, all processes), so the build needs no `ram` lock. With a much higher `--jobs` it would; then run it as `scripts/device-run --ram --timeout 36000 -- uv run --project python ttiom-convert build …`.
- `ttiom-convert verify` took 692 s (1.14 GB/s) at max RSS 1.5 GB, on the 787 GB without the Coded Pack.

Measured for the Host Pack (`005-SSD-STREAMING/HOST-TIER/HOST-PACK`, `ttiom-convert host-pack --jobs 8` on the existing directory, 2026-11-20, commit `222cb3f`):
- The step took 1,031 s (17 min 11 s): plan and input check 58 s (headers only), records 863 s (149.06 GB at 172.8 MB/s to `/v/data1`, read from the same drive), patch 1 s, the Host Pack's full check and the directory's quick check 107 s. Load 9–17, I/O pressure (`full avg60`) 0.1 at start and 73 at the end (other agents' I/O too).
- Peak RSS was 2.7 GB (anonymous, all processes), so it needs no `ram` lock. The other files kept their sizes and mtimes; the manifest gained the one entry (`version` [1, 2], 9 entries).
- `ttiom-convert verify` then took 686 s (1.20 GB/s) on the 819.55 GB, at max RSS 1.3 GB, load 9–35, I/O pressure 70.

## Running the engine

`build/ttiom` is the engine process: requests as JSON lines on stdin, tokens and results on stdout, events on stderr. The protocol, exit codes and an example session are in `docs/ENGINE-JSONL.md`; every config key and the startup in `docs/engine.md`.

```sh
cmake --build build --target ttiom
set -a; . .cswd/machine.env; set +a
scripts/device-run --device --ram -- build/ttiom --model-dir "$TTIOM_MODEL_DIR" < requests.jsonl
```

- Start it only under `scripts/device-run --device --ram` (it takes the device and RAM locks and resets the device after a failure), one engine process on the card at a time. `--fake-backend` runs it without the device or a Model Directory.
- A config file is one JSON object of keys, prefixes as nested objects, read with `--config FILE`; `--set KEY=VALUE` overrides a key:
  ```json
  {"context_length": 32768, "cache": {"budget_mib": "auto"}, "log": {"level": "debug"}}
  ```
- Reproducible Mode, `--set reproducible=true`: greedy sampling with seed 0, the shipped Usage Profile only, a blocking initial load and a frozen placement, so the same request gives the same tokens.
- All Routed Experts on the CPU, `--set cache.budget_mib=0`: no Expert Cache slots on the card.
- Locked Host Cache: `memory.lock_host_variants` (on by default) mlocks the Host Cache region, which `RLIMIT_MEMLOCK` must cover (`ulimit -l`; to raise it see `docs/SETUP.md` § Locked-memory limit); the default cap stays within it. At a 160 GiB cap the region holds every IQ2_XS Host Variant (≈ 150 GB) but only the ≈ 8,800 hottest of the 15,360 MXFP4 ones (≈ 166 GB of 289 GB); the rest are Offline, read from the SSD on demand (`docs/EXPERT-PLACEMENT.md`). A cap above the limit starts with `memory.lock_host_variants=false` (the MXFP4 186 GB cell, `memory.cap_mib` 177,152, needs a limit at or above it, or that setting). The engine reads the Host Variants into it in the background after startup and writes `host_cache_loaded` when done (≈ 2.5 min here); it serves meanwhile, slower. A failed lock is `startup_failed`.

## Quality and speed runs

`ttiom-eval` runs the engine on the Model Directory and writes a report: `quality` scores TEACHER's segments against the Teacher's rows, `repro` checks that Reproducible Mode gives the same tokens, `speed` measures prefill and decode. Build the engine from a clean tree first, so that the report's `ttiom_dirty` is false:

```sh
set -a; . .cswd/machine.env; set +a
cmake --build build --target ttiom
uv run --project python ttiom-eval quality --timeout 3600   # ≈ 9 min: two engines of ≈ 4.5 min
uv run --project python ttiom-eval repro --timeout 1350     # ≈ 6.5 min: two engines, ≈ 4 and 2.5 min
uv run --project python ttiom-eval speed --timeout 1350     # ≈ 4 min
```

- The times are device time, measured on this machine at a 1-minute load of 4–13, each engine with ≈ 30 s of startup. Each engine run is its own `scripts/device-run --device --ram` job, which the tool starts; nothing runs on the device bare. `quality` runs two engines (`default`, and `cpu-repro`: Reproducible Mode with all Routed Experts on the CPU), `repro` two (two requests in the first, one in a fresh second), `speed` one per run.
- Main options: `--out DIR` (the report directory), `--set K=V` (an engine key for every run, repeatable; recorded as `overrides`), `--runs N` (`speed` only: N fresh engines, the results their median), `--timeout S` (per engine job, device-run's limit; lock waits of up to 2 × `TTIOM_DEVICE_WAIT` (default 600 s) come on top). The rest: `ttiom-eval <command> --help`.
- `--cold`: before each engine, wait for a quiet machine (up to 30 min, else `gate_timeout`, exit 1) and drop the Model Directory's pages from the page cache; the machine's state at each engine's start and end goes into the report (`docs/PERF.md` § Cold cache and the quiet gate).
- `--cap-gib N|default`: each engine alone in a systemd user scope with `MemoryMax` N GiB (and `--set memory.cap_mib=N×1024`; `default`: the engine's own rule, no key), sampled at 1 Hz into `<out>/<config>/memory.tsv`, an OOM kill an error (exit 1), the `memory` verdict in the report (`docs/PERF.md` § Cap, cores and the scope runner).
- `--cores 8|16`: 8 pins the engine with `taskset` to the first 8 cores of CPU 0's L3 and their SMT siblings (`0-7,16-23` here); the engine's CPU keys then follow their rule over those CPUs. 16 (the default) pins nothing.
- Exit 0 means the tool completed, whatever the numbers; 1 a tool or engine failure; 2 a usage error.
- Many sessions (BATCH): `batch-speed` reports aggregate and per-session decode tok/s, decode ms and time to first token for 1, 8 and 32 concurrent requests (one fresh engine each, at `context_length` 131072, 16384 and 4096), with `kv_mib`, `cache_slots` and the Hot share; `batch-quality` scores TEACHER's segments at `sessions=1`, and at `sessions=32` idle and while 31 other requests generate. Their ctest entries are `batch_bench` and `batch_quality` (label `model`).
- Telemetry: `speed` (per run and the median) and `batch-speed` (per configuration, its requests pooled) add a table of Hot, Host and Offline pick rates, SSD bytes per token, mean demand read and queue times and stall times, from each `final`'s counters (`docs/PERF.md` § [Telemetry](docs/PERF.md#telemetry)).
- `quality --configs NAME,…` runs only the named configurations (`default`, `cpu-repro`; default both).
- `batch-speed --sessions N,…` runs only the named Session counts (1, 8, 32; default all).
- `abba --kind speed|batch-speed|quality [--rounds N] [--a K=V]… [--b K=V]…` runs the kind as A, B, B, A per round (each a fresh cold engine; `--a-engine`, `--b-engine`, `--a-model-dir`, `--b-model-dir` per arm) and reports each run and the paired `gain` of B over A with the same-arm `noise` (`docs/PERF.md` § [A-B-B-A runner](docs/PERF.md#a-b-b-a-runner-abba)).
- `matrix [--cores 8,16] [--caps 64,128,default] [--host-forms iq2_xs,mxfp4] [--kinds …] [--cells C:CAP:FORM,…] [--speed-runs N] [--dry-run]` runs `speed`, `batch-speed` and `quality` in every cell of cores × cap × Host Form (each its own `--cold` kind report under `<out>/<cell>/<kind>/`), resumes an existing `--out`, and writes one row per cell (`docs/PERF.md` § [Matrix driver](docs/PERF.md#matrix-driver-matrix)); `--dry-run` prints the plan, its engine count and an estimate.

**Results** (PERF's Acceptance runs, 2026-11-12). ttiom `d73b56491637` (`ttiom_commit`), tt-metal `ttiom/main` `21dfb03a74` (`tt_metal_commit`); RelWithDebInfo build of ttiom on the RelWithDebInfo `tt-metalium` packages; AMD Ryzen 9 9950X, 186 GiB, PCIe 16.0 GT/s x4, `memlock_ok` true. Targets: prefill ≥ 50 tok/s, decode ≥ 10 tok/s.

| run | `prefill_tok_s` | `decode_tok_s_median` | decode ms p50 |
|---|---|---|---|
| speed 1 | 86.40 | 8.24 | 121.40 |
| speed 2 | 86.41 | 8.37 | 119.45 |
| speed 3 | 86.32 | 8.37 | 119.45 |
| median | 86.40 (met) | 8.37 (missed) | 119.45 |

| quality | KL | top-1 | PPL (Teacher's) |
|---|---|---|---|
| `default` | 0.0902 | 88.59 % | 3.300 (3.157) |
| `cpu-repro` | 0.1044 | 87.81 % | 3.354 (3.157) |

`repro`: `identical` true (3 runs of 256 tokens).

Decode breakdown per step of the median run (speed 3, 119.9 ms; how to read it: `docs/PERF.md` § [Breakdown](docs/PERF.md#breakdown)):
- device compute: `device_a_ms` 69.56 (Σ A_L + C over 40 layers), `device_h_ms` 3.49, `device_b_ms` 0;
- Cold Experts not hidden behind the device: `cold_ms` 45.44;
- host–device sync: `sync_ms` 0.76 (112 writes, 41 readbacks, 81 trace replays per step);
- Promotion I/O `promotion_ms` 0.25, dispatch 0.22, routing 0.15, Engram reads `engram_ms` 0.008 (0.07 and 2.66 in the other runs), other 0.04.

Report directories under `$TTIOM_DATA_DIR/eval/`: `20261112-181739-speed`, `20261112-182557-quality`, `20261112-183211-repro`.

**Results (BATCH, 2026-11-15)** (BATCH's Acceptance runs). ttiom `1b64704eec27` (`ttiom_commit`), tt-metal `ttiom/main` `670c211f1e` (`tt_metal_commit`); RelWithDebInfo build of ttiom on the RelWithDebInfo `tt-metalium` packages; AMD Ryzen 9 9950X, 186 GiB, PCIe 16.0 GT/s x4, `memlock_ok` true. All runs at `--set sessions=1` but the two BATCH reports. Target: prefill and decode at most 5 % below the build before BATCH, ttiom `985eb1cb7af6` (BASELINE), re-measured on the same package just before.

| run | `prefill_tok_s` | `decode_tok_s_median` | decode ms p50 |
|---|---|---|---|
| speed 1 | 127.67 | 9.76 | 102.47 |
| speed 2 | 127.92 | 9.78 | 102.26 |
| speed 3 | 128.15 | 9.81 | 101.90 |
| median | 127.92 (×1.457, met) | 9.78 (×1.000, met) | 102.26 |
| BASELINE `985eb1cb7af6`, median of 3 | 87.82 (floor 83.43) | 9.78 (floor 9.293) | 102.22 |

BASELINE's earlier figures on the previous package (`a80ac370e1`) were 87.90 / 9.75. The prefill gain is the Cold Experts' (`cold_ms` 79.6 → 45.5 s over the 8,192-token prompt), from two non-BATCH changes merged meanwhile: 16 Cold pool workers in prefill and the 8–15-row expert kernels.

| quality | KL | top-1 | PPL (Teacher's) |
|---|---|---|---|
| `default` | 0.0859 | 89.01 % | 3.316 (3.157) |
| `cpu-repro` | 0.1041 | 87.69 % | 3.352 (3.157) |

`repro`: `identical` true (3 runs of 256 tokens). The ctest entries `batch_concurrent`, `batch_queue`, `batch_cancel` and `batch_repro` pass, and `scripts/fullcheck full` passes all 149 entries (2026-11-16).

`batch-speed` (`batch_bench`), greedy, 512-token prompts, 1,024 tokens each:

| sessions | context | aggregate tok/s | per-session tok/s (median) | decode ms p50 | TTFT p50 / max s | `kv_mib` | `cache_slots` | Hot share |
|---|---|---|---|---|---|---|---|---|
| 1 | 131072 | 10.42 | 10.54 | 94.9 | 2.9 / 2.9 | 527.6 | 596 | 42.2 % |
| 8 | 16384 | 23.09 | 2.89 | 346.1 | 22.0 / 40.2 | 578.1 | 596 | 23.3 % |
| 32 | 4096 | 33.39 | 1.04 | 961.4 | 90.4 / 189.6 | 728.6 | 589 | 24.9 % |

`batch-quality` (`batch_quality`), TEACHER's segments, 4,995 positions each:

| config | KL | top-1 | PPL (Teacher's) | Hot share | KL − `one-session` |
|---|---|---|---|---|---|
| `one-session` | 0.0866 | 88.97 % | 3.312 (3.157) | 23.1 % | |
| `idle` (`sessions=32`) | 0.0840 | 88.77 % | 3.307 (3.157) | 23.0 % | −0.0026 |
| `loaded` (31 others generating) | 0.0919 | 88.45 % | 3.333 (3.157) | 15.1 % | +0.0053 |

Report directories under `$TTIOM_DATA_DIR/eval/`: `20261115-223942-speed` (BASELINE), `20261115-224833-speed`, `20261115-225518-quality`, `20261115-230115-repro`, `20261115-232713-batch-speed`, `20261115-235646-batch-quality`.

Reports go to `$TTIOM_DATA_DIR/eval/<YYYYMMDD-HHMMSS>-<kind>/`, with `-2`, `-3`, … appended when a run of the same kind started in the same second has taken the name (an explicit `--out DIR` is used as is, and an existing DIR is reused):
- `summary.json` and `summary.md`; each configuration's subdirectory has the engine's `engine.stderr.jsonl`, and `quality`'s also `run.tsv` (its rows) and `compare.txt` (`ttiom-quality compare --segments` against the Teacher), `repro`'s `tokens.json`, `speed`'s `events.jsonl`;
- one line per run appended to `$TTIOM_DATA_DIR/eval/history.jsonl`: kind, start, commits, overrides, report directory and headline numbers.

`summary.json` has `kind`, `started`, `finished`, `engine_cmd`, `ttiom_commit`, `ttiom_dirty`, `tt_metal_commit`, `model_dir`, `manifest`, `host` (`cpu`, `ram_gib`, `pcie_speed`, `pcie_width`, `memlock_ok`), `overrides`, `out` (the report directory), and `configs`: a list of `{name, config, results}`. The `results` per kind:
- `quality`, per configuration: `positions` (4,995), `kl`, `kl_p99`, `top1`, `ppl`, `ppl_teacher`, and the same without `kl_p99` per segment in `segments`;
- `repro`: `runs` (3), `tokens` (256), `identical`, `first_difference` (`[run, index]` of the first token that differs from run 1, or null);
- `speed`: `prompt_tokens` (8,192), `prefill_tok_s`, `decode_tok_s_median`, `decode_ms_p10`/`p50`/`p90`/`mean`, `decode_steps` (256), `hot_share` (Hot Experts' share of the routed picks), `breakdown` (the per-component time, `{"prefill": {component: ms over the prompt}, "decode": {component: ms per step}}`, with the counts `writes`, `readbacks`, `replays`; the median over runs; `docs/PERF.md` § Breakdown says how to read it; `summary.md` has it as a table), and `per_run` (each run's results, its `breakdown` too).

**Raising the memlock limit.** `host.memlock_ok` is false when a run had `memory.lock_host_variants` off, so where the machine has swap its Host Cache could be paged out, which changes its speed (without swap, as here, it stays in RAM); with it on a run whose lock fails does not start. Every run waits for `host_cache_loaded` before its first request. To raise the limit, follow `docs/SETUP.md` § [Locked-memory limit](docs/SETUP.md#locked-memory-limit-memlock).

**systemd-oomd.** With systemd-oomd active, a long test run can be killed with its whole terminal or tmux session; turn it off as `docs/SETUP.md` § [systemd-oomd](docs/SETUP.md#systemd-oomd) says.

**The full test set.** Every `host`, `device` and `model` test, the six pytest entries included (`test_golden_real.py` is not: a manual check, `docs/TESTING_MANUAL.md` § Manual checks), in a fresh build with `-DTTIOM_TEST_TAKE_LOCKS=ON` and no outer `scripts/device-run`: each test takes its own locks, so each device or RAM hold is one test. Run it only while nothing else is on the device; a lock busy for 300 s fails its test. From the checkout's root:

```sh
set -a; . .cswd/machine.env; set +a
export TMPDIR=$TTIOM_TMP_DIR/$(basename "$PWD") TT_METAL_LOGS_PATH=$PWD/build-full-tests
mkdir -p "$TMPDIR"; logs=$TTIOM_DATA_DIR/eval/$(date +%Y%m%d-%H%M%S)-tests; mkdir -p "$logs"
rm -rf build-full-tests && cmake --preset default -B build-full-tests -DTTIOM_TEST_TAKE_LOCKS=ON
[ -d build ] || cmake --preset default
if cmake --build build-full-tests --parallel && cmake --build build --parallel; then
  for l in host device model; do
    TTIOM_TEST_WRITES=$logs/writes.tsv timeout -k 60 27000 ctest --test-dir build-full-tests -L "^$l\$" \
      --output-on-failure --no-tests=error --test-output-size-passed 1048576 \
      --output-junit "$logs/$l.junit.xml" > "$logs/$l.log" 2>&1
  done
  scripts/test-writes "$logs/writes.tsv" > "$logs/writes.txt"
fi
```

- `build/` is rebuilt too, because the client and eval pytests run `build/ttiom`. If a build fails, no test runs.
- The logs go to `$TTIOM_DATA_DIR/eval/<YYYYMMDD-HHMMSS>-tests/`: `<label>.log`, `<label>.junit.xml`, `writes.tsv` and its report `writes.txt`.
- ≈ 1–2 h of device time, ≈ 4.5 h wall: the `model` label took 3.2 h without `pytest_model_ram`, which adds ≈ 75 min on the ram lock alone. Only `engine_128k` holds the device over 22.5 min (a recorded exception, `docs/TESTING_MANUAL.md`).
- On a pass of all three labels, update the record line in § [Last passing tt-metal commit](#last-passing-tt-metal-commit), and drop the note above it: the installed package's sha expanded with `git -C $TT_METAL_SRC rev-parse`, the run's date, and `<N>`, the distinct passed ctest entries of the three JUnit files (fixture setups run under several labels):
  `python3 -c 'import sys,xml.etree.ElementTree as E; print(len({t.get("name") for f in sys.argv[1:] for t in E.parse(f).iter("testcase") if t.get("status")=="run" and t.find("failure") is None and t.find("skipped") is None}))' $logs/*.junit.xml`

## Tests

Every test has exactly one ctest label:
- `host`: no device, under ~16 GB of RAM, no Model Directory and no weight payloads;
- `device`: opens the device; fixture-sized;
- `model`: the full model, from the Model Directory or the source weights;
- `long`: any other test too long for the default set (opt-in).

`host` and `device` are the default set. Default tests stay fast; long ones are opt-in (`docs/TESTING_MANUAL.md` § Test duration).

Tests are registered with `ttiom_add_test()` (`cmake/TtiomTest.cmake`), which sets the label, the timeout and the skip rules. Each area has one doctest executable `test_<area>`, built from `test/test_<area>.cpp` and registered as `<label>_<area>`.

- `scripts/quickcheck`: the style check, the build, then the `host` and `device` tests, in under 7.5 minutes. It prints one summary line; the log is `build/quickcheck.log`.
- `scripts/fullcheck`: the slow checks run by hand (static analysis, sanitizers, valgrind, the tt-metal watcher, a clang build, and every test including `model`); see `docs/TESTING_MANUAL.md`.

Plain ctest, after building:

```sh
ctest --test-dir build -L host
scripts/device-run --device -- ctest --test-dir build -L device
ctest --test-dir build -L long
ctest --test-dir build-fullcheck/full   # every test, each under its own locks (configured by scripts/fullcheck full; see § Quality and speed runs, "The full test set")
```

The test presets `host`, `device`, `model` and `long` select the same labels, e.g. `ctest --preset host`.

The Python tests live in `python/tests/`; ctest runs them as `pytest_host`, `pytest_host_convert`, `pytest_host_eval` and `pytest_host_ref` (`python/tests/convert`, `eval` and `ref`; `pytest_host` the rest), `pytest_device`, `pytest_model` (the `model` items that need no lock), `pytest_model_ram` (the `model` and `ram` items, holding the ram lock; `test_golden_real.py` is a manual check, `docs/TESTING_MANUAL.md` § Manual checks), the two GPU/REF profile pytests in entries of their own (`pytest_model_profile_resume` and `pytest_model_profile_ref`) and `pytest_long`. Directly, with the machine values loaded (§ Path options), so `tmp_path` lands under `TTIOM_TMP_DIR`:

```sh
set -a; . .cswd/machine.env; set +a; uv run --project python pytest
```

Their markers (`python/tests/conftest.py`; `--strict-markers` is on):
- `device`, `ram`: skipped unless that lock is in `TTIOM_LOCKS_HELD`, so run under `scripts/device-run --device` or `--ram`;
- `model`, `long`: left out of a run without `-m`; select them with `-m model`, `-m long`, or by naming a test's node ID (`docs/TESTING_MANUAL.md` § Opt-in tests);
- `needs("TTIOM_<X>", ...)`: skipped while one of these path options is unset.

`scripts/check-style` checks the C++ files with clang-format (tt-metal's `.clang-format`) and `python/` with ruff; `scripts/check-style --fix` rewrites them. quickcheck runs it first.

## tt-metal changes

Every tt-metal change is an Issue of its own: an upstream update, a fix, or adding a missing op or header to the packages. Adding an op or header goes the way of a fix below.

Branches of the source checkout `$TT_METAL_SRC`:
- `ttiom/main`, the integration branch: upstream plus every fix, each merged in. The packages are built from it, and ttiom is used with it.
- `ttiom/<slug>`, one per fix: only that fix (its tests, the change, its comments) and nothing from other fixes, so it can be submitted upstream on its own. It is kept after its merge into `ttiom/main`, until upstream has merged the fix.
- `candidate/<slug>`: short-lived, `ttiom/main` plus one change, to test it. `ttiom/*` holds nothing but `ttiom/main` and the fix branches.

Agents work in worktrees `$TT_METAL_SRC/../tt-metal.worktrees/<name>` and never switch the checkout of `$TT_METAL_SRC`, which other Workers read as the reference. Agents never build or install the packages, and never push.

A fix:
1. **Branch.** Cut `ttiom/<slug>` from the upstream commit `ttiom/main` was last updated to, `git -C $TT_METAL_SRC merge-base ttiom/main origin/main`, never from `ttiom/main` itself, and work in the worktree `tt-metal.worktrees/<slug>`. A fix that needs another fix not yet upstream is cut from that fix's branch instead; its Issue says so, and it is submitted after that one.
2. **Test.** Make `candidate/<slug>` at `ttiom/main` in a worktree `tt-metal.worktrees/candidate-<slug>` and merge `ttiom/<slug>` into it with `--no-ff`; a conflict with other fixes is resolved there, never on the fix branch. Remove that worktree, keeping the branch, and ask the user to build and install the packages from `candidate/<slug>` and then check out `ttiom/main` again (§ Installing tt-metal). Then run the full test set: `scripts/fullcheck full`.
3. **Merge.** On a pass, fast-forward `ttiom/main` to the candidate (`git -C $TT_METAL_SRC merge --ff-only candidate/<slug>`) and update the record line below. On a failure, `ttiom/main` stays as it was and the user reinstalls the packages from it. Delete the candidate either way.

The fix branch is never squashed, rebased or cherry-picked into `ttiom/main`, and is not rebased when upstream moves, only for its submission (below); `git log --first-parent ttiom/main` lists one merge per fix and per update.

**Upstream update:** steps 2 and 3 with `candidate/update-<date>`, `ttiom/main` with `origin/main` merged in (after `git fetch origin`). The fix branches are not touched.

**Upstream submission**, later and by the user, one fix at a time: `ttiom/<slug>` is rebased onto upstream of that time and submitted from there. `ttiom/main` keeps the commits it merged; upstream's version arrives with the next update. The branch is deleted once upstream has merged the fix.

## Last passing tt-metal commit

The commit of the installed `tt-metalium` package that the tests last passed against: the short sha in `dpkg-query -W -f='${Version}' tt-metalium`, expanded with `git -C $TT_METAL_SRC rev-parse`.

Last passing ttiom/main commit: 670c211f1edd289646c010d812e32342339beae2 (2026-11-16, labels: host, device, model, 132 tests)

## License

Apache License 2.0: `LICENSE` and `NOTICE`. Copied and linked third-party code, with its licenses: `THIRD_PARTY_NOTICES.md`.
