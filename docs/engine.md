# The ttiom engine

`build/ttiom` serves generate and score requests for DeepSeek-V4.1-Flash, up to `sessions` at once (1 by default), as JSON lines: requests on stdin, tokens and results on stdout, events on stderr. EVAL drives it for the Acceptance runs, and the Go server will drive it later. With `--fake-backend` it runs without the device or a Model Directory, for client tests.

The code: `app/main.cpp` (command line, startup, signals, exit codes), `src/engine/` and `include/ttiom/engine/` (config registry, request loop, `Backend` seam, `FakeBackend`, step watchdog).

## Command line

```
ttiom [--model-dir DIR] [--config FILE] [--set KEY=VALUE]... [--print-config] [--fake-backend] [--version] [--help]
ttiom --calibrate-reader [--calibrate-seconds S] [--model-dir DIR] [--config FILE] [--set KEY=VALUE]...
```

- **Precedence:** built-in defaults, then the `--config` file, then `--model-dir` and each `--set` in command-line order (wherever `--config` stands), then the values Reproducible Mode forces.
- Options take their value as the next argument (`--set K=V`, not `--set=K=V`). `--config` may be given once.
- `--config FILE`: one JSON object; prefixes are nested objects (`{"cache": {"budget_mib": 0}}` is `--set cache.budget_mib=0`).
- `--set KEY=VALUE`: split at the first `=`; the value is parsed as JSON, and taken as a plain string if that fails (`--set reader.cpus=2-3`, `--set log.level=debug`).
- `--model-dir DIR` is `--set model_dir=DIR`. `model_dir` defaults to `$TTIOM_MODEL_DIR`; empty outside fake mode is `bad_config` (exit 2). The engine never reads `TTIOM_CHECKPOINT_DIR` or `TTIOM_ISTA_DIR`.
- `--fake-backend`: `FakeBackend` and `ByteCodec` (below). No device, no Model Directory, no lock. Only this mode accepts the `fake.*` keys, wherever they appear on the command line.
- `--print-config`: writes the `config` event to stdout and exits 0. It opens nothing and starts no thread.
- `--calibrate-reader`: sweeps each drive holding a pack of the Model Directory and writes `.ttiom-reader-calibration.json` (§ Reader calibration), then exits 0. The config is read as for serving (exit 2 on an error); the Model Directory opens unmapped; no device, no `config` event. A pack that cannot be opened or a file that cannot be written is `fatal` `startup_failed`, exit 3. `--calibrate-seconds S` (S > 0, default 5) is the time per sweep point; given without `--calibrate-reader`, or `--calibrate-reader` with `--fake-backend`, is `bad_config`.
- `--version`: one line `ttiom <version> (<ttiom_commit>[-dirty], tt-metal <tt_metal_commit>)` on stdout, exit 0.
- `--help`: the usage on stdout, exit 0.
- `--help` and `--version` act before any config is read, but after the whole command line has passed its syntax check (`--help` wins). An unknown option, a missing option value, `--set` without `=` or a second `--config` is `bad_config`, naming the option.
- **One process on the card.** `build/ttiom` opens one MeshDevice. Start it under `scripts/device-run --device` (which takes the device lock and resets the device after a failure); the engine takes no lock itself. `--fake-backend`, `--print-config`, `--calibrate-reader`, `--version` and `--help` never open the device.

### Reader calibration

`ttiom --calibrate-reader` (`docs/architecture.md` § 10.4, decision 9) groups the Model Directory's pack copies by whole disk and sweeps one drive at a time, over its largest pack file: queue depths 1, 2, 4, 8, 16 × read sizes 18,800,640, 9,125,888 and 11,337,728 B, each point `depth` threads of back-to-back O_DIRECT reads at random 4 KiB-aligned offsets for S seconds (15 points × 5 s ≈ 80 s per drive, up to ~110 GB read; run it on a quiet machine). The drive's **depth** is the shallowest whose rate at 18,800,640 B is ≥ 90 % of that size's peak, its **rate** the rate there, its **latencies** the depth-1 p50 per size. Stderr gets one `diag` `{"calibrate": {"disk", "bytes", "depth", "rate_bps", "p50_ms", "p99_ms"}}` per point (and `{"calibrate": {"disk", "skipped"}}` for a drive without a sysfs model or serial: device-mapper, tmpfs), stdout one JSON line per drive `{"disk", "model", "serial", "depth", "rate_bps", "latency_ms", "files"}`.

- **The file** `.ttiom-reader-calibration.json`, in each directory holding a swept pack copy, written through a synced `.tmp` and a rename; another drive's entry in it is kept, this drive's replaced:
  `{"version": 1, "drives": [{"model", "serial", "disk", "depth", "rate_bps", "latency_ms": [{"bytes", "p50"}], "points": [{"bytes", "depth", "rate_bps", "p50_ms", "p99_ms"}], "seconds", "time", "ttiom"}]}` (`time` UTC ISO 8601, `ttiom` the `--version` line, rates in bytes/s).
- **Matching:** the reader (step `reader`) reads the file beside each pack copy; a drive takes the first entry whose `model` and `serial` equal its whole disk's `device/model` and `device/serial` in sysfs. `disk` is informative: a renamed `nvmeX` keeps its entry, a directory moved to another drive loses it.
- **Use:** the entry gives the drive's depth (`reader.depth` "auto"), the Engram drive's cap, the seed of the measured rate and `drives()[i].rate_bps`, and `Reader::record_latency_ms` (linear between the sizes). A drive without an entry has rate 0, and "auto" falls back to the default depth 2 (the Engram drive's cap still applies); it is named, with the depth it runs at, in the one warning `reader_uncalibrated`. A file that is not valid JSON, lacks a field or has another `version` is `startup_failed` at step `reader`, naming it.

## Protocol

Every line on every stream is one JSON object with a `type`. Request ids are strings of 1–128 characters (Unicode code points). stdout is written line by line under one mutex and flushed after each event. Every accepted id gets exactly one `final`.

### stdin

| type | Fields |
|---|---|
| `generate` | `id`; exactly one of `text` (special tokens parsed, no BOS added) or `tokens` (ids); `temperature` (≥ 0, default 1.0), `top_p` ((0, 1], 1.0), `top_k` (≥ 0, 0 = off), `seed` (u64, drawn at arrival if absent), `max_tokens` (≥ 1, default the rest of the context), `stop` (≤ 16 strings), `ignore_eos` (bool, false) |
| `score` | `id`, `tokens` (2 ≤ N ≤ `context_length`); no sampling fields |
| `cancel` | `id` of a queued or running request |

- Integer fields take JSON integers only (`3.0` is bad); `temperature` and `top_p` any finite number in range.
- Unknown fields and out-of-range values make a bad request: a `final` with `finish_reason` `error` plus an `error` event on stderr; the queue goes on. The first failing field is named.
- A line that is not JSON, or has no usable `id`, gets only a stderr `error`. So does a duplicate of a queued or running id.
- **Admission:** requests start in arrival order (FIFO), up to `sessions` at once; the rest queue. At each step boundary, while fewer than `sessions` run, the head of the queue takes the lowest free session slot, passes its start checks (a reject takes no step and frees the slot) and starts from that session's empty KV cache at position 0; placement, heat and counts carry over. `queue_ms` is arrival to admission. With `sessions` = 1 this is v1's one request at a time.
- `text` is tokenized when its request starts. A prompt that reaches `context_length` tokens is a bad request.
- **Cancel** is per request. A queued request that is cancelled gets its `final` `cancel` at once. A running one stops at the next step boundary (after its prefill chunk, its decode step or its score window); a prompt cut short still ends (its rows count towards its prompt tick, as v1; FakeBackend makes none); the other running requests go on. A cancel of an unknown or finished id is a `warning` `unknown_cancel`.
- **Steps** (`docs/architecture.md` § 8.2.5): a prefill chunk holds one request's prompt rows; decode rows, score windows and short prompts (a prompt's tail of ≤ 32 tokens) of several requests share 32-row steps. While a request has rows ready, at most one chunk runs between two 32-row steps, and prefilling requests take chunk turns round-robin. The calls a request's tokens go through depend only on the request and the configuration, never on the other requests.

### stdout

| type | Fields |
|---|---|
| `token` | `id`, `token`, `text` (the incremental UTF-8 piece, possibly empty; special tokens render as their text, so the client sees `</think>` and the EOS), `ms` (the time since this request's previous event; for the first token, since its prefill started) |
| `score` | `id`, `pos`, `target`, `logp`, `argmax`, `logp_argmax`, `logp_eos`, `top` (64 × `[id, logp]`); see Score requests |
| `final` | `id`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `positions` (score), `seed`, `reproducible`, `timings` {`queue_ms`, `tokenize_ms`, `prefill_ms`, `decode_ms`, `score_ms`, `prefill_tok_s`, `decode_tok_s`, `breakdown` (below)}, `stats` {`routed_picks`, `hot_picks`, `promotions`, `promotion_failures`, `evictions`} (this request's deltas); `stop_text` or `error` {`code`, `message`} when they apply |

- **Interleaving:** the events of concurrent requests interleave on stdout, each carrying its `id`; each request's are its tokens or scores, then its one `final`. The events of one step come in the admission order of its requests.
- Every `final` carries every field above but `positions`, `stop_text` and `error`; a value not known (a request that never started) is 0. In Reproducible Mode `seed` is 0. `stats.routed_picks` and `hot_picks` count this request's own rows; `promotions`, `promotion_failures` and `evictions` are the engine's totals over its lifetime, shared with the requests that ran meanwhile.
- `timings.breakdown` is `{"prefill": P, "decode": P, "score": P}`, the backend's per-component host timers of the calls that carried this request's rows in each phase (a step shared with other requests counts whole in each; `prefill_ms`, `decode_ms` and `score_ms` are the phases' wall times) (`docs/PERF.md` § Breakdown has the attribution rules and how to read them). Each `P` has `steps` (prefill chunks, decode or score windows), `total_ms` (the phase's `timings` value), the components `device_a_ms`, `device_b_ms`, `device_h_ms` (waits for the device, by the segment kind waited for), `dispatch_ms` (enqueueing segments: trace replays, eager ops' host dispatch), `cold_ms` (Cold Experts), `promotion_ms` (the Expert Cache's write gate, commit and apply), `engram_ms` (waits for Engram rows), `sync_ms` (host–device transfers), `routing_ms` (router picks, Hot/Cold split, Policy), `sampling_ms` (host sampling; a score request's rows), `other_ms` = `total_ms` − the sum of the others, and the counts `writes`, `readbacks`, `replays`. A phase that did not run is all 0. With `perf.breakdown=false` every component but `other_ms` is 0; the counts are still counted. The first sample after prefill counts in `decode`, as `decode_ms` does.
- `finish_reason`: `stop` (EOS, unless `ignore_eos`), `length` (`max_tokens` reached, or prompt plus completion reached `context_length`), `done` (a score request finished), `cancel`, `error`.
- The EOS token is emitted as a token and counted.
- Stop strings are matched against the generated text, special tokens included. Text is not held back: the client trims after `stop_text`.

### stderr

| type | Fields (all also carry `t`, seconds since the process started) |
|---|---|
| `config` | `protocol` (1), `version`, `build` {`ttiom_commit`, `ttiom_dirty`, `tt_metal_commit`}, `config` (every key, flat, dotted), `source` per key (`default`, `file`, `set`, `reproducible`) |
| `memory_ledger` | the device backend's step `memory`, once, before the lock thread and the device (`docs/architecture.md` § 10.8): `cap` (B), `cap_source` (`rlimit_memlock`, `mem_available` or `set`), `entries` [{`name`, `bytes`, `kind`}] in the order `engram_allowance`, `fixed_buffers`, `prefill_window`, `promotion_staging`, `startup_transient`, `session_state`, `ttmetal_sysmem`, `ttmetal_libraries`, `page_tables`, `page_cache_slab`, `malloc_slack`, `host_cache_metadata`, `router_copies`, `host_form_scratch` (kinds `anonymous`, `page_cache`, `hugetlb`, `kernel`), `host_cache` {`bytes`, `region`, `classes` [{`slot_bytes`, `slots`, `reserve_floor`}]} (the Host Cache is not among `entries`; the entries and its `bytes` sum to `cap`), `anonymous` (Σ the anonymous entries + `region`: the figure to compare with `VmHWM`). Until HOST-CUTOVER, `classes` is empty and `region` 0. Also written before a `memory` failure. `--fake-backend` writes none |
| `ready` | `startup_ms`, `kv_mib` (the KV of all sessions, the index keys' TILE copies included: `LayerStack::memory().kv_all()`), `cache_slots`, `vocab` |
| `cache_loaded` | `ms`, `experts`, `failed`; exactly once, also with 0 slots |
| `warning` | `code`, `message` |
| `error` | `code`, `message`, `id` when known |
| `fatal` | `code`, `message`; the last line the engine writes |
| `diag` | after each `final` of a request that started: `id`, its token counts, `prefill_tok_s`, `decode_tok_s`, `hot_share` (the share of routed picks that hit Hot Experts); more at `log.level` `debug` (below); and other code's text (below). With `perf.sync_segments`, after the request's diag, one `{"id", "perf_layers": {"phase", "steps", "a_ms": [40], "b_ms": [40], "h_ms"}}` per phase that ran (at any `log.level`): per-layer device ms of A_L (layer L−1's combine at its head) and B_L, and of H, each the median over the phase's steps. With `perf.breakdown` (at `log.level` `info` or `debug`), after those, one `{"id", "perf_writes": {"phase", "steps", "p", "l2", "l3", "e0", "e"}}` per phase that ran: its host → device writes per step by class (`docs/architecture.md` § 3.7; `docs/PERF.md` § Transfers). With `perf.layer_events`, one `{"id", "perf_events": {"phase", "steps", "layers": {event: [40]}, "median": {event}}}` per phase that ran: each event's ms after its layer's L1 readback returned, the per-layer median over the phase's steps (null where a layer never reached it) and the median over all its layer steps |

- The `config` event is the first stderr line of every run that reads its config (not of exit 2).
- CMake records the commits at build time, or `unknown`.
- **Foreign output.** Other code writes plain text to fds 1 and 2: tt-metal's logger (stdout), DENSE's memory report (`std::clog`), POLICY's warnings (`std::cerr`). The engine points both fds at pipes in every serving mode (`ForeignOutput`, `src/engine/foreign_output.cpp`) and writes each line as a `diag` `{"source": "stdout"|"stderr", "text": <the line>}`, so every line of both streams stays one JSON object. The protocol goes to duplicates of the original fds. The pipes are drained at exit, after tt-metal's static destructors (lines arriving with no engine left are written directly), and before the `fatal` of exit 3. `--help`, `--version`, `--print-config` and exit 2 write their streams directly.
- **Reader diag** (device backend, step `reader`, at any `log.level`): `{"reader": {"drives": [{"disk", "depth", "packs", "engram"}]}}`, one entry per drive pool: the whole-disk name (`nvme0n1`; `dev-MAJ:MIN` without a block device), the pool's depth after the Engram-drive cap, the packs it holds a copy of (`coded`, `host`), and whether it holds `engram.gguf`.
- **Shutdown diags** (device backend, `log.level` `debug`): `{"close": "layer_stack"|"moe"|"engram"|"reader"|"device"}` after each, in that order, and `{"dram_after_open": B0, "dram_before_close": B1}` (DRAM bytes allocated right after the device open, and once the stages are closed) before the device closes; the two are equal when the stages freed everything. When the input ends before the initial Hot Expert load does, the backend cancels the rest of it first, so `cache_loaded` still comes exactly once; a failure of that wait is a `diag` `{"initial_load_not_reported": "<what>"}` (at any `log.level`).

Warning codes:

| Code | Meaning |
|---|---|
| `memory_lock_failed` | the lock thread's `IstaGguf::lock()` failed (the message names `RLIMIT_MEMLOCK`); the engine runs with the Host Variants unlocked |
| `promotion_failed` | CACHE could not promote an expert (it stays Cold) |
| `host_load_failed` | a Host Cache read failed or was cancelled (layer, expert, cause): a prefetch's or the fill's expert stays Offline, a demand or wave read's slot is freed |
| `reader_cpus_ignored` | the reader could not pin its pool threads, or CACHE its thread, to `reader.cpus`; they run unpinned (one warning from each) |
| `reader_uncalibrated` | a drive holding a pack has no entry in `.ttiom-reader-calibration.json` (§ Reader calibration); the message names every such disk with the depth it runs at ("auto" falls back to the default depth, `reader.depth` and the Engram cap still apply) |
| `fill_cpus_ignored` | the Host Cache could not pin its fill thread to `reader.cpus` (`HostCacheConfig::fill_cpus`); it runs unpinned |
| `profile_save_failed` | `UsageProfile::save()` failed; the engine goes on |
| `perf_sync_segments` | at startup, `perf.sync_segments` is on: decode is slower, for diagnosis only |
| `sampling_overridden` | Reproducible Mode replaced a request's sampling fields with greedy, seed 0 |
| `unknown_cancel` | a cancel of an id that is neither queued nor running |

## Score requests

Score requests are teacher-forced; the rows follow Strata's `--score`.

- Positions `a .. a+T−1` with `T = min(16, N−1−a)`. Each window feeds `tokens[a .. a+T−1]` through the decode path with logits for all T rows, as one part of a 32-row step (possibly shared with other requests' rows), then one swap tick for the step. N tokens give N−1 positions, scored in order; the last token is never fed.
- Position `p` scores `target = tokens[p+1]`. Logits come to the host in fp32, and the log-softmax runs in double over the full vocabulary (natural log).
- `top`: the 64 largest logits, by logit descending, ties by lower id. `argmax` is `top[0]`. `logp_eos` is for the tokenizer's EOS (id 1).
- Values are written at full double precision.

## Generation

- At `sessions` = 1 the prompt goes through `Backend::prefill` in chunks of `prefill.chunk_tokens`, then `end_prompt` and one sample. At `sessions` > 1 a prompt of P tokens runs ⌊P / `prefill.chunk_tokens`⌋ full chunks, then its tail: a chunk if over 32 tokens, else a short-prompt part of a 32-row step. Each later token is one decode row of 1 token in a 32-row step, then one sample.
- Temperature 0 is greedy (argmax, ties by lower id). `seed` plus the step index fixes the draw.
- Reproducible Mode (`reproducible=true`) forces greedy sampling with seed 0 (`sampling_overridden` when a request asked otherwise) and `placement.profile.shipped_only=true` (source `reproducible`). MOE and CACHE apply the rest: blocking initial load, frozen placement, fixed-order reductions.

## Configuration keys

Owners add keys under their prefix and list them here. CPU lists are strings such as `"2-15"` or `"1,3"` (a non-negative integer is taken as a one-CPU list). The CPU defaults come from a rule over the CPU topology read at startup (`docs/architecture.md` § 2); the values shown are this machine's (16 cores, SMT siblings n + 16).

| Key | Type, default | Read by |
|---|---|---|
| `model_dir` | path, `$TTIOM_MODEL_DIR` | LOADER: `ModelDir::open(model_dir, MapMode::map)`; resolves the profile paths |
| `context_length` | int 1–131072, 131072 | per session: DENSE: `dense::Config::context_length` (each session's KV); each request's limits. With `cache.budget_mib` "auto", a KV of `sessions` × `context_length` that leaves the Expert Cache below the Policy's slot floor is `startup_failed`, exit 3 (the device backend's check) |
| `sessions` | int 1–32, 1 | ENGINE: how many requests run at once (§ Protocol); DEVICE: `dense::Config::sessions`, the KV per session and the same "auto" budget check as `context_length`. 1 is v1 |
| `reproducible` | bool, false | MOE: `MoeOptions::reproducible` (static policy, blocking initial load, freeze); ENGINE (sampling); CONFIG forces `placement.profile.shipped_only` |
| `step_timeout_ms` | int ≥ 1000, 120000 | the step watchdog |
| `device.id` | int ≥ 0, 0 | DENSE: `DeviceConfig::device_id` (`open_device`) |
| `device.trace_region_mib` | int ≥ 16, 160 | DENSE: `DeviceConfig::trace_region_bytes` (MiB × 2^20) |
| `prefill.chunk_tokens` | int 32–131072, a multiple of 32 (of 256 above 256), 2048 | DENSE: `dense::Config::chunk_tokens`; the prefill chunks (§ Generation). At `sessions` > 1, 512 is the recommended setting when decode latency matters: a decoding request waits up to one chunk of another's prompt (≈ 25 s at 2048, ≈ 8 s at 512; `docs/architecture.md` § 8.2.5) |
| `threads.step_cpu` | int 0–1023, rule: 0 (first CPU of the first core) | ENGINE: the Step Thread (the main thread) is pinned to it before the backend is built |
| `threads.aux_cpus` | cpulist, non-empty, rule: `"18-31"` (every non-first CPU the pool does not take, with SMT also not the service CPUs: `"8,10-15"` on 8 cores) | ENGINE: `move_other_threads` at startup, the stdin reader, watchdog and signal threads, the Host Variant lock thread; DENSE: `DeviceConfig::metal_thread_cpus` (tt-metal's threads, inherited at the device open) |
| `host.cpus` | cpulist, non-empty, rule: `"2-17"` (the first CPU of every core from the third; with SMT and more than 8 cores also the second CPU of cores 0 and 1) | HOSTEXP: `ThreadPoolOptions::cpus`, the Cold Expert pool. Set `threads.aux_cpus` with it: a pool CPU inside `threads.aux_cpus` can share its logical CPU with CQ0's spinning reader, which the engine does not check |
| `host.spin_us` | int ≥ 0, 2000 | HOSTEXP: `ThreadPoolOptions::spin_us` |
| `host.decode_spin_us` | int ≥ 0, 10000 | MOE: the Cold Expert pool's spin after each decode or score layer's Cold job (`ThreadPool::start`'s `spin_us`), instead of `host.spin_us`: longer than the device work between two layers' jobs (A_L, 5–8 ms here), so the workers never sleep inside a decode step; a worker woken from its futex ran the next job ≈ 0.3 ms slower (`docs/PERF.md` § Overlap gap). Prefill chunks keep `host.spin_us` |
| `engram.decode_readers` | int ≥ 1, 4 | ENGRAM: `engram::Config::decode_readers` |
| `engram.batch_readers` | int ≥ 1, 16 | ENGRAM: `engram::Config::batch_readers` |
| `engram.cpus` | cpulist, non-empty, rule: `"1"`, the service CPUs (with fewer than 3 cores: the pool's SMT siblings, or `host.cpus` without SMT) | ENGRAM: `engram::Config::cpus` (the readers) |
| `memory.lock_host_variants` | bool, true | the device backend: starts the lock thread (`IstaGguf::lock`, LOADER); `memory_lock_failed` on a failure |
| `memory.cap_mib` | `"auto"` or int ≥ 1 (MiB), `"auto"` = min(RLIMIT_MEMLOCK soft limit, MemAvailable − 8 GiB, at least 0), read at startup | the device backend's step `memory`: the host-memory cap that `engine::MemoryLedger` splits (`docs/architecture.md` § 10.8). A set value is used as given, also above RLIMIT_MEMLOCK. Until HOST-CUTOVER nothing allocates by it: the split is only printed (`memory_ledger`) and checked |
| `cache.budget_mib` | `"auto"` or int ≥ 0, `"auto"`; 0 = no slots, every Routed Expert Cold | CACHE: `ExpertCacheConfig::budget_mib` (`"auto"` → none) |
| `cache.reserve_mib` | int ≥ 0, 600 (device memory kept free under `"auto"`) | CACHE: `ExpertCacheConfig::reserve_mib` |
| `cache.verify_checksums` | bool, false (each Promotion matrix is hashed across its parts and checked before its last part's write) | CACHE: `ExpertCacheConfig::verify_checksums` |
| `reader.cpus` | cpulist, may be empty (unpinned), rule: `"1"`, the service CPUs: core 1's CPUs that the pool does not take (`"1,9"` on 8 cores with SMT; empty with fewer than 3 cores) | READER: `ReaderConfig::cpus`, every drive pool's threads; CACHE: `ExpertCacheConfig::cpus`, its one Promotion thread (`reader_cpus_ignored` when a pin fails) |
| `reader.depth` | `"auto"` or `"<disk>=<n>,…"` (whole-disk names such as `nvme0n1`, n ≥ 1), `"auto"` = the drive's calibrated depth (§ Reader calibration), 2 without one | READER: `ReaderConfig::depth`, the threads of each drive pool. A disk that matches no drive of the run is `startup_failed` at step `reader`, listing the drives |
| `reader.part_kib` | int 68–4096, 4096 | READER: `ReaderConfig::part_bytes` (KiB × 2^10, whole 4 KiB pages): the largest part of a Promotion, prefetch or fill read; demand reads go whole. CACHE: `ExpertCacheConfig::part_bytes`, the Promotion part, floored to whole 69,632 B units (4,177,920 B at the default), one read each; CACHE's 4 staging buffers hold one part each |
| `reader.engram_drive_depth` | `"auto"` or int ≥ 1, `"auto"` = the drive's depth (calibrated, `reader.depth`'s or 2) − 1, at least 1 | READER: the depth of the pool on the drive that holds `engram.gguf`, which keeps a lane for Engram's buffered reads |
| `cache.write_kib` | int ≥ 1, 256 (whole tiles) | CACHE: `ExpertCacheConfig::write_bytes` (KiB × 2^10), the size of each CQ1 write call |
| `placement.policy` | `"strata"` or `"static"`, `"strata"` | `placement::parse_config()` (POLICY) |
| `placement.strata.heat_scale` | number > 0, 512 | POLICY |
| `placement.strata.decay` | number in (0, 1], 0.9 | POLICY |
| `placement.strata.decay_tokens` | int ≥ 1, 256 | POLICY |
| `placement.strata.margin` | number > 0, 1.25 | POLICY |
| `placement.strata.bonus` | number ≥ 0, 1.0 | POLICY |
| `placement.strata.max_inflight` | int ≥ 1, 32 (Strata's 8; tuned on PCIe Gen4 x4 and this machine's SSD, which bound the Promotion rate: `docs/PERF.md` § Placement sweep) | POLICY |
| `placement.profile.shipped` | path, `""` = the manifest's shipped Usage Profile | ENGINE resolves it (`<model_dir>/usage-profile.shipped` when empty) for `ProfileOptions::shipped` (`UsageProfile::load`) and MOE's `placement::Config` |
| `placement.profile.learned` | path, `""` = `<model_dir>/usage-profile.learned` | `ProfileOptions::learned` (`UsageProfile`, POLICY), via `learned_profile_path` |
| `placement.profile.read_only` | bool, false: learned counts are read but never written | `ProfileOptions::read_only` (`UsageProfile`); ENGINE's saves and trace flushes |
| `placement.profile.shipped_only` | bool, false: learned counts neither read nor written (forced true by `reproducible`) | `ProfileOptions::shipped_only` (`UsageProfile`); ENGINE's saves and trace flushes |
| `placement.trace` | path, `""` = off | `TraceRecorder` (`open_trace()`, given to `MoeStep`) |
| `log.level` | `"warning"`, `"info"` or `"debug"`; `"info"` | stderr; `debug` also turns on the device backend's shutdown diags |
| `perf.breakdown` | bool, true | the backends' `perf::Breakdown` timers (`final.timings.breakdown`); false: no timers, components 0 but `other_ms` |
| `perf.sync_segments` | bool, false | a `Finish` on CQ0 after every segment: exact per-kind device times and pure readback transfers, the `perf_layers` diag; slows decode, diagnosis only (warning `perf_sync_segments`) |
| `perf.layer_events` | bool, false | the Step Thread's events per layer and step (`perf::Event`: L1 landed → picks, split, Cold job start, L2, B_L enqueued, wait, the pool's first task and end, L3, A_{L+1} enqueued), the `perf_events` diag; costs ≈ 12 clock reads a layer (`docs/PERF.md` § Overlap gap) |

The `fake.*` keys, only with `--fake-backend` (`FakeBackend`, `src/engine/fake_backend.cpp`). Each prefill chunk and each `window` call (one 32-row step, whatever its rows and sessions) is one step, numbered from 0 over the process's lifetime.

| Key | Type, default | Effect |
|---|---|---|
| `fake.salt` | int, 0 | seeds the byte logits, a hash of (salt, position, previous token) |
| `fake.eos_after` | int ≥ −1, 16 | the EOS logit is +30 once this many tokens were generated (−1 = never) |
| `fake.step_ms` | int ≥ 0, 0 | each step sleeps this long |
| `fake.hang_at_step` | int ≥ −1, −1 (off) | that step blocks forever (the watchdog's test) |
| `fake.throw_at_step` | int ≥ −1, −1 (off) | that step throws `DeviceError` |
| `fake.warn_at_step` | int ≥ −1, −1 (off) | that step reports `promotion_failed` |
| `fake.tie_logits` | bool, false | rounds the logits to integers, to make ties |

`FakeBackend` has a 259-id vocabulary matching `ByteCodec`: ids 0/1/2 are BOS/EOS/pad with the real model's special texts, ids 3–258 the bytes (invalid UTF-8 decodes to U+FFFD). BOS and pad sit at −30.

## Startup, Usage Profile saves, shutdown

Startup order in `main`:

1. Read the command line and the config (exit 2 on an error); point fds 1 and 2 at the foreign-output pipes (§ stderr); write the `config` event.
2. Move every thread already running (Tracy's, started when the program loads) to `threads.aux_cpus`, then pin the main thread, the Step Thread, to `threads.step_cpu`. An error of either is `bad_config` naming the key.
3. Block SIGTERM and SIGINT, ignore SIGPIPE; start the signal thread and the watchdog thread.
4. Start the stdin reader: requests queue from here on.
5. Build the backend (`src/engine/device_backend.cpp`), in this order: open the Model Directory (Host Variants mapped); the Usage Profile; the memory ledger (step `memory`: resolve `memory.cap_mib`, split it, write `memory_ledger`); start the lock thread (mask `threads.aux_cpus`), which locks the Host Variants in the background (`memory_lock_failed` on a failure); the tokenizer; the reader (step `reader`: its drive pools, the `reader` diag); the Cold Expert pool and the trace; `MoeStep` and `EngramStage`; open the device; `LayerStack::open`, which uploads the dense weights and allocates the KV cache of `sessions` × `context_length`, the Engram stage's buffers and the Expert Cache last, which under the "auto" `cache.budget_mib` takes the rest. A failure is `startup_failed`, exit 3, its message starting with the step (`model_dir: …`, `reader: …`, `device: …`, `layer_stack: …`; at `sessions` > 1 `layer_stack (sessions=S, context_length=C): …`). A Model Directory whose manifest lists no Coded Pack is `startup_failed` at step `model_dir`, before the device opens (`ModelDir::open` requires it). A cap below the other ledger entries, or one whose Host Cache is below its classes' reserve floors, is `startup_failed` at step `memory`, before the device opens, after the `memory_ledger` event: `memory: cap <cap> B (<cap_source>): …`, naming the bytes needed and `memory.cap_mib` and RLIMIT_MEMLOCK as the remedies. Under "auto", a Placement whose smallest layer has fewer than 2 Expert Cache slots (`docs/architecture.md` § 8.2.1) is `startup_failed` too: `cache: sessions=S × context_length=C take K MiB of KV and leave N Expert Cache slots (…), below the floor …; lower sessions or context_length`.
6. `ready`; then the initial Hot Experts load in the background, then `cache_loaded`. In Reproducible Mode the load blocks and `cache_loaded` comes before `ready`.

A signal during startup is held: once serving starts, the queued requests end with `cancel` and the engine exits 0. The startup itself is not interrupted.

- **Profile saves:** `UsageProfile::save()` (atomic) and `TraceRecorder::flush()` run once after each step boundary at which at least one request that reached the backend ended (after each `final` at `sessions` = 1), and at exit (EOF or signal), never after a failure. With `placement.profile.read_only` or `placement.profile.shipped_only` nothing is saved. A failed save is a `warning` `profile_save_failed`, and the engine goes on.
- **EOF on stdin:** the queue drains, the profile is saved, exit 0.
- **Device shutdown order** (exit 0 only; exits 3–5 skip it): `LayerStack`, `MoeStep` (the Expert Cache), `EngramStage`, the reader (its pools joined), the device, then the pool, the Usage Profile, the trace (flushed), the lock thread (joined) and the Model Directory.
- **SIGTERM or SIGINT:** the queued requests end with `cancel` at once, every running one with `cancel` at the next step boundary; the profile is saved, exit 0. A second signal does nothing more.
- **stdout closed** (a failed write, `EPIPE` included): handled as SIGTERM, exit 0; later output is dropped. A failed stderr write is ignored.
- **The step watchdog** times each backend call (a prefill chunk, `end_prompt`, a 32-row step, a sample, a reset) from its start. A call that does not return within `step_timeout_ms` is `step_timeout`, exit 5: the running requests get `final` `error` in admission order, then the queued ones in arrival order, then the `fatal`. The initial Hot Experts load and the profile saves are not timed.

## Exit codes

| Exit | Cause | `fatal` code |
|---|---|---|
| 0 | EOF, SIGTERM/SIGINT, or stdout closed | — |
| 2 | bad command line or config | `bad_config` |
| 3 | startup failure (Model Directory, weights, device, allocation; `--calibrate-reader`'s reads and file) | `startup_failed` |
| 4 | an exception from the backend during a request (tt-metal error or other) | `backend_error` |
| 5 | a step made no progress for `step_timeout_ms` | `step_timeout` |

On codes 3–5 the running requests, in admission order, then every queued one (a request is queued once the reader has read its line; a line still unread on stdin gets nothing) get `final` `error` (a running request's counts exactly the `token` lines, for score the `score` lines, written for it before), the `fatal` event is written last, and the process ends through `std::_Exit`: no destructor runs and the learned profile is not saved. After 3–5 on the device, the caller resets it (`scripts/device-run` does after a failed job). Exit 2 writes only the `fatal`, with no `config` event before it.

## Example session

`build/ttiom --fake-backend` with one generate, one cancel of an unknown id, then EOF (exit 0), the lines as they came.

stdin:

```
{"type":"generate","id":"r1","text":"Hello","max_tokens":4,"temperature":0}
{"type":"cancel","id":"r0"}
```

stdout:

```
{"id":"r1","ms":0.003497,"text":"","token":200,"type":"token"}
{"id":"r1","ms":0.033343,"text":"Ÿ","token":187,"type":"token"}
{"id":"r1","ms":0.009088,"text":"�","token":150,"type":"token"}
{"id":"r1","ms":0.004518,"text":"l","token":111,"type":"token"}
{"completion_tokens":4,"finish_reason":"length","id":"r1","prompt_tokens":5,"reproducible":false,"seed":7977457325071423754,"stats":{"evictions":4,"hot_picks":960,"promotion_failures":0,"promotions":4,"routed_picks":1920},"timings":{"decode_ms":0.048602,"decode_tok_s":82301.13987078721,"prefill_ms":0.001844,"prefill_tok_s":2711496.7462039045,"queue_ms":0.147502,"score_ms":0.0,"tokenize_ms":0.001553},"type":"final"}
```

stderr:

```
{"build":{"tt_metal_commit":"9d0df20ca0","ttiom_commit":"f69af2fa60e22c2f8beb54060a1eddd76ae58c5c","ttiom_dirty":true},"config":{"cache.budget_mib":"auto","cache.reserve_mib":600,"cache.verify_checksums":false,"cache.write_kib":256,"context_length":131072,"device.id":0,"device.trace_region_mib":160,"engram.batch_readers":16,"engram.cpus":"18-31","engram.decode_readers":4,"fake.eos_after":16,"fake.hang_at_step":-1,"fake.salt":0,"fake.step_ms":0,"fake.throw_at_step":-1,"fake.tie_logits":false,"fake.warn_at_step":-1,"host.cpus":"2-17","host.spin_us":2000,"log.level":"info","memory.lock_host_variants":true,"model_dir":"","placement.policy":"strata","placement.profile.learned":"","placement.profile.read_only":false,"placement.profile.shipped":"","placement.profile.shipped_only":false,"placement.strata.bonus":1.0,"placement.strata.decay":0.9,"placement.strata.decay_tokens":256,"placement.strata.heat_scale":512.0,"placement.strata.margin":1.25,"placement.strata.max_inflight":32,"placement.trace":"","prefill.chunk_tokens":2048,"reproducible":false,"step_timeout_ms":120000,"threads.aux_cpus":"18-31","threads.step_cpu":0},"protocol":1,"source":{"cache.budget_mib":"default","cache.reserve_mib":"default","cache.verify_checksums":"default","cache.write_kib":"default","context_length":"default","device.id":"default","device.trace_region_mib":"default","engram.batch_readers":"default","engram.cpus":"default","engram.decode_readers":"default","fake.eos_after":"default","fake.hang_at_step":"default","fake.salt":"default","fake.step_ms":"default","fake.throw_at_step":"default","fake.tie_logits":"default","fake.warn_at_step":"default","host.cpus":"default","host.spin_us":"default","log.level":"default","memory.lock_host_variants":"default","model_dir":"default","placement.policy":"default","placement.profile.learned":"default","placement.profile.read_only":"default","placement.profile.shipped":"default","placement.profile.shipped_only":"default","placement.strata.bonus":"default","placement.strata.decay":"default","placement.strata.decay_tokens":"default","placement.strata.heat_scale":"default","placement.strata.margin":"default","placement.strata.max_inflight":"default","placement.trace":"default","prefill.chunk_tokens":"default","reproducible":"default","step_timeout_ms":"default","threads.aux_cpus":"default","threads.step_cpu":"default"},"t":0.000388692,"type":"config","version":"0.0.1"}
{"cache_slots":0,"kv_mib":0.0,"startup_ms":1.276749,"t":0.001283652,"type":"ready","vocab":259}
{"experts":0,"failed":0,"ms":0.0,"t":0.002519354,"type":"cache_loaded"}
{"code":"unknown_cancel","message":"cancel of r0: no queued or running request has it","t":0.002646907,"type":"warning"}
{"completion_tokens":4,"decode_tok_s":82301.13987078721,"hot_share":0.5,"id":"r1","prefill_tok_s":2711496.7462039045,"prompt_tokens":5,"t":0.002800691,"type":"diag"}
```

The first token's `text` is empty: byte 197 (0xC5) starts a two-byte UTF-8 sequence, which the next token completes as `Ÿ`; token 150 (byte 0x93) is a lone continuation byte, U+FFFD.
