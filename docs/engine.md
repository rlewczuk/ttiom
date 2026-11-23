# The ttiom engine

`build/ttiom` serves generate and score requests for DeepSeek-V4.1-Flash, up to `sessions` at once (1 by default), as JSON lines: requests on stdin, tokens and results on stdout, events on stderr. EVAL drives it for the Acceptance runs, and `build/ttiom-server` serves it over HTTP. The protocol (requests, stdout and stderr events, warning and error codes) is in `docs/ENGINE-JSONL.md`. With `--fake-backend` it runs without the device or a Model Directory, for client tests.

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
- `--calibrate-reader`: sweeps each drive holding a pack copy (the Model Directory's and those of `reader.replica_dirs`) and writes `.ttiom-reader-calibration.json` (§ Reader calibration), then exits 0. The config is read as for serving (exit 2 on an error); the Model Directory opens unmapped; no device, no `config` event. A pack that cannot be opened, a Replica that fails its check (`reader: replica …`, before any sweep) or a file that cannot be written is `fatal` `startup_failed`, exit 3. `--calibrate-seconds S` (S > 0, default 5) is the time per sweep point; given without `--calibrate-reader`, or `--calibrate-reader` with `--fake-backend`, is `bad_config`.
- `--version`: one line `ttiom <version> (<ttiom_commit>[-dirty], tt-metal <tt_metal_commit>)` on stdout, exit 0.
- `--help`: the usage on stdout, exit 0.
- `--help` and `--version` act before any config is read, but after the whole command line has passed its syntax check (`--help` wins). An unknown option, a missing option value, `--set` without `=` or a second `--config` is `bad_config`, naming the option.
- **One process on the card.** `build/ttiom` opens one MeshDevice. Start it under `scripts/device-run --device` (which takes the device lock and resets the device after a failure); the engine takes no lock itself. `--fake-backend`, `--print-config`, `--calibrate-reader`, `--version` and `--help` never open the device.

### Reader calibration

`ttiom --calibrate-reader` (`docs/architecture.md` § 10.4, decision 9) checks the Replicas of `reader.replica_dirs` as step `reader` does, then groups the used pack copies (the Model Directory's and the Replicas', one per whole disk) by whole disk and sweeps one drive at a time, over its largest pack file: queue depths 1, 2, 4, 8, 16 × read sizes 18,800,640, 9,125,888 and 11,337,728 B, each point `depth` threads of back-to-back O_DIRECT reads at random 4 KiB-aligned offsets for S seconds (15 points × 5 s ≈ 80 s per drive, up to ~110 GB read; run it on a quiet machine). The drive's **depth** is the shallowest whose rate at 18,800,640 B is ≥ 90 % of that size's peak, its **rate** the rate there, its **latencies** the depth-1 p50 per size. Stderr gets one `diag` `{"calibrate": {"disk", "bytes", "depth", "rate_bps", "p50_ms", "p99_ms"}}` per point (and `{"calibrate": {"disk", "skipped"}}` for a drive without a sysfs model or serial: device-mapper, tmpfs), stdout one JSON line per drive `{"disk", "model", "serial", "depth", "rate_bps", "latency_ms", "files"}`.

- **The file** `.ttiom-reader-calibration.json`, in each directory holding a used pack copy on the swept drive (a Replica directory left out because its disk already has a copy gets none), written through a synced `.tmp` and a rename; another drive's entry in it is kept, this drive's replaced:
  `{"version": 1, "drives": [{"model", "serial", "disk", "depth", "rate_bps", "latency_ms": [{"bytes", "p50"}], "points": [{"bytes", "depth", "rate_bps", "p50_ms", "p99_ms"}], "seconds", "time", "ttiom"}]}` (`time` UTC ISO 8601, `ttiom` the `--version` line, rates in bytes/s).
- **Matching:** the reader (step `reader`) reads the file beside each pack copy; a drive takes the first entry whose `model` and `serial` equal its whole disk's `device/model` and `device/serial` in sysfs. `disk` is informative: a renamed `nvmeX` keeps its entry, a directory moved to another drive loses it.
- **Use:** the entry gives the drive's depth (`reader.depth` "auto"), the Engram drive's cap, the seed of the measured rate and `drives()[i].rate_bps`, and `Reader::record_latency_ms` (linear between the sizes). A drive without an entry has rate 0, and "auto" falls back to the default depth 2 (the Engram drive's cap still applies); it is named, with the depth it runs at, in the one warning `reader_uncalibrated`. A file that is not valid JSON, lacks a field or has another `version` is `startup_failed` at step `reader`, naming it.

## Score requests

Score requests are teacher-forced; the rows follow Strata's `--score`.

- Positions `a .. a+T−1` with `T = min(16, N−1−a)`. Each window feeds `tokens[a .. a+T−1]` through the decode path with logits for all T rows, as one part of a 32-row step (possibly shared with other requests' rows), then one swap tick for the step. N tokens give N−1 positions, scored in order; the last token is never fed.
- Position `p` scores `target = tokens[p+1]`. Logits come to the host in fp32, and the log-softmax runs in double over the full vocabulary (natural log).
- `top`: the 64 largest logits, by logit descending, ties by lower id. `argmax` is `top[0]`. `logp_eos` is for the tokenizer's EOS (id 1).
- Values are written at full double precision.

## Generation

- At `sessions` = 1 the prompt goes through `Backend::prefill` in chunks of `prefill.chunk_tokens`, then `end_prompt` and one sample. At `sessions` > 1 a prompt of P tokens runs ⌊P / `prefill.chunk_tokens`⌋ full chunks, then its tail: a chunk if over 32 tokens, else a short-prompt part of a 32-row step. Each later token is one decode row of 1 token in a 32-row step, then one sample.
- Temperature 0 is greedy (argmax, ties by lower id). `seed` plus the step index fixes the draw.
- With `generate.grammar`, the logits are masked first: the tokens the grammar does not allow are removed before temperature, `top_k` and `top_p` (`docs/ENGINE-JSONL.md` § Grammars).
- Reproducible Mode (`reproducible=true`) forces greedy sampling with seed 0 (`sampling_overridden` when a request asked otherwise) and `placement.profile.shipped_only=true` (source `reproducible`). MOE and CACHE apply the rest: the `static` policy, a blocking initial load and Host Cache fill, all three tiers frozen after them, fixed-order reductions.

## Request statistics

Each `final` carries `stats` and `timings.breakdown` (`docs/ENGINE-JSONL.md` § stdout lists every field and which are this request's own; `docs/PERF.md` § Breakdown reads the components). The miss path's (`docs/architecture.md` § 10.6) are:

- `stats.host_picks`, `stats.offline_picks`: this request's Cold picks found in the Host Cache, and those read for their step; with `hot_picks` and `skipped_picks` they sum to `routed_picks`.
- `stats.skipped_picks`, `stats.substituted_picks`: this request's router picks the opt-in skip rule did not compute (`moe.skip.*`; decode and score rows only), and the stand-ins computed in their place. Both 0 with `moe.skip.candidates` `off` and on `FakeBackend`. Only in `stats`: the breakdown phases have no such fields.
- `stats.ssd_demand_bytes`, `ssd_promotion_bytes`, `ssd_prefetch_bytes`, `ssd_fill_bytes`: the reader's completed bytes by class over the request's lifetime, shared with concurrent requests.
- `stats.promotions_from_host`: of `promotions`, those uploaded from the expert's Host Cache slot instead of read from the Coded Pack (MXFP4 mode only, `docs/architecture.md` § 5.3 decision 15); their bytes are in no `ssd_*` field. Over the same lifetime as `promotions`; `FakeBackend` reports 0.
- `stats.promotion_bytes`, `stats.promotion_upload_ms`: the done Promotions' bytes, uploads from a Host copy included, and the sum of their upload times (`ExpertCacheStats::bytes`, `upload_ms`); the upload rate is bytes ÷ ms. Over the same lifetime as `promotions`; `FakeBackend` reports 0 and 0.0.
- **Stall ms**, per layer max(0, the Cold wait's return − max(the wait's entry, the Cold job's resident end)), the resident end being the end of the job's last unit that waited for no arriving read: the time a step waited for Offline Experts' reads past the work it could do without them. Each breakdown phase sums it over its steps as `stall_ms` (within `cold_ms`); `stats.stall_ms` is the sum over the three phases.
- Each breakdown phase's `demand_reads` and `demand_bytes` (the demand and wave reads MOE submitted; a join of a fill read is not counted), and `demand_queue_ms` and `demand_read_ms` (the sums of each read's queue time and service time, `reader::ReadResult`). `FakeBackend` reports 0 for each of them.
- Each breakdown phase's `demand_ms_p50`: the median latency of those demand reads, a read's latency being `queue_ms + read_ms` (submit to done, so a read split into parts counts as one). The reads' latencies go into `perf::LatencyHistogram`, 32 log-spaced bins per octave from 1/16 to 65,536 ms plus an under- and an overflow bin, summed over the phase's calls like the counts; the value is the geometric midpoint of the bin holding sample ⌈n/2⌉, within ±1.1 % (2^(1/64) − 1) of the true median, and the end bins report 1/16 and 65,536. null when the phase has no demand reads (`FakeBackend`, Hot-only steps). The histogram itself is not printed.
- Each breakdown phase's `demand_ms_p50_uploading`: the same median over only the demand reads submitted while CACHE was uploading to the card (`reader::ReadResult::during_upload`, `docs/architecture.md` § 10.4 Shared link), in a second histogram with the same bins, summed the same way; null without such reads.
- `stats.drives`: the reader's bytes per drive, `[{"disk", "demand", "promotion", "prefetch", "fill", "rate_bps"}]` in the `reader` diag's drive order, over the same lifetime as the `ssd_*` fields; per class the drives sum exactly to `ssd_<class>_bytes` (one read of the reader's counters). `rate_bps` is the drive's rate at the final (the calibrated seed, then the measured mean), not a delta. Each breakdown phase's `drives` has the four byte fields, charged as the phase's `ssd_*` bytes are and summing to them. `[]` without a reader (`FakeBackend`).
- Each breakdown phase's `routed_picks`, `hot_picks`, `host_picks`, `offline_picks` and `ssd_demand_bytes`, `ssd_promotion_bytes`, `ssd_prefetch_bytes`, `ssd_fill_bytes`: the request's tier picks and the reader's bytes by phase, so a decode's hit rates and SSD bytes per token read apart from its prefill's. The request loop reads `session_picks()` of each request in a backend call before and after it, and `counters()` once after it: the picks are the request's own rows' delta, the bytes engine-wide since the request's previous charged call (since `begin()` for the first), so Promotions, prefetch and fill reads completed between calls land in the next call's phase; `Running::final` puts the remainder since the last call in the last charged phase, from the same `counters()` read as `stats`. The three phases thus sum to the `stats` fields of the same names (not in an engine failure's finals, which carry the phases as last published, nor for a request ended before its first call, whose phases are 0).

## Configuration keys

Owners add keys under their prefix and list them here. CPU lists are strings such as `"2-15"` or `"1,3"` (a non-negative integer is taken as a one-CPU list). The CPU defaults come from a rule over the CPU topology read at startup (`docs/architecture.md` § 2); the values shown are this machine's (16 cores, SMT siblings n + 16).

| Key | Type, default | Read by |
|---|---|---|
| `model_dir` | path, `$TTIOM_MODEL_DIR` | LOADER: `ModelDir::open(model_dir)` (nothing mapped; the Cold Experts' records come from its Host Pack, or under `host.form` mxfp4 its Coded Pack); resolves the profile paths |
| `context_length` | int 1–131072, 131072 | per session: DENSE: `dense::Config::context_length` (each session's KV); each request's limits. With `cache.budget_mib` "auto", a KV of `sessions` × `context_length` that leaves the Expert Cache below the Policy's slot floor is `startup_failed`, exit 3 (the device backend's check) |
| `sessions` | int 1–32, 1 | ENGINE: how many requests run at once (`docs/ENGINE-JSONL.md` § Admission and cancel); DEVICE: `dense::Config::sessions`, the KV per session and the same "auto" budget check as `context_length` |
| `reproducible` | bool, false | MOE: `MoeOptions::reproducible`: the `static` policy; before `ready`, the Expert Cache's initial load and the Host Cache fill (`HostCache::wait_fill`), each with all its Results, then the Expert Cache freezes; at every tick `static` releases the tick's transients and decides nothing else (no Promotion, admission, Host eviction or prefetch), so the three tiers stay as loaded and a result does not depend on the cap; ENGINE (sampling); CONFIG forces `placement.profile.shipped_only` |
| `step_timeout_ms` | int ≥ 1000, 120000 | the step watchdog: a backend call's longest time without returning or a progress mark (`docs/ENGINE-JSONL.md` § Lifecycle) |
| `input.max_line_bytes` | int ≥ 4096, 8388608 | ENGINE: the stdin reader's line cap; a longer line is skipped with an `error` `line_too_long` (`docs/ENGINE-JSONL.md` § Requests) |
| `device.id` | int ≥ 0, 0 | DENSE: `DeviceConfig::device_id` (`open_device`) |
| `device.trace_region_mib` | int ≥ 16, 160 | DENSE: `DeviceConfig::trace_region_bytes` (MiB × 2^20) |
| `prefill.chunk_tokens` | int 32–131072, a multiple of 32 (of 256 above 256), 2048 | DENSE: `dense::Config::chunk_tokens`; the prefill chunks (§ Generation). At `sessions` > 1, 512 is the recommended setting when decode latency matters: a decoding request waits up to one chunk of another's prompt (≈ 25 s at 2048, ≈ 8 s at 512; `docs/architecture.md` § 8.2.5) |
| `threads.step_cpu` | int 0–1023, rule over the affinity mask's CPUs: 0 (first CPU of the first core) | ENGINE: the Step Thread (the main thread) is pinned to it before the backend is built |
| `threads.aux_cpus` | cpulist, non-empty, rule over the affinity mask's CPUs: `"18-31"` (every non-first CPU the pool does not take, with SMT also not the service CPUs: `"8,10-15"` on 8 cores, `"16,18-23"` under `taskset -c 0-7,16-23`) | ENGINE: `move_other_threads` at startup, the stdin reader, watchdog and signal threads; DENSE: `DeviceConfig::metal_thread_cpus` (tt-metal's threads, inherited at the device open) |
| `host.cpus` | cpulist, non-empty, rule over the affinity mask's CPUs: `"2-17"` (the first CPU of every core from the third; with SMT and more than 8 cores also the second CPU of cores 0 and 1; `"2-7"` under `taskset -c 0-7,16-23`) | HOSTEXP: `ThreadPoolOptions::cpus`, the Cold Expert pool. Set `threads.aux_cpus` with it: a pool CPU inside `threads.aux_cpus` can share its logical CPU with CQ0's spinning reader, which the engine does not check |
| `host.spin_us` | int ≥ 0, 2000 | HOSTEXP: `ThreadPoolOptions::spin_us` |
| `host.decode_spin_us` | int ≥ 0, 10000 | MOE: the Cold Expert pool's spin after each decode or score layer's Cold job (`ThreadPool::start`'s `spin_us`), instead of `host.spin_us`: longer than the device work between two layers' jobs (A_L, 5–8 ms here), so the workers never sleep inside a decode step; a worker woken from its futex ran the next job ≈ 0.3 ms slower (`docs/PERF.md` § Overlap gap). Prefill chunks keep `host.spin_us` |
| `host.form` | "iq2_xs" or "mxfp4", "iq2_xs" | ENGINE: the Host Form of step `host_form` (`host::make_host_form`, `docs/architecture.md` § 10.5): "iq2_xs" reads `host-pack.gguf`; "mxfp4" reads the Coded Pack's expert regions with the K-BF16 kernel (one class of 18,800,640 B slots, no Host Pack needed, AVX-512 F, BW, DQ, VL and BF16 required). Interim default until FINAL-BENCH (§ 10.9) |
| `engram.decode_readers` | int ≥ 1, 4 | ENGRAM: `engram::Config::decode_readers` |
| `engram.batch_readers` | int ≥ 1, 16 | ENGRAM: `engram::Config::batch_readers` |
| `engram.cpus` | cpulist, non-empty, rule over the affinity mask's CPUs: `"1"`, the service CPUs (`"1,17"` under `taskset -c 0-7,16-23`; with fewer than 3 cores: the pool's SMT siblings, or `host.cpus` without SMT) | ENGRAM: `engram::Config::cpus` (the readers). By the rule they share the service CPUs with the reader's pools and the Host Cache's fill thread (`reader.cpus`) |
| `memory.lock_host_variants` | bool, true | MOE: `HostCacheConfig::lock`, `mlock2` of the Host Cache region when `MoeStep::prepare` maps it; a failed lock is `startup_failed` `layer_stack: host_cache: …` (naming the region's bytes and `RLIMIT_MEMLOCK`). false: the region stays unlocked and may be paged out |
| `memory.cap_mib` | `"auto"` or int ≥ 1 (MiB), `"auto"` = min(RLIMIT_MEMLOCK soft limit, MemAvailable − 8 GiB, at least 0), read at startup | the device backend's step `memory`: the host-memory cap that `engine::MemoryLedger` splits (`docs/architecture.md` § 10.8). A set value is used as given, also above RLIMIT_MEMLOCK. Its Host Cache entry sizes the Host Cache's classes; any cap whose Host Cache holds the reserve floors starts, and the Host Variants that do not fit are Offline, read on demand (`docs/architecture.md` § 10.6) |
| `moe.host_fill` | bool, true | MOE (`moe.*` is MOE's prefix): `MoeOptions::host_fill`. true: the Host Cache's default fill at startup (per class, the hottest records that fit). false: the fill starts with no loads, so `host_cache_loaded` comes at once with `experts` 0 and every non-Hot expert is Offline until a step reads it (the `model` test kits' setting) |
| `moe.skip.candidates` | `"off"`, `"offline"` or `"cold"`; `"off"` | MOE: the opt-in, lossy skip rule (`MoeOptions::skip`, `src/moe/skip.hpp`; docs/architecture.md § 10.6 step 5.2). Per decode or score row (never prefill), low-mass picks of the class it names are not computed: `offline`, picks that would need a demand read or join one; `cold`, every pick that is not Hot. `off`: no skip work, outputs bit-identical; another `moe.skip.*` key off its default is then warning `skip_inactive` at startup, and the run goes on. Reproducible Mode allows skipping (its tiers are static). Never part of a default |
| `moe.skip.threshold` | number in [0, 1], 0 (off) | MOE: a candidate whose mass (its weight over the row's weight sum) is below it is skipped |
| `moe.skip.layer_thresholds` | string `"L:v,L:v"` (L 0 … 39, each once; v in [0, 1]), `""` | MOE: per-layer overrides of `moe.skip.threshold` |
| `moe.skip.mass_budget` | number in [0, 1], 0 (off) | MOE: then further candidates in ascending mass (ties: the later router rank first) while the skipped mass stays ≤ it |
| `moe.skip.min_keep` | int 1 … 6, 2 | MOE: the skip set is trimmed, highest mass first, until the row keeps this many router picks |
| `moe.skip.renormalize` | bool, false | MOE: the computed picks' weights are scaled back to the row's sum (for comparison; worse than off) |
| `moe.skip.substitute` | bool, false | MOE; DENSE (the router's alternates): each skipped pick gets a stand-in, the highest-ranked of the router's ranks 7 … `moe.skip.substitute_top` that is not picked, not used yet in the row and outside the candidate class (Hot, or Host-resident under `offline`), at its own weight; router ranks 1-2 are never skipped |
| `moe.skip.substitute_top` | int 7 … 384, 12 | DENSE: the router sorts to this rank when substitution is on |
| `cache.budget_mib` | `"auto"` or int ≥ 0, `"auto"`; 0 = no slots, every Routed Expert Cold | CACHE: `ExpertCacheConfig::budget_mib` (`"auto"` → none) |
| `cache.reserve_mib` | int ≥ 0, 600 (device memory kept free under `"auto"`) | CACHE: `ExpertCacheConfig::reserve_mib` |
| `cache.verify_checksums` | bool, false (each Promotion matrix is hashed across its parts and checked before its last part's write) | CACHE: `ExpertCacheConfig::verify_checksums` |
| `reader.cpus` | cpulist, may be empty (unpinned), rule over the affinity mask's CPUs: `"1"`, the service CPUs: core 1's CPUs that the pool does not take (`"1,9"` on 8 cores with SMT, `"1,17"` under `taskset -c 0-7,16-23`; empty with fewer than 3 cores) | READER: `ReaderConfig::cpus`, every drive pool's threads; CACHE: `ExpertCacheConfig::cpus`, its one Promotion thread (`reader_cpus_ignored` when a pin fails); MOE: `HostCacheConfig::fill_cpus`, the Host Cache's fill thread (`fill_cpus_ignored`) |
| `reader.depth` | `"auto"` or `"<disk>=<n>,…"` (whole-disk names such as `nvme0n1`, n ≥ 1), `"auto"` = the drive's calibrated depth (§ Reader calibration), 2 without one | READER: `ReaderConfig::depth`, the threads of each drive pool. A disk that matches no drive of the run is `startup_failed` at step `reader`, listing the drives |
| `reader.part_kib` | int 68–4096, 4096 | READER: `ReaderConfig::part_bytes` (KiB × 2^10, whole 4 KiB pages): the largest part of a Promotion, prefetch or fill read; demand reads go whole. CACHE: `ExpertCacheConfig::part_bytes`, the Promotion part, floored to whole 69,632 B units (4,177,920 B at the default), one read each; CACHE's 4 staging buffers hold one part each |
| `reader.engram_drive_depth` | `"auto"` or int ≥ 1, `"auto"` = the drive's depth (calibrated, `reader.depth`'s or 2) − 1, at least 1 | READER: the depth of the pool on the drive that holds `engram.gguf`, which keeps a lane for Engram's buffered reads |
| `reader.replica_dirs` | JSON array of non-empty path strings, `[]` (`--set reader.replica_dirs='["/a","/b"]'`); paths used as given | READER: the Replica directories, each holding copies of `coded-pack.gguf` and/or `host-pack.gguf` (symlinks allowed). Each is checked at step `reader` (§ Startup): it must open and hold a pack the manifest lists; each listed pack in it must have the manifest's size and header checksum. The reader reads one copy per whole disk, the Model Directory's first; a copy on a disk that already has one is checked, then left out. After a pack is rebuilt, copy it to the Replicas again |
| `reader.replica_choice` | `"expected"` or `"round_robin"`, `"expected"` | READER: the drive for each read or part among those holding its pack: `"expected"`, the lowest (queued bytes at or above the read's priority + its bytes) ÷ the drive's rate (calibrated, then measured; an unrated drive at the mean of the rated ones), a tie to the lower drive; `"round_robin"`, the holders in turn, one counter per pack |
| `cache.write_kib` | int ≥ 1, 256 (whole tiles) | CACHE: `ExpertCacheConfig::write_bytes` (KiB × 2^10), the size of each CQ1 write call |
| `placement.policy` | `"strata"` or `"static"`, `"strata"` | `placement::parse_config()` (POLICY). Both decide the Expert Cache and the Host Cache (`docs/architecture.md` § 10.2). `strata`: Strata's swaps; the Host Cache fill in profile rank over every expert, Hot ones included; every transient released at each tick. `static`: no swaps; the fill in profile rank over the experts that are not Hot; every transient released at each tick |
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
| `log.level` | `"warning"`, `"info"` or `"debug"`; `"info"` | stderr; `debug` also turns on the device backend's shutdown diags and its Promotion diags (`docs/ENGINE-JSONL.md` § stderr) |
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
| `fake.join_at_step` | int ≥ −1, −1 (off) | that step makes `fake.join_marks` fake Host Cache fill joins land, one every `fake.join_every_ms`, each a step progress mark (`Notices::step_progress`) |
| `fake.join_marks` | int ≥ 0, 15 | the joins of `fake.join_at_step` |
| `fake.join_every_ms` | int ≥ 1, 200 | the time between them |
| `fake.join_stall` | bool, false | after its joins, `fake.join_at_step`'s step blocks forever (a join that stops landing) |
| `fake.throw_at_step` | int ≥ −1, −1 (off) | that step throws `DeviceError` |
| `fake.warn_at_step` | int ≥ −1, −1 (off) | that step reports `promotion_failed` |
| `fake.tie_logits` | bool, false | rounds the logits to integers, to make ties |

`FakeBackend` has a 266-id vocabulary matching `ByteCodec`, whose ten special tokens have the real model's texts: BOS, EOS, pad and the seven other texts the chat template writes into a prompt (no task or image tokens):

| Ids | Texts |
|:--|:--|
| 0, 1, 2 | `<｜begin▁of▁sentence｜>` (BOS), `<｜end▁of▁sentence｜>` (EOS), `<｜▁pad▁｜>` |
| 3 + b | byte b (invalid UTF-8 decodes to U+FFFD) |
| 259–265 | `<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`, `｜DSML｜` |

BOS, pad and ids 259–265 sit at −30, so the only special token it generates is EOS.

## Startup, Usage Profile saves, shutdown

Startup order in `main`:

1. Read the command line and the config (exit 2 on an error); point fds 1 and 2 at the foreign-output pipes (`docs/ENGINE-JSONL.md` § stderr); write the `config` event.
2. Move every thread already running (Tracy's, started when the program loads) to `threads.aux_cpus`, then pin the main thread, the Step Thread, to `threads.step_cpu`. An error of either is `bad_config` naming the key.
3. Block SIGTERM and SIGINT, ignore SIGPIPE; start the signal thread and the watchdog thread.
4. Start the stdin reader: requests queue from here on.
5. Build the backend (`src/engine/device_backend.cpp`), in this order: open the Model Directory (nothing mapped); the Host Form (step `host_form`: `host.form`'s, the IQ2_XS form over `host-pack.gguf` or the MXFP4 form over the Coded Pack, which first checks the CPU's AVX-512 F, BW, DQ, VL and BF16); the reader (step `reader`: the Replica check of `reader.replica_dirs`, then its drive pools, the `reader` diag); the Usage Profile; the memory ledger (step `memory`: resolve `memory.cap_mib`, split it with the form's slot bytes and scratch and the reserve floor of the reader lanes of the form's pack + `host.cpus`, write `memory_ledger`); the tokenizer; the Cold Expert pool and the trace; `MoeStep` and `EngramStage`; open the device; `LayerStack::open`, which uploads the dense weights and allocates the KV cache of `sessions` × `context_length`, the Engram stage's buffers and the Expert Cache last, which under the "auto" `cache.budget_mib` takes the rest, then `MoeStep::prepare` maps the Host Cache region (locked by `memory.lock_host_variants`), copies the heat and starts its fill in the background. A failure is `startup_failed`, exit 3, its message starting with the step (`model_dir: …`, `host_form: …`, `reader: …` (a Replica check failure is `reader: replica <file or directory>: <why>`: the directory cannot be opened, holds no pack the manifest lists, or a pack's size or header checksum differs from the manifest's), `device: …`, `layer_stack: …`; at `sessions` > 1 `layer_stack (sessions=S, context_length=C): …`). A Model Directory whose manifest lists no Coded Pack is `startup_failed` at step `model_dir`, under `host.form` iq2_xs one without `host-pack.gguf` at step `host_form` (naming the file and `ttiom-convert host-pack`), and under mxfp4 a CPU without one of its features at step `host_form` too (`host_form: HostForm (mxfp4): the CPU lacks AVX512_BF16…`), all before the device opens. A cap below the other ledger entries, or one whose Host Cache is below its classes' reserve floors, is `startup_failed` at step `memory`, before the device opens, after the `memory_ledger` event: `memory: cap <cap> B (<cap_source>): …`, naming the bytes (the Host Cache's and the bytes needed) and `memory.cap_mib` and RLIMIT_MEMLOCK as the remedies. A failed `mmap` or `mlock2` of the region is `startup_failed` `layer_stack: host_cache: …`. Under "auto", a Placement whose smallest layer has fewer than 2 Expert Cache slots (`docs/architecture.md` § 8.2.1) is `startup_failed` too: `cache: sessions=S × context_length=C take K MiB of KV and leave N Expert Cache slots (…), below the floor …; lower sessions or context_length`.
6. `ready`; then the initial Hot Experts load in the background, then `cache_loaded`. In Reproducible Mode the load and the Host Cache fill block, and `cache_loaded` and `host_cache_loaded` come before `ready`. The Host Cache's fill runs on from step 5 and ends with `host_cache_loaded`, before or after `ready` (at once, with `experts` 0, under `moe.host_fill=false`): requests are served during it, a Cold pick of an expert still loading joins its read (it waits for that expert's bytes only), so the first steps run slower. Timed runs start after `host_cache_loaded` (`ttiom-eval` waits for it). One call may wait on most of the fill (a 2,048-row chunk joins nearly every expert), or on minutes of demand reads (a 2,048-row MXFP4 chunk at 64 GiB), longer than `step_timeout_ms`: while a layer's Cold wait waits on joined or leased demand reads, `MoeStep` marks progress each time more of them have landed (`MoeOptions::join_progress` → `Notices::step_progress`), and the step watchdog times only the time since the last mark, so reads that keep landing never end the call, a stalled one still does. The same mark writes `busy` on stdout after min(`step_timeout_ms` / 2, 10 s) of silence, keeping the Liveness guarantee (`docs/ENGINE-JSONL.md` § Lifecycle).

- **Profile saves:** `UsageProfile::save()` (atomic) and `TraceRecorder::flush()` run once after each step boundary at which at least one request that reached the backend ended (after each `final` at `sessions` = 1), and at exit (EOF or signal), never after a failure. With `placement.profile.read_only` or `placement.profile.shipped_only` nothing is saved. A failed save is a `warning` `profile_save_failed`, and the engine goes on.
- **Device shutdown order** (exit 0 only; exits 3–5 skip it): `LayerStack`, `MoeStep` (the Expert Cache, and the Host Cache, whose fill it cancels), `EngramStage`, the reader (its pools joined), the Host Form, the device, then the pool, the Usage Profile, the trace (flushed) and the Model Directory.
- **Signals, EOF, a closed stdout and the step watchdog**, as a driver sees them: `docs/ENGINE-JSONL.md` § Lifecycle.
- **Exit codes** and an example session: `docs/ENGINE-JSONL.md` § Exit codes and § Example session.
