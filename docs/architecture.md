# ttiom v1 architecture

The design of ttiom v1: DeepSeek-V4.1-Flash-1017 on one p150a Blackhole card and a Ryzen 9 9950X, one request at a time, 128K context. It turns the Epic Spec (`002-ENGINE`) into the decisions the impl Sub-issues build on: components and their boundaries (§ 1), threads and cores (§ 2), the per-layer data flow (§ 3), device memory (§ 4), the Expert Cache slots and Promotions (§ 5), Metal trace (§ 6), TTNN op coverage (§ 7), the hooks for later work (§ 8) and the Placement Policy's inputs (§ 9). Terms are those of `GLOSSARY.md`; terms this document introduces are listed at the end. Decisions are recorded in `docs/adr/002-engine.md`.

Every decision below gives its reason and, where one existed, the alternative rejected. Numbers marked *(E<n>)* come from the device experiments listed under "Experiments"; the tt-metal facts are from `ttiom/main` at `962a1f71e69`, the commit of the installed Debug packages.

## 1. Components and boundaries

### 1.1 Components

One component per Sub-issue. "Calls" lists the components whose code it calls; every callee belongs to a Sub-issue it depends on, directly or transitively, in the Epic's Sub-issue table (`002-ENGINE/plan.md`). The only inversions are DENSE's two hooks, which MOE and ENGRAM implement and DENSE calls. DENSE's row uses the needs of DENSE's parts (`002-ENGINE/DENSE/spec.md` § Split), since DENSE itself lists only ARCH.

| Component (Sub-issue) | Namespace | Main classes and functions | Directories | Config keys | Owns | Calls |
|---|---|---|---|---|---|---|
| LOADER (`002-ENGINE/LOADER`) | `ttiom`, `ttiom::gguf`, `ttiom::io` | `ttiom::gguf::Reader`, `ttiom::ModelDir`, `DevicePack`, `CodedPack`, `HostPack`, `IstaGguf`, `EngramFile`, `ttiom::io::DirectReader`, `io::AlignedBuffer`, `TensixFormat`, `PackTensor` | `include/ttiom/loader/`, `src/loader/` | `model_dir` (ENGINE's key, read here) | the Model Directory's files and their checks, the packs' expert ranges, direct-I/O reads; no Host Variant is mapped or locked (§ 10.5) | — |
| TOKENIZER (`002-ENGINE/TOKENIZER`) | `ttiom` | `ttiom::Tokenizer`, `Tokenizer::Decoder` | `include/ttiom/tokenizer.hpp`, `src/tokenizer/` | — | vocabulary, merges, special tokens | LOADER |
| HOSTEXP (`002-ENGINE/HOSTEXP`) | `ttiom::host` | `ttiom::host::ThreadPool`, `ttiom::host::ColdExpertFfn`, `ColdPick`, `parse_cpu_list`; `HostForm`, `HostKernel`, `make_host_form` (§ 10.5) | `include/ttiom/host/`, `src/host/`, `src/host/ggml/` | `host.*` | the Cold Expert pool and its CPUs; the Host-form seam and the Host Forms' kernels over Host Cache slots | LOADER |
| DENSE (`002-ENGINE/DENSE`) | `ttiom::dense` | `ttiom::dense::LayerStack` with `MoeHook` and `EngramHook`, `Hook`, `Context`, `Step`, `MoeInput`, `MoeDeviceInput`, `Sampling`, `Config`, `DeviceConfig`, `open_device`, `move_other_threads` | `include/ttiom/dense/`, `src/dense/` | `context_length`, `prefill.chunk_tokens`, `device.*` (ENGINE's keys, read here) | device open (§ 1.3), the dense weights, the KV cache, the step's device work and its traces, the MoE hook and Engram hook interfaces, sampling | LOADER, ROUNDING; MOE and ENGRAM through the hooks |
| ROUNDING (`002-ENGINE/ROUNDING`) | `ttiom::ops` | `ttiom::ops::round_fp8_e4m3`, `ttiom::ops::round_fp4_e2m1`, `Fp4Scale` | `include/ttiom/ops/`, `src/ops/rounding/` | — | the rounding device ops and their kernels | — |
| POLICY (`002-ENGINE/POLICY`) | `ttiom::placement` | `ttiom::placement::Policy`, `StrataPolicy`, `StaticPolicy`, `UsageProfile`, `TraceRecorder`, `TraceReader`, `Config`, `make_policy` | `include/ttiom/placement/`, `src/placement/` | `placement.*` | Promotion and Eviction decisions, slot counts, the Usage Profile files, the routing trace | — |
| CACHE (`002-ENGINE/CACHE`) | `ttiom` | `ttiom::ExpertCache`, `ExpertCacheConfig`, `SlotTensors` | `include/ttiom/cache/`, `src/cache/` | `cache.*` | the Expert Cache allocation (the last device allocation), residency, the Promotion pipeline and its one thread, whose source is the reader's parts or a pinned Host Cache copy (§ 5.3), CQ1 | LOADER, POLICY (types only); READER (§ 10.4) |
| DEVEXP (`002-ENGINE/DEVEXP`) | `ttiom` | `ttiom::HotExpertFfn`, `HotPick` (§ 5.4) | `include/ttiom/devexp/`, `src/devexp/` | — | the Hot Expert FFN op and its buffers | CACHE (`SlotTensors`), ROUNDING, MXFP4-MATMUL |
| MXFP4-MATMUL (`004-IQUANTS/OP-MXFP4-MATMUL`) | `ttiom::ops` | `ttiom::ops::mxfp4_matmul`, `Mxfp4Mode` | `include/ttiom/ops/mxfp4_matmul.hpp`, `src/ops/mxfp4_matmul/` | — | the Coded Form decode-and-matmul op and its kernels | — |
| MOE (`002-ENGINE/MOE`) | `ttiom` | `ttiom::MoeStep` (implements `MoeHook`), `MoeOptions` | `include/ttiom/moe/`, `src/moe/` | `reproducible`, `prefill.stream_slots` (ENGINE's keys, read here); `moe.*` | the Hot/Host/Offline split and the miss path (§ 10.6), the combine order, swap ticks, the `ExpertCache`, `HostCache` and `Policy` instances (the `HostForm` and the `Reader` are ENGINE's, passed in) | DENSE (hook types), POLICY, CACHE, DEVEXP, HOSTEXP; HOST-CACHE, READER (§ 10) |
| ENGRAM (`002-ENGINE/ENGRAM`) | `ttiom::engram` | `ttiom::engram::EngramStage` (implements `EngramHook`), `Hasher`, `SessionHashers`, `RowReader`, `Config`, `Timings` | `include/ttiom/engram/`, `src/engram/` | `engram.*` | n-gram hashing, Engram row reads and their threads, the device Engram add | LOADER, ROUNDING, DENSE (hook types) |
| ENGINE (`002-ENGINE/ENGINE`) | `ttiom::engine` | `ttiom::engine::Backend`, `DeviceBackend`, `FakeBackend`, `Engine`, `Config`, `Codec`, `MemoryLedger` (§ 10.8), the hardware-defaults table (§ 10.9); `app/main.cpp` | `include/ttiom/engine/`, `src/engine/`, `app/` | ENGINE's own keys (`model_dir`, `context_length`, `reproducible`, `step_timeout_ms`, `device.*`, `prefill.*`, `memory.*`, `threads.*`, `log.*`) and the key table | the MeshDevice handle, the step thread (main thread) and its loop, startup order, config keys, Usage Profile saves, the step timeout and failure path; the `HostForm` and `Reader` instances, made at startup before the device opens and passed to MOE (§ 10) | TOKENIZER, MOE, ENGRAM, DENSE (`open_device`, `move_other_threads`); through them POLICY, CACHE, HOSTEXP, LOADER; HOSTEXP (`make_host_form`), READER and POLICY (`host_classes`) at startup (§ 10) |

**Three-tier rows** (`005-SSD-STREAMING`, § 10). One row per Sub-issue of `.cswd/issues/005-SSD-STREAMING/plan.md` § Sub-issues and per part of HOST-TIER's § Split. A Sub-issue that extends a component of the table above names it and keeps its namespace and directories, so only READER and HOST-CACHE add header directories. Every callee belongs to a Sub-issue the caller depends on, directly or transitively, HOST-TIER's parts counting as HOST-TIER and ordered by HOST-TIER's § Split; the components of `002-ENGINE` and `004-IQUANTS` are done. Canceled Sub-issues have no row (§ 10.1, Not built).

| Sub-issue (component) | Namespace | Main classes and functions | Directories | Config keys | Owns | Calls |
|---|---|---|---|---|---|---|
| HOST-TIER/HOST-PACK (extends LOADER; CONVERT) | `ttiom`; Python `ttiom.convert.host` | `ttiom::HostPack` (record ranges, the Host Pack's checks); `ttiom-convert host-pack` | `include/ttiom/loader/host_pack.hpp`, `src/loader/host_pack.cpp`; `python/src/ttiom/convert/host.py` | — | the Host Pack's writer, reader and checks (`docs/formats.md` § Host Pack) | LOADER |
| HOST-TIER/READER (READER; extends ENGINE) | `ttiom::reader` | `Reader`, `ReaderFiles`, `ReaderStats`, `ReadRequest`, `ReadResult`, `ReaderConfig`, `Priority`, `ByteClass`, `Pack`, `parse_depth` | `include/ttiom/reader/`, `src/reader/`; `src/engine/` | `reader.cpus`, `reader.depth`, `reader.part_kib`, `reader.engram_drive_depth`; `engram.cpus`' default (the service CPUs) | the drive pools, their priorities, parts, join, cancel, counters and measured rates (§ 10.4); ENGINE's startup step `reader`, which makes the `Reader` | LOADER |
| HOST-TIER/READER-CALIBRATION (extends READER, ENGINE) | `ttiom::reader::calibration` (internal) | the command `ttiom --calibrate-reader`; `sweep`, `choose`, `interpolate`, `drive_key`, `read_file`, `write_entry`, `run`; `Reader::record_latency_ms` | `src/reader/calibration.{hpp,cpp}`, `src/reader/reader.cpp`, `app/main.cpp` | — | the sweep, the choice rule, `.ttiom-reader-calibration.json` and its use by the `Reader` (§ 10.4, `docs/engine.md` § Reader calibration) | READER (whole disks), LOADER |
| HOST-TIER/PROMOTION-READS (extends CACHE, LOADER, MOE, ENGINE) | `ttiom::cache`, `ttiom` | the asynchronous `cache::ExpertReader` (`submit`, `wait`, `cancel`), `make_reader_expert_reader`; `ChecksumStream` | `include/ttiom/cache/slot_writer.hpp`, `src/cache/`, `include/ttiom/loader/checksum.hpp`, `src/moe/adapters.cpp`, `src/engine/` | `reader.part_kib`, `reader.cpus` (read here); retires five `cache.*` keys (§ 10.9) | CACHE's Promotion reads through the `Reader` at Promotion priority, its one thread and 4 staging buffers (decision 8, § 5.3) | READER, LOADER |
| HOST-TIER/REPLICAS (READER; extends ENGINE, CONVERT) | `ttiom::reader` | `Replicas`, `Copy`; ENGINE's `path_list` key kind; `ttiom-convert verify --replica` | `include/ttiom/reader/replicas.hpp`, `src/reader/`; `src/engine/config.cpp`; `python/src/ttiom/convert/verify.py` | `reader.replica_dirs`, `reader.replica_choice` | the Replica check, the copy choice, the per-drive reports, the shared-link flags and CACHE's upload signal (`ExpertCacheConfig::upload` → `Reader::uploading`) | READER, LOADER, CACHE |
| HOST-TIER/MEM-LEDGER (extends ENGINE) | `ttiom::engine`; `ttiom::placement` | `engine::MemoryLedger`, `split_memory`, `resolve_cap`, `ledger_inputs`; `placement::HostClass`, `HostBudget`, `host_classes`, `host_rank`, `profile_heat` | `src/engine/memory_ledger.{hpp,cpp}`, `src/engine/device_backend.cpp`; `include/ttiom/placement/policy.hpp`, `src/placement/host_classes.cpp` | `memory.cap_mib` | the cap, the ledger and its print, the startup step `memory` (§ 10.8) | POLICY |
| HOST-TIER/HOST-CACHE (HOST-CACHE) | `ttiom` | `HostCache`, `HostCacheConfig`, `HostSlot`, `HostReads` | `include/ttiom/hostcache/`, `src/hostcache/` | `memory.lock_host_variants` (ENGINE's key, read here) | the region, map, states, flags and reserve, demand reads, and the Policy's Host Cache decisions at the tick (§ 10.3) | READER, POLICY (types) |
| HOST-TIER/HOST-FILL (extends HOST-CACHE) | `ttiom` | `HostCache::start_fill`, `wait_fill`, `HostCacheLoadReport`, `HostCacheConfig::fill_cpus` | `include/ttiom/hostcache/`, `src/hostcache/` | — | the fill, its thread and the claim (§ 10.3 § Fill) | READER |
| HOST-TIER/HOST-FORM (extends HOSTEXP, MOE's adapter) | `ttiom::host` | `HostForm`, `HostKernel`, `WaveReads`, `make_host_form`; the IQ2_XS form and kernel, the ordered sweep; `moe::make_cold_seam` | `include/ttiom/host/host_form.hpp`, `src/host/`, `src/moe/adapters.cpp` | — | the seam, the IQ2_XS form on Host Pack records, the ordered sweep and its landed gating (§ 10.5) | LOADER, READER |
| HOST-TIER/HOST-CUTOVER (extends ENGINE, MOE, LOADER, HOSTEXP, EVAL) | `ttiom`, `ttiom::moe`, `ttiom::engine` | `moe::HostSeam`'s first part (`find`, `state`, `failed`, `landed`, `demand`, `set_hot`, `commit`, `set_heat`, `start_fill`, `offset`), `Backend::make_host`, `moe::default_fill`; `engine::open_host_form`; `Notices::host_cache_loaded`; `ModelDir::open(dir, shape)` | `src/moe/`, `src/engine/`, `src/loader/`, `src/host/cold_expert_ffn.cpp`, `python/src/ttiom/{client,eval}/` | `memory.lock_host_variants` (wired to `HostCacheConfig::lock`) | the engine on Host Cache slots: startup steps `host_form` and `memory`'s real inputs, the Host Cache in `MoeStep::prepare`, the default fill and heat copy, joins of loading picks, the duplicate flag, the event `host_cache_loaded` and `ttiom-eval`'s wait for it; the ISTA shards unmapped | HOST-FORM, HOST-CACHE, HOST-FILL, MEM-LEDGER, READER |
| HOST-TIER/OFFLINE-MISS (extends MOE, ENGINE; three parts: LEASES, WAVES, ENGINE-CAPS) | `ttiom`, `ttiom::moe`, `ttiom::engine` | the three-way split, the skip hook, leases, demand reads, waves (`src/moe/waves.{hpp,cpp}`); the rest of `moe::HostSeam` (`touch`, `lease`, `wave_read`, `end_waves`, `transients`, `check`, `apply`; HOST-CUTOVER started it) and `moe::ReaderSeam` (`Backend::make_reader`); `placement::Tier`, `LayerStep::tiers`; `MoeOptions::host_fill`; `MoeCounters::host_picks`/`offline_picks`, `perf::Totals`' stall and demand counts, `engine::Counters`' and `Picks`' fields | `src/moe/`, `include/ttiom/placement/policy.hpp`, `include/ttiom/perf/breakdown.hpp`, `src/engine/` | `moe.host_fill` (the first `moe.*` key) | the miss path and its counters (§ 10.6), in `final.stats` and `timings.breakdown` (`docs/engine.md` § Request statistics); lifted HOST-CUTOVER's interim cap | HOST-CACHE, READER, HOSTEXP |
| HOST-TIER/MXFP4-FFN (extends HOSTEXP) | `ttiom::host` | the MXFP4 form and its K-BF16 kernel: `detail::make_mxfp4_form`, `make_mxfp4_kernel`, `mxfp4::rows_dot`; the shared `detail::PickTable` | `src/host/mxfp4_form.{hpp,cpp}`, `src/host/mxfp4_kernels.{hpp,cpp}`, `src/host/host_form.cpp` | — | the MXFP4 Host Form over Coded Pack regions and its CPU check (§ 10.5) | LOADER |
| HOST-TIER/MXFP4-KERNEL (extends HOSTEXP, ENGINE) | `ttiom::host`, `ttiom::engine` | the engine in MXFP4 mode: `DeviceParams::host_form`, `open_host_form(dir, kind)`, `LedgerInputs::copies_feed_promotions`; leased demand reads mark step progress (`MoeStep::wait_cold`) | `src/engine/`, `src/moe/moe_step.cpp` | `host.form` | the form choice at startup (one MXFP4 kernel, MXFP4-FFN's K-BF16, no activation key) and the MXFP4 ledger inputs (§ 10.5, § 10.8) | HOST-TIER/MXFP4-FFN |
| HOST-TIER/PROMOTE-FROM-RAM (extends CACHE, MOE) | `ttiom` | `cache::HostCopy`, `ExpertCache::apply(decisions, copies)` with pinned Host copies, `MoeOptions::promotion_result` | `src/cache/`, `src/moe/` | — | Promotions uploaded from a Host Cache copy (§ 5.3) | READER, HOST-CACHE |
| POLICY-IFACE (extends POLICY, MOE) | `ttiom::placement`, `ttiom` | the types of § 10.2; `static` and `strata` in three tiers; trace 2.1 | `include/ttiom/placement/`, `src/placement/`, `src/moe/`, `test/placement/sweep.{hpp,cpp}` | — | the Host Cache's decisions at the tick, the fill order, Reproducible Mode's fill wait | HOST-CACHE, READER, CACHE, POLICY |
| TRACE-REPLAY (extends POLICY's tests) | `ttiom::placement::sweep` | `sweep::replay`, `placement_sweep`, the oracle's Host Cache emulation | `test/placement/`, `test/data/placement/` | the replay's grid keys `host.bytes`, `host.form`, `host.reserve_floor` (not engine keys) | three-tier replay, felt wait, gate-mass share | POLICY |
| POLICY-TIERED (extends POLICY) | `ttiom::placement` | `TieredPolicy`, `TieredConfig`; `TieredOracle` | `include/ttiom/placement/`, `src/placement/tiered_policy.cpp`, `test/placement/` | `placement.policy` `tiered`, `placement.tiered.*` | the `tiered` decisions | POLICY |
| PREFILL-STREAM (extends MOE) | `ttiom` | the chunk-step stream path | `src/moe/`, `src/host/`, `src/cache/` | `prefill.stream_slots` (ENGINE's key, read by MOE) | stream slots and their counters (§ 10.7) | HOST-CACHE, READER, HOSTEXP |
| PREFILL-WINDOW (extends ENGINE) | `ttiom::engine` | the chunk size per chunk turn | `src/engine/scheduler.{hpp,cpp}`, `src/engine/config.cpp` | `prefill.shared_chunk_tokens`; `prefill.stream_slots`' "auto" rule | chunk growth | MOE |
| LAYER-SKIP (extends DENSE) | `ttiom::dense` | the chunk loop's layer skip | `src/dense/layer_stack.cpp`, `src/dense/step_tables.cpp` | `prefill.layer_skip` | — | MOE |
| LAYER-MAJOR-SWEEP (extends DENSE, MOE, ENGINE) | `ttiom::dense`, `ttiom`, `ttiom::engine` | the Prefill Sweep: `dense::Config::sweep_tokens`, the layer-major chunk loop, MoE `cold_sum`; the scheduler's sweep turn; the ledger's `prefill_sweep` entry | `src/dense/`, `src/moe/moe_step.cpp`, `src/engine/` | `prefill.sweep_tokens` | the sweep's per-chunk tensor sets and host buffers (§§ 3.2, 4.4, 10.7, 10.8) | MOE, HOST-CACHE, READER |
| BATCH-STREAM (extends MOE, ENGINE) | `ttiom`, `ttiom::engine` | union reads and waves at 32 rows, per-row tiers, the alternation under streaming | `src/moe/moe_step.cpp`, `src/engine/scheduler.hpp`, `src/engine/engine.cpp`, `python/src/ttiom/eval/batch.py` | — | per-Session tier and stall counters | HOST-CACHE, POLICY |
| OFFLINE-SKIP (extends MOE, DENSE; EVAL) | `ttiom`; Python `ttiom.eval` | the skip rule and substitution | `src/moe/skip.{hpp,cpp}`, `src/dense/routing.{hpp,cpp}`, `python/src/ttiom/eval/` | `moe.skip.*` | skip sets, teacher-forced NLL | DENSE |
| BENCH-HARNESS (EVAL) | Python `ttiom.eval` | the cgroup runner, matrix driver, A-B-B-A runner, report tables | `python/src/ttiom/eval/`, `python/src/ttiom/client/` | — (sets the engine's keys) | the benchmark tools | ENGINE (through `ttiom.client`) |

**Decision 20: three-tier code goes into the components it extends, with two new ones.** *Why:* the reader and the Host Cache are new objects with their own headers; everything else (the Host Pack's reader, the forms, the miss path, the ledger, the policies) extends a component whose seam it changes, so its tests stay where that component's are. *Rejected:* one new component per Sub-issue (a header directory per Sub-issue, and the seams of MOE and HOSTEXP split across them).

- **Names.** The interface names of the Epic plan and the sibling Specs are used verbatim. LOADER's Spec puts its headers "under `include/ttiom/`" without a directory: they go in `include/ttiom/loader/` (`gguf.hpp`, `io.hpp`, `model_dir.hpp`, `device_pack.hpp`, `ista.hpp`, `engram_file.hpp`), so no two components share a header directory. `TOKENIZER` keeps the single header its Spec names.
- **Config key prefixes** are the owners' (`002-ENGINE/plan.md` decision 19): `placement.*` POLICY, `cache.*` CACHE, `host.*` HOSTEXP, `engram.*` ENGRAM, `reader.*` READER and `moe.*` MOE (§ 10.9), everything else ENGINE. New keys this document adds are under their owner's prefix and listed in `docs/engine.md` by ENGINE: `device.trace_region_mib`, `threads.step_cpu`, `threads.aux_cpus` (ENGINE), `cache.write_kib` (CACHE; `cache.io_cpus` retired, § 10.9), `engram.cpus` (ENGRAM) (§ 2). The three tiers add `reader.*` (READER; the Replica keys REPLICAS's), `moe.*` (MOE), `memory.cap_mib` (ENGINE, MEM-LEDGER), `host.form` (HOSTEXP) and `placement.tiered.*` (POLICY), retire `cache.io_cpus` and four other `cache.*` keys, and make `memory.lock_host_variants` lock the Host Cache region (HOST-CUTOVER, § 10.9).
- **Hooks.** DENSE defines `MoeHook` and `EngramHook`; MOE and ENGRAM implement them. Each hook's per-layer work is split into host phases and device phases, so that DENSE can capture the device phases in its traced segments (§ 1.5). The data crossing them:
  - MoE host phases `route` and `cold` take `MoeInput`: `picks` (rows×6 int32), `weights` (rows×6 fp32) and `x_host()` (rows×5120), all host data. MoE device phases `hot` and `combine` take `MoeDeviceInput`: `x_fp8` `[1,1,R,5120]` bf16 TILE, and for `combine` the output `out` `[1,1,R,5120]` fp32 TILE. R is 32 or the chunk rows.
  - Engram host phase `upload(step, layer)` writes the layer's rows; device phase `add(layer, streams)` updates `streams` `[1,1,R,4·5120]` fp32 TILE in place before blocks 1 and 14.

### 1.2 Shared things and their owners

| Thing | Owner | Rule |
|---|---|---|
| MeshDevice | ENGINE holds it; DENSE opens it (`dense::open_device`) | Opened first and closed last by `DeviceBackend`, so every tensor (dense, KV, Engram, slots) is freed before the device closes. Everyone else gets a `ttnn::MeshDevice&` through `Context` or `LayerStack::device()`. |
| CQ0 (compute queue) | the step thread | Only the step thread enqueues on CQ0: DENSE's work, the hooks' device phases and the host phases' writes (§ 1.5). |
| CQ1 (Promotion queue) | CACHE's thread | Only Promotion writes and the device-side event waits that order them. Nothing on CQ1 is recorded to the host, so CQ1's completion-queue reader never polls (§§ 2, 5.3). |
| The MeshDevice's API mutex | tt-metal: one per MeshDevice, taken by every call on either queue | Shared by the step thread and CACHE's thread on the host, so CACHE's thread calls tt-metal only while the write gate is open (§ 2). |
| Host Cache map, free slots and slot states | HOST-CACHE; changed on the Step Thread only: at startup (`start_fill`), at `MoeStep::begin` (`commit`), in `route` (`touch`, leases, stream slots), in `cold` after the wait (`end_waves`) and at the tick (`apply`) | The fill thread only submits reads into the slots `start_fill` assigned; reader threads only set landed marks; CPU jobs read them (§ 10.3). |
| Drive pools and their queues | READER | Every O_DIRECT expert read goes through them, in priority order (§ 10.4). |
| Write gate (`ExpertCache::pause_writes`, `resume_writes`) | CACHE; MOE closes and opens it on the step thread | Open only where the step thread makes no device call that the device waits for: around each layer's Cold Experts and from a step's `end` to the next `begin` (§ 2). |
| Device allocation | DENSE, then ENGRAM, then MOE (CACHE last) | All in `LayerStack::open` and the hooks' `prepare()`, in that order; nothing inside a step (§ 4.3). |
| The step loop | ENGINE | One request at a time (up to `sessions` with BATCH, § 8.2.5); `Backend::prefill`, `window`, `sample` on the step thread. |
| Config keys | ENGINE | One registry; the owners parse their own sections (`placement::parse_config`, `ExpertCacheConfig`, `engram::Config`, `host::ThreadPoolOptions`). |
| Usage Profile files | POLICY | `UsageProfile::save()` called by ENGINE after each step boundary at which a request that reached the backend ended, and at exit (docs/engine.md § Startup). |
| Step timeout and failure path | ENGINE | The watchdog times each step; a tt-metal error or timeout ends the request with `error`, writes `fatal` and exits non-zero (`002-ENGINE/spec.md` § Engine interface). A failed Promotion stays Cold with a warning (CACHE). |

**Startup order** (ENGINE § Startup): the config event; the Model Directory (the Host Pack's checks with it; no Host Variant is mapped), tokenizer and Engram File; the Host Form (`host::make_host_form`, § 10.5); the reader (its pools, calibration and Replica check, § 10.4); the memory ledger and its print `memory_ledger` (§ 10.8), before the device opens; then `dense::open_device` and `LayerStack::open`, which uploads the dense weights, allocates the KV cache and DENSE's buffers, calls `EngramStage::prepare`, then `MoeStep::prepare` (`HotExpertFfn`'s fixed buffers and the Host Form's kernel buffers, the Host Cache region, mapped and locked with its reserve slots faulted in now that the dense upload's transient is freed (§ 10.3), then `ExpertCache::budgets()`, `Policy::initial()` with the scan-output sizing of § 4.3, the scan outputs, and the `ExpertCache` constructor: the last allocation), and finally captures the traces (§ 6.3); `ready`; then, in the background, the initial Hot Experts load on CQ1 (`MoeStep::load_initial_experts`) and the Host Cache fill through the reader (§ 10.3), each with its event (`cache_loaded`, `host_cache_loaded`). Of the files, startup waits only for the dense weights; the allocations and the capture after them read nothing from disk, and no Hot Expert or Host Variant is waited for (`002-ENGINE/spec.md` § Memory and placement): an expert not yet loaded is Offline. Reproducible Mode waits for both loads before `ready`.

### 1.3 Device open

`ttiom::dense::open_device(const DeviceConfig&) -> std::shared_ptr<ttnn::MeshDevice>` (DENSE, part DEVICE), with `DeviceConfig { int device_id = 0; std::size_t trace_region_bytes = 160 MiB; int command_queues = 2; std::size_t l1_small_bytes = 0; std::vector<int> metal_thread_cpus; }`. An empty `metal_thread_cpus` leaves the caller's mask for the open. ENGINE maps `device.id`, `device.trace_region_mib` and `threads.aux_cpus` onto it, passing `threads.aux_cpus` as `metal_thread_cpus` (§ 2), and passes the device to `LayerStack::open(ttnn::MeshDevice&, const ModelDir&, const Config&, MoeHook&, EngramHook*)`.

- **Why DENSE opens and ENGINE holds.** The open parameters (trace region, two command queues) follow from DENSE's traces and CACHE's queue, so one function in DENSE owns them; ENGINE holds the handle because it outlives every component that allocates on the device. Rejected: `LayerStack` owning the device (DENSE's Spec today), because MOE's slot tensors would outlive it at shutdown; ENGINE calling `ttnn::open_mesh_device` itself, because ENGINE would then encode DENSE's trace needs. This changes DENSE's `LayerStack::open` signature (Open issues).
- **Two command queues.** CQ0 computes, CQ1 carries Promotion writes (§ 5.3, E3). The second queue costs no DRAM and no worker cores *(E4)*.
- **tt-metal's threads start on `metal_thread_cpus`.** `open_device` sets the calling thread's CPU mask to `metal_thread_cpus` for the open and restores it afterwards. Every thread tt-metal creates in the open inherits that mask and keeps it: 36 threads with the installed build *(E10)*. § 2 explains why that mask is all the placement they need. The threads the packages start when the program loads (Tracy's client, 4 threads) exist before any mask is set; `dense::move_other_threads` moves them at ENGINE's startup (§ 2).
- **Trace region 160 MiB**, fixed at open, taken from DRAM *(E4)*; § 6.3 explains the size.
- **Core grid** read at runtime: this card has an 11×10 compute grid (110 cores) with worker dispatch *(E4)*, not the 13×10 of tt-metal's docs. Ethernet dispatch aborts at open on this card.
- **Program cache** is on by default. The 32-row shape's programs are compiled at open, by the warm-up before trace capture (§ 6.3). DENSE's prefill chunk has one shape (R = `chunk_tokens`), warmed at open before that warm-up, and no chunk program depends on the step's valid rows, which reach the device only through the step tables; so DENSE's step allocates nothing after open. DEVEXP's prefill compiles on the first chunk that uses each grouped-row shape: an op whose shape differs gets a new program (E2: a new `num_active` adds one), so DEVEXP buckets those shapes (§ 5.2) and the set of prefill programs is bounded and compiled once per open (closing a `LayerStack` clears the program cache, § 4.3). Rejected: compiling every prefill bucket at open, which would delay `ready` for shapes a short prompt never uses.

### 1.4 ttiom's own device ops

New device ops are out-of-tree TTNN device operations in ttiom, built by ttiom's CMake against the installed packages; a `ttiom/<slug>` tt-metal branch is only for tt-metal defects (`002-ENGINE/spec.md` § tt-metal). E7 built and ran such an op.

- **Form.** A device operation struct in the descriptor style of tt-metal's `ttnn/cpp/ttnn/operations/examples/example`: `operation_attributes_t` (at least one member), `tensor_args_t`, a program factory returning a `ProgramDescriptor`, launched with `ttnn::device_operation::launch<Op>`. Buffer addresses are runtime args bound with `KernelDescriptor::emplace_runtime_args`, so a program-cache hit patches new addresses and a trace replays it. Preallocated outputs travel in `tensor_args_t` as `std::optional<Tensor>` (a `Tensor&` member breaks tt-metal's reflection-based hashing, E7).
- **Kernel sources** are embedded in the library at build time as `KernelDescriptor::SourceType::SOURCE_CODE` (CMake reads `src/ops/<op>/kernels/*.cpp` into string literals). The engine then needs no source path, CWD or `TT_METAL_KERNEL_PATH`, and the kernels always match the binary. Rejected: absolute `FILE_PATH`s into the source tree (break when the build moves; allowed in tests), installing kernels next to tt-metal's (a second install step), `TT_METAL_KERNEL_PATH` (an environment dependency). The JIT build cache keys on the source text.
- **Layouts at the rounding points.** Activations are DRAM- or L1-interleaved TILE tensors at every rounding point; ROUNDING's ops take interleaved inputs only. Sharded activations are left to PERF, since they would multiply the program variants of the first custom op without a measured need.
- **Bit-exact data paths.** A tile copy through srcA and the FPU (`copy_tile` → `pack_tile`, as in `ttnn.clone`) turns −0 into +0, as the hardware documents: with a 16-bit DST the packer's early conversion to bf16 is a rounding one, and rounding turns −0 into +0 (tt-isa-documentation `WormholeB0/TensixTile/TensixCoprocessor/Packers/FormatConversion.md` § Early format conversion; tt-metal reads DST raw only for Int8 and UInt8); with `fp32_dest_acc_en` the copy is an `ELWADD` of srcA and a srcB that tt-metal zeroes (`UNP_ZEROSRC`); `ELWADD.md` there models it as a float add of the two, and −0 + +0 is +0 under round-to-nearest, as measured on the p150a. Blackhole has no such pages; the p150a behaves the same. With `fp32_dest_acc_en` the copy also added 2^-127 to every value, changing bf16 values below 2^-115: a tt-metal defect, fixed on the tt-metal branch `ttiom/copy-tiny-neg-zero` (`002-ENGINE/TTMETAL-COPY-TINY-NEG-ZERO`), so the copy is exact on bf16-exact values other than −0 once the installed packages carry it. fp32 sources still pass through srcA as TF32 and lose 13 mantissa bits (tt-metal `tech_reports/op_kernel_dev/accuracy_tips/accuracy_tips.md`). The FPU row max (`reduce_tile<MAX, REDUCE_ROW>`) is exact on bf16-exact values other than −0, as measured on the p150a: its math-side `ZEROSRC` gives a real zero to the `ELWADD` even with the Src zero flag kept. A kernel that must keep every bit, −0 and fp32 precision included, therefore moves its values where no float conversion touches them: fp32 CBs unpacked straight to DST (`UnpackToDestFp32`, which the JIT applies to Float32 CBs only, `data_format.cpp`; a bf16 CB with it still goes through srcA) and packed by an identity conversion, or bf16 bits in UInt16 CBs, as ROUNDING's kernels do (`src/ops/rounding/kernels/`): the tile copy moves them as integers into the low 16 bits of each DST word, the SFPU widens them (`<< 16`, exact) and computes on the fp32 bits, and stores its bf16 result raw (`SFPSTORE`'s HI16 mode, not DST's fp32 encoding, which reorders the high half) for the packer's UInt16 identity, which writes each word's high 16 bits. Its block amax is a max of the sign-cleared bits (−0 counts as 0), exact for every normal value, so every amax below a variant's floor (each floor normal, ≥ 2^-123) still gives the floor's scale.
- ROUNDING's two ops are the first such ops (`ttiom::ops`, `src/ops/rounding/`). Every later op is an Issue of its own, `OP-<NAME>` under the Epic that needs it (`AGENTS.md` § Planning); § 7 names it where it marks a gap. `ttiom::ops::mxfp4_matmul` (`004-IQUANTS/OP-MXFP4-MATMUL`) is the Hot path's (§ 5.4).

### 1.5 Hook phases and the call order

A Metal trace holds device commands only: no host write, read or wait, and no host branch that changes the op sequence (§ 6). A layer's MoE and Engram work mixes both. MOE splits the picks on the host, writes the Hot pick tables, runs the Cold Experts on the CPU and writes their sum, around the Hot Experts on the device; ENGRAM writes its rows, then adds on the device. So each hook's per-layer work is split into **hook phases**: host phases, which DENSE calls between trace replays, and device phases, which DENSE calls inside its captures. They replace the single calls `MoeHook::routed` and `EngramHook::apply` of DENSE's Spec (Open issues).

```cpp
namespace ttiom::dense {
struct MoeInput {                   // host phases: one layer of one step
  const Step& step;
  int layer;                        // 0..39
  int rows;                         // valid rows
  std::span<const int32_t> picks;   // rows×6 expert ids, biased score descending, ties to the lower id
  std::span<const float> weights;   // rows×6 gate weights (unbiased, normalized, ×1.5)
  std::function<std::span<const bfloat16>()> x_host;  // rows×5120, from the staging readback
};
struct MoeDeviceInput {             // device phases: device tensors only
  int layer;
  const ttnn::Tensor& x_fp8;        // [1,1,R,5120] bf16 TILE, DENSE's buffer for the shape
};
class MoeHook : public Hook {
 public:
  virtual void route(const MoeInput&) = 0;       // H: Hot/Cold split, start the Cold Experts, write L2
  virtual void hot(const MoeDeviceInput&) = 0;   // D: the Hot Experts into the hook's Hot sum
  virtual void cold(const MoeInput&) = 0;        // H: observe, wait for the Cold Experts, write their sum (L3)
  virtual void combine(const MoeDeviceInput&, ttnn::Tensor& out) = 0;  // D: out = Hot + Cold, fp32
};
class EngramHook : public Hook {
 public:
  virtual void upload(const Step&, int layer) = 0;         // H: wait for the layer's rows, write them (E)
  virtual void add(int layer, ttnn::Tensor& streams) = 0;  // D: streams += gate · value
};
}  // namespace ttiom::dense
```

- **Device phases** enqueue device work only, on CQ0: no host write, read, wait or allocation. At the 32-row shape a device phase enqueues the same ops on the same buffers at every call, whatever the step's picks and rows. DENSE calls it once in the warm-up (after the chunk shape's warm-up) and once inside the capture, then replays the capture (§ 6.3); its per-step inputs are tensors that host phases wrote (§ 6.2). In prefill chunks DENSE calls it at every chunk, and there it may depend on what the host phases kept (DEVEXP's grouped rows), since prefill runs eagerly.
- **Host phases** enqueue no compute. They wait on the host and write preallocated device tensors on CQ0 (L2, L3, E).
- **Call order** in `LayerStack::run`, per block L (§ 3.2 lists the device work):
  1. L = 1 or 14: Engram `upload(step, L)`.
  2. Segment A_L: for L > 0, MoE `combine` of layer L−1, then Shared + routed and `hc_post` (DENSE); for L = 1 or 14, Engram `add(L, streams)`; then block L up to the staging copy (DENSE).
  3. Readback L1; top-6 and gate weights on the host (DENSE).
  4. MoE `route`: the Hot/Cold split, then the Cold Experts' start on the pool (`ColdExpertFfn::start`, the write gate still closed), then L2.
  5. Segment B_L: the Shared Expert (DENSE), then MoE `hot`.
  6. MoE `cold`: opens the write gate, runs the Policy's `observe` and the Usage Profile's count, waits for the pool (`ColdExpertFfn::wait`), closes the gate, then writes L3. The pool computes from step 4 on, alongside the L2 write, B_L's enqueue and B_L itself.

  `begin` (Engram, then MoE) comes before the embedding upload, as in DENSE's Spec. After block 39, segment H runs MoE `combine` of layer 39, Shared + routed, `hc_post` and the head; then `end`.
- **A Prefill Sweep** (§ 3.2, decision 22) calls the same phases chunk by chunk, layer-major: per layer, steps 1–4 for each chunk (with MoE `cold_sum` of layer L−1 before each chunk's segment A, and the Hot and Cold job of § 10.7), then step 5 for each chunk, then step 6 once; `begin` and `end` once per call. The phases carry the chunk (`MoeInput::chunk`, `first_row`, `chunks`; `MoeDeviceInput::chunk`), and Engram's `upload` takes the chunk's row range.
- **The Shared Expert moves after `route`.** DENSE's Spec enqueues it before `routed()`, so before the pick tables are written. In B_L it overlaps the Cold Experts and stays off the critical path. Enqueued in A_L, it would hold back the L1 readback by ≈ 0.2 ms per layer (8 ms per token, § 3.8), since CQ0 runs in order. B_L cannot start before the pick-table write, because `hot` reads the tables. Rejected: a third segment per layer for the Shared Expert alone, one more replay per layer for no gain.
- **MOE's shortcuts go at the 32-row shape.** MOE's Spec writes the Hot result straight into `out` when no pick is Cold, and the Cold sum straight into `out` when no pick is Hot: that changes the op sequence with the step's data. Instead, `hot` always writes the Hot sum buffer, `cold` always writes the Cold sum staging (zeros for a valid row without Cold picks), and `combine` always adds. Prefill chunks may skip an empty side, since they run eagerly.
- **Timings.** MOE's `layer_ms` runs from one `route` to the next `route` or `end`. With `overlap = false`, `route` starts nothing and `cold` waits for the device before it starts the pool and measures `device_ms`. `cpu_ms` is the pool job's time from its start call to its last task's end (`ThreadPool::last_job`). A job left running by an exception is waited for in `route`, at the next `begin` and in the destructor, before `x` and the Cold sum may change. A layer's step record (`TraceRecorder::step`) holds all three timings, so MOE writes layer L's record when its `layer_ms` ends: at layer L+1's `route`, or at `end` for layer 39. Rejected: ending `layer_ms` at `cold`, which would leave out the combine and the next layer's segment A, the device work that waits for the layer's Cold sum.
- **DEVEXP** splits `HotExpertFfn::run` the same way: a host part that writes the pick tables, called by `route`, and a device part that enqueues the FFN, called by `hot` (Open issues).

## 2. Threads and cores

The Ryzen 9 9950X has one NUMA node and two CCDs of 8 cores with 32 MiB of L3 each. Logical CPUs 0–7 are CCD0's cores and 8–15 CCD1's; the SMT sibling of CPU n is n + 16. The engine reads the topology at startup (`/sys/devices/system/cpu/cpu*/topology/{core_id,thread_siblings_list}`), limits it to the CPUs of its affinity mask (`sched_getaffinity`), and derives the defaults below by rule; on this machine, unpinned, the rule gives the CPU IDs shown. Under `taskset -c 0-7,16-23` (`ttiom-eval --cores 8`) it gives step CPU 0, `host.cpus` "2-7", `threads.aux_cpus` "16,18-23" and `reader.cpus`/`engram.cpus` "1,17".

| Thread or pool | Count | CPUs (this machine; rule) | Spin or block | Waits on | Config key |
|---|---|---|---|---|---|
| Step thread (ENGINE's main thread) | 1 | 0 (first CPU of the first core) | spins only while it waits inside a step for the Cold Expert pool, and when it closes the write gate, for CACHE's current write call (≤ 25 µs, E11); waits for readbacks on a condition variable; takes finished Promotions from CACHE's ready list at each commit, with no event query; blocks on the request queue between requests | readbacks (CQ0), the Cold job's end (`ThreadPool::wait`), the write call in progress at a gate close | `threads.step_cpu` (0) |
| tt-metal completion-queue readers (one per CQ) | 2 | 18–31, inherited from the open (below) | block on a condition variable; **spin** (a `std::this_thread::yield()` loop) while a read or a host-notified event of their queue is outstanding. CQ0's spins during each readback (L1, T). CQ1's never spins: nothing on CQ1 is recorded to the host (§ 5.3, E10) | outstanding reads and host-notified events (`fd_mesh_command_queue.cpp` 1037–1098, `system_memory_manager.cpp` 57–106) | `threads.aux_cpus`, inherited |
| tt-metal's other threads from the open: the JIT build pool (Taskflow, `hardware_concurrency()` = 32 workers, `tt_metal/common/executor.hpp`), the Inspector's RPC server (on by default, `rtoptions.hpp` 114–121), one thread in `epoll_wait` | 34 *(E10)* | 18–31, inherited from the open | the JIT workers run only while the step thread waits for a compile (at open, at the warm-up, on the first chunk of each prefill shape), then sleep on a futex; the RPC server sleeps 1 ms between polls (`rpc_server_controller.cpp` 110–122); the third blocks | build tasks, RPC clients | `threads.aux_cpus`, inherited |
| Tracy's profiler client (`libtracy.so.0.14.1`, linked by the installed packages), started when the program loads, named `Tracy` | 4 *(E11)* | 18–31, moved there at startup (below) | block (`hrtimer_nanosleep`, `poll`, futex) | a timer, a profiler connection | `threads.aux_cpus` |
| ENGINE's stdin reader, stdout writer, watchdog, signal thread (`sigwait`), the Prompt Cache Store's sweeper (`pc_sweeper`, while the Prompt Cache is on), the SSD Tier's writer (`pc_ssd_writer`, while `prompt_cache.ssd.dirs` is set) | 5–6 | 18–31 (the SMT siblings but those of the first two cores) | block | stdin, the output queue, a timer, signals, the next expiry or drop deadline | `threads.aux_cpus` ("18-31") |
| Cold Expert pool (`ttiom::host::ThreadPool`) | 16 | 2–17 (first CPU of every core except the first two, and the second CPU of those two) | spin after each job, then block: `host.decode_spin_us` (10,000 µs) after a decode or score layer's job, longer than the A_L between two jobs (5–8 ms), so in decode the workers never sleep; `host.spin_us` (2,000 µs) after a prefill chunk's | a job's tasks: up to 4 phases, each phase's tasks claimable once the phase before has ended; `wait` returns at the last task's end, not when every worker has checked in | `host.cpus` ("2-17"), `host.spin_us`, `host.decode_spin_us` |
| Promotion I/O (CACHE: Promotion parts through the reader into staging buffers, or a pinned Host Cache slot, § 5.3; CQ1 writes of at most `cache.write_kib` each) | 1 | the service CPUs: 1 here (§ 10.4's `reader.cpus`) | block (the reader's completions, condition variable, the write gate while it is closed); a write call spins (`yield()`) only while CQ1's queues are full | the Promotion queue, its parts' reads, the write gate, space in CQ1's queues | `reader.cpus`, `cache.write_kib` (256) |
| Reader pools (READER: one pread pool per drive, § 10.4) | Σ queue depth: 2 per 660p, 8 for the SN3000 | the service CPUs: 1 here | block (`pread`) | the drive's priority queues | `reader.cpus`, `reader.depth`, `reader.engram_drive_depth` |
| Host Cache fill (HOST-FILL, from `start_fill` to the fill's end, § 10.3) | 1 | the service CPUs: 1 here | block | a free lane (its reads' completions), page faults | `HostCacheConfig::fill_cpus` (the caller passes `reader.cpus`) |
| Engram decode readers | `engram.decode_readers` (4) | the service CPUs: 1 here | block | a per-step wake-up, `pread` | `engram.decode_readers`, `engram.cpus` (the service CPUs) |
| Engram batch readers (prefill chunks, score windows) | `engram.batch_readers` (16) | the service CPUs: 1 here | block | `pread` | `engram.batch_readers`, `engram.cpus` |
| Usage Profile saves, trace recorder | 0 (on the step thread, after each step boundary at which a request that reached the backend ended, and at exit) | — | — | — | `placement.profile.*`, `placement.trace` |

- **Device dispatch.** The step thread is the only thread that enqueues on CQ0 (DENSE's work and the hooks' phases, § 1.5). CACHE's thread is the only one on CQ1, including the Promotion writes and the event waits that order them. On the device the two queues barely touch: CQ1's writes slowed trace replays queued back to back on CQ0 by 2% *(E3)*. With one card tt-metal's dispatch and reader thread pools are pass-through (`mesh_device.cpp` 103–110): the enqueuing thread does the dispatch work itself.
- **On the host the two queues share one mutex.**
  - Every command-queue call on a MeshDevice takes the device's single API mutex: trace replays, writes, reads, event records and waits, `Finish`. The mutex is `MeshDeviceImpl::api_mutex_` (`mesh_device_impl.hpp` 134, 243), and both queues lock it through `lock_api` (`mesh_device.cpp` 1874–1881).
  - A non-pinned write holds it while it copies its payload into the issue ring (`mesh_command_queue_base.cpp` 304–310 → `buffer_dispatch::write_to_device_buffer`): ≈ 0.5 ms per 6.6 MB *(E3)*.
  - A blocking read holds it until the read lands (`enqueue_read_shards` → `finish_nolock`, `mesh_command_queue_base.cpp` 378–383, `fd_mesh_command_queue.cpp` 735–760).
  - So a step-thread call made while CACHE's thread is inside a write waits for the rest of that write. In a decode-like loop with Promotions back to back at the SSD's pace, whole-matrix writes made each step 1.7–1.9 ms slower (of 77 ms), and one small CQ0 write waited 1.1 ms *(E11)*.
- **The write gate.** CACHE's thread makes a tt-metal call (a write, an E_free wait, an E_ready record, § 5.3) only while the write gate is open. Each write call carries at most `cache.write_kib` (256 KiB, whole pages), ≈ 20 µs of copying into the issue ring.
  - MOE closes the gate at `MoeStep::begin` and after each layer's Cold Experts, before the L3 write. `ExpertCache::pause_writes()` stops new calls and returns once CACHE's current call has returned.
  - MOE opens it (`resume_writes()`) in MoE `cold`, after B_L's enqueue, around its host-only `observe` and the wait for the Cold job, where the step thread makes no device call. The job itself starts in `route` with the gate still closed: the L2 write and B_L's enqueue follow it. It also opens it at `MoeStep::end`. After `end` the step thread only enqueues behind the head's device work and waits for the token, so a call there that waits for a write costs no device time. Between requests the gate stays open.
  - So from `begin` to `end`, no device call of the step thread waits for a write. Only a close does, for at most the one capped call in progress.
  - With the gate, the E11 loop ran 0.8 ms slower per 77 ms step during back-to-back Promotions. 0.11 ms of that was waiting at closes (each ≤ 25 µs), and the rest was the Promotion traffic itself, on the link and in DRAM. No CQ0 call took longer than without Promotions, and the I/O thread kept the SSD's 1.8 GB/s *(E11)*.
  - A layer without Cold picks opens no gate, so at hit rates near 1 Promotions advance mostly between steps. If CACHE or PERF find them lagging, a readback that waits on a host event outside the mutex (`EventSynchronize` takes no lock, `distributed.cpp` 141–161) would open its ≈ 1 ms wait to the I/O thread.

  Rejected:
  - capping the write calls without a gate: `std::mutex` does not hand the mutex to the thread it wakes, so the I/O thread's next call usually takes it first, and 256 KiB calls made the step 5.1 ms slower *(E11)*;
  - 1 MiB or whole-matrix calls with the gate: each close then waits for a longer call, and the step ran 1.4–1.5 ms slower instead of 0.8 ms *(E11)*;
  - tt-metal's pinned transfer, which holds the mutex only while it writes commands but records a host event that CQ1's reader polls (§ 5.3);
  - issuing the Promotion writes from the step thread while it waits for the pool, which needs no gate but ties every write to a step, so the initial load would stall between requests.
- **tt-metal's threads stay on the SMT siblings.** A thread starts with the CPU mask of the thread that creates it, and on one card tt-metal sets no mask of its own. The open creates 36 threads with the installed build, all unnamed *(E10)*: the two completion-queue readers (`FDMeshCommandQueue`'s constructor, `fd_mesh_command_queue.cpp` 236), the Inspector's RPC server (`rpc_server_controller.cpp` 37), the JIT build pool of 32 workers, which the open's first build step creates, and one thread in `epoll_wait`. `open_device` runs the open with the calling thread's mask set to `threads.aux_cpus` (18–31, § 1.3). So all of them start and stay on the siblings, however many there are, and the JIT build gets 14 CPUs when it compiles. No thread has to be told apart from the others. Rejected:
  - pinning each reader to a CPU of its own by listing `/proc/self/task` around the open, because the open creates 36 threads, not two, the readers have no name to find them by, and a mask narrow enough for two readers would also hold the 32 JIT workers;
  - disabling the Inspector's RPC server (`TT_METAL_INSPECTOR_RPC=0`) to make the count predictable, which still leaves 35 threads *(E10)*.
- **Threads from before `main` are moved at startup.**
  - The installed packages link Tracy's client, which starts 4 threads named `Tracy` when the program loads, with every CPU in their mask *(E11)*. No mask set later reaches them.
  - So ENGINE calls `dense::move_other_threads(threads.aux_cpus)` once the config is read and before it starts its stdin reader, watchdog and signal threads (ENGINE § Startup, step 1). The function sets the mask of every thread of the process except the caller (`sched_setaffinity` on each `/proc/self/task` id).
  - At that point the only other threads are the ones the libraries started at load, whatever their number or name. E11 moved the 4 Tracy threads to 16–31 this way. They block but wake on timers, so on CPU 0 or 2–17 they would preempt the step thread or a pool worker.
  - The function lives in DENSE, beside `open_device`, so that DENSE's test below runs the same code as ENGINE.
  - Rejected: finding them by name, which breaks when a library adds or renames a thread; and requiring packages built without Tracy, which ttiom does not build.
- **A test guards it.** That tt-metal creates its threads inside the open, so that none starts later from the step thread pinned to CPU 0, is what E10 observed with this build. DENSE's device test `dense_device_threads` first calls `move_other_threads` as ENGINE does. It then lists the process's threads after the open and after the warm-up, and fails if any thread that ttiom did not start may run on `threads.step_cpu` or on a CPU of `host.cpus`.
- **Spinning.** Three kinds of threads spin, each on logical CPUs where no other thread spins:
  - the step thread on CPU 0, while it waits for the Cold Expert pool and, at a gate close, for CACHE's current write call (it waits for readbacks on a condition variable, `wait_for_outstanding_reads`);
  - the Cold Expert pool on CPUs 2–17, one worker per CPU, through a whole decode step (`host.decode_spin_us`);
  - CQ0's completion reader on one CPU of 18–31, during each readback (L1, T). The other threads on 18–31 do not spin:
    - CQ1's reader, Tracy's threads and ENGINE's auxiliary threads block;
    - the Inspector's RPC server sleeps 1 ms between polls (it polls without sleeping only for 10 ms after a client request, i.e. while tt-triage queries it);
    - the JIT workers run only during a compile, while the step thread waits for it and no readback is outstanding.

  CQ1's reader never spins, because nothing on CQ1 is recorded to the host (§ 5.3). E_free and E_ready are device-only events, and the slot writes are plain non-blocking writes, which record nothing. In E10's 20 Promotions, CQ1's reader ran for 0.000 ms with a device-only E_ready, and for 6.3 ms (≈ 0.3 ms per Promotion) with an E_ready recorded to the host.

  On the service CPUs the reader pools, the fill thread and the Engram readers block; CACHE's Promotion thread spins only while CQ1's queues are full.

  So no logical CPU has two spinning threads. A core can have two: the step thread on 0 and the pool worker on its sibling 16 while the step thread waits for the pool, and CQ0's reader may run on the sibling of a pool worker's core, which slows the reader a little during each ≈ 30 µs readback. A logical CPU never has two.
- **Pinned threads fit:** the step thread, the service CPU (CACHE's Promotion thread, the reader pools, the fill and the Engram readers, all blocking) and 14 pool workers take the 16 first CPUs, and 2 more pool workers the siblings of the first two (16, 17). Every other thread, tt-metal's and Tracy's included, floats on the siblings 18–31, where only CQ0's reader spins.
- **Decode and prefill use the same Cold Expert pool** of 16 workers: one per core from the third, plus the siblings of the step thread's and the service core's CPUs, which spin little (the step thread only while it waits for the pool, the service CPU's threads only while CQ1's queues are full). In decode the kernels are AVX-512/VNNI and weight-bandwidth bound, so a second worker on a pool core adds little, and those siblings stay free for the auxiliary threads. Prefill's Cold FFN is compute-bound: the two extra workers give it ≈ 5 % at no measurable decode cost, the step thread's own host time rising by ≈ 0.8 ms per decode step with a worker spinning on its sibling (`docs/PERF.md` § Host kernels, Pool size and placement). Strata uses the physical cores minus the host core and two more (`research/strata-engine-facts.md` § 4); ttiom keeps one core for the step thread and one for the service CPUs.
- **The service core** (decision 17 below) holds every blocking I/O thread: the reader pools, CACHE's Promotion thread, the fill thread and the Engram readers. They mostly sleep in `pread` (≈ 0.017 CPU-s per GB read, `.cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md`), and CACHE's Promotion thread copies a Promotion's bytes through the issue ring at ≈ 13 GB/s while the gate is open *(E3)*, so one core takes them all off the pool's cores.
- The rule over the topology: the step thread takes the first CPU of core 0; core 1 is the **service core**, and its CPUs that the pool does not take are the service CPUs (`reader.cpus`, `engram.cpus`); the pool takes the first CPU of every other core and, with SMT and more than 8 cores, also the second CPU of cores 0 and 1. tt-metal's threads, the threads from before `main` and ENGINE's auxiliary threads take every other CPU (`threads.aux_cpus`). Without SMT, the service CPU is core 1's only CPU, and tt-metal's threads and the auxiliary threads float on every CPU but the step thread's. CQ0's reader may then poll on a pool worker's CPU, which only machines without SMT accept.
- **On an 8-core/16-thread Zen 5** (one CCD, siblings n + 8) the rule gives the step thread 0, the service CPUs 1 and 9, a pool of 6 workers on 2–7, and `threads.aux_cpus` 8 and 10–15, all on one L3; no spinning threads share a logical CPU, as here. With 8 cores the pool takes no siblings, so the service core keeps both its CPUs. No cap is needed. On this machine a pool of 8 is DRAM-bound like 14 in decode (`cold_ms` +3 %), but prefill's compute-bound Cold FFN loses a third, and the CCD placement of a small pool changes nothing measurable, so the rule stays one worker per core from the third (`docs/PERF.md` § Host kernels, Pool size and placement).

**Decision 17: one service core for every blocking I/O thread, the pool's CPUs a parameter.** The core budget on this machine's 16 cores: Step Thread 0; service CPU 1; pool workers 2–17 (2–15 and the siblings 16, 17 of cores 0 and 1); auxiliary 18–31. On 8 cores: Step Thread 0; service CPUs 1 and 9; pool workers 2–7; auxiliary 8 and 10–15. The worker counts are a parameter (`host.cpus`), which keeps its rule in both Host Forms: there is no MXFP4 default, and a per-form default goes to FINAL-BENCH's hardware-defaults table only if it measures a gain. `reader.cpus` and `engram.cpus` default to the service CPUs; v1's lock thread goes with the ISTA mapping. *Why:* the reader's threads sleep (≈ 0.12 of a core at 7.2 GB/s from three drives, `.cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md` § CPU cost), so one core is enough for them, Engram's readers and the fill (`.cswd/issues/005-SSD-STREAMING/plan.md` decision 7), and the pool keeps every other core. **Risk:** on 16 cores Engram's 20 readers share CPU 1 with the reader pools (≈ 0.1 s of CPU per warm 2,048-row chunk, an estimate); `engram.cpus` stays a key to move them back to the siblings if PERF measures a loss. *Rejected:* a core per drive pool (the pool would lose a core for 2 % of one); the Engram readers on the pool's siblings as in v1 (they would then share cores with the workers that the decode kernels spin on, and the Epic's budget puts them on the service core).

## 3. Per-layer data flow

### 3.1 Modes and shapes

| Mode | Device shape R | Valid rows | Logits | Picks count toward heat | Swap tick |
|---|---|---|---|---|---|
| Decode | 32 (ADR "Decode uses full 32-row tiles") | 1 | last row: greedy on the device, otherwise read back and sampled on the host (§ 3.6) | yes | after each step |
| Score window | 32 | T ≤ 16, teacher-forced (`002-ENGINE/plan.md` decision 5) | every valid row, read back | yes (phase `score`, treated as decode) | after each window |
| Prefill chunk | `prefill.chunk_tokens`, **default 2,048** | up to R, chosen per chunk (§ 8.2.5 rule 1); a shorter chunk padded | none, or the last row for the prompt's last chunk | yes | none between chunks; once after the prompt |
| Prefill Sweep | R, the chunk shape | up to `prefill.sweep_tokens` in one call, run as W = ⌈rows / R⌉ chunks of up to R rows, layer by layer (§ 3.2, decision 22); only where a grown chunk may run (§ 8.2.5 rule 1) | as a prefill chunk: none, or the last row when the call ends the prompt | yes, per chunk | none |

- **Default chunk 2,048 rows.** Prefill is bound by the Cold Experts on the CPU: in a 2,048-row chunk nearly every one of a layer's 384 experts is picked (2,048 × 6 / 384 = 32 rows each on average), so each Host Variant is read once per chunk and decoded once per 8 of its rows (ttiom's AVX-512 IQ×Q8_K rows, `docs/PERF.md` § Host kernels). A 2,048-row chunk reads the Host Variants half as often per token as a 1,024-row one, for ≈ 1.09 GB more scratch and ring KV than 1,024 rows (42 slots: 580 instead of 622). Strata uses 1,024–8,192 (`research/strata-engine-facts.md` § 5). A chunk over 256 rows must be a multiple of 256, the indexer's score blocks (open refuses others). PERF retunes it; the scratch follows the configured value at open (§ 4.4). Under streaming, where the SSD is the bound, a grown chunk (e.g. 8,192) reads each Offline Expert once per more rows (`docs/PERF.md` § Prefill chunk growth); FINAL-BENCH's per-hardware defaults set it per config.
- **Grown and shared-size chunks share the R shape.** R is `prefill.chunk_tokens`; while another Session has a part ready a chunk takes at most `prefill.shared_chunk_tokens` rows (§ 8.2.5 rule 1) and runs at the R shape with padding rows, like the last chunk. Rejected: a third shape for shared-size chunks, whose buffers would cost about another 1.5 GB of Expert Cache.
- **Prefill Sweep (LAYER-MAJOR-SWEEP).** Where a grown chunk may run, the call can take up to `prefill.sweep_tokens` rows and run them as W chunks of the R shape layer by layer: per layer each chunk's attention, then one MoE job over all W chunks' rows, so each Offline Expert is read once per sweep instead of once per chunk (§ 10.7). It is for prompts longer than the chunk: a 32,768-token prompt at chunk 8,192 reads the Offline set 4 times (≈ 217 GB a pass at MXFP4 / 64 GB, `docs/PERF.md` § Prefill chunk growth run (d)), a 32,768-row sweep about once. At a prompt the chunk already covers it saves only the bytes of the slots it gives back (`.cswd/issues/005-SSD-STREAMING/LAYER-MAJOR-SWEEP/research/sweep-arithmetic.md`, not committed). The shape stays R: a grown chunk costs ≈ 890 KB of device memory per added row (2,048 → 8,192 rows cost 291 slots, PREFILL-WINDOW), a sweep ≈ 140 KB per row past its first chunk (§ 4.4). Rejected: growing the chunk past 8,192 for long prompts, and a third shape (the Epic's Exclusions).
- **Short prompts and the last chunk.** A prefill step of at most 32 rows runs at the 32-row shape (the decode shape and its traces, with phase `prefill`); a longer one runs at the chunk shape with padding rows. Padding rows get zero input and never write KV, compressor or indexer state (DENSE). Rejected: always padding to 2,048 rows (≈ 0.3 s of device time for a 10-token prompt) and Strata's rule of feeding prompts under 96 tokens as 16-row windows (a third shape to size and trace).

- **Prefill layer-skip (`prefill.layer_skip`, off by default; 005-SSD-STREAMING/LAYER-SKIP).** Let S be the first layer with compress ratio 1 (20 here) and T = (n_layers − 1 − S)(window_size − 1) + 1 (2,414), both from `inference/config.json` (`dense::skip_layout`). A generate prompt's chunk of more than 32 rows that ends at or before X − T, X the next mark or end of prompt with the Prompt Cache on, else P (`Step::full_from` = its rows; with the cache on the T rows before each mark and before the end of prompt run every layer, so their Restore Points are exact, § 8.2.5 rule 7), runs layers 0 .. S − 1 and segment A_S, nothing after: no routing, B_S, layers S + 1 .. n_layers − 1 or H. Exact (`LAYER-SKIP-CHECK` findings): past S no layer owns compressed KV or index keys, all read S's, and the index sources score their own row only, so a row reaches other rows only through each layer's window of W rows; the last row's output at layer S + k needs rows from P − 1 − k(W − 1), so rows before P − T need from S only the attention-side writes A_S makes (its ring, compressed KV, index keys, candidates). Window slots of layers past S that skipped rows leave stale are read only by the boundary rows nothing needed reads. Chunk boundaries stay as without the key (top-k ties depend on `valid_len`); grouped Hot rows are independent of the other rows' picks (`devexp_device`), Cold and dense ops per row. A Prefill Sweep (a call over the chunk, § 3.2) never skips, wherever it ends; where sweeps run, only the calls of at most the chunk (the shared size beside another request's parts) skip. *Why:* a sweep reads each Offline Expert once for all its chunks, and the tail rows still need nearly every expert of the layers from S on, so cutting the call at P − T would read the experts of layers 0 .. S − 1 a second time, more than the skip saves in an SSD-bound cell; skipping per chunk inside the sweep would need MOE's one Cold job and the sweep's per-layer loop to run a subset of the chunks past S (not done). Rows that skip add no picks, heat, Usage Profile counts, trace records or reads from S's FFN on: the result is bitwise the same in Reproducible Mode, while outside it the heat differs and so may later Promotions. Score requests, decode and short-prompt parts never skip.

### 3.2 One layer, in order

The same sequence runs in every mode; D is device work on CQ0 (the step thread enqueues it), H host work, S a sync point where the host waits for the device. Transfers are numbered for § 3.7; the hook phases are those of § 1.5.

0. **D (head of segment A): the previous layer's combine** (step 6 of layer L−1), and before blocks 1 and 14 the Engram add (§ 3.5). Block 0's segment starts instead by tilizing the embedding rows (E0) into the streams.
1. **D (segment A, § 6): hyper-connections, attention, router.**
   1. `hc_mixes` for attention: RMS statistic over the flattened 4 × 5120 fp32 streams, fp32 projection by `hc_attn_fn` [24, 20480], Sinkhorn split into pre, post and comb (`model.py` 950–957). The streams are fp32 from the embedding to the head.
   2. `hc_pre` with the **lagged pre-mix**: block L's attention input uses the pre-mix produced by block L−1's FFN `hc_mixes`; block 0 uses a one-hot mix (`make_identity_pre_mix`, `model.py` 1162–1166). The pre-mix of the attention computed in step 1.1 is kept for this block's FFN (`model.py` 970–996).
   3. `attn_norm`; attention (§ 3.3): q and kv LoRA projections with FP8 rounding before each FP8-weight matmul, norms, RoPE, the window ring write, the compressor and indexer on their layers, `sparse_sdpa` over the layer's KV group, inverse RoPE, FP8 rounding, grouped `wo_a`, `wo_b`.
   4. `hc_post` (attention) into the streams; `hc_mixes` for the FFN; `hc_pre` with the attention's pre-mix; `ffn_norm` → `x` bf16; FP8 rounding → `x_fp8`.
   5. Router scores in fp32: `sqrt(softplus(x · W_gateᵀ))` (HiFi4, fp32 accumulation), unbiased. `x` (bf16) and the scores (fp32) are copied into the row-major **staging tensor** `[R, 2,944]` fp32: `x` fills each row's first 10,240 B through a bf16 view `[R, 5,888]` of the same pages, the scores its last 384 fp32 columns.
2. **S, transfer L1 (readback):** the step thread reads the step's valid rows of the staging tensor. This is the layer's one blocking round trip.
3. **H: routing (DENSE) and MoE `route`** (§ 3.4). Top-6 by biased score and gate weights; then MOE's Hot/Cold split by `ExpertCache::slot` (with the Host Cache, a split into Hot, Host and Offline, then the opt-in skip rule, the leases and the demand reads, § 10.6), `x` to fp32 and the start of the Cold Experts on the pool (step 5's work, from here on), then **transfer L2 (write): the Hot pick tables** for this layer (slot mask and weight table at the 32-row shape; DEVEXP's grouped-row tables in prefill).
4. **D (segment B): Shared Expert and MoE `hot`.** Shared Expert on `x_fp8` (`w1`, `w3`, `clamped_silu_glu`, FP8 rounding, `w2`), then `HotExpertFfn`'s device part over the slots into the Hot sum (fp32) (§ 5.4).
5. **H, from step 3 on, while the device runs step 4: the Cold Experts; MoE `cold` waits for them.** The Cold Experts on the Cold Expert pool (started in `route`; `cold` opens CACHE's write gate after B_L's enqueue and waits, § 2) from the staged `x` rows, summed per row in ascending expert id; the same job computes the Offline Experts as their reads land, in waves when the reserve runs out (§ 10.6), so `cold` still waits once; then **transfer L3 (write): the Cold sum**, the valid rows only, into a row-major fp32 staging tensor `[R, 5120]` (§ 3.7).
6. **D (segment C, the head of the next layer's segment A): MoE `combine` and `hc_post`.** Tilize the Cold sum staging; routed = Hot + Cold (MOE); FFN output = Shared + routed, in that order (`002-ENGINE/plan.md` decision 11); `hc_post` (FFN) into the streams (DENSE); the FFN `hc_mixes`' pre-mix becomes the next block's attention pre-mix.

After block 39: segment H runs layer 39's step 6, the final `hc_pre` with block 39's FFN pre-mix (`model.py` 1272; there is no separate head mix), `norm`, the head, and sampling or logits (§ 3.6).

How the modes differ along that sequence:

| Step of § 3.2 | Decode | Score window | Prefill chunk |
|---|---|---|---|
| 1 (device, segment A) | replay of the traced segment; 1 valid row; ratio-2 compressors emit on odd positions only (§ 3.3) | same traces; T ≤ 16 valid rows, each attending to its own window and visible compressed positions | eager ops at R = 2,048; KV, compressor and index-key rows written for every valid row; a compressed position becomes visible once its group completes |
| 2 (readback L1) | row 0 | T rows | all valid rows (45 MB at 2,048) |
| 3 (routing) | 6 picks | 6 × T picks | 6 × rows picks; heat counts per expert (`LayerStep`, phase `prefill`) |
| 3 (L2 write) | slot mask and weight table, whole (S_l × 4 KiB + 2·S_l B: ≈ 132 KiB at S_l = 33) | same | DEVEXP's grouped-row tables |
| 4 (Shared + Hot) | traced segment B: scan-mode slot mask | same | eager, rows grouped per slot (DEVEXP) |
| 5 (Cold, L3 write) | ttiom's AVX-512 IQ×Q8_K rows (bit-identical to ggml's vec_dots), one row per Cold pick, spread over the pool; 1 row written; the same path for every row of every mode: no expert reaches the tiled threshold, so a row's bits do not depend on the other rows (§ 8.2.7 row 1) | rows batched per expert (ttiom's AVX-512 rows, each weight block decoded once per 8 of an expert's rows); T rows written | rows batched per expert, the same kernels; skipped without a Cold pick |
| 6 (combine) | traced, at the head of the next segment A | same | eager |
| after block 39 | head and greedy `argmax`, 1 token read back; non-greedy: the row's logits read back and sampled on the host | head for every row, logits read back | nothing, or the last row's head and sampling for the prompt's last chunk |

**Prefill Sweep.** One call of n rows of one Session (R < n ≤ `prefill.sweep_tokens`), cut into W = ⌈n / R⌉ chunks c = 0 … W − 1 of R rows (the last one possibly shorter, padded), runs the sequence above layer by layer. Each chunk keeps the prefill-chunk column of the table; only the order changes:

1. **Once, at the start:** Engram `begin` and MoE `begin` over the sweep's Step (all n rows); DENSE computes every chunk's step tables on the host; at `sessions` > 1 the Session's window KV moves into the chunk ring (§ 8.2.1), once.
2. **Per layer L, for c = 0 … W − 1:** DENSE binds chunk c's tensor set (§ 4.4), writes P from chunk c's tables (`StepTables::write` writes only the tables that changed), at L = 0 E0 (chunk c's embedding rows), at L > 0 MoE `cold_sum` (chunk c's rows of layer L−1's Cold sum, L3), at L = 1 or 14 Engram `upload` of chunk c's rows; then segment A(L, c), whose head is chunk c's step 6 of layer L−1; readback L1; routing; MoE `route` for chunk c.
3. **Per layer L, for c = 0 … W − 1:** chunk c's set; segment B(L, c): the Shared Expert, then MoE `hot` for chunk c.
4. **Per layer L, once:** MoE `cold`, the one wait for the layer's Cold job over all n rows (§ 10.7, decision 24).
5. **After layer 39:** the last chunk only: `cold_sum` and segment H. The other chunks' layer-39 FFN output reaches nothing: they have no logits, and their KV rows were written by attention. Then at `sessions` > 1 the window KV back out of the chunk ring, once; Engram and MoE `end`.

- **Why the order gives each chunk the inputs of its chunk step.** A(L, c) reads only layer L's state and chunk c's own tensors. Layer L's window ring (S = 128 + R slots, § 3.3) holds what A(L, 0 … c − 1) wrote, as in chunk order; its ratio-2 compressor state is written by A(L, c − 1) only; its KV source's compressed rows and index keys of later chunks lie past chunk c's visible counts and valid lengths, which every reader respects (§ 10.7, Accuracy); its index source's top-512 and layer 20's candidate blocks are chunk c's own, kept per chunk (§ 4.4). Layer L+1 of chunk c needs only chunk c's step 6 of layer L. At `sessions` > 1 the chunk ring keeps the last S positions of each layer across the chunks, so the copies between chunks, which a sequence of chunk steps makes, would move the same bits out and back (§ 8.2.1).
- **What DENSE keeps per chunk:** the device tensor set of § 4.4; the host step tables (8,232 B a row, `src/dense/step_tables.hpp`:36–63), written into the one set of step tables per (layer, chunk); the chunk's embedding rows, gathered at L = 0. Positions advance once, by n, after the call. `last_step` is the sweep's Step and the last chunk's tables give `head_row`, so `logits()` and `sample` see the sweep's last row, as after a prompt's last chunk. Every host write of step 2 is followed in CQ0's order by that chunk's blocking L1 readback, so DENSE reuses its per-shape host buffers (staging, E0 rows) chunk by chunk as a chunk step does (§ 3.7); what spans the chunks is MOE's job input and Cold sum and ENGRAM's rows (§ 10.8).
- **ENGRAM over a sweep:** `begin` hashes the sweep's n tokens once and issues both layers' reads for all of them; the Session's hasher carries its last 3 tokens across the chunk boundaries as it does across chunk steps, so the rows are the chunk steps' bits. `upload` writes chunk c's rows of the n into the one `[R, 6144]` staging. *Rejected:* a Lookup step per chunk, since layer 14's rows of chunk c are needed after the next chunk's `begin` replaced them: keeping them costs the same memory, and hashing again would advance the hasher twice.
- **Interface.** `LayerStack::run` takes the sweep's Step: a prefill Step of one Session of up to `dense::Config::sweep_tokens` rows (`check_step` rule 4, § 8.2.4: ≤ `sweep_tokens` instead of ≤ `chunk_tokens` in a step of one Session); up to R rows it is a chunk step as before. The hook phases gain the chunk: `MoeInput::chunk`, `chunks` (W) and `first_row` (c · R, the chunk's first row among the n); `MoeDeviceInput::chunk`; a host phase `MoeHook::cold_sum(const MoeInput&)`, chunk c's L3 write; `EngramHook::upload(step, layer, first_row, rows)`; `Context::sweep_tokens`. A chunk step is the case W = 1: chunk 0, and `cold` writes L3 itself, as today.

**Decision 22: a Prefill Sweep is one call of W chunks at the R shape, layer by layer, with every chunk's segment B after the layer's segments A.** *Why:* one call keeps the Epic's Exclusions (no yielding between a sweep's layers, § 8.2.5) and lets the step watchdog time it as one backend call; the R shape keeps each chunk's ops, tables and buffers, so its bits (§ 10.7) and no third shape; B after all the A's lets the device run every chunk's Shared and Hot Experts while the CPU runs the layer's one Cold job, which can start only once every chunk's picks are known, as a chunk step overlaps B_L with its Cold job (prefill Σ B_L 3,364 ms per 2,048-row chunk in Coded Form, `docs/PERF.md` § Hot Experts in Coded Form; ≈ 17 % of PREFILL-WINDOW run (c)'s compute-bound time if B waited for the job). *Rejected:* a sequence of calls, one per chunk and layer (ENGINE could run other calls between a sweep's layers: the excluded per-layer yielding, and state held across calls); B right after each chunk's A (the CPU would idle while the device runs W − 1 chunks' B, ≈ 50 s of a 32,768-row sweep, an estimate from the same 3,364 ms); segment H for every chunk (work no output reads); a `sweep` entry point beside `run` (two calls for one kind of Step).

### 3.3 Layer kinds and shared attention state

From `inference/config.json`: `compress_ratios` 0 for layers 0–1 (window only), 2 for 2–19, 1 for 20–39; KV sources 2/8/14/20; index sources 2/8/14/20/24/28/32/36; candidate source 20. `SharedAttentionRuntime` (`model.py` 1169–1183) hands each layer the compressed KV, index keys, top-k indices and candidates of the latest source, so layers run in order.

| Layers | Reads compressed KV of | Writes compressed KV and index keys | Computes top-512 | Uses the top-512 of | Candidate mask |
|---|---|---|---|---|---|
| 0, 1 | — (window only) | — | — | — | — |
| 2 | 2 | yes, one row per 2 positions | yes | 2 | — |
| 3–7 | 2 | — | — | 2 | — |
| 8 / 14 | 8 / 14 | yes, one row per 2 positions | yes | 8 / 14 | — |
| 9–13 / 15–19 | 8 / 14 | — | — | 8 / 14 | — |
| 20 | 20 | yes, one row per position | yes | 20 | computes the top 2,048 blocks of 8 (`select_candidate_blocks`, `model.py` 584–611) |
| 21–23 | 20 | — | — | 20 | — |
| 24 / 28 / 32 / 36 | 20 (its index keys too) | — | yes, with its own `wq_b` and `weights_proj` | itself | applies layer 20's |
| 25–27 / 29–31 / 33–35 / 37–39 | 20 | — | — | the index source before them | — |

- **KV groups.** `sparse_sdpa` reads one KV tensor per call, addressed by index *(E1)*. So the window rings and the compressed rows of one KV source share one row-major bf16 tensor `[1, 1, T_g, 512]` per **KV group**: {0, 1} (2 rings), {2..7}, {8..13}, {14..19} (6 rings + 65,536 compressed rows each) and {20..39} (20 rings + 131,072 rows). The rings come first, the j-th layer's at row j·S (its ring base), then ⌈`context_length` / ratio⌉ compressed rows at the group's compressed base, |layers|·S. Each layer's index list is the ring slots of its 128-position window (offset by the ring's base), then its top-512 compressed rows (offset by the group's compressed base), then a sentinel tail; `sparse_sdpa` needs valid entries first and sentinels only at the end *(E1)*. Rejected: separate window and compressed tensors with two attention calls, which needs a log-sum-exp merge that no op provides.
- **Window rings of S = 128 + max(32, `chunk_tokens`) slots** (2,176 at the default chunk, 160 at the 32-row minimum). Position q lives in slot q mod S. A step writes all its rows into the ring before attention, so a row at p0 still needs p0 − 127 while the step writes up to p0 + rows − 1; S ≥ rows + 127 keeps every needed slot (`002-ENGINE/DENSE/TABLES` `research/step-table-rules.md`). S = 128 would let row 15 of a 16-row score window overwrite a slot that row 0 reads. With `sessions` > 1 each Session has a ring of 160 slots and one Session at a time prefills on a chunk ring (§ 8.2.1). The host computes each row's slots and every write target (TABLES' step tables, in P, § 3.7).
- **The ratio-2 compressor** emits a compressed row only when its group of 2 positions completes, i.e. every other decode step. The compressor runs every step. Its state keeps the one value a later step reads: slot 0, written only from the step's last row when that row's position is even (its group continues into the next step); the next step's odd row pools with that slot, and odd positions write no state (TABLES' `state_rows2`, `002-ENGINE/DENSE/TABLES` spec § Step tables). It writes the pooled row (and its index key) to row `pos div 2`, from an odd position or from an even one that ends the step; the row only becomes visible when the indexer's valid length (a device tensor, the count of complete groups) passes it, so a partial row written early is overwritten by the complete one a step later. One sequence of ops therefore serves both parities (§ 6). Layer 20's ratio-1 compressor emits every step.
- While at most 512 compressed positions are visible, top-512 keeps all of them (`model.py` 579).

### 3.4 Router, Hot/Cold overlap and combine

- **Top-k on the host** *(E8)*. The device computes the fp32 scores; the host adds the router bias (selection only), takes the top 6 by biased score (ties to the lower id), normalizes the unbiased scores of the picks (+1e-20) and scales by 1.5 (`model.py` 794–829). `ttnn::topk` accepts fp32 and 384 columns, but the picks and weights must reach the host anyway (Cold Experts, `MoeInput`, the Placement Policy), the weights need a gather of the unbiased scores, and `topk.hpp`/`gather.hpp` are missing from the installed headers. The scores add 1,536 B per row to a readback that happens anyway. With skip substitution on (`moe.skip.substitute`, OFFLINE-SKIP), `route_rows` sorts to `moe.skip.substitute_top` instead of 6 by the same total order, so the picks and weights are bitwise unchanged, and hands MOE ranks 7 … M with their weights over the picks' sum (`MoeInput::alternates`, `dense::Config::alternates`); otherwise it computes none.
- **Picks map to slots on the host** (`ExpertCache::slot`, DEVEXP's `HotPick.slot`, MOE step 1), in MoE `route`. It writes the layer's Hot pick tables into preallocated device tensors (L2): for the 32-row shape the slot mask `[1,1,1,S_l]` bf16 and a weight table `[1,S_l,32,1]` fp32 TILE (slot s, row r: the gate weight of r's pick in s, else 0; one 4 KiB tile per slot, so `ttnn::multiply` broadcasts it over the columns), two writes; for prefill chunks DEVEXP's grouped-row tables (slot ids, row maps, weights). Rejected: a device slot map updated at the swap tick (§ 5.2).
- **Offline picks** take the same overlap: their leases and demand reads are issued in `route` before the job starts, the job computes them as they land, and `cold`'s one wait covers them (§ 10.6).
- **Overlap** (after Strata's sync path, `ds4_model.cu` L10142–10325, `research/strata-engine-facts.md` § 4): the device runs the Shared Expert and the Hot Experts (segment B) while the CPU computes the Cold Experts (MoE `cold`); the host then writes the Cold sum (L3) and the combine follows in segment C. The routing weight multiplies h before `w2` on both sides (`model.py` 843–853).
- **Combine order** (Reproducible Mode, `002-ENGINE/plan.md` decision 11: Hot and Cold outputs combined in a fixed order):
  - the Cold side sums a row's experts in ascending expert id (HOSTEXP), whichever tier supplied their bytes and whatever their arrival order (§ 10.5, decision 12);
  - the Hot side sums in **slot order**: the scan output has one place per slot (`[S_l, 32, 5120]`, E2) and carries no expert order, so DEVEXP reduces over the slot dimension in a fixed order; prefill's grouped rows add in the same slot order;
  - then routed = Hot + Cold; then Shared + routed.

  Slot order is fixed whenever residency is. In Reproducible Mode `StaticPolicy` never promotes, the initial load completes before the first request, and CACHE gives the i-th load of a layer (in `Placement::loads` order) slot i (§ 5.3), so the order repeats from run to run. Outside it, Promotions change which experts are Hot anyway. Rejected: the ascending expert id that DEVEXP's Spec promises for the Hot side, which needs a per-row slot list sorted by expert id in L2 and a device gather of each row's six outputs before the sum, extra device work per layer to change fp32 rounding only. The all-CPU run (decision 12) has 0 slots: segment B runs only the Shared Expert and the Hot sum stays 0.
- **The Cold sum is written in every decode and score step**, the valid rows only, zeros for a row without a Cold pick, so the traced segment C always adds the current step's values (§ 3.7). Prefill skips the write and the add when a chunk has no Cold pick.

### 3.5 Engram

- **CPU, from the step's start:** `EngramStage::begin` hashes the step's tokens (24 rows per token and Engram layer), each with its own Session's last 3 tokens (`SessionHashers`, one `Hasher` per Session; position 0 or `EngramStage::reset(session)` starts a Session over), and issues the row reads for both layers at once, since they need only token IDs; `upload` waits only for its own layer's rows. Readers: § 2; each hints its task's rows with `POSIX_FADV_WILLNEED` before its preads, so a step's uncached rows are read from the SSD at once. Layer 1's rows are due ≈ 2.3 ms after `begin` in Decode; Promotion reads on the same SSD queue ahead of them, which v1's 1 MiB staging reads kept short (`docs/PERF.md` § Components); with the reader, Engram's drive keeps a lane free of expert reads (`reader.engram_drive_depth`, § 10.4).
- **Host phase `upload`, before segment A of blocks 1 and 14:** the dequantized rows (bf16 `[rows, 6144]`), the valid rows only, are written into a row-major staging tensor (transfer E).
- **Device phase `add`, at the head of that segment:** tilize the rows, FP8-round them (ROUNDING), project them by `wkv` into key (4 × 5120) and value (5120), compute the gate per (row, stream) in fp32, and `streams += gate · value` (`model.py` 328–365). After `wkv` it runs one 32-row block (one tile row) at a time: within a tile row each stream of `streams` and each key block of `kv` is a contiguous page range, so the 4 streams are dim 1 of page views (`hc::page_view`) with no slices or concats; the block's 12 row sums (h·h, k·k, h·k·qk per stream) are one reduce over 12 tile rows, and the gate chain and the `addcmul` run on `[1,4,32,·]` views, about 20 programs per block. Rejected: the whole R at once, since past one tile row key and value interleave (slices again) and the fp32 scratch grows with R (≈ 0.7 GB at 2,048 rows, taken from the Expert Cache).
- **`wkv` runs on the device in bf16** (exact FP8 values; 629 MB for both layers, § 4) at LoFi (§ 3.9), through `ds::Linear` in 2 width-sharded chunks of 12,800 columns (§ 4.2): at R = 32 into page views of the one kv `[32, 25600]`; at R > 32 into two kv parts `[R, 12800]` (a page view cannot cut columns over several tile rows), each 32-row block typecast from both. Rejected: on the CPU, which would read 315 MB of weights per token and layer (≈ 5 ms at 60 GB/s) and add 2 × 0.32 TMAC per 2,048-row chunk to the CPU, the prefill bottleneck; in bfp8_b, which shares one exponent per 16 values and so does not hold the FP8 values exactly (the Epic keeps dense weights exact).
- **Measured lookup latency** (`engram_bench`, 2026-11-07, load 1.5–2.7, io full avg60 1.0–2.7; `Config{}`: 4 decode and 16 batch readers, unpinned; l1-inject's ids, 8 chunks of 2,048 then 256 Decode steps, while the 40-layer stack runs them). Lookup = hash + the slower layer's reads (begin → rows dequantized); wait = what `upload` waited; p50 / p99 in ms:

  | Page cache, step | lookup | wait L1 | wait L14 | stack step | distinct rows |
  |---|---|---|---|---|---|
  | warm, decode | 0.039 / 0.069 | 0.000 / 0.001 | 0.000 / 0.001 | 245 / 245 | 48 |
  | warm, 2,048-row chunk | 9.8 / 12.6 | 0.000 / 0.001 | 0.000 / 0.001 | 4,858 / 5,436 | 64,749 |
  | cold (`POSIX_FADV_DONTNEED`), decode | 1.46 / 3.0 | 0.000 / 0.001 | 0.000 / 0.002 | 245 / 245 | 48 |
  | cold, 2,048-row chunk | 998 / 1,826 | 443 / 849 | 0.000 / 0.001 | 5,297 / 5,710 | 64,749 |

  In the engine (2026-11-13, cold `engram.gguf`, Promotions reading the same SSD): layer 1's reads 0.91 / 2.76 ms p50 / p90, its wait 0.00 / 0.39, `engram_ms` 0.11 per Decode step; before the hint and 1 MiB Promotion reads 16.1 / 28.8, wait 13.8 / 26.3, `engram_ms` 11.5.

  Layer 1's reads finish behind block 0 and layer 14's behind blocks 0–13, except in a cold chunk, where block 1 waits ~0.45 s for rows from the SSD; read tuning is PERF's.

### 3.6 Head, sampling and the swap tick

- **Head:** final `hc_pre`, `norm`, head matmul (bf16 weights, fp32 logits `[R, 129,280]` for the 32-row shape; prefill computes the last row only, through the 32-row head buffer).
- **Generate** (decode steps and the prompt's last chunk): greedy is `ttnn::argmax` in segment H over the last valid row's fp32 logits (ties to the lower id), which `ops::write_rows` copies on the device by `head_row` (a prefill chunk: row 0) into a one-row buffer, read back as one int32 (transfer T, 4 B). Otherwise, or when the row is constrained (a mask from the engine's grammar, `RowSample::allowed`), the last row's fp32 logits are read back (517,120 B) and sampled on the host in double over the full vocabulary (`src/dense/sampling.hpp`): temperature, top_k, top_p, and a splitmix64 draw keyed by (`seed`, the sampled token's position), so the same request repeats on any machine. A constrained row's masked ids count as −∞ before temperature, top_k and top_p; a constrained greedy row is a host masked argmax over the 129,280 read logits (ties to the lower id), so it reads 517,120 B instead of 4 B; there is no mask on the device. Unconstrained rows keep their path and bytes. Host time per token, measured (HEAD, 2026-11-05): `sample_logits` at `-O2` pinned to one core, load 3–4, 5 calls on each of `s2`'s 200 golden prefill rows: median 0.6 ms (T 1, or T 0.7), 0.72 ms for (T 0.7, top_p 0.9, top_k 40), max 1.05 ms; without top_k, a row of high entropy walks a long sorted prefix (the top_p cut and the draw both go in p order), max 3.7 ms (top_p 0.9) and 6.2 ms (0.95) on `s2`; on synthetic N(0, 2.5) logits 3.0 ms at plain T 1 and 8.6 ms with top_p 0.9. Faster sampling is PERF's. Rejected: `ttnn::sampling`, which takes top_k ≤ 32 and bf16 values only, so top_k 0 (off) and top_p over a flat distribution would be cut at 32 candidates, and whose seed is a compile-time argument (`manual_seed` between replays).
- **Rows of a batched step** (`LayerStack::sample(std::span<const RowSample>)`, 002-ENGINE/BATCH/SAMPLING): each entry names a row of the last step with its own `Sampling`, seed and position, and gets the id that row would get sampled alone. `plan_sample_reads` (`src/dense/sampling.hpp`) validates the list before any device call and plans at most two readbacks: one span of ids, `[min, max]` of the unconstrained greedy rows, and one span of fp32 logits rows, `[min, max]` of the other rows (drawn or constrained, each sampled with its mask) (not read again when this step's `logits()` or an earlier `sample` read them). Unconstrained greedy entries only on the head row read segment H's one-row `argmax_out` (v1's 4 B); any other unconstrained greedy row makes `sample` enqueue an eager `ttnn::argmax` over all 32 rows of `logits_rm` into `argmax_rows` `[32, 1]` u32 (ties to the lower id), compiled at the end of `open` after the captures, and then every unconstrained greedy entry reads from it. A mask of other than 2,020 words (⌈129,280 / 64⌉) is refused before any readback. The host samples row after row on the Step Thread. After a prefill chunk only its last row has logits. `sample(const Sampling&, allowed)` is the one-entry list `{rows − 1, s, position(), allowed}`, v1's path and bytes when unconstrained.
  - **Why the rows argmax is outside H:** it costs 1,492.7 µs against 49.7 µs for one row (`docs/PERF.md` § opbench, linear in rows); inside H every one-session decode step would pay ≈ 1.44 ms (≈ 2.4 % of a step). Outside, a one-session step costs v1's, and a step with other greedy rows pays one eager dispatch and the argmax. Rejected: a second capture of H by row count (the host would pick a trace by data), per-row eager argmaxes on page views (4-byte output pages, untried), host argmax (up to 16.5 MB read back).
  - **Measured** (`HEAD: row sampling times, printed`, fixture stack, load 8.7 of 16 cores, io full avg60 0.7, 2026-11-14; median of 5 after a fresh traced 32-row step): non-greedy lists of 1, 8 and 32 rows at (T 0.7, top_p 0.9, top_k 40) take 1.18, 8.5 and 31.6 ms wall, of which readback (`sync`) 0.10, 0.65 and 2.54 ms and host sampling 1.06, 7.85 and 29.1 ms; at T 1 0.80, 8.7 and 33.1 ms (readback the same, host 0.69, 8.06 and 30.5 ms). Host sampling dominates and is linear in rows (parallel sampling is a later Issue's). A 32-entry greedy list takes 1.60 ms (1.51 ms the rows argmax and the 128 B read), one greedy entry on the head row 0.03 ms.
- **Score windows:** readback T of the logits for every valid row, fp32, 517,120 B per row; ENGINE computes the log-softmax in double and the top 64 (`002-ENGINE/ENGINE/spec.md` § Score requests). A device log-softmax in fp32 would not match the Teacher's double precision.
- **Swap tick and commit** (`002-ENGINE/plan.md` decision 20; MOE § Swap tick):

| Mode | Commit (finished Promotions become Hot; then `HostCache::commit`: landed Host Cache loads become resident) | Swap tick (`Policy::tick` → `HostCache::check` → MOE's pins → `ExpertCache::apply` → `HostCache::apply`, § 10.2) |
|---|---|---|
| Decode | `MoeStep::begin`, before the embedding | `MoeStep::end`, after the head is enqueued and before the token readback, so Promotions start while the device finishes the step |
| Score window | `MoeStep::begin` of the window | `MoeStep::end` of the window |
| Prefill | `MoeStep::begin` of each chunk (only Promotions from before the prompt, e.g. the initial load) | none between chunks; `MoeStep::end_prompt(session)` after the last chunk (ENGINE), phase `prefill`, over that Session's prompt rows (§ 8.2.6); its Promotions commit at a later step's `begin` |

### 3.7 Transfers per layer and per step

Bytes for one row and for a 2,048-row chunk. H→D are writes on CQ0, D→H readbacks; Promotion writes on CQ1 are not counted here (§ 5.3).

| # | Direction | Content | When | 1 row | 2,048-row chunk |
|---|---|---|---|---|---|
| E0 | H→D | embedding rows, bf16, the valid rows into a row-major staging tensor `[R, 5120]` (CPU gather from the table in RAM) | step start | 10,240 B | 20,971,520 B |
| P | H→D | step tables, 16 u32 tensors, each written whole when its contents differ from its last write (`StepTables::write`; ≈ 9 a decode step past position 1,023): TABLES' 11 (positions and ratio-2 RoPE positions `[1, R]`, window slots `[1, 1, R, 128]`, visible compressed counts per ratio `[R]` × 2, valid lengths per ratio `[1, 1]` × 2, write targets for the ring, the compressed rows per ratio and the ratio-2 state `[R]` × 4: 544·R + 8 B), ATTN's `index_perm0/1/2` `[1, 1, R, 640]` and INDEXER's `candidate_pin` `[R]`: 8,228·R + 8 B, plus the head's `head_row` `[R]` (4·R B, 32·R allocated, not in the figures here or in § 4.2); allocated (§ 4.4) 8,480·R + 1,024 B for R a multiple of 16, as an interleaved tensor takes the same pages in all 8 DRAM banks, each rounded up to 64 B, so a one-page table reserves its page 8 times | step start | 263,304 B (the 32-row tables; 272,384 B allocated) | 16,850,952 B (17,368,064 B allocated) |
| E | H→D | Engram rows, bf16, the valid rows into a row-major staging tensor `[R, 6144]`, layer 1 and layer 14 | Engram `upload`, before blocks 1 and 14 | 12,288 B each | 25,165,824 B each |
| L1 | D→H | staging: `x` bf16 ‖ router scores fp32, the valid rows of `[R, 2,944]` fp32 (`x` as a `[R, 5,888]` bf16 view) | every layer | 11,776 B | 24,117,248 B |
| L2 | H→D | Hot pick tables, each written whole from preallocated host bytes when they differ from its last write (`devexp::ScanStage`) | every layer with slots, MoE `route` | 32-row shape, 0–2 writes: mask 2·S_l B + weights 4,096·S_l B, one fp32 tile per slot (57,372 B at S_l = 14); a layer without a Hot pick after one without writes none | ≤ 8 B per Hot row-pick, ≤ 98,304 B |
| L3 | H→D | Cold sum, fp32, the valid rows into a row-major staging tensor `[R, 5120]`; a layer without Cold picks only zeroes the rows that are not 0 yet | every layer, MoE `cold` | 20,480 B | 41,943,040 B |
| T | D→H | unconstrained greedy token id; or the last row's fp32 logits (non-greedy or constrained sampling); or (score windows) fp32 logits `[rows, 129,280]`; a list of rows (§ 3.6): one span of ids and one span of logits rows | step end | 4 B, or 517,120 B | 4 B or 517,120 B (last chunk only) |

- **Valid rows only.** E0, E and L3 go into row-major staging tensors (one page per row), and the host writes the step's valid rows with one `BufferRegion`. The device phase that reads them tilizes them first (`ttnn::tilize_with_zero_padding`, ≈ 15 µs at `[32, 5120]`, exact for fp32 *(E9)*). Each staging tensor is zero-filled once, when it is allocated (DENSE's E0 tensor in `LayerStack::open`, ENGRAM's E and MOE's L3 tensors in `prepare`): tt-metal does not clear DRAM on allocation (E9 cleared its own), and the warm-up (§ 6.3) and the first steps read rows that no write has touched. Rows that were valid in the previous write and are padding now are overwritten with zeros in the same step, so padding rows stay zero: one more region write per staging tensor, only after a step with more rows. Whole 32-row TILE tensors would write 655,360 B per layer for L3 (≈ 125 µs on the critical path against ≈ 29 µs for one row and its tilize, E9), ≈ 4 ms more per token in all (§ 3.8). Rejected: writing the valid row straight into the TILE tensor, because a TILE row is spread over the 160 tiles in two 64 B pieces each.
- P (16 tensors) and L2 (2) are written whole, ≤ 82 KB per tensor (`index_perm` at R = 32), one small write each, and only when changed: the writer (`StepTables`, `HotExpertFfn`) is each tensor's only writer and keeps the host bytes it last wrote, starting from the zero-filled allocation. Most writes cost their call (≈ 9 µs), not their bytes, so the skip saves calls. L1 and T read back only the valid rows (row-major staging, one buffer region per readback).

**Counts.** Per layer: 1 readback (L1) and at most 3 writes (L2 mask and weights, L3), plus one more write (E) at layers 1 and 14; the all-CPU run writes no L2. Per decode step: **41 readbacks** (40 × L1 + T) and at most **139 writes** (16 × P + E0 + 2 × E + 40 × 3); with the skips, past position 1,023, ≈ 9 P writes (7 tables change every step, 4 every second step, `candidate_pin` every 8th; `index_perm0/1/2` and `head_row` stay), and the L2 writes of the layers whose picks changed (the `perf_writes` diag, `docs/PERF.md` § Transfers, has the measured counts). T is 4 B unconstrained greedy and the row's 517,120 B of logits otherwise. A score window has the same counts with logits for T. A prefill chunk has 40 readbacks (41 for the prompt's last chunk) and per layer DEVEXP's grouped-row tables plus L3 when the chunk has a Cold pick, besides E0, P and 2 × E. Zeroing rows that turned into padding adds at most one write per staging tensor, in the step after a score window or a short prefill step.

### 3.8 Decode estimate (an estimate, not a measurement)

Per layer, the device work and the host round trip are serial, and the Shared and Hot Experts overlap the Cold Experts:

t_layer = A + round trip + max(L2 + B, Cold) + L3 + C

The Cold Experts start before the L2 write and B_L's enqueue (§ 1.5), so of the host's work only the split, the start, the end of the wait and the L3 write stay serial; measured in decode (`docs/PERF.md` § Overlap gap) they add ≈ 0.03 ms a layer.

| Term | Value | Basis | measured (DECODE-OPS, 2026-11-12, 86618d1) |
|---|---|---|---|
| A: attention, router, hyper-connections | 1.0 ms | 260 MB of bf16 attention and router weights per layer at an assumed 350 GB/s (E2 measured 215–350 GB/s for weight-bound matmuls at M = 32) = 0.74 ms, plus `sparse_sdpa` 0.05 ms *(E1)* and ≈ 0.2 ms of small ops | A + C: plain A_L **1.40 ms** (combine, `hc_post` and the mixes run inside A_{L+1}) |
| round trip | 0.06 ms | the blocking readback of the valid staging row ≈ 30 µs, plus the L3 write of the valid row and its tilize at the head of the next segment ≈ 29 µs *(E9; E5: 29–33 µs per small blocking read; Debug-build upper bounds)* | in `device_a_ms` and `sync_ms` 0.77 ms per step |
| B: Shared Expert + Hot Experts | 0.21 ms + 0.11 ms per Hot pick | the L2 write ≈ 14 µs *(E9)*; 71 MB of Shared Expert weights at 350 GB/s; measured B_L fit 0.619 + 0.061 · p ms over layers 1–39 (`docs/PERF.md` § Hot Experts in Coded Form) | B_L **0.19 ms** (Shared Expert alone, zero MoE hook) |
| Cold: Cold Experts on 14 cores | 0.267 ms per Cold pick | 9.6 MB per IQ2_XS expert (≈ 148 GB / 15,360) at 36 GB/s, Strata's one-token ggml figure on 16 Zen 5 threads (`src/dsv41/ds4_gg_cpu.cpp` L190), not scaled to 14 cores (see below) | `cold_ms` 45.3 ms per step, 1.13 ms per layer not hidden by B_L |
| C: combine, `hc_post`, mixes | 0.1 ms | small fp32 ops | in A_L |
| per step | 6.1 ms | head 1.32 GB at 350 GB/s = 3.8 ms; Engram `wkv` 2 × 0.9 ms; E0 and 2 × E (valid rows, ≈ 30 µs each with the tilize, E9), the P writes and the token readback ≈ 0.5 ms (P's 15 tables ≈ 0.2 ms at E9's 14 µs per small write); non-greedy adds the 517 KB logits readback and host sampling: median 0.6–0.75 ms on one core on `s2`'s rows, up to a few ms without top_k on rows of high entropy (§ 3.6 gives how it was measured) | H **3.43 ms** |
| hit rate h (share of picks that are Hot) | 0.3 assumed, 0.2–0.5 | 766 Hot Experts of 15,360 (5.0%) chosen by the Usage Profile and heat. A 3.1% cache gave 40% decode hits with LRU on another model (`research/expert-placement-policies.md` § 1); measured by EVAL/PERF | `hot_share` 0.056 |

Measured (`002-ENGINE/PERF/DECODE-OPS/MEASURE`, ttiom 86618d1, `segment_profile --profiler off --segments all`, best replay walls; `docs/PERF.md` § Decode segments § Recorded runs): Σ A_L + B_L + H = 62.03 + 7.74 + 3.43 = 73.2 ms per Decode step. A_L medians per layer kind: window 1.38, window+engram 3.13, ratio2+kv_src+idx_src 1.92, ratio2 1.40, ratio2+kv_src+idx_src+engram 3.66, ratio1+kv_src+idx_src 1.81, ratio1 1.40, ratio1+idx_src 1.57 ms. The speed run (`ttiom-eval speed`, 8K prompt, `hot_share` 0.056) decodes at **132.8 ms per step** (p50, 7.53 tok/s) against the estimate's 97.3 ms: `device_a_ms` 69.2, `cold_ms` 45.3, `engram_ms` 11.9, `device_h_ms` 3.5, `sync_ms` 0.8. The Cold Experts and the dense weight bytes stay the longest terms, as estimated; A_L is 1.4× the estimate.

`experiments/estimate.py` in the Issue Directory derives the rows below and the figures after them.

| h | Hot / Cold picks per layer | t_layer | Per token (40 layers + per step) | tok/s |
|---|---|---|---|---|
| 0.5 | 3 / 3 | 1.96 ms | 84.5 ms | 11.8 |
| **0.3** | 1.8 / 4.2 | 2.28 ms | **97.3 ms** | **10.3** |
| 0.2 | 1.2 / 4.8 | 2.44 ms | 103.7 ms | 9.6 |
| 0 (all-CPU run) | 0 / 6 | 2.76 ms | 116.5 ms | 8.6 |

At the assumed hit rate the estimate meets the Epic's 10 tok/s on Gen4 x4, with no margin, and only because decode writes the valid rows: whole 32-row writes of E0, E and L3 would add ≈ 4.0 ms per token (101.3 ms, 9.9 tok/s; E9). Two assumptions decide the outcome:

- **The Cold rate** is Strata's 16-thread figure applied to 14 cores. If it scales with the thread count (31.5 GB/s), h = 0.3 gives 103.7 ms (9.6 tok/s), and 10 tok/s needs h ≥ 0.36 instead of h ≥ 0.26.
- **The hit rate** is unmeasured.

**Promotions** cost ≈ 1% of a decode step while they run back to back.
- E11's decode-like step (76.8 ms) ran 0.8 ms (1.06%) slower with the write gate and 256 KiB write calls (§ 2). 0.11 ms of that was the step thread waiting at gate closes; the rest was the Promotion traffic itself, on the link and in DRAM.
- At h = 0.3 that gives 98.3 ms (10.2 tok/s), and 10 tok/s then needs h ≥ 0.28.
- Promotions run back to back during the initial load (806 slots, ≈ 15.15 GB, ≈ 8.4 s at the SSD's 1.8 GB/s, while requests run) and whenever POLICY promotes faster than the SSD delivers. At other times the cost is in proportion to the time Promotions run.

The Cold Experts are the longest term in every row, then the dense weight reads (44 ms per token for 15.35 GB). The host round trips and writes on the critical path cost ≈ 2.7 ms per token, so a faster link changes little once only the valid rows cross it. The levers are PERF's: Strata's AVX-512 one-token rows (35 → 44–48 GB/s, `ds4_gg_cpu.cpp` L190), and a better hit rate; the FP8 dense and expert matmuls already run at LoFi (§ 3.9). Prefill, for comparison, is CPU-bound at an estimated 200–400 tok/s for 2,048-row chunks (every Host Variant read once per chunk and layer, ≈ 62 ms at 60 GB/s, plus the AVX-512 IQ×Q8_K compute of the own rows, each weight block decoded once per 8 rows), above the 50 tok/s target.

### 3.9 Formats and fidelities

The device numerics v1 builds: `002-ENGINE/PRECISION`'s final table (`findings.md` § Final table, § KV cache, § Q4), with the ADR decisions "Routed Experts' Device Variants exist only in Coded Form" (`docs/adr/retire-native.md`) and "v1's KV cache is bf16 and skips the window-KV FP8 rounding" applied. Every other section points here for a format or fidelity.

Every matmul runs with `ComputeKernelConfig{math_fidelity, math_approx_mode = false, fp32_dest_acc_en = true, packer_l1_acc = true}`, in0 bf16, out bf16 unless fp32 is named. `fp32_dest_acc_en = false` loses the partial sums to bf16, with an error that grows with K (0.11–0.13 rel. L2 at K = 8,192, `findings.md` § Accumulation), so it is never used, except where an op forces it: `indexer_score_dsa` (§ 7 row 13), accepted because DENSE/INDEXER's check holds: 7.5e-3 rel. L2 to fp64 over 131,104 keys at HiFi2 (bound 1e-2).

| Class | On the device | Fidelity | Out | Rounding steps |
|---|---|---|---|---|
| FP8 dense: `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, indexer `wq_b`, Shared Experts, Engram `wkv` | bf16 weights holding the FP8 values exactly | LoFi | bf16 | FP8 E4M3 per 32 before every matmul and before `wo_a`: kept |
| BF16 dense: router, compressor `wkv`/`wgate`, indexer `weights_proj`/`wk`, head | bf16 | HiFi4 | fp32 for the router, the ratio-2 compressor and the head; else bf16 | — |
| `hc_*_fn` (20,480 → 24) | x and the weight each split into bf16 hi + lo (round to nearest even); hi·hi + hi·lo + lo·hi in one K-parallel op (`ttiom::ops::hc_mixes`) | HiFi4 | fp32; each core's partial sums added in fp32 on reducer cores per 32-row tile (the projection's, and Σ x²'s when the grid has room), in an order fixed by the core grid | — |
| Routed Experts (Hot) | Coded Form: the checkpoint's MXFP4, lossless (§§ 5.2, 5.4) | LoFi | bf16 for gate and up; fp32 for down (§ 4.4) | FP8 E4M3 per 32 before `w1`/`w3` and before `w2`: kept |
| Attention q·kᵀ and p·v (`sparse_sdpa`) | q and P bf16, KV bf16 (below) | HiFi4 | bf16 | FP4 compressed KV (E2M1 × E4M3 per 16): kept; FP8 window KV: **skipped** |
| Indexer q·kᵀ (`indexer_score_dsa`) | q and k FP4-valued, bfp8_b (exact on them): the TILE copy of the keys (kept current by row writes) and a copy of q; weights bf16 | HiFi2 (LoFi truncates the bf16 weights: 2.3e-2 rel. L2 to fp64) | bf16 | FP4 E8M0 per 32 on q and k: kept |
| Other F32 (sinks, router bias, `hc_*_base`, `hc_*_scale`) | fp32, elementwise | — | — | — |

| Cache | Stored | Note |
|---|---|---|
| Window KV | ROW_MAJOR bf16, unrounded | bf16 holds the values exactly |
| Compressed KV | ROW_MAJOR bf16, FP4-rounded | bfp8_b measured free and would take 178.3 MB instead of 335.5 MB, but `sparse_sdpa` reads only ROW_MAJOR bf16 or fp8 KV |
| Index keys | ROW_MAJOR bf16, FP4-rounded; the scorer's TILE copy bfp8_b | bfp8_b is exact on them; the row writes are ROW_MAJOR page copies (`ttiom::ops::write_rows`) and, into the TILE copy, `ttiom::ops::write_tile_rows`, which packs each written face row by tt-metal's host bfp8_b rule |

- **Exact products.** On FP8-rounded activations LoFi forms the FP8 × FP8 and FP8 × FP4-valued products exactly, and HiFi4 every bf16 × bf16 product. Skipping a rounding step before a matmul is free by KL too, but raises that matmul to HiFi3 or HiFi4, so those steps stay. The counts hold for kernels that put in1 (the weight) in srcA, as `ttnn::matmul`'s do; a ttiom op that swaps the operands re-runs PRECISION's product probe (`findings.md` § Confidence).
- **Summation.** The FPU adds each group of 8 products before it accumulates in fp32, so every matmul output carries a ≈ 2^-12 relative error that does not grow with K (1.8–2.0e-4 rel. L2 for FP8 operands, 7e-5 for FP4 weights, 3.1e-4 for bf16, `findings.md` § Blackhole FPU). Device-vs-golden bounds on fp32 outputs allow for it.
- **Streams** stay fp32 (`002-ENGINE/spec.md` § Weights and precision).
- **Cost of the choices.** The whole table, with the Routed Experts lossless in Coded Form, measured `default` KL 0.0788 and top-1 89.43 % on the engine (`004-IQUANTS/FINAL-BENCH` `findings.md`, `docs/PERF.md` § Hot Experts in Coded Form).

## 4. Device memory budget

### 4.1 Total

The p150a has 8 DRAM banks of 4,278,190,080 B (34,225,520,640 B raw). After open, the allocator offers 4,272,341,376 B per bank, 34,178,731,008 B in all; tt-metal keeps 5,848,704 B per bank *(E4)*. The trace region is taken from that DRAM, evenly over the banks, so the 160 MiB trace region leaves **34,010,958,848 B (31.68 GiB) usable** for buffers *(E4, allocator statistics and an allocation probe; E4 measured the cost of a region at 128 MiB, which is its size)*. Everything is allocated up front (`002-ENGINE/spec.md` § Compute).

### 4.2 Budget

Bytes for one session at 131,072 positions and the default prefill chunk of 2,048 rows (§ 3.1). Weights are logical sizes (parameters × bytes per element) from the checkpoint's shard headers (`research/arch-planning-facts.md` § 6); tile padding is a separate line. Dtypes follow § 3.9: FP8 and BF16 → bf16, F32 → fp32, the Routed Experts in Coded Form, the KV cache bf16.

| Item | Bytes | Notes |
|---|---|---|
| **Allocatable DRAM after open** | **34,178,731,008** | *(E4)*; ≤ 8 × 4,278,190,080 |
| Trace region | 167,772,160 | 160 MiB, fixed at open (§ 6.3) |
| **Usable for buffers** | **34,010,958,848** | |
| Dense, FP8 class → bf16: `attn.wq_a` | 524,288,000 | 262,144,000 params |
| `attn.wq_b` | 3,355,443,200 | 1,677,721,600 |
| `attn.wkv` | 209,715,200 | 104,857,600 |
| `attn.wo_a` | 2,684,354,560 | 1,342,177,280 |
| `attn.wo_b` | 3,355,443,200 | 1,677,721,600 |
| `attn.indexer.wq_b` (8 index sources) | 83,886,080 | 41,943,040 |
| Shared Experts `w1`, `w2`, `w3` | 2,831,155,200 | 1,415,577,600 |
| Dense, BF16 class: `attn.compressor.wkv` (layers 2/8/14/20) | 20,971,520 | 10,485,760 |
| `attn.compressor.wgate` (layers 2/8/14) | 15,728,640 | 7,864,320 |
| `attn.indexer.weights_proj` + `wk` | 3,145,728 | 1,572,864 |
| Router `ffn.gate.weight` | 157,286,400 | 78,643,200 |
| Norm weights | 977,920 | 488,960 |
| Head `head.weight` | 1,323,827,200 | 661,913,600 |
| Dense, F32 class: `hc_{attn,ffn}_fn` | 157,286,400 | 39,321,600; on the device the two bf16 halves (hi, lo) of § 3.9, the same bytes |
| `hc_*_base`, `hc_*_scale`, `attn_sink`, router bias | 80,320 | 20,080 |
| **Dense weights** | **14,723,589,568** | embedding excluded (CPU). On the device each tensor's buffer also rounds up to whole pages per DRAM bank: the 40 layers and the head allocate 14,815,461,376 B, the Pack's 14,809,202,688 B of dense tensors (tile padding included) plus 6,258,688 B of that alignment (DENSE/STACK), and with the DRAM-sharded padding below 14,925,561,856 B (DRAM-SHARDED, COMPRESSOR-INDEXER-DRAM-SHARDED) |
| Tile padding (`docs/formats.md` § Small and odd tensors) | 86,760,000 | `hc_*_fn` stored [20480, 24], N padded to 32: 52,428,800; the 1-D tensors (norm weights, `attn_sink`, router bias, `hc_*_base`, `hc_*_scale`), each a `[1, n]` row padded to `[32, ⌈n/32⌉·32]`: 33,184,320; Engram's q·k [4, 5120] fp32 padded to 32 rows: 1,146,880. Every other device weight has tile-multiple dims |
| DRAM-sharded padding (`src/dense/dram_sharded.hpp`) | 110,100,480 | the table's weights are width-sharded over the DRAM banks (the grouped `wo_a` height-sharded, one group per bank), N padded with zero tiles at its end to a multiple of banks × readers per bank (× chunks): the router 384 → 512 (40 × 5,120 × 128 × 2 = 52,428,800), the indexer's `weights_proj` 32 → 512 (8 index sources × 5,120 × 480 × 2 = 39,321,600), the head 129,280 → 131,072 in 8 chunk tensors of 16,384 (5,120 × 1,792 × 2 = 18,350,080); the other table weights divide evenly, Engram's `wkv` as 2 chunk tensors of 12,800 columns, loaded by its hook. One copy each: the Pack's pages stay interleaved tiles (`docs/formats.md`) |
| Engram `wkv`, FP8 → bf16 (layers 1 and 14) | 629,145,600 | 314,572,800 params; § 3.5 |
| Engram `q_weight · k_weight` (fp32, [4, 5120] per layer) | 163,840 | multiplied once at `prepare` |
| KV: window rings, 40 × 2,176 × 512 bf16 | 89,128,960 | S = 128 + max(32, `chunk_tokens`) slots per layer (§ 3.3) |
| KV: compressed, (3 × 65,536 + 131,072) × 512 bf16 | 335,544,320 | layers 2/8/14 at ratio 2, layer 20 at ratio 1 |
| KV: index keys, the same 327,680 rows × 128 bf16 | 83,886,080 | owned by the KV-source layers |
| KV: compressor state, layers 2/8/14, `kv_state` + `score_state` [2, 512] fp32 | 24,576 | per session |
| **KV cache** | **508,583,936** | bf16 (§ 3.9); allocated 508,657,664 B, each tensor's buffer rounding up to whole pages per DRAM bank (the compressor-state tensors' 8,192 B take 32,768 B each; DENSE/STACK); compressed KV and index keys in bfp8_b would take 196,608,000 B less (311,975,936 B, the rings staying bf16), which needs a `sparse_sdpa` that reads bfp8_b KV and a bfp row write |
| Activations and scratch, prefill shape (2,048 rows) | 1,744,536,576 | incl. the step tables (P), 17,368,064 B, DENSE/ATTN's buffers, 497,811,456 B, and DENSE/INDEXER's, 95,027,200 B (its scores are transients of 256-row blocks); § 4.4 |
| Activations and scratch, 32-row shape (decode, score windows) | 46,705,664 | incl. the step tables (P), 272,384 B, DENSE/ATTN's buffers, 7,819,264 B, and DENSE/INDEXER's, 5,390,336 B; § 4.4 |
| RoPE tables, for both shapes | 67,182,592 | cos and sin `[131,072, 64]` bf16 for θ 10000 and θ 160000 with YaRN (64 MiB), the pair-swap matrices and the sinks; § 4.4 |
| Index keys' TILE copies, for both shapes | 44,664,832 | bfp8_b `[rows + 32, 128]` per KV source (3 × 65,568 + 131,104 rows); § 4.4 |
| Hot Expert scan outputs, 32-row shape | 28,540,928 | every slot's place for 32 rows in the largest layer (26 slots × 1,097,728 B); § 4.4 |
| Promotion staging on the device | 0 | Promotions write straight into the spare slot; the staging buffers are in host RAM (CACHE) |
| Reserve (`cache.reserve_mib` 600) | 629,145,600 | trace-capture intermediates and op-internal temporaries (§ 4.3) |
| **Expert Cache** (the rest) | **15,501,939,712** | 806 slots, 15,153,315,840 B (§ 5.1); § 5.1's sizing assigns the other 348,623,872 B to no slot |
| **Sum** | **34,178,731,008** | = allocatable DRAM |

The dense items equal parameters × bytes per element exactly. With all three dense classes and Engram, the device holds 15.35 GB of weights, 15.44 GB with their tile padding (the size of the Device Pack's dense tensors, `docs/formats.md`), 45% of its DRAM; the Expert Cache gets 15.50 GB, 5.4% of the Routed Experts' Device Variants (766 Hot Experts of 15,360).

### 4.3 Allocation order, owners, and "no allocation inside a step"

1. `dense::open_device` (ENGINE): device, 2 CQs, trace region.
2. `LayerStack::open` (DENSE): dense weights (Device Pack pages uploaded in their logical order, except `hc_*_fn`, uploaded as its bf16 halves, § 3.9; the weights of `src/dense/dram_sharded.hpp`'s table are resharded at load, their pages written straight into DRAM-sharded buffers, the router's, the indexer's `weights_proj`'s and the head's with zero tiles padding N and the head as 8 chunk tensors, so no interleaved copy persists; at R > 32 each call copies its weight, or one chunk of it, to an interleaved transient out of the reserve, ≤ 84 MB for DENSE's and 157 MB for Engram's `wkv` chunk, `TTMETAL-MATMUL-SHARDED-IN1-AUTO`, § 4.2), the KV cache, DENSE's activation and scratch buffers for both shapes. Startup waits for this step only.
3. `EngramHook::prepare` (ENGRAM): Engram `wkv` (ds's 2 width-sharded chunks, through `Context::upload_sharded`), `q·k`, row and output buffers for both shapes.
4. `MoeHook::prepare` (MOE): `HotExpertFfn`'s fixed buffers, `ColdExpertFfn`'s buffers, MOE's own scratch; then `ExpertCache::budgets()` (free DRAM from `allocator()->get_statistics(BufferType::DRAM)` minus `cache.reserve_mib`, or `cache.budget_mib`) and `Policy::initial()`; then `HotExpertFfn`'s scan outputs for the largest layer's slot count (below); then the `ExpertCache` constructor, which allocates every slot tensor: the last allocation (`002-ENGINE/plan.md` decision 22).
   - **Sizing the scan outputs.** The 32-row shape's scan outputs hold every slot's place (§ 5.2), one set reused by every layer, so their size follows the largest S_l, which `Policy::initial()` gives only after the budget is known. MOE therefore calls `initial()` on the budget, subtracts 1,097,728 B per slot of the largest layer (32 rows of gate, up, h in bf16 and y in fp32), calls `initial()` again, and repeats until the largest layer no longer grows; then it allocates the scan outputs for the final largest layer. The repeat is needed because the leftover rule is not monotone: a smaller budget can lower every layer's floor and give layer 0 more leftover slots. Here two passes suffice (28 subtracted, 26 allocated, § 5.1). `allocate_scan` also allocates the pick tables, which come out of the reserve: per layer the mask and an fp32 tile per slot for the 32-row shape (≈ 3.3 MB for § 5.1's 806 slots), and the flat prefill tables sized for the largest layer (≈ 8.5 MB at R = 2,048 and 26 slots). `initial()` is pure, so calling it twice is free. Rejected: scan outputs for a fixed slot cap, which would cap POLICY's slot counts; and DEVEXP running the scan in passes over sub-tensors of the slot tensor, which TTNN does not offer without copies.
5. Trace capture (DENSE, § 6), at the end of `LayerStack::open`, after every allocation: a buffer allocated after a capture may sit where the capture's transient intermediates were, and a replay would overwrite it. So every segment runs once eagerly before the first capture (§ 6.3), at the chunk shape first: a program first compiled in a later segment's warm-up, or in the first chunk, would otherwise be allocated after the earlier captures (`002-ENGINE/DENSE/POST-CAPTURE-ALLOC`, `002-ENGINE/DENSE/PREFILL-WARM-OPEN`).
   - **After `open`.** Kernel binaries of programs first compiled after the captures (a new shape, such as a DEVEXP prefill bucket, or an eager probe's slice) are accepted: they are allocated top-down and could reach a capture's transients only when they exceed the reserve minus the largest capture's transient high-water mark (596.6 MiB measured with 600 MiB free). An op whose first run at a shape allocates a bottom-up program-cache buffer must not first run at that shape after the captures: known in tt-metal are reshape's tiled path (its page-mapping tensor, DRAM), row-major pad (L1) and sort. Their allocations carry the context `ttnn.to_device`, not `program_cache: …`, so `TT_METAL_TRACE_ALLOC_SKIP_PROGRAM_CACHE` does not hide them.
   - **Close.** `~LayerStack` releases its traces and buffers, then clears the device's program cache, so a close leaves the device's DRAM as before the open. Otherwise the kernel binaries of the programs compiled after MOE measured its budget (warm-up, captures, later shapes), which the reserve covered, would stay allocated and lower the next open's `"auto"` budget a second time: 9,421,312 B after REPRO's 40-layer run, 6,193,152 B (322 programs) after `moe_device`'s 2-layer open, enough to change the Placement (`002-ENGINE/MOE/REOPEN-DRAM`). The next open recompiles from tt-metal's JIT caches (no measurable cost at 2 layers). Precondition: no other `LayerStack` or trace is alive on the device when one closes.
   - **Test:** `expect_no_buffer_in_transients` (`test/dense/support/transients.hpp`) checks that no buffer alive and allocated after a capture overlaps that capture's transient range; `dense_trace` runs it after an eager chunk, and STACK and MOE can run it with real stages.

"No allocation inside a step" for TTNN means:

- Every persistent buffer (weights, KV, slots, hook outputs, the per-step tables written by the host) is allocated in steps 2–4.
- Every op is called with a preallocated output where it takes one (`optional_output_tensor`, `output_tensor`, `memory_config` with an output). Ops that take none allocate transient outputs and intermediates that are freed within the step; in traced segments their addresses are fixed at capture and replays allocate nothing. These transients come out of the reserve, which is why the reserve exists under `"auto"`.
- **Test** (DENSE/STACK, MOE): after a warm-up, record `allocator()->get_statistics(DRAM)` and `(L1)` `total_allocated_bytes` before and after a decode step, a score window and a prefill chunk; they must be equal. Wrap one step of each mode in `ttnn::graph::begin_graph_capture`/`end_graph_capture` (`ttnn/graph/graph_processor.hpp`): decode and score windows (traced) must show no buffer allocation; a prefill chunk's transient allocations must peak below `cache.reserve_mib`.

### 4.4 Activations and scratch

One set of buffers per shape, reused by every layer; the larger items for the prefill shape (R = 2,048) are:

| Buffer | Bytes at R = 2,048 |
|---|---|
| streams in and out, fp32 `[R, 4 × 5120]` × 2 | 335,544,320 |
| q bf16 `[R, 64 × 512]` TILE, `wq_b`'s output, and the head-major q `[64, R, 512]` (DENSE/ATTN) | 268,435,456 |
| DENSE/ATTN's RoPE slice `[64, R, 64]` (q's and o's), bf16 TILE | 16,777,216 |
| DENSE/ATTN's other buffers: `x8` `[R, 5120]`, q LoRA and its FP8 copy `[R, 1280]` × 2, kv `[R, 512]` and its RoPE slice `[R, 64]`, cos/sin `[R, 64]` × 2, bf16 TILE; the norms' fp32 inputs `[R, 1280 + 512]`; the index list `[R, 640]` u32 | 54,263,808 |
| DENSE/INDEXER's buffers: the top-512 `[R, 512]` u32 per KV Group × 4 and the candidate blocks `[R, 2048]` u32; q `[R, 4096]`, head-major `[32, R, 128]` bf16 and its bfp8_b copy, the RoPE slices `[32, R, 64]` and `[R, 64]`; weights `[R, 32]`, keys `[R, 128]` bf16 and fp32 | 86,376,448 |
| `wo_a` output `[8, R, 1024]` bf16 (DENSE/ATTN) and `wo_b` output | 75,497,472 |
| MoE input `x`, `x_fp8`, router scores, host staging fp32 `[R, 2,944]` (§ 3.4) | 69,206,016 |
| Shared Expert intermediates bf16 `[R, 2304]` × 3 | 28,311,552 |
| routed output, Hot sum and Cold sum staging (row-major) fp32 `[R, 5120]` × 3 | 125,829,120 |
| Hot Experts for up to 2R grouped rows (x, gate, up, h bf16; y fp32) | 182,452,224 |
| Engram rows (`[R, 6144]` bf16 × 2 layers), `wkv` output `[R, 25600]` bf16 (two `[R, 12800]` parts at R > 32), gates R/32 × `[4, 32, 1]` fp32 TILE (4 tiles each) and the add's fp32 scratch for one 32-row block, shared by both shapes: key ‖ value `[32, 25600]` and the products `[12, 32, 5120]` | 167,378,944 |
| the rest (norm output, new KV rows, mixes, indexer q, embedding rows, logits `[32, 129,280]` fp32, pick tables) | 90,734,592 |
| step tables (P), 15 of the 16 u32 tensors (all but `head_row`), allocated (§ 3.7) | 17,368,064 |
| **Prefill shape** | **1,518,175,232** |

DENSE/ATTN preallocates the output of every op that takes one, but for RoPE's slice at R = 32 (`ttnn::slice` into a preallocated output runs a slice and a copy; the RoPE slices above are allocated at R = 2,048 only). The outputs of the ops that take none are transients out of the reserve (§ 4.3): q's ROW_MAJOR copy (`untilize`), `sparse_sdpa`'s output, the TILE attention output (`to_layout`), each RoPE's rotated slice (`rotary_embedding_llama`, `[H, R, 64]`: RoPE rotates in place through a ROW_MAJOR page view of its input, `attn::rope`) and at R = 32 its input slice (`[H, 32, 64]`, ≤ 256 KiB), and at R = 2,048 only the grouped `wo_a` input and the flat `wo_a` output (`transformer::concatenate_heads`). At R = 32 the head-major q (DENSE/ATTN's and DENSE/INDEXER's), the groups and the flat `wo_a` output are page views of `wq_b`'s output, of the attention output and of `wo_a`'s output (one tile row: the same pages in the same order), so they add no bytes. A prefill chunk at R = 2,048 peaks at 335,544,320 B for the whole step in the 4,096-position fixture (`ATTN: no allocation`) and at 268,435,456 B at 131,072 positions (`dense_indexer_full`), below the 600 MiB reserve, plus the interleaved transient of one DRAM-sharded weight at a time (≤ 83,886,080 B, `wq_b`; § 4.3 item 2), whose peak at 131,072 positions is not measured; COMPRESS's transients (its `concat`, `untilize`, `to_layout` and RoPE rotation, ≤ 8 MiB each) stay below ATTN's peak. INDEXER's are its scores and candidates, computed in blocks of 256 q rows so the `[256, T]` bf16 scores are ≈ 64 MiB at T = 131,104: the scorer's row-major output, which goes straight to `topk_large_indices` at layers 2, 8 and 14, through the in-place candidate mask at 24–36, and at 20 also to the block maxima `[256, 16,416]` bf16 (≈ 8 MiB; `ops::candidate_block_maxima`). ENGRAM's add (`src/engram/stage.cpp`) also gives every op that takes one a preallocated output, its fp32 scratch of the Engram row above; its transients are the staging's tilize and, per 32-row block, the transpose of its products (`[1, 12, 5,120, 32]` fp32, 7,864,320 B), their column sums and the sums' transpose back (then worked on in place) and their slice of the key norms, and at R > 32 `ds::Linear`'s interleaved copy of one `wkv` chunk; they peak at 182,452,224 B at R = 2,048 (the tilize and one 157,286,400 B chunk copy; `ENGRAM: allocation`). The full concat and tilize of a TILE copy (32 MiB at layer 20) remains only after a test's `write_state` of index keys. COMPRESS's own buffers, `attn.latent`, the copy of it that RoPE rotates and its fp32 scratch, take 38,277,120 B at R = 2,048 and 602,112 B at R = 32, inside the activation figures of § 4. The index keys' TILE copies belong to the KV (`KvState`, § 8.2.2): allocated with it, last, and counted under the memory report's `kv_tile`. The RoPE tables are allocated once for both shapes. They take 67,182,592 B with the pair-swap matrices and the sinks: cos and sin `[131,072, 64]` bf16 ROW_MAJOR for θ 10000 and for θ 160000 with YaRN, the two `[32, 32]` pair-swap matrices, a `[1, 64]` bf16 sink per layer. RUNTIME's memory report counts them under activations.

At R = 32 HC's mixes (`attn_mix_*`, `ffn_mix_*`, `pre_mix`, the one-hot pre-mix) and the `hc_mixes` projection, ≈ 28 KB per core, are L1-interleaved, so `hc_post` and `hc_pre` read them from L1 (≈ 1.4 ms per step); in the prefill shape they are in DRAM.

The 32-row shape uses the same list at R = 32 without the grouped Hot rows and ENGRAM's block scratch (counted once above), 40,635,392 B; its largest item is the logits (16.5 MB). Its Hot Experts run in scan mode, whose outputs `[1, S_l, 32, N]` hold every slot's place whether the slot is active or not: gate, up and h bf16 and y fp32 come to 1,097,728 B per slot, 28,540,928 B for layer 0's 26 slots, sized as § 4.3 says (§ 5.4). The tilized copies of the staging tensors (E0, E, L3) are transients of the segments that read them and come out of the reserve. DEVEXP processes more than 2R Hot rows of a chunk in several passes. The list is ARCH's sizing; DENSE/RUNTIME allocates the real buffers and may share or shrink them, which only grows the Expert Cache under `"auto"`. `prefill.chunk_tokens` sets R at open, so a smaller chunk gives more slots.

**R at open.** Every R-proportional item above is sized at open for R = `prefill.chunk_tokens`, and so are the host buffers that scale with R (staging, the Cold job's x and y, the streaming prefill's per-row sums), which the memory ledger counts at the resolved R (`prefill_window` 170,514 B per row, `host_form_scratch`; § 10.8). A step's transient DRAM peak is 131,072 B × R (`005-SSD-STREAMING/PREFILL-MEASURE` findings § A: 256 MiB at 2,048, 1,024 MiB at 8,192), so `cache.reserve_mib`'s default follows R: max(600, R / 8 + 88) MiB, 600 up to 4,096 and 1,112 at 8,192, keeping the 88 MiB of headroom for post-capture kernel binaries (§ 4.3) that 4,096 leaves at 600. With `prefill.sweep_tokens` above R, open also allocates the Prefill Sweep's store (below), and the host buffers that span a sweep's chunks are sized for `sweep_tokens` rows (§ 10.8).

**The Prefill Sweep's store.** Between its segment A and its step 6 (§ 3.2), a chunk's rows live in the tensors below. The chunk shape's buffers are chunk 0's set; open allocates W_max − 1 more sets (W_max = `prefill.sweep_tokens` / R), each made like the chunk shape's own (zero-filled; the top-512 and candidates with their initial index rows), DENSE's with the chunk shape, MOE's in `prepare`. Bytes per row from the code (main `0e912e7`):

| Tensor of chunk c | Bytes per row | Allocated at | Written → last read |
|---|---|---|---|
| `streams_mid` fp32 `[R, 4 × 5120]` TILE | 81,920 | `src/dense/buffers.cpp`:34 | `hc_ffn` (A_L) → `ffn_hc_post` (step 6 of L) |
| `ffn_mix_post` fp32 `[R, 128]`, `ffn_mix_comb` fp32 `[R, 512]` (mix columns at pitch 32) | 512 + 2,048 | `src/dense/stages/hc_shared.cpp`:70–75 | `hc_ffn` → `ffn_hc_post` |
| `pre_mix` fp32 `[R, 128]` | 512 | `hc_shared.cpp`:70 | `hc_ffn` (A_L) → `hc_attn` (A_{L+1}), the head |
| `x_fp8` bf16 `[R, 5120]` | 10,240 | `buffers.cpp`:38 | the router (A_L) → B_L |
| `shared_out` bf16 `[R, 5120]` | 10,240 | `src/dense/stages/ffn_add.cpp`:21 | the Shared Expert (B_L) → `ffn_add` (step 6) |
| MOE's Hot sum fp32 `[R, 5120]` | 20,480 | `src/moe/seams.hpp`:116 (`DeviceWork::hot_sum`), `src/moe/adapters.cpp`:211 | `hot` (B_L) → `combine` (step 6) |
| `attn.topk512` u32 `[R, 512]`: one per chunk, which every KV Group's name binds to (only one group's is live at a time) | 2,048 | `src/dense/stages/attention/indexer.cpp`:117 | an index source → its KV Group's later layers |
| `attn.candidates` u32 `[R, 2048]` | 8,192 | `indexer.cpp`:127 | layer 20 → layers 24, 28, 32, 36 |
| **Per row** | **136,192** | | |
| DEVEXP's flat prefill tables (gather, target, index, weight; MOE), one set per chunk | 15,177,216 of DRAM per chunk at 26 slots in the largest layer and R = 2,048 (≈ 7,411 per row; 8,950,464 B of tables, but gather, target and index are one-page buffers, which take their size in each of the 8 banks; `HotExpertFfn::prefill_table_bytes`) | `src/devexp/tables.cpp`:173, `hot_expert_ffn.cpp` (`State::set_bytes`, `allocate_prefill_tables`) | the last chunk's `route` → B_L |

- **Not per chunk:** `streams` at a real layer (written by step 6 of L, read only inside A_{L+1}; carry layers below); everything that lives inside one segment (attention's buffers, `hc_pre_out`, the router's `x`, `moe_out`, `ffn_out`, DEVEXP's grouped rows); the KV state (one per layer, written in chunk order); the staging tensors E0, E, L1, L3 (each written right before the one segment that reads it, behind the previous chunk's blocking readback).
- **Cost:** (W − 1) × (136,192 × R + one table set) of DRAM, out of the Expert Cache under "auto": 4,411,476,480 B ≈ 235 slots for a 32,768-row sweep at R = 2,048 (W = 16), 882,295,296 B ≈ 47 slots at 8,192 (W = 4). From run (c)'s 824 slots that leaves ≈ 589 and ≈ 777 (an estimate: POLICY's rule and the scan outputs move a few; LAYER-MAJOR-SWEEP measures `cache_slots`); chunk 8,192 has 533 (run (d)), whose decode is 0.57 tok/s against 0.63 at 824. `/v/data2/tmp/layer-major-sweep-arch-figures.py [R] [sweep_tokens …]` recomputes these figures, but with the tables' logical 8,950,464 B a set (≈ 5 slots more at 32,768 rows). Every segment still runs at R, so a step's transient peak stays 131,072 B × R and `cache.reserve_mib`'s rule is unchanged.
- **Binding:** before chunk c's segments DENSE assigns chunk c's tensors to the `Buffers` entries (`streams_mid`, `x_fp8`, the HC mixes, `shared_out`, `attn.topk512.<g>`, `attn.candidates`). Every stage reaches them through a reference or pointer to that entry (`HcBuffers`, `FfnAdd::shared_out_`, `SharedExpert::shared_out_`, `Indexer::picks`) or reads `Buffers` at run time, so no stage changes. MOE picks the Hot sum and table set by `MoeDeviceInput::chunk`. This applies to the chunk shape only. The 32-row shape and its traces are untouched.
- **Carry layers.** At a layer L whose stages leave `streams` unchanged, `streams` itself carries a chunk's rows from A(L) to A(L+1). That is an identity layer: the identity `hc_ffn` reads `streams` and the identity `ffn_hc_post` leaves it as it is (`src/dense/stages/identity.cpp`:19–34). Every layer the weights lack is one, and so is every layer under `identity_stages` (`src/dense/stages/layer_stages.hpp`:21–31). A layer that a point sink skips is one too (`runs_layer` false, `src/dense/points.hpp`:20). The DENSE device tests open such stacks (`kBlocksLayers` with real layers 0–3, 20, 21 and 24, `identity_stages`, the probes' stack without weights). In a sweep, A(L, c + 1) would overwrite chunk c's rows there, so for W > 1 DENSE copies `streams` into chunk c's `streams_mid` at the end of A(L, c) and back into `streams` at chunk c's step 6 of L, before the `out` point. No stage of a carry layer writes `streams_mid`. Same dtype and memory config on both sides, so `ttnn::copy` moves the pages without a compute kernel and the bits are the chunk steps' (tt-metal `ttnn/cpp/ttnn/operations/data_movement/copy/device/copy_same_memory_config_program_factory.cpp`:77 and 204: the compute kernel is built only to convert the dtype). Each copy moves 81,920 B a row (`src/dense/buffers.cpp`:33–34), with no store bytes added, so the cost figures above stand. A production stack has every layer real and no sink, so it copies nothing. No other per-chunk tensor needs a rule. At a carry layer the stages read none of them (the identity router writes `x_fp8`), and chunk c's `pre_mix` and HC mixes keep its last real layer's values for its next real layer, as in a chunk step. One effect stays: at a layer that a point sink skips, `Runtime::run` still reads back the staging and calls `RouterStage::pick`, and in a sweep the staging holds chunk W − 1's rows of the last layer that ran, not chunk c's, so that layer's picks, MOE records and `routed.out` are not the chunk path's; `ffn_add` is skipped there, so logits, KV and compressor state are unaffected. At W = 1 nothing changes. LAYER-SKIP, if it lands, runs its skipped (layer, chunk)s under the same rule.
- **Step tables are rewritten, not kept:** ≈ 552 B a row change per (layer, chunk) (§ 3.7 row P, all but `index_perm`). Past position 1,023, `index_perm0/1/2` (7,680 B a row) stay the same from chunk to chunk. A sweep that starts below position 1,024 still rewrites them twice a layer, because chunk 0's differ from chunk 1's and from the last chunk's that the previous layer wrote. A short last chunk may add two more. Per 32,768-row sweep, from position 1,024 on: 0.72 GB, ≈ 0.15 s at 4.71 GB/s. From position 0, as in the 32,768-token cell: 0.72 + 1.26 = 1.98 GB, ≈ 0.42 s. These are estimates (PCIe under load, `005-SSD-STREAMING/PREFILL-MEASURE` findings § Device).
- **The DEVEXP tables are per chunk because B(L, 0 … W − 1) run back to back.** MOE writes all W chunks' tables after the last chunk's readback, when none of the layer's device work is in flight, so no table is rewritten under a running B. Like the scan outputs, their size follows the largest layer, so MOE's sizing loop (§ 4.3 item 4) subtracts the W_max − 1 extra sets with them, before the slots.

**Decision 23: a sweep's rows wait on the device, in per-chunk tensor sets bound by assignment.** *Why:* once the SSD bytes go, the sweep is compute-bound (§ 10.7), so PCIe time would sit on its critical path, while the store costs ≈ 6.4× fewer bytes per row than growing the chunk (≈ 140 KB against ≈ 890 KB). Binding the role entries reuses every stage unchanged and copies nothing at real layers. At carry layers the copy through chunk c's `streams_mid` costs no device memory and only touches stacks that tests open. *Rejected:* parking the rows on the host (2 × 136 KB a row per layer, down after B and up before step 6: 357 GB, ≈ 76 s per 32,768-row sweep at 4.71 GB/s, an estimate, against a sweep of ≈ 300 s, plus 4.5 GB of host RAM out of the Host Cache); parking only `streams_mid` (215 GB, ≈ 46 s, and 2.7 GB of host RAM, to save ≈ 134 slots); device-to-device copies between one working set and a store (2 × 136 KB a row per layer of DRAM traffic, for what a binding does without it); step tables kept per chunk on the device (8,480 B a row allocated, ≈ 14 slots at 32,768 rows, to save ≈ 0.15–0.42 s of writes). For carry layers: `streams` per chunk in every sweep (81,920 B a row more, ≈ 134 slots at 32,768 rows, for a case only test stacks have); `streams` per chunk only on stacks with a carry layer (a point sink is set after open, `set_point_sink`, `src/dense/layer_stack.cpp`:805, and its `runs_layer` may change per step, so open cannot size the store from it, and the test stacks' store would no longer be production's); identity stages that copy `streams` ↔ `streams_mid` themselves (that changes every chunk step's ops on the test stacks, and misses the layers a sink skips, whose stages do not run).

### 4.5 What batching and the Drafter would take

- **Batching (BATCH):** the per-session KV items, the sessions × context table, the slot floor and the ring size are § 8.2.1.
- **Drafter:** 3 layers. Their dense parts, if shaped like a Backbone layer's attention and Shared Expert, take ≈ 0.33 GB each, ≈ 1 GB; their 3 × 128 experts take 7.2 GB in Coded Form (18,800,640 B each) if shaped like the Backbone's (Strata places all of them first). The Drafter's experts therefore go through the same Hot/Cold path, with `Policy::initial` giving them slots from the same budget.

## 5. Expert Cache slot layout

The slots hold the Coded Pack's Coded Form pages (`docs/formats.md` § Coded Pack), and the Hot path is `HotExpertFfn` on `ttiom::ops::mxfp4_matmul` (§ 5.4). Dense weights, the embedding and the hyperparameters come from the Device Pack; the Cold path computes from the Host Variants in the Host Cache (§ 10).

`ModelDir::open` (`src/loader/model_dir.cpp`) requires the Coded Pack: a Model Directory whose manifest lists none, or whose Coded Pack fails the quick check, fails at startup step `model_dir`, before the device opens.

### 5.1 Slots per layer

A slot is 18,800,640 B in every layer: gate, up and down, three matrices of 5,760 pages of 1,088 B (§ 5.2).

Slot counts are POLICY's (`StrataPolicy::initial()`, `002-ENGINE/POLICY/spec.md` § StrataPolicy): `frac = min(1, cache_bytes / Σ_l slot_bytes[l] · 384)`, `slots[l] = floor(frac · 384)`; the whole slots left over go to the lowest layer first, as many as fit (Strata `ds4_model.cu` L4476–4483); a layer with 2 ≤ slots < 384 keeps one spare. With equal slot bytes, every layer gets the same share and layer 0 the leftover.

The example below applies that rule to 15,194,397,696 B, § 4's free DRAM after every other buffer and before any scan outputs (`experiments/budget.py` in the Issue Directory derives the basis). § 4.3's loop runs with `HotExpertFfn::scan_bytes`, 1,097,728 B per slot (§ 5.4):
1. The full budget gives layer 0 28 slots.
2. With 28 slots' scan outputs subtracted, it gives 26.

Two passes suffice: 28 subtracted, 26 allocated (28,540,928 B).

| Layers | Slot bytes | Slots | Hot + spare | Bytes |
|---|---|---|---|---|
| 0 | 18,800,640 | 26 | 25 + 1 | 488,816,640 |
| 1–39, each | 18,800,640 | 20 | 19 + 1 | 376,012,800 |
| **Total** | Σ one slot per layer 752,025,600 | **806** | **766 + 40** | **15,153,315,840** |

- `frac` is 0.0525: every layer gets 20 slots (20.16 before the floor), and the leftover 123,149,312 B gives layer 0 6 more. 10,345,472 B are left to no slot. Whether a round-robin leftover suits ttiom better is POLICY's question (Open issues); it would also shrink the scan outputs, which follow the largest layer (§ 4.4).
- `StaticPolicy` (Reproducible Mode) uses the same counts with no spare: 806 Hot Experts.
- The runtime counts follow the measured budget, not this derivation: 824 slots at FINAL-BENCH's `"auto"` budget, for example.

### 5.2 Slot tensors

- **One device tensor per (layer, matrix)**, gate, up and down: `UINT32`, ROW_MAJOR, DRAM interleaved, `[1, S_l, P, 272]`. CACHE's `SlotTensors` holds the three and the layer's slot count `count`.
  - P = N·K / 2048 pages per slot, 5,760 for every matrix of the model. The matrices are gate and up W `[2304, 5120]` and down W `[5120, 2304]`, i.e. W [N, K] as the checkpoint stores it (`nk`).
  - A ROW_MAJOR page is one row of the last dimension: 272 u32 = 1,088 B, one Coded Form page holding two tiles (`docs/formats.md` § Coded Pack, Page layout).
  - Dim 1 is the slot count, and S_l includes the spare. A layer takes S_l × 18,800,640 B.
- **Pages match the Coded Pack unchanged.** Slot s of a matrix holds pages s·5,760 … s·5,760 + 5,759, i.e. `BufferRegion(s · 6,266,880, 6,266,880)`, in the Coded Pack's page order, so a Promotion copies the matrix's bytes with no conversion (`002-ENGINE/plan.md` decision 10).
  - 5,760 is a multiple of the 8 banks, so every slot starts in bank 0.
  - 1,088 = 17 × 64 B, so every page starts on a DRAM-aligned boundary with no padding.
  - Rejected: DRAM-sharded slot tensors, TTNN's usual layout for decode weight bandwidth. Sharding splits a slot across the banks' blocks, so a slot would no longer be one page range of the pack, and a Promotion would have to scatter it (against decision 10).
- **Decision: opaque UINT32 pages.** *Why:*
  - No TTNN op and no host path can read the pages as numbers by mistake: an accidental read gives integers, not plausible values.
  - It is MXFP4-PROBE's tested form.
  - Each page is one row.
  - `mxfp4_matmul` takes N and K from x and from its output, and checks N·K / 2048 = P.

  *Rejected:*
  - a BFLOAT8_B TILE `[1, S_l, N, K/2]` holding the same pages. Any TTNN op or `to_vector` would decode the pages as bfp8_b garbage, and K/2 misstates the matrix.
  - MXFP4-PROBE's 2-D `[S_l · 5760, 272]`, whose slot count is only implied.
- **Separate gate and up tensors.** *Rejected:* a fused `[1, S_l, 2·P, 272]`. It saves one call's fixed cost per layer (≈ 31 µs, `004-IQUANTS/MXFP4-MATMUL` § Device time), but the elementwise chain then needs a slice per call. Fusing is a tuning item for PERF.
- **Residency** is a host map from (layer, expert) to slot (`ExpertCache::slot`, `residency`), stable between commits. There is no device slot map: the picks are on the host anyway (§ 3.4), so the host writes each layer's slot mask or group indices into a preallocated device tensor (§ 3.4). Rejected: a device slot map tensor updated at the swap tick and indexed by device-side picks, which needs a device top-k and gather and gains nothing while Cold Experts need the picks on the host.
- **Addressing.** Decode and score windows run `mxfp4_matmul` in scan mode over the stacked slot tensor with a device mask `[1,1,1,S_l]`: one program and one trace for any number of active slots. Prefill chunks run it in grouped mode, one slot index per group of rows (§ 5.4).
- **Inactive slots.** `mxfp4_matmul` writes +0 into every inactive slot's output places on every call, eager and replayed, so the sum over slots needs no mask. `HotExpertFfn` still zero-fills its scan outputs at `allocate_scan`, and DENSE warms up and captures B_L while MOE's pick tables are all zero (§ 6.3), so no slot is read before it is loaded.
- **Prefill shapes are bucketed.** A grouped call's shape `[1, n, Mg, K]` is part of its program. `devexp::prefill_passes` (`src/devexp/tables.hpp`) groups each picked slot's rows, splits a group at 128 rows, and cuts the groups, in ascending slot order, into passes: Mg is the power of two in {32, 64, 128} that holds a pass's largest group, n' the power of two ≥ its groups but at most min(S_l, 2R / Mg), so a pass holds at most the 2R grouped rows of § 4.4; padding groups repeat group 0's slot with zero rows and zero weights. Per pass: `ttnn::embedding` gathers the rows of a row-major copy of `x_fp8`; gate, up and down run `mxfp4_matmul` grouped; the fp32 outputs go back one rank at a time (a row's k-th pick of the pass by ascending slot) through `ttiom::ops::write_rows` into a row-major stage, which is tilized and added into the output, so each row adds its picks in ascending slot order, with the bits of the 32-row path. The programs are bounded by the distinct S_l values × 3 Mg × the few n' values, and the first chunks that use them compile them (§ 1.3).

### 5.3 Promotion protocol

A Promotion streams one expert's Coded Form pages into a slot, from the Coded Pack on the SSD through the reader (§ 10.4) or from a pinned Host Cache copy (decision 15 below), on CACHE's thread and CQ1 (§ 2), while steps run on CQ0. An expert is one contiguous range of 18,800,640 B at off(L, E) (`docs/formats.md` § Coded Pack, Expert regions): gate, up and down, 6,266,880 B each. `ExpertCache` takes the `const CodedPack&` (its constructors, `budgets` and `slot_bytes`), and the default `ExpertReader` submits the Coded Pack's parts to the reader at Promotion priority.

1. **Decide** (step thread, swap tick): `Policy::tick` returns Promotions; `ExpertCache::apply` queues them. When `Budgets.host.copies_feed_promotions` holds and a promoted expert has a resident, transient or lingering Host Cache copy whose read landed without failure, MOE pins that slot first (after `HostCache::check`, § 10.2's tick order) and passes it to `apply` beside the Decisions (decision 15). A Promotion with `replaces ≥ 0` targets its layer's spare slot. An initial load takes the next slot of its layer in `Placement::loads` order (the i-th load of a layer gets slot i), so the slot of every initially loaded expert depends on the placement alone, which keeps the Hot sum's slot order repeatable (§ 3.4). A refill after a failed load takes any free slot.
2. **Fence on the freed slot** (CACHE's thread): before its first write, CACHE's thread enqueues `wait_for_mesh_event(CQ1, E_free(s))`, where E_free(s) is the CQ0 event recorded at the commit that made slot s free. E_free is a device-only event (`MeshCommandQueue::enqueue_record_event`, no host notification), so no completion-queue reader polls for it (§ 2). CQ1 then writes only after the device has finished every step enqueued before that commit, the last ones that could read s. A slot never read since startup has no fence.
3. **Read and write** (CACHE's thread): with a pinned Host Cache copy, the slot's bytes are the source and nothing is read. Otherwise the reader reads the expert's range in parts of at most `reader.part_kib` into 4 page-aligned staging buffers in host RAM, one part each: CACHE's thread keeps up to 4 parts submitted, so part i + 1 is read while part i is written, and the next Promotion's first parts while the current one's last are (decision 8). The staging unit is `lcm(1,088, 4096)` = 69,632 B, and a part is whole staging units (60 = 4,177,920 B at the default), so every part is whole pages and aligned for direct I/O. Each part, or the Host copy's bytes, goes to the slot in write calls cut at whole pages, `max(page, write_bytes / page · page)`: 240 pages = 261,120 B at the default `cache.write_kib` of 256 KiB, overlapping the next read. Pages go up unchanged into `BufferRegion(s · 6,266,880, 6,266,880)` of each matrix's slot tensor (§ 5.2).
   - Each call is `ttnn::copy_to_device(CQ1, bytes, slot_tensor, BufferRegion(...))`: a non-blocking write through CQ1's issue ring, which records nothing to the host.
   - These calls, like the event calls of steps 2 and 4, are made only while the write gate is open (§ 2).
   - A call copies its bytes into the issue ring at ≈ 13 GB/s (0.5 ms per 6.6 MB, *E3*), so a 256 KiB call holds the API mutex for ≈ 20 µs.
   - The link runs at 6.5 GB/s while CQ0 replays traces *(E3, E5)*. The SSD (≈ 1.8 GB/s) sets the pace, ≈ 10 ms per expert, and the gate's windows kept that pace *(E11)*.
   - `cache.verify_checksums` checks the Coded Pack's per-matrix checksums, hashing each matrix across its parts with the streaming XXH3 (`XXH3_128bits_update`).
   - Rejected: tt-metal's pinned transfer (the staging buffer's `experimental::PinnedMemory` attached to the write). Each non-blocking pinned write records a host-notified event (`mesh_command_queue_base.cpp` 288–297) that CQ1's reader polls until the write lands. The issue ring already carries the link's 6.5 GB/s, well above the SSD's rate, and the gate already limits the step thread's wait to one capped call, which is all that a pinned write's shorter hold of the mutex would gain.
4. **Ready** (CACHE's thread): when the last part's write call has returned, it records E_ready on CQ1 as a device-only event (`MeshCommandQueue::enqueue_record_event`) and puts the Promotion on the ready list. Nothing on CQ1 is recorded to the host, so CQ1's completion reader never polls (§ 2, E10).
5. **Commit** (step thread, `MoeStep::begin` → `ExpertCache::commit`, between steps only): for each Promotion on the ready list, map the expert to the slot, evict `replaces` (its slot becomes the layer's new spare and gets E_free recorded on CQ0 now), enqueue `wait_for_mesh_event(CQ0, E_ready)`, and return the Result. The host does not ask whether the writes have landed; CQ0 waits for them on the device before any work enqueued after the commit.
   - **Cost on the device.** CQ0 waits only for Promotion bytes still crossing the link at the commit.
     - With the gate, CACHE's thread writes during the Cold Experts and after the step's `end`.
     - In decode, bytes written in layer 39's Cold window have the combine and the head (≈ 4 ms of CQ0 work) to cross the link before CQ0 reaches the wait.
     - So only the one or two calls made after `end` can still be in flight: ≈ 0.1 ms on the link, an estimate.
     - E10 measured the worst case of a commit right after a large write: ≈ 0.3 ms after a paced half-slot write and ≤ 0.65 ms after a 6.6 MB one.
   - **Cost on the host.** A step never waits for a Promotion to finish: a Cold pick runs on the CPU while its Promotion streams, as `002-ENGINE/spec.md` § Memory and placement requires. The step thread waits for CACHE's thread only at a gate close, for the one tt-metal call in progress (≤ 25 µs, § 2). Back-to-back Promotions cost ≈ 1% of a step (§ 3.8).
   - Rejected: E_ready recorded to the host and polled with `EventQuery` at the commit. CQ0 would then never wait, but CQ1's reader would poll for ≈ 0.3 ms at the end of every Promotion *(E10)*: a second spinning tt-metal thread that needs a CPU of its own, and that nothing can single out from the open's other threads (§ 2).

**Invariant: no slot an in-flight step can read is ever written.** A step reads only slots in the residency map at its `begin`. A slot is written only while it is free (the spare, or empty), and a slot becomes free only at a commit, which removes it from the map before the next step is enqueued; its write waits on the device for E_free, i.e. for every step enqueued before that commit. A written slot enters the map only at a commit after its last write was enqueued on CQ1 with E_ready behind it, and that commit makes CQ0 wait on the device for E_ready before any later work, so the first step that reads the slot starts after the writes have landed (E10: no stale read). Residency never changes inside a step, so all layers of a step see one map.

- **Limits:** a layer has one spare, so at most one swap per layer is in flight; POLICY's `max_inflight` caps the total at 32 (`placement.strata.max_inflight`; Strata's 8, `docs/PERF.md` § Placement sweep; `002-ENGINE/spec.md` § Memory and placement). CACHE rejects a Promotion with no free slot.
- **Cancellation:** a queued Promotion is dropped; one in flight stops at its next part boundary. The slot returns to the free list (it is still the spare, with its old E_free already satisfied), and the Result is `cancelled`.
- **Failed upload** (read error, short read, checksum mismatch, tt-metal exception): the expert stays Cold, the slot is freed, the Result is `failed`, and CACHE warns `promotion_failed` (`002-ENGINE/spec.md` § Engine interface, Failures).
- **Initial load and Reproducible Mode** use the same path: `Placement::loads` are Promotions with `replaces = -1` into the empty slots, committed as their last writes are enqueued, while requests run. Reproducible Mode calls `wait_initial_load()` before the first request, which waits on the host until every initial load's writes are enqueued and commits them, then `freeze()`; CQ0's waits on their E_ready events put the first request after the writes. `StaticPolicy` has no spare.

**Decision 15: Promotion from RAM** (PROMOTE-FROM-RAM, `tiered`'s gate G1; § 10). When `copies_feed_promotions` holds and the expert has a resident, transient or lingering copy, landed (its read succeeded) and not already pinned, MOE pins that slot after `HostCache::check` and before `ExpertCache::apply`, which takes the copies (`cache::HostCopy`: the record's bytes, the expert's Coded Pack region) beside the Decisions (a Host eviction of the copy in the same or a later tick stays legal: the pin keeps its bytes until `unpin`, § 10.3, Flags); CACHE's thread writes the slot's pages straight to CQ1 (no read, no staging), in the write calls a read Promotion of the same layer makes, under the same write gate, fences, `cache.verify_checksums` and commit as above; a cancel stops it at its next write call. MOE unpins the slot at the Promotion's Result, between the commit that returns it and `HostCache::commit`, and `~MoeStep` destroys the Expert Cache before the Host Cache. A transient counts: at the pin it holds the expert's exact bytes and becomes resident or lingering in the same tick, and Strata mostly promotes experts that just missed. The invariant above, the fences and the gate are unchanged: the copy is a host source like a staging buffer. Without a copy the Promotion reads the Coded Pack through the reader at Promotion priority. The copy then becomes a duplicate (`set_hot` at the commit). *Why:* in MXFP4 mode a Host copy is the Promotion's exact bytes, so the SSD is not read again. *Rejected:* copying the slot into staging first (a 18.8 MB copy for nothing).

### 5.4 Hot path

- **`ttiom::HotExpertFfn`**, in `include/ttiom/devexp/hot_expert_ffn.hpp` and `src/devexp/hot_expert_ffn.cpp` (DEVEXP): the constructor `(MeshDevice&, int max_rows)`, static `scan_bytes` (1,097,728 B per slot), `allocate_scan`, `write_picks`, `enqueue` and `run`. MOE reaches it through `moe::HotSeam`, whose device implementation is `RealHot` in `src/moe/adapters.cpp`; MOE's host tests fake the seam.
- **Pick tables** (§ 3.4): the L2 mask `[1,1,1,S_l]` bf16 and the weights `[1,S_l,32,1]` fp32 TILE for the 32-row shape, and `src/devexp/tables.hpp`'s grouped-row tables.
- **Scan mode** (R = 32: decode, Score Windows, prefill steps of ≤ 32 rows, and up to 32 sessions' rows, § 8.2):
  1. `mxfp4_matmul` scan for gate and for up, with the shared x and bf16 outputs `[1, S_l, 32, 2304]`;
  2. the elementwise chain: fp32 `silu(min(gate, 10)) · clamp(up, ±10)`, × the routing weight, bf16, `round_fp8_e4m3`;
  3. `mxfp4_matmul` scan for down, with per-slot h `[1, S_l, 32, 2304]` and an fp32 output `[1, S_l, 32, 5120]`;
  4. the fp32 sum over slots in ascending slot order from +0 (slot 0 plus +0, then slots 1, 2, …).

  The scan outputs are `[1, S_l, 32, N]`: gate, up and h bf16, y fp32, 1,097,728 B per slot. The routing weight is applied to h before `w2` (REF's order), so a row that did not pick an active slot gets exactly 0 there.
- **Grouped mode** (R = `max_rows`, prefill chunks): the passes of § 5.2, `mxfp4_matmul` grouped for gate, up and down with the chain between them, then the `write_rows` back-scatter in ascending slot order. So each row adds its picks in ascending slot order.
- **Inactive slots.** h and y are exactly +0 in inactive slots' places (§ 5.2).
- **Reproducible Mode:** `StaticPolicy` never promotes, the i-th load of a layer goes to slot i, and the slot sum is in ascending order (§§ 3.4, 5.3).
- **Rows are independent.** Each output row depends on its own x row only (§ 8.2.7).
- **`ttiom::ops::mxfp4_matmul`**, `include/ttiom/ops/mxfp4_matmul.hpp`, `src/ops/mxfp4_matmul/` (`004-IQUANTS/OP-MXFP4-MATMUL`). Its design is `004-IQUANTS/MXFP4-MATMUL`'s A1 (§ Designs tried):
  - each call decodes each active slot's (or group's) W tiles once into L1, as bfp8_b, through MXFP4-PROBE's carrier decode;
  - it multiplies them with every row tile of the call on all 110 cores, with x multicast from one core.

  The header, in the form of `include/ttiom/ops/`:

  ```cpp
  enum class Mxfp4Mode : std::uint8_t { scan, grouped };

  // Fused Coded Form decode and matmul: out = x · Wᵀ per slot (scan) or per group (grouped), W read from a Coded
  // Form slot tensor as stored (docs/formats.md § Coded Pack, Page layout). LoFi, fp32 Dest; K reduced in ascending
  // K-tile order with exact fp32 partials between K blocks. Enqueued on CQ0; allocates nothing; the mask and index
  // values are read on the device, so one program and one trace serve any picks.
  //
  // | Tensor          | Shape                                         | Dtype              | Layout    | Memory            |
  // |-----------------|-----------------------------------------------|--------------------|-----------|-------------------|
  // | x (scan)        | [1, 1, 32, K] (shared) or [1, S, 32, K]       | BFLOAT16           | TILE      | DRAM interleaved  |
  // | x (grouped)     | [1, n, Mg, K], Mg ∈ {32, 64, 128}             | BFLOAT16           | TILE      | DRAM interleaved  |
  // | w               | [1, S, N·K / 2048, 272]                       | UINT32             | ROW_MAJOR | DRAM interleaved  |
  // | select (scan)   | [1, 1, 1, S]: 1.0 active, 0.0 inactive        | BFLOAT16           | ROW_MAJOR | DRAM interleaved  |
  // | select (grouped)| [1, 1, 1, n]: the slot of each group          | UINT16             | ROW_MAJOR | DRAM interleaved  |
  // | out (scan)      | [1, S, 32, N], preallocated                   | BFLOAT16 / FLOAT32 | TILE      | DRAM interleaved  |
  // | out (grouped)   | [1, n, Mg, N], preallocated                   | BFLOAT16 / FLOAT32 | TILE      | DRAM interleaved  |
  void mxfp4_matmul(Mxfp4Mode mode, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& select,
                    const ttnn::Tensor& out);
  ```

  - **Output dtype** is out's, bf16 or fp32.
  - **Scan mode.** Each active slot s gives x · W_sᵀ, from the shared x (gate, up) or from its own row block of x (down, x = h). Inactive slots' output places are +0 on every call, eager and replayed.
  - **Grouped mode.** Group g gives x_g · W_sᵀ for slot s = `select[g]`. All n groups are computed, padding groups and repeated indices included; `HotExpertFfn` discards the padding rows' outputs.
  - **The same bits in scan and grouped mode.** K is reduced in ascending K-tile order into fp32 Dest, with exact fp32 partials between K blocks, so scan and grouped mode give the same bits for the same row and slot. OP-MXFP4-MATMUL tests it.
  - **The compute config is fixed:** LoFi, `fp32_dest_acc_en`, `math_approx_mode` false. *Why:* the op has one caller, and the decode's exactness needs fp32 Dest.
  - **The program-cache key** is the mode, x's shape (shared or per slot), S, N, K, n and Mg, and out's dtype. It never contains the mask or index values, or buffer addresses (runtime arguments, § 1.4).
  - **It allocates nothing:** no output and no program-cache buffer, so § 4.3's rules hold inside a step and after the captures. It is enqueued on CQ0, and one B_L capture serves any picks (§ 6.1).
  - **Validation and out-of-range mask or index values** are as `004-IQUANTS/OP-MXFP4-MATMUL/spec.md` § Op behaviour says.

  *Rejected:*
  - a device slot list `[1,1,1,S]` uint16 plus a count, a second table format beside the mask, for a few µs of a ≤ 32-entry scan on the reader;
  - two function names: one op serves scan and grouped mode;
  - a compute-config parameter, since there is no second caller.

## 6. Trace strategy

Constraints (`research/tt-metal-op-coverage-facts.md` § 4; `tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrectness.md`): no host reads, writes or event syncs inside a capture; programs compiled before capture; fixed buffer addresses; nothing allocated after capture may be needed across replays; ops with compile-time-constant arguments recompile, so per-step values go in tensor arguments.

### 6.1 Per mode

| Mode | Traced | Eager |
|---|---|---|
| Decode, score windows, prefill steps of ≤ 32 rows (the 32-row shape) | per layer L: **segment A_L** = MoE `combine` of layer L−1 (with the L3 tilize), Shared + routed and `hc_post` (segment C); Engram `add` before blocks 1 and 14 (with the E tilize); then everything up to the staging copy (§ 3.2 step 1); A_0 starts with the E0 tilize instead. **Segment B_L** = the Shared Expert and MoE `hot` (`HotExpertFfn`'s device part). **Segment H** = MoE `combine` of layer 39, Shared + routed, `hc_post`, final `hc_pre`, `norm`, head and greedy `argmax`. 81 traces; only device phases inside them (§ 1.5) | the host phases (`route`, `cold`, Engram `upload`, DENSE's top-6) with their writes and readbacks between replays (E0, P, E, L1, L2, L3, T); host sampling after the step for non-greedy sampling; after the step, the 32-row argmax when a greedy entry of `sample`'s list is not the head row (§ 3.6) |
| Prefill chunks (> 32 rows) | none | every op, at the chunk shape |

- **Why per-layer segments.** Each layer has one blocking readback (L1) and two host phases with writes (`route` with L2, `cold` with L3) that the next device work depends on (§ 3.2), and a trace can hold none of them, so a layer splits into the two segments around them, and the hooks into phases that fall on either side (§ 1.5). Rejected: one trace per step (impossible with host round trips inside it) and eager decode, which dispatches ≈ 2,400 ops per token from the host; at tens of µs each that is tens of ms per token against a ≈ 97 ms budget (§ 3.8).
- **Why prefill is eager.** A chunk's device time (≈ 0.3–0.5 s) and its CPU time (seconds) dwarf the host dispatch of ≈ 2,400 ops; DEVEXP's grouped-row shapes vary with the chunk's picks; and a 2,048-row capture would need its own trace memory. PERF may trace the dense part of prefill.
- One set of traces serves decode, score windows and short prefill steps: they share the 32-row shape, and the valid rows, positions and phases are data (padding rows are zeros and write no state). The capture of B_L uses DEVEXP's scan mode (a slot mask), so one capture covers any set of Hot picks *(E2)*; with 0 slots (all-CPU run) B_L holds only the Shared Expert. B_L captures `HotExpertFfn::enqueue` at R = 32, whose `mxfp4_matmul` calls read the slot mask on the device (§ 5.4). Rejected: the A1 prototype's active-slot list in runtime arguments, which takes one program and one capture per pick pattern.

### 6.2 Values written between replays

Every value that changes between replays is a preallocated device tensor written by the host on CQ0 between replays; no op in a traced segment takes a per-step scalar. A P, L2 or L3 tensor is written only when its bytes change (§ 3.7): the replay reads the same fixed address either way, and the tensor still holds the bytes of its last write.

| Value | Tensor | Written | Read by |
|---|---|---|---|
| positions, ratio-2 RoPE positions (`p − p mod 2`) | `[1, 32]` u32 each (P) | step start | RoPE via `ttnn::embedding(position, cos/sin table)` *(E6)* |
| window slots | `[1, 1, 32, 128]` u32 (P) | step start | index lists (plus each layer's ring base, added on the device) |
| visible compressed counts `(p + 1) div r`, valid lengths `max((start_pos + rows) div r, 1)`, per ratio | `[32]` and `[1, 1]` u32 (P) | step start | the index lists, `topk_large_indices(valid_length_tensor)` *(E6)* |
| write targets: ring slot, compressed row per ratio, ratio-2 state slot, `kSentinel` for rows that do not write | `[32]` u32 × 4 (P) | step start | `ttiom::ops::write_rows`, with the layer's ring or compressed base as its `row_offset` |
| ATTN's `index_perm0/1/2`, INDEXER's `candidate_pin` | `[1, 1, 32, 640]` u32 × 3, `[32]` u32 (P) | step start | the index lists (`ttiom::ops::index_list`), the candidate blocks |
| embedding rows | `[32, 5120]` bf16 row-major, valid rows (E0) | step start | the tilize at the head of A_0 |
| Engram rows | `[32, 6144]` bf16 row-major, valid rows (E) | Engram `upload`, before A_1 and A_14 | the tilize in Engram `add` |
| Hot pick tables (slot mask, weights) | `[1,1,1,S_l]` bf16, `[1,S_l,32,1]` fp32 TILE (L2) | MoE `route`, before B_L | MoE `hot` (`HotExpertFfn`) |
| Cold sum | `[32, 5120]` fp32 row-major, valid rows (L3) | MoE `cold`, before A_{L+1} (or H) | the tilize in MoE `combine` |

- **Ops whose behaviour depends on position or length take tensor arguments** *(E6)*: RoPE cos/sin by `ttnn::embedding` from the position tensor, `topk_large_indices` with `valid_length_tensor`, `sparse_sdpa` with device index lists; one capture replayed at positions 700 and 3,001 was bitwise equal to eager runs. KV, compressed-row, index-key and compressor-state writes at device-given rows are `ttiom::ops::write_rows` (§ 7 row 14), and the index keys' TILE copy `ttiom::ops::write_tile_rows` (§ 7 row 13), one call each with the targets from P.
- **The ratio-2 compressor's alternate steps** use one capture: the compressor always runs, the state slot and output row are tensors, and the valid length hides a partial row until its group completes (§ 3.3). Fallback if a needed op cannot take the row as a tensor: two captures of A_L for layers 2, 8 and 14 (complete and incomplete group), chosen by the host from the position's parity.
- **Command queues.** CQ0: every trace replay, every eager op, the writes and readbacks above, and `wait_for_mesh_event` on CACHE's E_ready events. CQ1: Promotion writes and their waits on E_free (§ 5.3).
  - On the device, CQ1's writes slowed trace replays queued back to back by 2% *(E3)*.
  - On the host, both queues take the MeshDevice's one API mutex, so CACHE's thread writes only while the write gate is open, in calls of at most 256 KiB (§ 2).
  - With the gate, a decode-like loop of replays, readbacks and small writes ran ≈ 1% slower while Promotions ran back to back *(E11)*.

### 6.3 Capture and trace region

- Capture runs at the end of `LayerStack::open`, after every allocation including the Expert Cache (§ 4.3), with the hooks prepared; every segment runs once eagerly, in step order, at the chunk shape and then at 32 rows, so its programs are compiled, then every segment is captured on CQ0 (§ 4.3 item 5). DENSE calls the hooks' device phases inside both runs and no host phase in between, so MOE's pick tables are still all zero, as `prepare` left them: no slot is read before it is loaded (§ 5.2). The warm-up runs on zero inputs with every row padding; DENSE calls `reset()` after the capture. The all-zero masks make `mxfp4_matmul` read no slot page and write zeros; its grouped programs compile on first use, after the captures, and allocate no program-cache buffer, so § 4.3 item 5's rule holds.
- **Trace region: 160 MiB** (`device.trace_region_mib`), in the memory budget (§ 4.2). The 81 captures hold only dispatch commands for the 32-row shape (≈ 60–80 ops per layer): DENSE/STACK measured them at 102,711,296 B (98.0 MiB) for the 40 layers with every stage real and the Padding hooks standing in for MOE's and ENGRAM's device phases (largest segment A_20, 3.1 MiB). The default is the smallest multiple of 16 MiB ≥ 1.5 × that, the 1.5 leaving room for the real hooks' device phases (≈ 15 ops per layer against DENSE's 60–80); MOE and ENGRAM meet it at their own capture, where a capture that does not fit fails at startup with an error. At `sessions` = 32 × 4K (8.2.1's TESTS configuration), with every stage real and the Padding hooks over zero MoE and Engram, the 81 captures total 19,013,632 B (18.1 MiB, largest A_14 802,816 B; `dense_sessions` case 2, 2026-11-14, ttiom 9d33895 with that test), as at one Session (`dense_stack`'s 18.2 MiB the same day): the captures shrank since STACK's figure, and the per-row tables add no op but the ratio-2 compressor's two `write_rows` (8.2.3).

## 7. TTNN op coverage

One row per function on `model.py`'s decode and prefill paths (`Transformer.forward`, 1245–1275, and its callees in 152–1019, plus `sample`), engram.py's hashing, and each kernel.py kernel (`research/deepseek-reference-code-facts.md` § 1). Vision (`merge_image_embeddings`, `bias_vl`) and the Drafter (MTP/DSpark, 1022–1159; `forward_spec`, 1278–1285) are excluded. Status: **fits** (the op exists and matches, by reading or by an experiment), **check** (an op exists; its owner confirms semantics or shapes in its first tests), **gap** (no usable op; the row says what is written or proposed). DENSE is the owner as a whole; its Planning splits the rows among its parts.

| # | Op (function, `model.py` line) | Decode | Prefill | Implementation | Status | Owner |
|---|---|---|---|---|---|---|
| 1 | `ParallelEmbedding` 152–178 | CPU | CPU | gather from the bf16 table in RAM, upload of the valid rows (E0), tilized at the head of A_0 (`tilize_with_zero_padding`, E9) | fits | DENSE |
| 2 | `linear()` 181–207, FP8 weights (`wq_a`, `wq_b`, `wkv`, `wo_b`, indexer `wq_b`, Shared Expert) | device | device | `round_fp8_e4m3` on the input, `ttnn::linear` over bf16 weights holding the FP8 values exactly, LoFi, fp32 accumulation (§ 3.9) | fits | DENSE |
| 3 | `linear()`, BF16 weights (router, compressor, indexer `weights_proj`/`wk`, head) | device | device | `ttnn::linear` (`wk`) or `ds::Linear` (the others, DRAM-sharded, § 4.2), HiFi4, fp32 accumulation | fits | DENSE |
| 4 | `linear()`, FP4 weights (Routed Experts) | device (Hot) | device (Hot) | `HotExpertFfn` on `ttiom::ops::mxfp4_matmul` (row 21, § 5.4) | built (row 21) | DEVEXP |
| 5 | `Linear`, `ColumnParallelLinear`, `RowParallelLinear` 210–278 | device | device | `ttnn::linear` on one device (no split) | fits | DENSE |
| 6 | `RMSNorm` 281–293 (all norms) | device | device | block norms (`attn_norm`, `ffn_norm`, the final norm): `ttiom::ops::block_norm` (`src/ops/block_norm/`), the fp32 statistic and bf16 rounding in one program, since `ttnn::rms_norm` with `fp32_dest_acc_en` missed HC's fp32-statistic check by 1.5e-3 (bound 5e-4); the other norms (ATTN's q_norm and kv_norm, the compressor's and indexer's): the same op on an fp32 copy (`typecast`) of their bf16 input | block norms fit (golden s2 and c1, layers 0, 1, 20, 39: worst \|scale − 1\| 3.6e-4); `rms_norm` check for the other norms by their owners | DENSE |
| 7 | `ParallelEngramEmbedding` 296–325 | CPU | CPU | hashed rows read from the Engram File, FP8 × E8M0 dequantized to bf16 | fits | ENGRAM |
| 8 | `Engram` 328–365 | device | device | `round_fp8_e4m3`, `ds::Linear` (`wkv` in 2 DRAM-sharded chunks, bf16), fp32 eltwise gate (`multiply`, `sum`, `rsqrt`, `sign`, `abs`, `sqrt`, `sigmoid`), `add` into the 4 streams | check: the gate chain in fp32 against the golden Engram points (ENGRAM's device tests) | ENGRAM |
| 9 | `precompute_freqs_cis` 368–389 | host at open | host at open | cos/sin tables per position for θ 10000 and θ 160000 with YaRN, uploaded once | fits | DENSE |
| 10 | `apply_rotary_emb` 392–406 (forward and inverse) | device | device | adjacent pairs `x·cos + (x·T)·sin` by `experimental::rotary_embedding_llama` (prefill mode, interleaved TILE) on the last 64 dims of each head, sliced off and concatenated back; T the 32×32 pair-swap matrix, its transpose for the inverse; cos/sin per row by `ttnn::embedding(positions)` from bf16 tables uploaded at open. `rotary_embedding_indexed` takes one start offset per call, not per-row positions: not used | fits *(E6; DENSE/ATTN: attn.q within 5.5e-3 rel. L2 of golden s2)* | DENSE |
| 11 | `get_window_topk_idxs` 409–426 | host | host | window index rows written per step (P), ring base added per layer | fits | DENSE |
| 12 | `Compressor` 429–485 | device | device | ratio 1: bf16 `linear` (HiFi4) + norm; ratio 2: `linear` (`wkv`, `wgate`) into fp32, the partner row by a static shift through a `[R + 1, 1024]` fp32 ROW_MAJOR buffer (row 0 the state's slot 0, copied before the step's state write; `slice_write`, `slice`), the 2-position softmax pooling in fp32 on the SFPU (`maximum`, `subtract`, `exp`, `divide`, the partner score clamped to −FLT_MAX), then a bf16 rounding and the norm (`ops::block_norm` on an fp32 copy, as q_norm's). `experimental::deepseek_prefill::csa_compressor` takes bf16 only, so it does not repeat REF's fp32 pooling | fits (DENSE/COMPRESS: composite ops; `attn.latent` ≤ 2.4e-3 rel. L2 to golden, the state bitwise); `csa_compressor` stays unused, since PRECISION did not measure bf16 pooling | DENSE |
| 13 | `Indexer` 488–581 | device | device | q: `linear`, RoPE, `round_fp4_e2m1(E8M0_per32)`; keys (KV sources): `wk`, the fp32 RMSNorm, RoPE at the group's first position, FP4 rounding, row writes into the ROW_MAJOR keys and into their bfp8_b TILE copy (the keys + 32 zero rows; `ttiom::ops::write_tile_rows`, `002-ENGINE/DENSE/OP-TILE-ROW-WRITE`: 0.18 ms eager and 0.035 ms replayed per decode step for the four at 131,072 positions, against 2.0 ms for re-tilizing the copies); weights × 1/64 (exact); scores Σ_h relu(q·k)·w: `experimental::indexer_score_dsa` at HiFi2 with the bf16 DEST it forces (§ 3.9), `chunk_start_idx` T − 32 so its own mask touches only the zero rows, and the step tables as `kv_len_tensor` (`valid_len`: only the prefix ceil32(valid_len) is scored, work ∝ it, the columns past it stale) and `row_kv_len_tensor` (`visible`: −inf past each row's count, the causal mask), both read on the device so a replay follows them; nothing reads the stale columns (`topk_large_indices` stops at `valid_len`, the candidate ops at ceil32(`valid_len`), row 16; with nothing visible `valid_len` is 1, not 0, which `topk_large_indices` takes as the whole row, and column 0 is −inf from the mask); in blocks of 256 q rows; top-512: `experimental::topk_large_indices` with `valid_length_tensor` (Blackhole only) into one `[R, 512]` buffer per KV Group | fits (DENSE/INDEXER: golden q, k, scores, top-512 on s2 and c1 at 4,096 and 131,072 positions) | DENSE |
| 14 | `Attention._window_kv` 701–721 and the compressed-row writes of `_compress_kv` | device | device | window rows written unrounded (§ 3.9), compressed rows after `round_fp4_e2m1(E4M3_per16)`; each by a row write into the row-major bf16 KV group tensor at a row given by a device tensor. DENSE/ATTN writes the untilized window kv with `write_rows` before the list is built; the ring then holds the device's own `attn.kv` rows bitwise | gap: `paged_update_cache`, `update_cache`, `indexed_page_cache` work on TILE caches, and `update_padded_kv_cache` copies 32-row-aligned slabs on a 2D mesh; the ttiom op `ttiom::ops::write_rows` (`002-ENGINE/DENSE/OP-ROW-WRITE`, § 1.4); for the index keys' TILE copy (row 13), whose rows `paged_update_cache` cannot write safely when they share a tile row, `ttiom::ops::write_tile_rows` (`002-ENGINE/DENSE/OP-TILE-ROW-WRITE`) | DENSE |
| 15 | `Attention._compress_topk_idxs` 723–738 | device | device | index list: the ttiom op `ttiom::ops::index_list` (`src/ops/index_list/`, `002-ENGINE/PERF-EXTRAS/OP-INDEX-LIST`), one dataflow-only program per layer with the bases as runtime arguments: entry j is window slot + ring base or top-512 pick + compressed base, as the step's `index_perm` selects, or the sentinel, so the valid window and compressed entries come ahead of the sentinel tail | fits (DENSE/ATTN: every window set equals the golden one) | DENSE |
| 16 | `select_candidate_blocks` 584–611 | device | device | `ops::candidate_block_maxima` (OP-INDEX-CANDIDATES): the block maxima over 8 of the scorer's row-major output below ceil32(valid_len), −inf after, the row's newest block (`candidate_pin`) +inf, then `topk_large_indices(k = 2048)` over all ≥ 2,048 blocks (a narrower search orders ties differently); at 24/28/32/36 `ops::mask_candidate_blocks`: −inf in place outside the row's candidate blocks, below ceil32(valid_len) | fits (DENSE/INDEXER: golden blocks on c1; synthetic scores over 131,072 positions against a host port); real data beyond 16,384 positions is STACK's (`dense-long`) | DENSE |
| 17 | `Attention.forward` 766–791: sparse attention with sinks | device | device | `ttnn::transformer::sparse_sdpa`, 64 heads, `v_dim` 512, `k_chunk_size` 128, ROW_MAJOR q and KV, HiFi4 with fp32 dest and exact exp (§ 3.9); `attention_sink` = `attn_sink / scale`, since the op multiplies it by scale; valid entries first and the sentinels a contiguous tail, at least one valid entry per row (padding rows list slot 0); its output is a transient | fits *(E1; DENSE/ATTN: rel. L2 1.9–2.0e-2, PCC 0.9998 on REF's `kernels/sparse_attn` cases)* | DENSE |
| 18 | `Attention.forward`: output FP8 rounding, grouped `wo_a` (8 groups, 4096 → 1024), `wo_b` | device | device | `round_fp8_e4m3`; batched `ttnn::matmul` `[8, R, 4096] × [8, 4096, 1024]` or `experimental::deepseek::mla::matmul_wo`; `linear` | fits (batched matmul); `matmul_wo` check by DENSE/ATTN if PERF wants it | DENSE |
| 19 | `Gate` 794–829 | device + host | device + host | `linear` with fp32 output, `softplus`, `sqrt` on the device; bias, top-6, normalization, ×1.5 on the host | fits *(E8)* | DENSE |
| 20 | `Expert` 832–853, Shared Expert | device | device | `round_fp8_e4m3`, `linear` `w1`/`w3`, `ttnn::clamped_silu_glu` (limit 10), `round_fp8_e4m3`, `linear` `w2` | fits | DENSE |
| 21 | `Expert` 832–853, Hot Routed Experts | device | device | `HotExpertFfn` (`src/devexp/`): `ttiom::ops::mxfp4_matmul` at LoFi over the Coded Form slot tensors (§ 5.2), gate/up (scan mode in the 32-row shape, grouped mode in prefill), `clamped_silu_glu`'s multiply in fp32, weight × h, `round_fp8_e4m3`, `mxfp4_matmul` down, summed per row in slot order by an fp32 `ttnn::add` chain (§§ 3.4, 5.4) | built (DEVEXP; `004-IQUANTS/CODED-FFN`) | DEVEXP |
| 22 | `Expert` 832–853, Cold Routed Experts | CPU | CPU | `ColdExpertFfn`: ttiom's AVX-512 IQ×Q8_K rows (bit-identical to ggml's vec_dots, 8 rows a pass, every expert size; `src/host/iq_avx512.cpp`; ggml's tiled AVX-512 VNNI path is kept for the bench and tests), Q8_K activations; the same path for every row: no expert reaches the tiled threshold (§ 8.2.7 row 1) | fits | HOSTEXP |
| 23 | `MoE.forward` 856–906 | device + CPU | device + CPU | hook phases (§ 1.5): Hot/Cold split and pick tables (`route`), Cold sum upload of the valid rows (`cold`), its tilize and Hot + Cold with `ttnn::add` into preallocated fp32 tensors (`combine`); DENSE adds Shared + routed in one `ttnn::add` with `fast_and_approximate_mode = false` (by default a bf16 operand makes binary_ng read the fp32 one as TF32; the flag takes the SFPU's fp32 add, every operand unpacked to fp32) | fits *(E9 for the tilize)* | MOE |
| 24 | `Block.hc_mixes` 950–957 | device | device | `ttiom::ops::hc_mixes` (`002-ENGINE/PERF/DECODE-OPS/OP-HC-MIXES`, § 1.4): x split on the SFPU into bf16 hi + lo, the `[R, 20480] × [20480, 24]` projection as hi·hi + hi·lo + lo·hi at HiFi4 and the fp32 Σ x² in one K-parallel program, the partials added in fp32 in a fixed order on reducer cores per 32-row tile (Σ x² on a second core when the grid has room), × rsqrt(mean + eps) (§ 3.9); then `ttiom::ops::split_sinkhorn` (row 37) | fits: golden s2 and c1, layers 0, 1, 20, 39, mixes rel. L2 ≤ 3.8e-4 (bound 1e-3); the op within 1.1× the error of the TTNN composite it replaced (`dense_op_hc_mixes_long`) | DENSE |
| 25 | `Block.hc_pre` 959, `Block.hc_post` 964 | device | device | `ttiom::ops::hc_pre` and `ttiom::ops::hc_post` (`OP-HC-PRE`, `OP-HC-POST`, § 1.4): one multi-core program each, fp32 multiply-adds over the 4 streams on the SFPU, the 4 × 4 comb too, terms in a fixed order (an fp32 matmul would read the streams as TF32, § 1.4) | fits: bit for bit equal to the TTNN composites they replaced (`test/ops/hc_reference`), within 1e-6 · Σ\|terms\| of a host double reference (`dense_op_hc_pre_long`, `dense_op_hc_post_long`, `dense_blocks` HC) | DENSE |
| 26 | `Block.forward` 970–996 | device | device | the sequence of § 3.2 with the lagged pre-mix | fits | DENSE |
| 27 | `make_identity_pre_mix` 1162–1166 | device | device | constant one-hot tensor uploaded at open | fits | DENSE |
| 28 | `SharedAttentionRuntime` 1169–1183 | host | host | bookkeeping in `LayerStack`: each layer's KV group, index source and candidate tensors | fits | DENSE |
| 29 | `ParallelHead` 999–1019 (with the final `hc_pre` and `norm`, 1272–1273) | device | device | `ttiom::ops::hc_pre` (row 25), `ttiom::ops::block_norm` (row 6), `linear` with bf16 head and fp32 logits (HiFi4) | fits | DENSE |
| 30 | `Transformer.forward` 1245–1275 | device + host | device + host | `LayerStack::run` (§ 3.2) with the hook phases' call order (§ 1.5), Engram hook before blocks 1 and 14 | fits | DENSE |
| 31 | `sample` 1288–1295 | device (greedy) or host | device (greedy) or host (last chunk) | greedy: `ttnn::argmax` over the last valid row (ties to the lower id) in segment H; other greedy rows of a 32-row step: one eager `ttnn::argmax` over all 32 rows after the step; otherwise host sampling of each row's fp32 logits (§ 3.6) | fits: `ttnn::argmax` (HEAD's ties tests, one row and 32 rows); host sampling (fits) | DENSE |
| 32 | engram.py: compressed token map 17–61, multipliers 64–83, primes 102–126, `NgramHashState.forward` 160–184 | CPU | CPU | `ttiom::engram::Hasher` with the tables from the Engram File | fits | ENGRAM |
| 33 | kernel.py `act_quant` 40–124 (FP8, ue8m0 scale per 32) | device | device | `ttiom::ops::round_fp8_e4m3`: new op | gap: new op (`per_token_cast_to_fp8` rounds per 128 with fp32 scales) | ROUNDING |
| 34 | kernel.py `fp4_act_quant` 127–204 (E2M1 with E8M0/32 or E4M3/16 scales) | device | device | `ttiom::ops::round_fp4_e2m1`: new op | gap: new op (tt-metal has no FP4 activation rounding) | ROUNDING |
| 35 | kernel.py `fp8_gemm` 207–307 | device | device | `ttnn::linear` over bf16 weights (row 2); LoFi (exact products on FP8-rounded inputs), fp32 accumulation (§ 3.9) | fits | DENSE |
| 36 | kernel.py `sparse_attn` 310–403 | device | device | `sparse_sdpa` (row 17) | fits *(E1)* | DENSE |
| 37 | kernel.py `hc_split_sinkhorn` 406–474 | device | device | `ttiom::ops::split_sinkhorn` (`002-ENGINE/DENSE/OP-SINKHORN`, § 1.4): fp32 on the SFPU, one 32-row tile per SFPU vector set with lane = row, values unpacked straight to DST; at small R a tile's outputs split over S cores (decode: 9, one for pre and post, eight for comb's planes, each computing its part alone, bitwise the same for every S; `002-ENGINE/PERF-EXTRAS/SINKHORN-MULTICORE`), at prefill's R one core per tile; outputs at a column pitch of 32 (mix column c in column 0 of tile c of its tile row, every other element 0), so `hc_pre` and `hc_post` read each mix column from its own tile; rows1024 within 2.4e-7 of golden | fits | DENSE |
| 38 | kernel.py `fp4_gemm` 477–591 | device | device | `ttiom::ops::mxfp4_matmul` over Coded Form slots (row 21, § 5.4) | built (`004-IQUANTS/OP-MXFP4-MATMUL`) | DEVEXP |

**Reused experimental ops** (`research/tt-metal-op-coverage-facts.md` §§ 1, 6; constraints read from their validation code at `962a1f71e69`):

| Op | One Blackhole | This config (hidden 5120, 64 heads × 512, 384 experts) | Decode shapes |
|---|---|---|---|
| `sparse_sdpa` | yes (Blackhole-only, single chip) | yes: H = 64 is a multiple of 32, `v_dim` = `K_DIM` = 512 | yes, S = 1/16/32 *(E1)* |
| `topk_large_indices` | yes (Blackhole-only) | k = 512 and 2,048 are multiples of 16; rows up to 2³⁰ | yes, 32 rows *(E6)* |
| `mhc_split_sinkhorn` | no mesh requirement found | n = 4: needs mixes width ≥ 24 and n² ≤ 32 | not used: its selection matmuls and eltwise ops read fp32 through srcA/srcB as TF32 (rows1024: comb max abs 2.3e-3, against HC's bound of 1e-3); the Sinkhorn path is row 37 |
| `indexer_score_dsa` | yes (Blackhole-only; the non-ring op on a 1×1 mesh) | 32 index heads × 128; q, k bfp8_b; `fp32_dest_acc_en` and `dst_full_sync_en` false; ratio 1 or 4 and `chunk_start_idx` host scalars; `kv_len_tensor` and `row_kv_len_tensor` (`ttiom/main` 21dfb03a74, `TTMETAL-INDEXER-KV-LEN`) give the trace-safe valid length and per-row mask, `kv_start_tensor` (670c211f1e, `TTMETAL-INDEXER-KV-START`) the trace-safe start of the scored span | yes, 32 and 256 rows against 131,104 keys (row 13) |
| `csa_compressor` | — | bf16 only, `[1,1,S,2·512]` | not used (row 12) |
| `rotary_embedding_indexed` | requires a 2D mesh (a 1×1 MeshDevice may qualify) | TILE caches per layer | one tile-aligned start offset per call, not per-row positions: not used (row 10) |

`models/demos/deepseek_v3_d_p` is Python, prefill-only, built for an 8×4 mesh and a different V4 config (hidden 4096, 256 experts), so it is a reference for call patterns, not code to reuse; `models/demos/deepseek_v3_b1` shows fused decode kernels (`micro_ops/flash_mla`, `dram_streaming_experts_matmul`) that PERF may draw on.

## 8. Hooks that v1 must not block

v1 builds none of these (`002-ENGINE/spec.md` § Target). For each, the v1 interfaces that already carry the extra dimension, and what v1 must not hard-code.

### 8.1 Drafter (DSpark)

The Drafter taps `h.mean(dim=2)` (the 4 streams averaged) at the inputs of layers 37–39, after Engram (`model.py` 1268–1269). It has 3 layers of 128 experts with top-3, drafts a block of 5 tokens, and the target model verifies the block in one step.

- **Carries it in v1:**
  - `dense::Step` with `tokens.size()` up to 32 at the 32-row shape: verifying 5 drafts plus the last token is a 6-row step, the same shape as a score window (≤ 16 rows, logits for every row; `Logits::All`).
  - The block input streams of every layer are a device buffer `[1,1,R,4·5120]` fp32 (`EngramHook`'s `streams`); a later tap is a third hook call site before blocks 37–39 with the same two phases as the Engram hook (§ 1.5).
  - The Expert Cache's slot counts come from `Budgets` and `Policy::initial()`: the Drafter's 3 × 128 experts are 3 more layers in the same `Placement` (Strata places the drafter's experts first, `ds4_model.cu` L4452).
  - The Usage Profile's shape comes from the file (Backbone layers × 384); FORMAT's format may carry extra layers.
- **v1 must not hard-code:**
  - "one new row per decode step": positions, window ring slots, compressor groups and the indexer's valid lengths are per-row device tensors, written per step (§ 6), never derived as `start_pos + 1` inside an op;
  - KV writes that cannot be undone: rejected draft rows must be rolled back. The window ring keeps S = 128 + max(32, `chunk_tokens`) slots per layer (§ 3.3), so the slots a draft overwrites hold positions older than any later row's window, and re-run positions rewrite their own slots before attention reads them: the ring needs no rollback. The ratio-2 compressor's `kv_state`/`score_state` (fp32, 8 KiB per layer) and the compressed-row and index-key writes of the rejected positions are restored from a per-layer save buffer that the step fills. v1 needs no save buffer, but its row writes go through one function per state kind (DENSE), so the Drafter adds the save there;
  - 384 experts and top-6 in the MoE interfaces: `MoeInput.picks` is rows × k with k from the model, and `HotPick`/`ColdPick` carry ids up to 383 (int16 suffices for 128 and 384).

### 8.2 Batching up to 32 sessions

`002-ENGINE/BATCH` fills the free rows of the 32-row decode tile with other sessions (ADR "Decode uses full 32-row tiles"). A **Session** is one of the KV sets (index 0 .. N − 1, N = `sessions`, plus `prompt_cache.device.sessions` while the Prompt Cache is on; below), each with its own positions, KV, compressor state, Engram look-back and MoE counters; a request runs in one Session from admission to its `final`. With `sessions` = 1 every op call, table and output is v1's (below, "one session"). Numbers come from `experiments/B0/batch_budget.py` and `batch_estimate.py` and experiment B1 in the Issue Directory (`.cswd/issues/002-ENGINE/BATCH/DESIGN/`, not committed); they rerun in seconds.

#### 8.2.1 Memory budget

**Basis.** The latest speed run (`ttiom-eval speed` `20261113-032854`, ttiom 378e0bf, one session at 131,072 positions, chunk 2,048, "auto" budget) printed `LayerStack::memory()`: weights 14,925,561,856 B, KV 508,657,664 B (`ready`'s `kv_mib` 485.09), activations 1,348,882,432 B (with the RoPE tables and the index keys' TILE copies), Engram hook 873,562,112 B, MoE hook 15,735,523,840 B, trace region 167,772,160 B, free 622,375,424 B; `cache_slots` 591. B0 recomputes v1's KV from the layout to the byte (508,657,664 B) and recovers v1's budget from the free bytes: 15,452,406,784 B (free − reserve + the slots, scan outputs and pick tables MOE allocates after `ExpertCache::budgets()`), which gives 591 slots by `StrataPolicy::initial()` and MOE's sizing loop. A cell's budget is v1's plus v1's KV, TILE copies and RoPE tables, minus the cell's; everything else (weights, the two shapes' scratch, hooks) does not depend on sessions or context. That run sized the retired Native Form slots (≈ 26 MB a slot: 15.40 GB / 591), so every slot count in § 8.2 is a Native Form count; the KV and the budgets do not depend on the slot layout. At Coded Form's 18,800,640 B a slot the same budgets hold about 1.4× as many slots (§ 5.1 derives 806 at 1 × 128K; FINAL-BENCH measured 824).

**Per-session items** (one Session of `sessions` > 1; computed from the layout of 8.2.2 with tt-metal's interleaved-DRAM rule, § 3.7; v1's sum checked against the measured KV):

| Item | Bytes | At 4K / 16K / 128K |
|---|---|---|
| window rings, 40 × 160 slots × 1,024 B | 6,553,600 | the same at every context |
| compressed KV, (3 · C/2 + C) rows × 1,024 B | 2,560 · C | 10,485,760 / 41,943,040 / 335,544,320 |
| index keys, the same rows × 256 B | 640 · C | 2,621,440 / 10,485,760 / 83,886,080 |
| their bfp8_b TILE copy, the same rows × 136 B | 340 · C | 1,393,728 / 5,571,648 / 44,565,568 |
| compressor state, 3 sources × 2 slots × 4,096 B | 24,576 | |
| **Shared, once:** the chunk ring, 40 × 2,176 × 1,024 B | 89,128,960 | sessions > 1 only (ring size, below) |
| shared: the TILE copies' 32 zero rows, RoPE tables 512 · C | 17,408; 2,097,152 / 8,388,608 / 67,108,864 | the RoPE tables follow `context_length`, not sessions |
| **shared, once:** step and copy buffers: `ranges2`, `ranges1` `[32, 2]` u32 (4,096), `partner_rows2`, `state_src2` `[32]` u32 (2,048), the partner buffer `[32, 1024]` fp32 (131,072), the ring-copy scratch `[160, 512]` bf16 (163,840) and its row tables `[160]` u32 × 3 and `[2,176]` u32 (84,992) | 386,048 | sessions > 1 only; computed (B0), one page a 1-D u32 table |

With one Session the rings stay v1's (2,176 slots, no chunk ring), so 1 × 128K takes 553,256,960 B with its TILE copies: v1's 508,657,664 + 44,599,296.

**Sessions × `context_length`**: KV (the items above, TILE copies, chunk ring and step and copy buffers included), GB / Expert Cache, GB / slots; ✗ = under the floor.

| sessions | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| 1 | 0.10 / 15.94 / 605 | 0.12 / 15.92 / 604 | 0.15 / 15.88 / 602 | 0.21 / 15.78 / 610 | 0.32 / 15.64 / 603 | 0.55 / 15.40 / 591 |
| 2 | 0.13 / 15.92 / 604 | 0.16 / 15.88 / 602 | 0.22 / 15.76 / 609 | 0.33 / 15.64 / 603 | 0.57 / 15.42 / 592 | 1.03 / 14.94 / 568 |
| 4 | 0.17 / 15.88 / 602 | 0.23 / 15.76 / 609 | 0.35 / 15.64 / 603 | 0.58 / 15.42 / 592 | 1.04 / 14.96 / 569 | 1.97 / 13.98 / 533 |
| 8 | 0.26 / 15.74 / 608 | 0.37 / 15.62 / 602 | 0.61 / 15.40 / 591 | 1.07 / 14.94 / 568 | 2.00 / 14.00 / 534 | 3.85 / 12.09 / 464 |
| 16 | 0.43 / 15.58 / 600 | 0.66 / 15.36 / 589 | 1.12 / 14.90 / 566 | 2.05 / 13.96 / 532 | 3.91 / 12.09 / 464 | 7.62 / 8.31 / 326 |
| 32 | 0.76 / 15.26 / 584 | 1.23 / 14.82 / 562 | 2.16 / 13.86 / 527 | 4.01 / 11.99 / 459 | 7.72 / 8.25 / 323 | 15.15 / 0.80 / 40 ✗ |

- Slots are not monotone in the budget (a smaller budget can give layer 0 more leftover slots and the scan outputs less, § 4.3), so a smaller KV sometimes gives a few slots fewer.
- **1 × 128K** gives 591 slots, the measured count of the Basis's run.
- **§ 4.5's 32 × 16K, recomputed.** With v1's rings per Session every item comes to 4,708,927,488 B: 4.53 GB plus the TILE copies (178,292,736 B) and the state slots beyond the scaled share § 4.5 counted (786,432 − 98,304 = 688,128 B: its 419,454,976 B × C / 131,072 already holds v1's 24,576 B a Session, scaled), 437 slots (154 fewer than one session). With 8.2.1's rings (and the step and copy buffers) it is 2,156,030,976 B and 527 slots (64 fewer).
- **Slot floor: 2 slots in every layer (80 slots).** A layer needs one Hot slot and the spare: with fewer, `StrataPolicy::initial()` keeps no spare there (`place()`: a spare only for 2 ≤ slots < 384), so the layer never swaps, and with 0 every pick of the layer is Cold. A Placement whose smallest layer has fewer than 2 slots fails at startup (`startup_failed`, decision 4). The check applies under the "auto" `cache.budget_mib` only, in every mode: an explicit budget, `0` included (`engine_smoke`, the all-CPU run), is the user's choice (DEVICE-BACKEND's Spec). Rejected: 1 slot per layer (no spare, so nothing adapts), and a floor on the total, which the leftover rule can meet with layers of 0 slots.
- At the Basis's Native Form slot sizes and the default `context_length` 131,072, `sessions` 30, 31 and 32 fail (smallest layer 1, 1 and 0 slots; 75, 52 and 40 slots); 29 passes with 87. 32 Sessions pass up to 64K (323 slots). Coded Form's smaller slots raise these counts.
- **TESTS' configuration at 32 sessions:** `sessions=32`, `context_length=4096` (KV 0.76 GB, 584 slots): its largest request needs 2,000 + 256 = 2,256 positions (32 × 2,304 would give 593 slots).
- **Ring size per Session: 160 slots (128 + 32), plus one chunk ring of 2,176 slots per layer for the one Session that prefills a chunk.** At 32 sessions that is 32 × 6,553,600 + 89,128,960 = 298,844,160 B, against 32 × 89,128,960 = 2,852,126,720 B for v1-sized rings: 2.55 GB, ≈ 97 slots, saved. A prefill chunk (one Session, decision 3) runs on the chunk ring, and the window KV moves in and out of it by `write_rows` staged through the scratch `[160, 512]` bf16, because `write_rows` needs src and dst in different buffers (`row_write.hpp`:19) and the small rings and the chunk ring share one KV Group tensor (8.2.2). Per layer, with `hc::page_view`s (`src/dense/hc.hpp`:53) of the Session's small ring (160 rows from ring_base_j + s · 160) and of the chunk ring (2,176 rows from ring_base_j + N · 160), both at a multiple of 8 rows, so page 0 sits in bank 0 as the view requires: **in**, the small-ring view → the scratch (`all160`: row r to r), then the scratch → the chunk ring (`in160`: slot q mod 160 to q mod 2,176 for the Session's last min(127, p) positions q before its position p, `skip_row` for the rest, `row_offset` ring_base_j + N · 160); **out**, the chunk-ring view → the scratch (`out2176`: slot q mod 2,176 to q mod 160 for the last 128 positions, `skip_row` for the rest), then the scratch → the small ring (`back160`: those 128 slots, `row_offset` ring_base_j + s · 160). Every call has a source and a destination in different buffers; the host writes `in160`, `out2176` and `back160` before the chunk's copies (eager, no allocation). 160 calls a chunk, 11,755,520 B in and 10,485,760 B out (B0), page copies, so the window KV is the same bits as with a large ring; 0.94 ms a chunk measured against a chunk's 8–25 s (`dense_rows`' Chunk case, at 4 × 4K: median of 5, load 4.8, io full avg60 1.0). Decode steps, score windows and short prompts need 32 + 127 ≤ 160 slots (§ 3.3's rule). Rejected: v1's ring per Session, for its 2.55 GB; for the copies, a `write_rows` change allowing disjoint rows of one buffer (an `OP-*` change for what the scratch does with the existing op), and the chunk ring in its own tensor (`sparse_sdpa` reads one KV tensor per call, 8.2.2).

#### 8.2.2 KV layout

**Session regions inside each KV Group tensor.** `sparse_sdpa` and `indexer_score_dsa` read one KV tensor per call and their `cache_batch_idx` is one scalar per call (`sparse_sdpa.hpp`:32, `src/ttnn_compat/indexer_ops.hpp`); index-list entries are absolute rows of that tensor. So the Sessions share each tensor, and one call per layer serves rows of any Sessions. For N = `sessions` > 1 and a group of L_g layers at ratio r:

| State | Layout (rows) | Per-row address |
|---|---|---|
| window rings | in the group tensor, layer j's block at ring_base_j = j · (N · 160 + 2,176): N rings of 160, then the chunk ring | Session s's ring at ring_base_j + s · 160, folded into the host's window slots and ring write targets |
| compressed KV | after the rings, at compressed_base = L_g · (N · 160 + 2,176): N regions of stride_r = ceil(C / r) rounded up to 64 rows | s · stride_r + p div r, folded into the compressed write targets; the top-k returns absolute rows (8.2.3) |
| index keys | `[1, 1, N · stride_r, 128]` bf16 per KV source | as the compressed rows, base 0 |
| TILE copy | `[1, 1, N · stride_r + 32, 128]` bfp8_b per KV source, moved from `Runtime::shared` into `KvState` | as the index keys; the 32 zero rows once, at the end (`chunk_start_idx` = T − 32) |
| ratio-2 compressor state | `[1, 1, 2N, 1024]` fp32 per source (layers 2, 8, 14) | Session s's slots 2s and 2s + 1 |

- The 64-row stride puts every region of a TILE copy at a page in DRAM bank 0 (2 tile rows of 4 bfp8_b tiles = 8 pages), so a prefill chunk can read its Session's keys as a page view (8.2.3). It equals v1's ceil(C / r) for every `context_length` that is a multiple of 128.
- With N = 1 the layout is v1's (2,176-slot rings, no chunk ring, compressed_base = L_g · 2,176, v1's row counts), so tables and tensors are v1's byte for byte.
- **KV sets beyond `sessions`** (006-CACHE/DEVICE-SETS, the Prompt Cache's device Tier). With the Prompt Cache on, N = `sessions` + `prompt_cache.device.sessions` KV sets, every one a Session region of this layout (`dense::Config::sessions` = N, and everything sized per Session above follows N: 8.2.1's items, the slot floor, the host ledger's `session_state`, the per-row buffers). At most `sessions` of them run; the scheduler's rules (8.2.5) and Reproducible Mode's gates (shared-size chunks, the sweep) read the running `sessions`, so at `sessions` 1 one request still runs alone, with sweeps and whole chunks, though its steps take the several-set path. Rule 3's choice ranges over every set not running, and a finished request's set parks with its chain until the choice reuses it, so a matching request resumes in place with no row upload. At several sets the reach behind a chain's end is short (8.2.10 Ring reach, rules 3–4): after a chunk and 32 decode steps only the last 33 positions are readable in place, so a cut further back takes the Restore Point's ring and state from the host Tier (≈ 5.2 MB, rows already resident). Each extra set costs ≈ 3,540 B × C + 6.58 MB (8.2.1); at `sessions` 1 the first one also switches from v1's layout to this one (KV 0.55 → 1.03 GB at 128K).
- **Largest tensor.** The {20..39} group at 32 × 64K (the largest context with 32 Sessions above the floor): `[1, 1, 2,243,072, 512]` bf16, 2,296,905,728 B, 287,113,216 B in each of the 8 banks of 4.27 GB; its largest list entry 2,243,071 fits u32 (and `write_rows`' u32 targets); the {20} TILE copy is `[1, 1, 2,097,184, 128]`. At 16 × 128K the group is 2,244,476,928 B. One interleaved buffer each, as in v1.
- **`reset(session)`** writes that Session's compressor-state slots (kv 0, score −inf, as `reset_compressor_state`) and sets its position to 0. KV, index-key and TILE-copy rows stay: the visible counts and valid lengths hide them. Other Sessions are untouched. `reset()` is `reset(0)` (v1's meaning); a step whose Session row starts at position 0 resets that Session first, as v1's `start_pos` 0 does; this implicit reset counts as a `reset(session)` (it takes a MoE request number, 8.2.6). A `restore(s, R)` does the same host side and slot reset, then sets position R and the point's ring (and state at odd R), § 8.2.10.
- Rejected: **per-session tensors** (`[B, 1, T, D]` with `cache_batch_idx`). A scalar per call means one `sparse_sdpa` per Session and layer, and a trace holds a fixed count: 40 × 32 calls × 52.5 µs (E1) ≈ 67 ms per step at any load, the scorer and top-k likewise. Rejected for the TILE copy: keeping it in `Runtime::shared`, which has no Session.

#### 8.2.3 Op decisions

Rules for every row below:
- **One session:** `sessions` = 1 keeps v1's calls, arguments and tables. The per-row forms are chosen at open by `sessions` > 1, a config value, so the path depends on configuration only. One session is v1's bit for bit by construction, and its decode step changes by nothing but the host's check of the empty per-row fields: within the Epic's 5 % (an estimate: no device work changes).
- **Any mix in one capture:** every per-row value (ranges, targets, slots, partner rows) is in a P table (§ 6.2), written between replays, so one capture per segment serves any Sessions and positions.
- **No allocation in a step:** the new tables, the partner buffer `[32, 1024]` fp32 and the ring-copy scratch with its row tables are allocated at open (8.2.1's step and copy buffers).
- **Trace region:** the 32-row segments keep their op count except the ratio-2 compressor (two `write_rows` for a `slice_write` and a `slice`). The 81 captures stay small against the 160 MiB region, which stays: 19,013,632 B (18.1 MiB) at `sessions` = 32 (`dense_sessions traces:`, § 6.3).

| Op | Choice | Cost: 1 / 32 sessions | Reason | Rejected |
|---|---|---|---|---|
| `ops::index_list` | no change | 0 / 0 (6.9 µs a call, as v1) | the Session's ring offset s · 160 is folded into the host's window slots (the op adds `ring_base` with a u32 add, `index_list.hpp`, so slot + s · 160 + ring_base is the row); compressed entries are the top-k's absolute rows plus the layer's scalar `compressed_base` | `OP-INDEX-LIST-ROW-BASE` (a per-row compressed base): needed only if the top-k returned region-relative ids |
| `indexer_score_dsa` | one call per index source over the TILE copy from a step-wide start, the lowest active region's `min s · stride_r` (the step tables `kv_start1/2`, `kv_start_tensor`, `TTMETAL-INDEXER-KV-START`), `kv_len` = max over rows of (region start + valid length), `row_kv_len` = region start + visible count | v1 / the span is (s_max − s_min + 1) regions, so a lone Session costs as v1 at its context in any slot (it paid 0.775 ms a step per slot below it at 16K, `ONE-SESSION-SLOW-AT-SESSIONS-32`); a step with a row in slot 0 keeps +6.0 ms a step at 32 × 4K, +25 ms at 32 × 16K (computed from B1's measured line, 41 µs + 7.27 ns per column at 32 rows; ratio-1 span N · C at 5 sources, N · C / 2 at 3) | B1: a row's scores below its `row_kv_len` are the same bits when `kv_len` grows from 4,096 to 524,288 and the other 31 rows change. A 32-row tile scores every column for all its rows, so the span's work is Σ C over the Sessions, as v1 at that context | per-session calls: the same columns plus 32 × 41 µs a source (≈ +10.5 ms a step); `TTMETAL-INDEXER-ROW-START`: a per-row lower bound saves no tile work, and nothing reads the columns below a row's start |
| `topk_large_indices` (top-512; layer 20's top-2,048 over blocks) | `TTMETAL-TOPK-ROW-RANGE`: a per-row `[start, length)` from a `[R, 2]` u32 tensor, absolute ids out | v1 / ≈ v1's call at the longest row range: 21 µs at 4,096, 73 µs at 16,384 (B1, score + top-512 − score; an estimate for the changed kernel) | ties are ordered by the searched width (`index_candidates.hpp`:22): in B1, growing one valid length past a row's own changed 503 of its 512 picks (304 as a set). Per row, the searched range is the row's own valid length (top-512) or its region's `stride_1 / 8` blocks (top-2,048), whatever the other rows and the Session's region | one valid length for all rows (B1's breach); per-session scorer and top-k calls on page views (no tt-metal change): 32 × (71 + 21) µs a source, ≈ +23 ms a step at 32 × 4K, and relative ids (then `OP-INDEX-LIST-ROW-BASE`). This is the fallback if the tt-metal change cannot land |
| `candidate_block_maxima`, `mask_candidate_blocks` | a change to ttiom ops: `OP-INDEX-CANDIDATES-ROW-RANGE`, each row's start and valid length from the top-k's range table and the region width `stride_1` (range forms beside the `valid_len` ones, `index_candidates.hpp`) | v1 / ≈ v1's per row (an estimate from v1's 20.3 and 21.8 µs a call, `docs/PERF.md` § OP-INDEX-CANDIDATES: the range only moves where a row's reads start) | they take one `valid_len` and read columns from 0; ttiom's own ops, so no tt-metal change | TTNN composites (the 4.66 ms a step chain DECODE-OPS removed) |
| ratio-2 compressor (`compressor.cpp`:107-168) | no new op: the partner buffer A `[32, 1024]` fp32 is built by two `write_rows`: the step's rows to A at r + 1 where row r + 1 is the same Session's next position (`partner_rows2`), and the Sessions' state slots to A at each Session's first row (`state_src2`); then v1's pooling of (A, rows); the state write takes slot 2s (`state_rows2`) | v1 / ≈ ±0 (2 dataflow calls for a `slice_write` and a `slice` at 3 layers; an estimate) | `write_rows` is a page copy, exact for fp32; ratio 1 pools no other row | `OP-COMPRESSOR-PARTNER` (a gather op), which `write_rows` makes unneeded; `ttnn::embedding` over fp32 rows, an untested dtype for a bit-exact gather |
| `write_rows`, `write_tile_rows` | no change | 0 / 0 | per-row targets already; the Session's offsets are folded into the targets (ring s · 160, compressed s · stride_r, state 2s); every call has src and dst in different buffers, the ring copies through the scratch (8.2.1) | a `row_offset` per Session, which takes a call per Session |
| `sparse_sdpa`, RoPE, positions | no change | 0 / 0 | per row already: absolute index-list entries, `ttnn::embedding(positions)` | `cache_batch_idx` (8.2.2) |
| head `head_row`, argmax | SAMPLING's (boundary): H keeps v1's one-row argmax of the step's last row; SAMPLING's eager 32-row argmax serves the other greedy rows | v1 / +1.49 ms a step with greedy rows other than the last (`docs/PERF.md` opbench) | SAMPLING's Spec | the 32-row argmax inside H (SAMPLING's Spec) |
| prefill chunk (> 32 rows) | one Session (decision 3), eager, with that Session's scalars: the chunk ring's `ring_base`, `compressed_base` + s · stride_r, the TILE copy as the page view of rows [s · stride_r, s · stride_r + stride_r + 32) (`chunk_start_idx` = stride_r: every Session has v1's scorer T and top-k widths, and the 32 rows past the region, the next Session's keys or the zero rows, are past every valid length), v1's top-k with the Session's valid length and its ids plus the Session's base; the top-2,048 is v1's call over its Session-independent max(2,048, ceil32(T / 8)) blocks (those past the valid ones −inf); the Session's state slots 2s, 2s + 1 by `slice` and `write_rows` | v1 / the ring copies through the scratch (8.2.1), 0.94 ms a chunk | eager calls take per-call scalars, so v1's ops serve any Session; the view starts the scorer at the Session's keys, so a chunk scores its own context only | the whole TILE copy with `kv_len` = region end: in slot 31 of 32 × 16K a chunk would score 512K columns at each of its 2,048 rows (≈ 2 s a chunk, an estimate) |

- **Top-k ties.** With the per-row range a row's searched width is its own valid length (or its region's block count), the same as when its Session runs alone in the same configuration in any slot; `TTMETAL-TOPK-ROW-RANGE`'s expected behaviour requires a row's ids, order included, to be those of the same values searched alone at `[0, length)`, plus `start`.
- **At equal cost a ttiom op beats a tt-metal change.** Only the top-k needs tt-metal. Its ttiom-only fallback, per-session calls, costs ≈ 17 ms more a step at 32 × 4K, so it is not equal.

#### 8.2.4 `Step`'s per-row fields

```cpp
struct Step {
    Mode mode;                               // v1; with per-row fields: row 0's mode
    std::span<const int32_t> tokens;
    int64_t start_pos;                       // v1; with per-row fields: row 0's position
    Logits logits;
    std::span<const int32_t> sessions;       // per row: the row's Session, 0 .. sessions-1
    std::span<const int64_t> positions;      // per row: the row's position in its Session
    std::span<const Mode> modes;             // per row: Decode, Score or Prefill
    std::span<const std::uint8_t> logit_rows;  // per row, with Logits::All: 1 = logits() returns the row
};
```

- **Empty fields** mean every row is Session 0, at `start_pos + i`, with the step's `mode` (`../plan.md` § Interfaces): v1's step. `sessions`, `positions` and `modes` are set together or not at all; an empty `logit_rows` with `Logits::All` means every row.
- **A mixed step** (rows of several Sessions, or of several modes) has `mode` = `modes[0]` and `start_pos` = `positions[0]`, kept for v1's readers; the runtime and the hooks read the per-row fields. `LayerStep.phase` per row follows `modes` (Decode → decode, Score → score, Prefill → prefill). `Logits::All` with `logit_rows` reads back the marked rows (the score windows' rows, contiguous by 8.2.5's order) and `logits()` returns them in row order; decode rows are sampled by `sample(rows)` (SAMPLING); `Logits::Last` needs one Session.
- **`check_step`'s new rules** (per-row fields set), each a `std::invalid_argument` before any device call:
  1. the four spans have `tokens.size()` entries (`logit_rows` may be empty);
  2. every session is in `[0, Config::sessions)`;
  3. each Session's rows are contiguous, at consecutive positions, the first at that Session's `position(s)` or at 0 (a restart); a restore sets `position(s)` (§ 8.2.10);
  4. one mode per Session: Decode 1 row, Score ≤ 16, Prefill ≤ 32 in a step of several Sessions and ≤ `sweep_tokens` in a step of one (`chunk_tokens` without sweeps; over `chunk_tokens` it runs as a Prefill Sweep, § 3.2);
  5. more than 32 rows only with one Session (a prefill chunk, decision 3);
  6. every position + 1 ≤ `context_length`;
  7. `logit_rows` only with `Logits::All`; `start_pos` and `mode` equal row 0's.

  At most 32 Sessions follows from rules 2 and 4 (32 rows). ENGRAM-SESSIONS' need (each Session's rows consecutive, from its next position or 0) is rule 3.

#### 8.2.5 Scheduling rules

Decision 3: a prefill chunk over 32 rows holds one Session's rows; decode rows, score windows and short prompts of several Sessions share the 32-row steps. SCHEDULER's one host function chooses the next call (`window(parts)`, `prefill(session, ids)`, `end_prompt(session)`, `sample(rows)`, `reset(session)`):

1. **Chunks and 32-row steps alternate; the chunk size is chosen at its turn.** While any running request has a part ready (a decode row, a score window, a short prompt), at most one prefill chunk runs between two 32-row steps. Prefilling Sessions take chunk turns round-robin in admission order, one chunk a turn, so a short prompt behind a long one waits one chunk per prefilling Session. A chunk takes min(rows left, S) rows: S = `prefill.chunk_tokens` if no other running request has a part ready at that choice, else `prefill.shared_chunk_tokens` (clamped to the chunk); in Reproducible Mode at `sessions` > 1, always the shared size. A part that becomes ready during a chunk waits for its end and shrinks only the next chunk; a chunk never yields between its layers. Where S is `prefill.chunk_tokens` and more than `prefill.chunk_tokens` rows are left, the call is a Prefill Sweep of min(rows left, `prefill.sweep_tokens`) rows (§ 3.2). It is chosen, waited for and never yields as a grown chunk does. With `prefill.sweep_tokens` equal to `prefill.chunk_tokens` there is no sweep. Rejected: the runner asking the loop for readiness (two places holding the rule), re-splitting the prompt at every turn (state to keep in step with the runner). Worst-case wait of a decoding Session: one shared-size chunk, ≈ 25.3 s at the default 2,048 (81 tok/s measured), ≈ 8.3 s at 512.
2. **Packing a 32-row step.** Parts are decode (1 row), score window (≤ 16 rows: a score request's score windows of 16 consecutive positions, its last one shorter, as v1), short prompt (a prompt's whole tail of ≤ 32 rows, or with the Prompt Cache on a cut part of ≤ 32 rows, rule 7). At most one part per Session per step. Parts are taken oldest-ready first (the step at which the part became ready, ties in admission order) while their rows fit in 32; a part never splits, and one that does not fit waits for the next step, where it is older than the new decode rows. Rows are placed score windows first, then short prompts, then decode rows, each in admission order.
3. **Admission** as v1's queue: FIFO; at a step boundary, while fewer than `sessions` requests run, the head request passes v1's start checks, then takes a free Session and `reset(session)`. With the Prompt Cache off it is the lowest free one. With it on (006-CACHE/ENGINE-RESTORE, `src/engine/cache_lookup.hpp`) the cache picks only which free one, never which request: a generate takes the idle Session with the deepest in-place match of its prompt, else the least recently used (never used first; a score always this one), and instead of the reset restores the deepest usable R there (in place, or rows and a point from the host Tier, § 8.2.10), so its prompt calls start at R. A 33rd request queues.
4. **Cancel point:** the next step boundary. The request's rows leave later steps; a prompt in chunks gets `end_prompt(session, false)` (it ticks, as v1); its `final` follows.
5. **The tail rule at each turn:** with L rows of a prompt left, its next call is a chunk at the chunk shape if L > 32 (of min(L, S) rows, rule 1), else a short-prompt part of L rows at the 32-row shape; at `sessions` = 1 the tail is always a chunk (v1). A prompt of ≤ 32 tokens is one short-prompt part.
6. **Path rule:** outside Reproducible Mode, at `sessions` > 1, a chunk's size depends on whether another Session had a part ready at its turn (rule 1), so a request's chunk sizes and its tail's shape can differ from those alone, unless `prefill.shared_chunk_tokens` equals `prefill.chunk_tokens` and `prefill.sweep_tokens` resolves to the chunk. Its other calls (mode, logits or sample) depend only on that request and the configuration. With the Prompt Cache on, a generate's marks and end of prompt are part of the request (its calls are cut at them, rule 7), and a restore's start position is part of the cache state. Reproducible Mode keeps the full guarantee: every chunk has the shared size, so the calls a request's rows take depend only on that request and the configuration, never on load. Growing only while no other Session has a part ready is what keeps a grown chunk safe at `sessions` > 1: a decoding Session waits at most one shared-size chunk. At `sessions` > 1, a shared size of 512 is the recommended setting when decode latency matters (worst wait 25.3 → 8.3 s, prefill 81 → ≈ 62 tok/s while sharing, an estimate: the per-chunk dispatch stays and the device time shrinks with R).
7. **Restore Points and the cuts** (006-CACHE/POINTS; `src/engine/scheduler.hpp`, Session positions, a point at R holding the KV of tokens [0, R)). With the Prompt Cache on, a generate's prompt call is cut at the first mark, odd end of prompt H or odd Q (below), inside the offer of rule 5 (`cache_feed`): the cut call is a chunk, or at `sessions` > 1 a short-prompt part when of ≤ 32 rows, though not the prompt's tail. The chooser may shorten the offer further; the target then falls in a later call and is cut there, so every mark, odd H and odd Q is read at a call's end. The layer skip's target (`target_left`, § 3.1) is the next mark or H, else P, so the T rows before each run every layer. A point after a call [first, end) (`call_points`) is a mark, H or segment end R with first < R ≤ end, R within what the ring reaches after the call (KV-IO's `point_reach`), and R even unless R = end (the ratio-2 compressor state exists only at the Session's position; an odd segment end moves to R − 1); a segment end needs `segment_gap` (1,024) from the previous point and before the next H, mark or P, and none follows H, but for the Anchor and the start of the last message before H (`CacheTargets::keep`, from the segment map: `kept_points`), which skip both gap tests (006-CACHE/ANCHOR-TURN-POINTS: a first prompt's Anchor, and a side Request's last user message, lie within 1,024 of H, and later Requests branch there); Q (`CacheTargets::pre_token`, at most H: the start of the last pre-token of the text that ends at H, `pre_token_point`, 006-CACHE/PRE-TOKEN-POINT) skips both gap tests too and is read where it lies, as a mark: a later prompt that joins text at H can merge that pre-token with it, so its shared prefix ends at Q, and Q − 1 would leave one token to recompute. One point per position, a mark before H before a segment. The end of generation is a point at any parity (`final_point`). With the cache off every call and `full_from` are as without it, with no point. *Why cut a mark:* its point is exact with no reach to predict, and marks are rare; *why cut an odd H:* zero recompute at the most used point, for one short trailer call; *why cut an odd Q:* zero recompute for a join, for one call of H − Q rows (usually 1–3; a short-prompt part at `sessions` > 1, a chunk of about one decode step at 1).

**Prefill Sweeps under these rules.** A sweep is a chunk turn whose size rule 1 grows past the chunk, so rules 1–6 and the Epic's Exclusions stay as they are:
- **The wait bound holds.** A sweep starts only when no other running request has a part ready. A running decode or score request always has one between steps, so no sweep starts while another Session decodes or scores, and such a Session still waits at most one shared-size chunk. Prefilling Sessions take their turns round-robin as before, each turn possibly a sweep.
- **What a sweep delays:** a request that arrives during it is admitted at the next step boundary (rule 3), the sweep's end, and its first part waits that long, as behind a grown chunk. A 32,768-row sweep is ≈ 330 s at ≈ 100 tok/s (an estimate, § 10.7), against 142 s for run (d)'s 8,192-row chunk. A deployment that needs a shorter first-token wait under load lowers `prefill.sweep_tokens`, as it lowers `prefill.chunk_tokens` today.
- **Reproducible Mode:** at `sessions` > 1 every chunk has the shared size, so no sweep runs (and `"auto"` turns sweeps off, § 10.9); at `sessions` = 1 a sweep's rows and chunks depend only on the request and the configuration, so rule 6's guarantee holds, and a sweep gives the bits of the chunk steps it replaces (§ 10.7, Accuracy).
- *Rejected:* a sweep while another request has a part ready (that part would wait W chunks, breaking rule 1's bound); yielding to 32-row steps between a sweep's layers (the per-layer yielding the Epic excludes).

**Under streaming** (005-SSD-STREAMING/BATCH-STREAM): rule 1 stays as it is. A streamed chunk's reads all land within its call, since each layer's `cold->wait()` waits for them, and its stream slots go back to the reserve at each layer's end (`HostCache::end_stream`, § 10.7). So no prefill stream read is queued while a 32-row step runs, and decode demand reads never wait behind one. What a decoding Session sees across another Session's chunk is one long token interval: `batch-speed`'s `chunk_stall_ms_p99` (`docs/PERF.md` § 32 Sessions). Tests: `host_engine_sessions` "step choice, streaming rule at 32 lanes"; `moe_step_host` "MOE stream: after a chunk step or a sweep no read is open".

**Estimates** (`batch_estimate.py`, an estimate, not a measurement): § 3.8's model with the speed run's measured terms. Dense part 67.0 ms a step (112.6 − `cold_ms` 45.5), 32 rows add 8.7 ms (L1 and L3 transfers, the 32-row argmax, routing), the scorer's span from B1. Cold Experts: the distinct Cold experts of n decode rows per layer under uniform routing, 384 · (1 − (1 − 6/384)^n) · (1 − 0.055), at the measured 0.201 ms each (weight-bound, ≤ 8 rows a pass). Real routing is skewed, so this is an upper bound. Prompts: n prompts of 512 tokens written at once; a 512-row chunk at the 2,048 shape takes ≈ 9.4 s (the chunk's fixed device and dispatch time plus the Cold time per row).

| sessions (context) | decode step | per Session | all Sessions | TTFT p50 / max |
|---|---|---|---|---|
| 1 (128K) | 112.6 ms | 8.9 tok/s | 8.9 tok/s | 9.4 / 9.4 s |
| 8 (16K) | 419 ms (Cold 345) | 2.4 tok/s | 19.1 tok/s | 48 / 77 s |
| 32 (4K) | 1,236 ms (Cold 1,154) | 0.8 tok/s | 25.9 tok/s | 167 / 323 s |

The Cold Experts set the step: 32 decode rows read ≈ 25× the Host Variant bytes of one. `batch_bench` measures it.

**Why a Session's tokens in Reproducible Mode equal those alone** (decision 1: the same configuration, one request). With the same configuration the layout, the slot counts and the static Placement are the same. The scheduler gives the request the same calls (rules 5 and 6), possibly in another Session slot, so its rows have the same tokens, positions, modes and part sizes. Each per-row state then goes through a rule of 8.2.7:
- position and window ring: per-row tables and per-Session rings (row 4);
- compressed KV and compressor state: per-Session regions and state slots, the partner rows from the row's own Session (row 4);
- indexer keys: the scorer's per-element bits and the top-k's per-row range (row 4, B1);
- Engram look-back (row 7);
- MoE: the Cold path the same for every row (row 1), the Hot scan mode (row 2), single-Session chunks (row 3), the combine order (row 5), and the frozen Placement (row 8);
- sampling (row 6).

The slot index only shifts absolute rows and addresses, which no op's arithmetic depends on (row 4's slot-independence test). Row 9 checks the whole.

The Prompt Cache is off in Reproducible Mode unless `prompt_cache.reproducible`. With it on, a request's calls depend on the configuration and the cache state: a hit starts its prompt calls at R (their chunk boundaries move) and gives it KV computed by earlier requests' calls, so a hit and a miss may give different tokens; for a given cache state the guarantee above holds. `engine_cache_exact` checks that a restore from the host Tier gives the bits of the same Session continued in place.

#### 8.2.6 Tick and heat rules

Decision 5: one swap tick after every 32-row step with at least one decode or score row, whatever its row count; a Session's prompt ticks once at `end_prompt(session)`; decay stays per token, the Strata constants unchanged.

- **Prefill chunks** have no tick (v1). Their rows, and a short prompt's rows in a shared step, add to their Session's prompt count. `end_prompt(session)` makes one `prefill` tick of that count (cancelled prompts too, as v1), and its trace session is that Session's request number.
- **A mixed step's tick:** `Tick.tokens` = its decode and score rows; `Tick.phase` = decode if any row is a decode row, else score. A step of prompt rows only has no tick of its own.
- **Heat per row by its phase:** a decode or score row adds +1 per pick in rank order; a maximal run of consecutive prefill rows of one request number is one chunk (+count per expert, ascending id), as v1 per chunk. A uniform step is one run, so v1's golden scenarios are unchanged.
- **Decay** per token: `counter_ += tick.tokens`, ×0.9 at 256, as v1.
- **`MoeStep::begin`'s session count from `start_pos == 0`** is replaced by request numbers taken at `reset(session)`, the implicit reset of a Session row at position 0 included (8.2.2), so a direct `LayerStack` user counts as v1's `start_pos == 0`: each row of a Session reset since its last step takes the next number (MOE-SESSIONS' Spec).
- **`LayerStep`** carries per-row `sessions`, `positions` and `phases` (row order), empty for a uniform step; its scalars are row 0's.
- **Host tier per step kind** (§ 10.2 `tiered` rule 4, § 10.7). The step kind is `LayerStep.tokens` ≤ 32 (MOE's `decode_rows`); there is no separate marker. A 32-row step follows the decode rules whatever its rows' phases: its transients, a short-prompt row's included, are admission candidates at its tick. A chunk step never admits or evicts. A step of short-prompt rows only has no tick: its transients are released at its end and linger in the reserve until a later pick takes them back (`touch`). There is no per-Session residency state.
- **Per-Session counters:** tier picks per row's Session (`MoeCounters` `counters(session)`), and each layer's stall split among the Sessions of its rows in proportion to their waiting Cold picks (Offline or joined; by rows when there are none), so the shares sum to the step's stall. They appear in each `final.stats` (`docs/engine.md` § Request statistics).
- **Usage Profile:** +1 per pick of every row; `learned_tokens` += the step's valid rows at layer 0, whatever the Sessions.
- **Effect of unchanged constants** (an estimate):

  | decoding Sessions | ticks per generated token | swap decisions per token | decay per token | decay per step |
  |---|---|---|---|---|
  | 1 | 1 | ≤ 40 (one per layer); ≈ 2.5 done (22.4 Promotions/s measured, `docs/PERF.md` § Recorded sweep, at 8.9 tok/s) | ×0.9 per 256 tokens | every 256th step |
  | 32 | 1/32 | ≤ 1.25 (40 a step) | ×0.9 per 256 tokens | every 8th step |

  So heat decays as fast per token, but the Expert Cache can follow each Session's experts 32× less often per token.

#### 8.2.7 Row independence

| # | Rule | Components | Owner | Test |
|---|---|---|---|---|
| 1 | every Cold row takes the vec_dots, whose output for a row equals ggml's vec_dot of that row alone: `detail::tiled_min_rows` (`1 << 30`) is above any step's rows, so a row's path and bits do not depend on the other rows or Sessions (decision 2). `ColdPick::group` (the row's Session) is validated, not used for the path. The condition is guarded: `ColdExpertFfn`'s constructor throws at `max_rows ≥ tiled_min_rows`; a lower threshold needs per-(expert, Session) runs first (MOE-ROWS' Spec, § Path rule) | `ColdExpertFfn` | MOE-ROWS | `test_determinism.cpp`: "a row's y is the same bits alone and among 31 rows of other groups", "one group gives v1's bits"; `test_ffn.cpp`: "construction throws when max_rows reaches tiled_min_rows", the group cases of "invalid arguments throw std::invalid_argument" |
| 2 | Hot scan mode: other rows add exact zeros, sums in slot order | `HotExpertFfn` decode | MOE-ROWS | `test_devexp_device.cpp`: "decode scan: a row's output is the same bits alone and among 31 other rows" |
| 3 | Hot grouped prefill: a chunk holds one Session | `check_step` rule 5, the scheduler | ROWS (rule), SCHEDULER (calls) | ROWS' `check_step` host test (a chunk of two Sessions throws); SCHEDULER's step-choice unit tests |
| 4 | each dense device op of 8.2.3 gives a row the same bits whatever the other rows and its Session slot: index list, scorer, top-k (ties included), candidates, compressor, row writes, `sparse_sdpa`; and whatever its row index in its tile: the HC ops `hc_mixes`, `block_norm`, `hc_pre`, `hc_post`, `split_sinkhorn` (`hc_mixes` and `block_norm` row-sum with ttiom's own sfpi `row_sum`, since tt-metal's SFPU row SUM adds rows 0-3 and 4-7 of a tile in different trees), and Engram's add (its row sums are the column sums of a transpose) | `LayerStack`, the HC ops, `EngramStage::add` | ROWS, REPRO-SESSIONS-DIVERGE (Engram) | the Sessions test (8.2.9): every Session's logits, KV rows and step tables bitwise equal to the same Session alone in another slot; `TTMETAL-TOPK-ROW-RANGE`'s and `OP-INDEX-CANDIDATES-ROW-RANGE`'s own tests; `test_hc_mixes.cpp` "rows: a real row copied into 32 rows gives every row the same bits, and R = 64 the same" (`dense_op_hc_mixes_rows`), and the `rows:` cases of `test_block_norm.cpp`, `test_hc_pre.cpp`, `test_hc_post.cpp`, `test_sinkhorn.cpp` and `test/engram/test_add.cpp` (`engram_device`) |
| 5 | combine order per row: Cold in ascending expert id, Hot in slot order, then Hot + Cold, then Shared + routed | MOE | MOE-ROWS | `test_determinism.cpp`: "a row's y is the same bits alone and among 31 rows of other groups" (the Cold down sums per row) |
| 6 | sampling: each row with its own settings, seed and position, from one readback | `LayerStack::sample(rows)` | SAMPLING | `test_dense_head_sampling_host.cpp`: an entry's id is independent of the list's other entries |
| 7 | Engram look-back per Session | `Lookup`, `Hasher` | ENGRAM-SESSIONS | `test_lookup_host.cpp`: golden ids hashed in steps of several Sessions |
| 8 | Reproducible placement: the static Placement follows the configuration's budget, loads before the first request and never changes | `MoeStep`, `StaticPolicy` | MOE-SESSIONS | its host test that ticks of a frozen Policy promote nothing; TESTS' `batch_repro` compares `cache_slots` |
| 9 | end to end: each Session's tokens in Reproducible Mode equal those alone | the engine | TESTS | `batch_repro` |
| 10 | union reads: a 32-row step's split and reads cover the union of its rows, one demand read per distinct Offline Expert per layer, a loading one joined, each expert computed once over all its rows (≤ 8 rows a pass, rule 1) | MOE `route` | BATCH-STREAM | `moe_step_host`: "MOE miss: 32 Sessions' decode rows read each distinct Offline Expert once and join a loading one once" |
| 11 | waves: when a layer's distinct Offline Experts outnumber the free reserve, a slot is reused only after its expert's last down block, in § 10.3's reuse order; every row still sums in ascending expert id | MOE, `HostKernel` | OFFLINE-MISS/WAVES, BATCH-STREAM | `moe_step_host`: "MOE miss: 32 Sessions over 20 Offline Experts in a 4-slot reserve"; `moe_waves_kernel`: "waves on the IQ2_XS kernel: 32 Sessions' rows over 20 Offline Experts in a 4-slot reserve" (bit for bit against all resident, three landing orders) |
| 12 | tier-independent sums: in Reproducible Mode a Session's ids do not depend on the cap (transients always released, no prefetch) | the engine | BATCH-STREAM | `batch_repro_capped`: 32 Sessions at 64 GB against each alone at 64 GB and at the default cap |

#### 8.2.8 Accuracy outside Reproducible Mode

Decision 6: the other Sessions' picks change heat and so the Hot set, and a Session's picks that land on Cold Experts run the Host Variant (IQ2_XS on the CPU, Q8_K activations) instead of the Device Variant (MXFP4 in Coded Form on the device). So a Session's quality can change with load. More Sessions also mean fewer slots (8.2.1's table, in Native Form slots: 591 at 1 × 128K, 584 at 32 × 4K, 527 at 32 × 16K).

Expected direction of a Session's hot share (an estimate, no threshold):
- **1 Session:** v1's, 5.5 % in the speed run.
- **8 Sessions:** a little lower. Heat sums 8 sequences' picks, so the Hot set follows their common experts rather than one sequence's, and a tick comes every 8 tokens of a Session's.
- **32 Sessions:** lower again: one tick per 32 tokens (8.2.6), the Hot set the mix of 32 sequences, and 7 fewer slots at TESTS' 32 × 4K (64 at 32 × 16K).

The KL against the Teacher moves with the share of picks on the Host Variants, in either direction by numerics. `batch_quality` reports the Teacher segments' `kl`, `kl_p99`, `top1` and hot share in `one-session`, `idle` and `loaded`, and the differences; `batch_bench` reports the hot share at 1, 8 and 32 Sessions.

#### 8.2.9 Work for ROWS

| Part | Candidate Issue | Depends on | Proving test |
|---|---|---|---|
| Step fields and `check_step` (8.2.4) | plain part | — | host: every rule of 8.2.4 throws; empty fields behave as v1 |
| step tables per row and Session: positions, window slots and targets folded per Session, valid lengths and ranges (`ranges2`, `ranges1` `[R, 2]`), `partner_rows2`, `state_src2`, `candidate_pin` (absolute blocks), `head_row` | plain part | Step fields | host: one Session's tables equal v1's byte for byte; several Sessions' tables against a host reference |
| KV layout and allocation (8.2.2), `Config::sessions`, `position(session)`, `memory()` per Session | plain part | Step fields | device: allocated bytes equal 8.2.1's items; one Session's tensors are v1's shapes |
| `reset(session)` | in the KV part | KV | device: a reset Session's compressor slots are reset, the others' bytes unchanged |
| index list | no Issue: no op change (8.2.3) | step tables | the Sessions test |
| indexer scorer over the span | plain part (attention wiring) | KV | device: a row's scores are independent of `kv_len`, the other rows and its region (B1's check plus a region shift) |
| top-k per-row range | `TTMETAL-TOPK-ROW-RANGE` (tt-metal, built by the user) | — | its tt-metal test (Open issues); ttiom's device check after the package update |
| candidates per-row range | `OP-INDEX-CANDIDATES-ROW-RANGE` | — | `test_index_candidates.cpp`: a row's output with a range equals the v1 call on that row's region alone |
| ratio-2 compressor partner and state slots | plain part (attention wiring, existing `write_rows`) | step tables, KV | device: pooled rows and state bitwise equal to each Session run alone |
| small rings, chunk ring and its copies through the scratch (`all160`, `in160`, `out2176`, `back160`); prefill-chunk Session bases and TILE-copy views | plain part | KV | device: a chunk after decode steps in Session 3 gives the same logits and KV as in Session 0 alone |
| readbacks of the valid rows (L1 staging, `logit_rows`) | in the attention wiring | step tables | device: `logits()` rows equal one-Session runs |
| the multi-session device test (the Sessions test) | plain part | all above | device, fixture-sized: ≥ 4 Sessions mixing decode rows, a score window and a short prompt, every Session's logits, KV and tables bitwise equal to the same Session alone in another slot; one Session equals v1 |

Candidate names confirmed: `TTMETAL-TOPK-ROW-RANGE` (replaces `TTMETAL-TOPK-ROW-VALID-LEN`: it needs a start too). New: `OP-INDEX-CANDIDATES-ROW-RANGE`. Dropped: `OP-INDEX-LIST-ROW-BASE` (no per-row base needed), `TTMETAL-INDEXER-ROW-START` (no saving), `OP-COMPRESSOR-PARTNER` (`write_rows` does it).

#### 8.2.10 KV I/O and restore

The `Backend` copies a Session's KV to and from plain host bytes, so the Prompt Cache can save it and later resume the Session at any position R (`include/ttiom/engine/backend.hpp`: `KvLayout`, `rows_bytes`, `point_bytes`, `read_rows`, `write_rows`, `read_point`, `restore`). The bytes are the device's raw bytes, little-endian, unconverted: KV rows bf16 [512], index keys bf16 [128] (FP4-rounded values), compressor state fp32 [1024] = kv ‖ score.

| Object | Layout | Device size |
|---|---|---|
| `KvLayout` | `format` 1; sources (layer, ratio) {2, 2}, {8, 2}, {14, 2}, {20, 1}, rows 1,024 + 256 B; ring 40 layers × 127 positions × 1,024 B; state 4,096 B | — |
| rows [first, end) | per source in order: its kv rows [first/r, ⌊end/r⌋), then its key rows over the same range | 1,638,400 B per 512 positions at a multiple of 512 |
| point at R | per layer 0..39: positions R − 127 .. R − 1, oldest first (zeros for positions < 0); then, iff R is odd, per ratio-2 source in order its state slot 2s | 5,201,920 B; + 12,288 B at odd R |

- 127 ring positions, not 128: a row at R reads only R − 127 .. R (`window_slots`, `src/dense/step_tables.hpp`), and the chunk ring's copy-in carries 127 (`src/dense/ring_copy.hpp`); a 128th row would be unread and may be stale.
- One state slot per source: only slot 2s is ever written (`state_rows2`); slot 2s + 1 stays at its reset value.
- At odd R the ratio-2 rows stop at ⌊R/2⌋: the partial row (R − 1)/2 is not saved; it is hidden by the valid length and rewritten when position R completes its group (§ 3.3).
- Positions are logical, so the bytes are portable across ring sizes and Session slots: `restore` places position q at slot q mod S of the target ring.

**Ring reach** (`src/engine/kv_reach.hpp`, `KvReach`, driven by each backend from its own calls). A point at R needs the exact rows of positions max(0, R − 127) .. R − 1 at all 40 layers, in the Session's own ring or in the chunk ring. Per Session the rule keeps its position p, `lo` (every position in [lo, p) is exact in the own ring) and, at several Sessions, whether it owns the chunk ring, with that ring's `lo_c` and end `e_c`. R is readable iff R ≤ p, R is even or R = p, and max(0, R − 127) ≥ lo, or ≥ `lo_c` with R ≤ `e_c`; `point_reach` is the bound from which every such R up to p is (`lo` + 127, or 0 for `lo` = 0, the chunk ring's when its range joins the own ring's). S is `LayerTable::ring_slots()` = 128 + max(32, `chunk_tokens`) (2,176 at the default); lag is T − 128 (2,286) with `prefill.layer_skip`'s tail T, else none.

1. `reset`: p = lo = 0, no chunk ring. A restore with a point: lo = max(0, R − 127), no chunk ring; in place: lo unchanged (or max(0, R − 127) when only the chunk ring held R, whose positions are copied into the own ring), no chunk ring.
2. One Session: a call ending at e: lo = max(lo, e − S); readable from e − S + 127 = e − 2,049.
3. Several Sessions, a call of over 32 rows (a chunk or a Prefill Sweep) of s from p to e: `lo_c` = max(lo, p − 127, e − S), then lo = max(`lo_c`, e − 128) (the copy-out); s owns the chunk ring, every other Session loses it. Conservative by 2 positions when s owned the chunk ring and p = `e_c`.
4. Several Sessions, a window part (≤ 32 rows) of s ending at e: lo = max(lo, e − 160); readable from max(`e_c` − 1, e − 33) after a chunk ending at `e_c`.
5. A skipped chunk (`full_from` = its rows) ending at e: lo and `lo_c` ≥ e + lag, since layer 20 + k is exact only from the first full row F + (k − 1) · 127: a point is readable from F + 2,413. A Prefill Sweep never skips.

`FakeBackend` keeps the same rule with its own S and no lag, so the engine meets the device's limits in host tests.

**Restore** (`restore(s, R, tail, point)`, `DeviceBackend` and `FakeBackend` alike). Every check comes before any change: the Session, 0 ≤ R < `context_length`, `tail` of min(3, R) ids (the ids at R − 3 .. R − 1), `point` empty or `point_bytes(R)`, and, for an empty point (in place), R readable by the reach rule. R = 0 is `reset(s)`. Otherwise, in order:

1. `EngramStage::seed(s, R, tail)`: the Engram Hasher's n-gram history at R. First, because it is the only effect that can throw (`std::out_of_range` for an id outside the token map, the Hasher unchanged).
2. `reset`'s host side: the routing trace's flush rule, `MoeStep::reset(s)` (a new MoE request number, § 8.2.6), and no last row for any Session: a restore ends the last step for every Session (`sample` throws until a row is fed; FakeBackend alike). The engine restores only at the admission boundary, which follows every sample of the previous step (KV-BACKEND review R2-2).
3. `LayerStack::restore(s, R, point, from)`: position R; the compressor slots reset (kept in place at odd R = p); a point goes into the own ring (and the state slots at odd R); in place from the chunk ring (only it reaches R) copies its 127 positions into the own ring; a TILE copy stale from `write_rows` is rebuilt.
4. `KvReach::restored`: lo = max(0, R − 127) with a point, rule 1 in place.

**Write-then-restore.** After `write_rows` on s, only `write_rows`, `restore` and `reset` may follow on s until a restore or reset: `prefill`, a `window` part, a `sample` row, `read_rows` and `read_point` of s throw `std::logic_error` before any device work (each backend keeps its own flag; `LayerStack`'s stale TILE check alone would pass a step that restarts at 0). Rows [0, R) restored are s's own or written since its last reset or restore.

**Copy rates** (`dense_kv_io_rates`, `context_length` 131,072, `sessions` 1, 2026-11-27, load 2.0–2.3, I/O full avg60 ≈ 5): `write_rows` of [0, 100,352) + `restore` with a point 50.5 ms, `read_rows` of the same range + `read_point` 50.9 ms (326 MB each way, ≈ 6.4 GB/s); `sessions` 4 the same (50.6 / 50.0 ms); the first restore after open 2.1 ms, as later ones.

### 8.3 Two to four cards

- **Carries it in v1:**
  - DENSE opens a `MeshDevice` (`open_device`), not a single device; all ops take mesh tensors. v1's mesh is 1×1.
  - Device Pack tiles are stored in logical order (`002-ENGINE/spec.md` § Weights and precision), so a weight can be split by rows or columns at upload without converting it again.
  - The Expert Cache is a per-card object: one `ExpertCache` per card, each with its own slot tensors and its own Promotion queue (CQ1 of that card). Each has its own write gate, and MOE pauses and resumes all of them: a MeshDevice of several cards still has one API mutex (§ 2).
- **Split or replicate** (what multi-card work would do; v1 only avoids blocking it): the attention projections (`wq_b`, `wo_a`, `wo_b`), the Shared Experts and the head split by heads or columns (tensor parallel); norms, router, hyper-connection parameters, compressor and indexer weights replicate; the KV groups split by heads where the op allows (`sparse_sdpa` needs 32 heads per call, so 64 heads split at most 2 ways) or replicate; Routed Experts split by expert (each card's Expert Cache holds different experts).
- **v1 must not hard-code:** a single `MeshDevice` shape (read it from the device), `ttnn::MeshDevice::get_device(0)`-style access, or a layer's slot tensors living on "the" device; `SlotTensors` belong to an `ExpertCache` instance.
- **Three tiers** (§ 10). **Decision 21:** one `ExpertCache` per card, one `HostCache` and one `Reader` per host; the card index is the position in `Budgets.cards` and `Placement.cards`, and `Promotion.card` and `Eviction.card` name it; each drive's `Drive::card_links` flags the cards whose PCIe link it shares. Nothing else is built: `static`, `strata` and `tiered` refuse more than one card (`detail::place`), MOE builds one `ExpertCache` and routes no `Decisions` by card, ENGINE passes `reader.cards = {device.id}`, and the ledger counts one card's tt-metal sysmem page. No three-tier type or seam assumes one card: PLACEMENT-GUIDE's reading check found each of these to be a policy body, an instance count or a value passed in, and the hardware-defaults table's key (cores, cap) a later dimension, not a block. While Routed Experts split by expert, an expert is Hot on one card at most, so `LayerStep`'s tiers and the `Result`s need no card index. *Why:* the Host Cache and the reader serve the host's RAM and drives, which every card shares, and the Policy sees every card's budget, so a multi-card build adds instances, not types (`spec.md` § Targets and hardware). *Rejected:* a Host Cache per card (each card's Hot set would need its own RAM copies of the same experts).

## 9. Placement Policy inputs

The Placement Policy (`ttiom::placement::Policy`) is pure and runs on the step thread (`002-ENGINE/POLICY/spec.md`). Each input and output of `002-ENGINE/spec.md` § Memory and placement:

| Input or output | Produced by | Available at | Reaches `Policy` through |
|---|---|---|---|
| phase (prefill, decode; score kept apart) | ENGINE (request kind), DENSE (`Step.mode`) | step begin | `LayerStep.phase`, `Tick.phase` (MOE maps `Mode` to `Phase`) |
| chunk length (tokens in the step or window) | DENSE (`Step.tokens.size()`) | step begin | `LayerStep.tokens`, `Tick.tokens` |
| layer | DENSE (`MoeInput.layer`) | each layer's MoE `route` and `cold` | `LayerStep.layer` |
| picked experts and gate weights | DENSE: router scores on the device, top-6 and weights on the host (§ 3.4) | each layer, after the router readback | `MoeInput.picks`/`weights` → MOE → `Policy::observe(LayerStep{experts, weights})` |
| residency | CACHE (`ExpertCache::slot`); HOST-CACHE (`HostCache::find`, § 10.3) | each layer, fixed within a step (commits only between steps) | `LayerStep.on_device` and, with the Host Cache, `LayerStep.tiers` (MOE's split, § 10.6), and the `Result`s of finished Promotions and Host Cache loads |
| budgets | CACHE (`ExpertCache::budgets()`: slot bytes per layer, cache bytes from allocator statistics), per card; the ledger and `placement::host_classes` (`Budgets.host`, § 10.8); READER (`Budgets.drives`) | startup, after every other allocation | `Policy::initial(Budgets, UsageProfile)` |
| measured transfer costs | CACHE's thread (`Result.bytes`, `queue_ms`, `read_ms`, `upload_ms`; `upload_ms` ends when the last write call returns and includes the time the write gate was closed, § 5.3); the Host Cache's loads (`upload_ms` 0) | when a Promotion's last write is enqueued, or a Host load lands; delivered at the next commit | `Tick.results` |
| Host Cache transients | HOST-CACHE (`HostCache::transients()`) | at the tick | `Tick.transients` |
| I/O state: unstarted bytes per priority, drive rates | READER (`Reader::snapshot()`, through MOE's `Backend::io()` on the Step Thread) | at the tick | `Tick.io` |
| prediction hints | none: LOOKAHEAD was canceled (§ 10.1, Not built) | — | `Tick.hints`, always empty; no Policy reads it |
| Usage Profile counts | POLICY (`UsageProfile`, shipped + learned) | startup | `Policy::initial` |
| **Promotions** (`Decisions.promote`) | `Policy::tick` | at the swap tick (§ 3.6) | MOE → `ExpertCache::apply` → CQ1 writes → committed at a later step begin (§ 5.3) |
| **Evictions** (`Decisions.evict`; also `Promotion.replaces`) | `Policy::tick` | at the swap tick | applied at the commit of the replacing Promotion, or the next commit for a standalone Eviction |
| **Host Cache loads** (`Decisions.prefetch`, with ids; the fill: `Placement.host_loads`) | `Policy::tick`, `Policy::initial` | at the swap tick; the fill after `ready` | `HostCache::apply` → the reader at prefetch priority; answered with a Result (`ExpertCache::apply` ignores them, as in v1) |
| **cancellation** (`Decisions.cancel`, Promotion or Prefetch ids) | `Policy::tick` | at the swap tick | `ExpertCache::apply` (Promotions), `HostCache::apply` (prefetches); answered with a `cancelled` or `done` Result |
| **Host Cache admissions, evictions, releases, tail duplicates** (`Decisions.admit`, `host_evict`, `release`, `tail_set`, `tail_clear`) | `Policy::tick` | at the swap tick | `HostCache::apply`, state and flag flips (§ 10.3) |
| **heat order** (`Policy::heat()`) | the Policy, after `tick` | at the swap tick | `HostCache::set_heat`, the wave reuse order (§ 10.2, decision 3) |

The trace recorder (`TraceRecorder`, POLICY, written in FORMAT's routing trace format) records per step and layer: session, phase, position of the first token (row 0's; with the per-row request numbers, positions and phases when the rows are not uniform, § 8.2.6), token count, layer, picks and gate weights, `on_device` per pick, and the layer timings `cpu_ms` (Cold Experts), `device_ms` (device wait, with `overlap = false`) and `layer_ms`; per tick: phase, tokens, the request number it belongs to, the Results with their transfer costs, and the decisions; from routing trace 2.1 also each pick's tier and, per tick, the Host Cache's transients, the I/O snapshot and the Host Cache decisions (§ 10.2, decision 5). MOE calls `step()` for layer L when its `layer_ms` ends, at layer L+1's `route` or at `end` (§ 1.5), and `tick()` at each swap tick; ENGINE calls `flush()` with each profile save: after each step boundary at which a request that reached the backend ended, and at exit.

## 10. Expert tiers

The three-tier expert hierarchy of `005-SSD-STREAMING`: the Expert Cache on the device, the Host Cache in host RAM and the packs on the SSD, with one Placement Policy over both caches. It fixes the types, seams, threads, memory split and config keys that the Epic's impl Sub-issues build on (`.cswd/issues/005-SSD-STREAMING/ARCH/spec.md`); the Host Pack's bytes are in `docs/formats.md` § Host Pack. Issue paths below are under `.cswd/issues/005-SSD-STREAMING/` unless they start with another Epic; `spec.md` is the Epic's.

### 10.1 Tiers and what the Epic fixed

| Tier (`placement::Tier`) | Where the expert's bytes are | Computed by | Enters the tier by |
|---|---|---|---|
| `device`: a Hot Expert | an Expert Cache slot, Coded Form (§ 5) | the device, `mxfp4_matmul` (§ 5.4) | a Promotion (§ 5.3) |
| `host`: a Cold Expert in host RAM | a Host Cache slot, in the run's Host Form (§ 10.3) | the CPU, the Host Form's kernel (§ 10.5) | the fill, a prefetch, an admission, or a lingering transient (§ 10.3) |
| `offline`: an Offline Expert | the Host Form's pack on a drive: the Model Directory or a Replica (§ 10.4) | the CPU, once a demand read has landed it in a reserve slot (§ 10.6) | — |
| `skipped` | — | nobody: OFFLINE-SKIP's opt-in rule (or a test's hook) dropped the pick (§ 10.6); MOE's execution tier only: `LayerStep::tiers`, `observe` and the trace keep the split's tier | — |

Fixed by the Epic, restated here and not reopened (each with the section that uses it):

- Hot Experts stay in Coded Form on `mxfp4_matmul`, and a miss never goes to the device (`spec.md` § Scope, § Execution; §§ 5, 10.6).
- Every configuration uses the Host Cache, and the engine maps no ISTA shard (`spec.md` § Host Cache and memory; ADR "Host Variants always live in a Host Cache"; §§ 10.3, 10.5).
- The Host Cache is one pinned, mlocked region of fixed slots: one MXFP4 class, seven IQ2_XS classes, capacities fixed at startup; the map changes only on the Step Thread; states free, loading, transient, resident; flags duplicate, tail, pinned; reads land in the slot and admission is a state flip (same §; § 10.3).
- The reserve is a probation FIFO sized by a miss EMA, between reader lanes + CPU workers and 2 % of the class; waves reuse slots by the heat order published at the last tick (same §; `research/policy-combination.md` § 2, Reserve; §§ 10.3, 10.6).
- The fill runs in the background in Usage Profile rank, unloaded experts are Offline meanwhile, and Reproducible Mode waits for it (same §; § 10.3).
- One cap key bounds all host RAM, Engram's included, by default min(RLIMIT_MEMLOCK, MemAvailable − 8 GiB); a static ledger is printed at startup and the Host Cache gets the rest (same §; § 10.8).
- Duplicates are reclaimed first except each layer's tail duplicate, and in MXFP4 mode a RAM copy feeds the CPU and the Promotions (same §; §§ 10.3, 5.3).
- The Host-form seam gives a record's location and size per (layer, expert) and a kernel entry over slot memory, with two implementations, not a plugin system (`spec.md` § Host Forms and CPU kernels; § 10.5).
- The Host Pack holds one 4 KiB-aligned IQ2_XS record (gate + up + down) per expert, with the checkpoint fingerprint, read in one O_DIRECT read and written by `ttiom-convert`; a changed format bumps its version and old files are refused (same §; `docs/formats.md` § Host Pack).
- The MXFP4 Host Form reads Coded Pack pages unless MXFP4-KERNEL-BENCH picks another source form, and the seam does not depend on that choice (same §; § 10.5).
- Results are bit-identical whichever tier supplied the bytes: each row sums in ascending expert id (same §, Correctness; § 10.5).
- One O_DIRECT reader serves every expert read: a pread pool per drive with its depth from calibration, no io_uring; demand > Promotion > prefetch; Promotion and prefetch in parts ≤ 4 MiB only while no demand read is queued; join; cancel of unstarted parts; a depth cap on Engram's drives (`spec.md` § Reader and Replicas; § 10.4).
- Replicas are configured directories, fingerprint-checked, subsets allowed; reads go to the lowest expected completion time, round robin selectable; the demand split is gated at 15 %; drives sharing the card's link are flagged (same §; § 10.4).
- The Policy decides both caches at the tick, the demand path is mechanism only, the policies are `static`, `strata` and `tiered`, and `tiered` follows its rules (`spec.md` § Placement Policy; ADR "The Placement Policy decides the RAM tier too"; `research/policy-combination.md` § 2; § 10.2).
- The miss path's steps 1–5; phase tags per row; chunk steps stream through fixed slots and never displace residents; 32-row steps follow the decode rules; prefill reads each Offline Expert once per chunk in file order; the chunk grows past 2,048 only while no other Session decodes; 32 Sessions use union reads and waves; Reproducible Mode's rules (`spec.md` § Execution; §§ 10.6, 10.7).
- The core budget: one core for the Step Thread, one service core for the reader, Engram and the fill, the rest expert workers (`spec.md` § Execution; `plan.md` decision 7; `research/architecture-consult.md` § B.7; § 2). Stream slots default to reader lanes + CPU workers (`plan.md` decision 8; § 10.7).
- Dimensions come from the files, no code assumes that every expert fits in RAM, and multi-card is not built but not blocked (`spec.md` § Targets and hardware; §§ 10.2, 8.3).
- Nothing is built without a measured gain (`exclusions.md`; `research/architecture-consult.md` § B.8): no io_uring, hugepages, transient pool with copies, dynamic memory arbiter or class rebalancing.

**Not built** (each measured against its gate and canceled; nothing of it is in the code, the keys or the ledger):

- **Lookahead** (LOOKAHEAD, with DOCS-2's ADR): the next layer's router applied to the current MoE input, prefetching into the Host Cache from a per-layer Policy entry point. Gate: ≥ 5 % less felt wait in replay; best +4.9 % pooled (MXFP4 / 64 GB / three Replicas; every one-drive cell lost), LOOKAHEAD-CHECK. `Tick.hints` stays in the types and the trace, always empty.
- **Device streaming window** (DEVICE-WINDOW): spare and borrowed Expert Cache slots streaming a prompt's experts on the device. Gate: ≥ 15 % more prefill at MXFP4 / 64 GB / 8 cores; predicted −0.0 % and −1.0 %, PREFILL-MEASURE.
- **Adopted `tiered` options** (POLICY-ADOPT): gate a live gain ≥ 3 % beyond noise; the best arm gave +1.8 % (MXFP4 / 64 GB grid point), the LRU control −7.8 %, IQ2_XS / 64 GB +0.4 %, POLICY-STUDY (`docs/PERF.md` § Placement Policy study). `tiered` keeps its defaults.
- **Victim writeback** (a demoted Hot Expert copied back from the device): trigger ≥ 5 % less felt wait in replay with free swaps at an MXFP4 cell; free swaps raised it by 0.04–0.98 % and never lowered it, POLICY-STUDY (`docs/PERF.md` § Placement Policy study).
- **Token-scaled swap caps** (TIERED-SWAPS-PER-TICK, a prototype): live KL 0.08159 against the 0.0808 bound at IQ2_XS / 128 GB, not landed.
- **Split demand reads and shared-link avoidance** (REPLICAS): measured, not adopted (§ 10.4).

Built from the conditional work: the prefill layer-skip (LAYER-SKIP: exact, ≈ 1.33× prefill at IQ2_XS / top cap; § 3.1) and the Prefill Sweep (LAYER-MAJOR-SWEEP: its trigger, SSD-bound prefill at MXFP4 / 64 GB, was met; § 10.7).

### 10.2 Placement Policy types

`include/ttiom/placement/policy.hpp` after POLICY-IFACE. Members not shown keep their v1 meaning (§ 9); `kLayers`, `kExperts` and `kPicks` are gone.

```cpp
namespace ttiom::placement {
enum class Tier : std::uint8_t { device, host, offline, skipped };

struct ExpertRef {
    std::uint16_t layer;
    Expert expert;
    bool operator==(const ExpertRef&) const = default;
};

struct LayerStep {                    // MOE -> observe(): one per step and layer, after routing
    std::uint32_t session;
    Phase phase;
    std::uint64_t pos;
    std::uint32_t tokens;
    std::uint16_t layer;
    std::span<const Expert> experts;            // T x k picks, in router order
    std::span<const float> weights;             // T x k gate weights as applied
    std::span<const std::uint8_t> on_device;    // T x k: 1 exactly where the tier is device
    std::span<const std::uint32_t> sessions{};  // per row, as in v1
    std::span<const std::uint64_t> positions{};
    std::span<const Phase> phases{};
    std::span<const Tier> tiers{};              // T x k; empty: device where on_device is 1, else host
};

struct CardBudget {                   // one Expert Cache; its card index is its position in Budgets::cards
    std::uint64_t cache_bytes;
    std::vector<std::uint64_t> slot_bytes;  // per layer
};
struct HostClass {                    // one Host Cache size class (§ 10.3)
    std::uint64_t slot_bytes;         // its records' bytes rounded up to 4 KiB
    std::uint32_t slots;              // the reserve included
    std::uint32_t reserve_floor;      // reader lanes + CPU workers (§ 10.4)
};
struct HostBudget {
    bool copies_feed_promotions = false;     // HostForm::slots_hold_coded_form(): a Host copy uploads as it is
    std::uint64_t bytes = 0;                 // the ledger's Host Cache entry (§ 10.8)
    std::vector<HostClass> classes;          // ascending slot_bytes; empty: every Host Variant resident (v1)
    std::vector<std::uint8_t> record_class;  // per (layer, expert), layer-major: an index into classes
};
struct Drive {                        // one drive pool of the reader (§ 10.4)
    double rate_bps;                  // the calibrated rate at startup
    std::uint16_t depth;              // the pool's queue depth
    std::uint32_t card_links;         // bit c: shares card c's PCIe link
};
struct Budgets {
    std::uint16_t layers, experts, picks;    // the Coded Pack's expert.layers and .count, the Device Pack's config
    std::vector<CardBudget> cards;           // one in v1
    HostBudget host;
    std::vector<Drive> drives;
};

struct Promotion {                    // replaces: evicted when applied; -1: none
    std::uint32_t id;
    std::uint16_t layer;
    Expert expert;
    Expert replaces;
    std::uint8_t card = 0;            // index into Budgets::cards
    bool operator==(const Promotion&) const = default;
};
struct Eviction {
    std::uint16_t layer;
    Expert expert;
    std::uint8_t card = 0;
    bool operator==(const Eviction&) const = default;
};
struct Prefetch {                     // a Host Cache load into a free slot of the record's class
    std::uint32_t id;                 // from the Promotions' id space; answered by a Result with upload_ms 0
    std::uint16_t layer;
    Expert expert;
    bool operator==(const Prefetch&) const = default;
};

struct IoSnapshot {                   // the reader at the tick (reader::Reader::snapshot)
    std::array<std::uint64_t, 3> queued{};     // unstarted bytes: demand, Promotion, prefetch (the fill's included)
    std::span<const double> drive_rate_bps{};  // measured, per Budgets::drives entry
};
struct Tick {
    Phase phase;
    std::uint32_t tokens;
    std::span<const Result> results;           // finished Promotions and Host Cache loads
    std::span<const Hint> hints;
    std::span<const ExpertRef> transients{};   // the Host Cache's transient slots, in reuse order
    IoSnapshot io{};
};
struct Decisions {
    std::vector<Promotion> promote;
    std::vector<Eviction> evict;
    std::vector<Prefetch> prefetch;            // executed by the Host Cache (v1 ignored them)
    std::vector<std::uint32_t> cancel;         // Promotion or Prefetch ids
    std::vector<ExpertRef> admit;              // transient -> resident
    std::vector<ExpertRef> host_evict;         // resident -> free
    std::vector<ExpertRef> release;            // transient -> free, lingering until its slot is reused
    std::vector<ExpertRef> tail_set;           // experts that become tail duplicates (§ 10.3, Flags)
    std::vector<ExpertRef> tail_clear;         // experts that stop being tail duplicates
};

struct CardPlacement {                // v1's Placement, per card
    std::vector<std::uint16_t> slots;
    std::vector<std::uint8_t> spare;
    std::vector<Promotion> loads;
};
struct Placement {
    std::vector<CardPlacement> cards;          // in Budgets::cards' order
    std::vector<Prefetch> host_loads;          // the fill: the Policy's rank in bands of 256, file order inside a band
};

class Policy {                        // v1's name, initial, observe, tick, plus:
public:
    // Per (layer, expert), layer-major, valid until the next tick() or initial(). Empty: the Policy has no heat of its
    // own, and the Host Cache keeps the scaled Usage Profile.
    virtual std::span<const float> heat() const { return {}; }
};

// The scaled Usage Profile: per (layer, expert), layer-major, StrataPolicy's prior at heat_scale (bit for bit).
// Also the Host Cache's heat copy until a Policy supplies heat() (decision 3).
std::vector<float> profile_heat(const UsageProfile&, double heat_scale = 512.0);
// Indices layer · experts + expert, hottest first, ties to the lower index: HOST-CUTOVER's default fill order.
std::vector<std::uint32_t> host_rank(std::span<const float> heat);
// Prefetch ids (the fill's and the prefetches') count up from here; Promotion ids (from 1) stay below it.
inline constexpr std::uint32_t kFirstPrefetchId = 0x8000'0001;
// static's and strata's fill (and a forced placement's): per class the first slots − reserve_floor of
// host_rank(heat) that skip does not mark, in rank order, ids from first_id; empty without classes.
std::vector<Prefetch> host_loads(const HostBudget&, std::span<const float> heat, std::span<const std::uint8_t> skip,
                                 std::uint16_t experts, std::uint32_t first_id = kFirstPrefetchId);
// The Host Cache's class capacities (decision 2): ranks every (layer, expert) by host_rank(profile_heat(profile));
// gives each class the count of the longest rank prefix whose slots fit in host_bytes − Σ reserve_floor · slot_bytes,
// plus reserve_floor. slot_bytes: per (layer, expert), layer-major. Throws std::invalid_argument when host_bytes is
// below the floors, slot_bytes has not layers · experts entries, or a slot size is 0 or not a multiple of 4096.
HostBudget host_classes(std::uint64_t host_bytes, std::span<const std::uint64_t> slot_bytes,
                        std::uint32_t reserve_floor, const UsageProfile&);
}  // namespace ttiom::placement
```

- **Contract additions** (thrown before any state changes, as in v1): a `Decisions` whose `admit` and `release` do not name each of the Tick's `transients` exactly once, that admits, Host-evicts or releases an expert that is not in the state it names, that Host-evicts a loading expert or one in the tail set after this `Decisions`' `tail_set` and `tail_clear`, or that names an expert in both `tail_set` and `tail_clear`, is `std::invalid_argument` from `HostCache::check`, the tick's first call after `Policy::tick`, so a violation leaves both caches as they were; `static`, `strata` and `tiered` refuse `Budgets::cards.size() != 1` with `std::invalid_argument`. Every condition is in the Policy's own terms: the transients, loads and tail set are its recorded inputs and decisions, and pins are not among the conditions (§ 10.3, Flags).
- **Tick order** (Step Thread, `MoeStep::end`, after the head is enqueued, § 3.6): `Policy::tick` → `HostCache::check(decisions)` → MOE pins the Host copies of the promoted experts, when `copies_feed_promotions` holds (§ 5.3, decision 15) → `ExpertCache::apply` (per card) → the duplicate flags of standalone Evictions (`set_hot`) → `HostCache::apply` (tail_set, tail_clear, admit, host_evict, release: flag and state flips only) → the Host Cache's prefetches to the reader, then the cancels → `HostCache::set_heat(Policy::heat())`, skipped when it is empty. A forced placement does not call the Policy: MOE releases the tick's transients itself, as at a step that does not tick. **Begin** (`MoeStep::begin`): `ExpertCache::commit`, MOE unpins the copies of the Promotions whose Results it returned, then `HostCache::commit`; both caches' Results join the next `Tick.results`. Each cache acts on the ids it owns: `ExpertCache` on Promotion ids, the Host Cache on Prefetch ids.
- **Ids.** Promotion ids count from 1 and Prefetch ids from `kFirstPrefetchId` (0x80000001), each per Policy run: one u32 space in two halves, so an id names its cache, and the Promotion ids of a run do not depend on its Host budget (a capped `strata` replays the uncapped goldens' Promotions).
- **Built** (POLICY-IFACE): the types above. MOE takes `Budgets.layers`, `.experts` and `.picks` from `Backend::dims()` (the Coded Pack's `expert.layers`, `expert.count` and its inference config's `n_activated_experts`), `.drives` from `Reader::drives()`, and `.host` from the ledger. The Usage Profile takes its dimensions from `ProfileOptions::layers` and `experts` (the engine passes the Coded Pack's), or from its header when they are 0. The trace takes them from `open_trace`'s `TraceDims`, and the sweep refuses a trace whose header or k differs from its budgets. `static` and `strata` fill with `host_loads` (`static` over the experts that are not Hot, `strata` over all of them) and release each tick's transients. MOE fills `tiers` for every pick and sets `on_device` exactly where the tier is `device`. `strata` ignores `tiers` but checks their count. `host_loads` is in rank order, and MOE's `fill_order` (`src/moe/host_fill.hpp`) sorts each band of 256 by record offset, ids kept, before `start_fill`.

**Decision 1: the types extend v1's in place.** *Why:* every field of the Interfaces' ARCH row (`plan.md` § Interfaces) gets one member, and v1's callers and goldens keep their meaning: an empty `tiers` derives the tier from `on_device`, so 2.0 traces and today's goldens replay unchanged, and an empty `host.classes` is today's configuration. `HostBudget` says `copies_feed_promotions`, not the Host Form's name: Promotion from RAM needs a slot that holds Coded Form pages, which holds for MXFP4 only while MXFP4-KERNEL-BENCH keeps Coded Pack pages as the source form, so the type assumes no kernel and no source form. `Decisions.tail_set` and `tail_clear` carry the changes of the Policy's tail duplicates to the Host Cache, whose tail flag (fixed by the Epic) would otherwise have no source; they name experts, not slots, because a tail member may have no Host copy yet (`research/policy-combination.md` § 2, Tail duplicate: it is prefetched), and they carry changes rather than the set, which would cost 160 B per decoded token in the trace (`docs/formats.md` § Size per decoded token). *Rejected:* replacing `on_device` with the tier (breaks 2.0 replay for nothing); a separate Host Cache Policy (ADR "The Placement Policy decides the RAM tier too"); a Host Form enum in `Budgets` (names the kernel's choice).

**Decision 2: the class capacities are a pure function in `ttiom_placement`,** `host_classes`, called by the engine before it allocates the Host Cache region (from the ledger's bytes) and by the replay with the same inputs; its result is `Budgets.host`. The Policy's residency mirror learns the step's transients from `Tick.transients` (the Host Cache's list at the tick), the Host loads from their `Result`s, and the picks' tiers from `LayerStep.tiers`. All three are recorded in the trace (decision 5), so decisions stay a function of recorded inputs. *Rejected:* `Policy::initial()` computing them, as it computes slot counts: capacities would then differ by policy, so A-B runs would compare unequal RAM, and the region must be sized from the ledger before any Policy runs; the Host Cache computing them (the replay could not share the rule); the mirror emulating leases and waves (it would duplicate the mechanism and break on any change to it).

**Decision 3: the heat order is a copy taken at the tick.** After the applies, the Host Cache copies `Policy::heat()` (15,360 floats, 61,440 B) into its own array, and the demand path reads only that copy, so it never calls the Policy. Reuse order: never-used slots first, then the oldest lingering transient, then, inside one step under waves, the step's computed transients coldest first by the copy. Until a Policy supplies `heat()`, the copy is the scaled Usage Profile. *Rejected:* the demand path calling the Policy (it must stay mechanism only); a rank vector in `Decisions` at every tick (the same bytes, and a second contract).

**Decision 4: dimensions come from the files.** `Budgets.layers` and `.experts` are the Coded Pack's `expert.layers` and `expert.count`, `.picks` the Device Pack's config; the Usage Profile and the trace headers carry their own, and a mismatch throws `std::invalid_argument` as in v1. The card index is the position in `Budgets.cards`, which is also `Placement.cards`' and the `card` of `Promotion` and `Eviction`; v1 has one card. *Rejected:* keeping the constants beside the files' values (two sources of one number).

**Decision 5: the trace records the tiers and the Host Cache's inputs and decisions,** as routing trace 2.1, a minor version (`docs/formats.md` § Routing trace): a tier array per step record (flag bit 3), a Host tick record (type 3) after each tick record with `transients`, `io`, `admit`, `host_evict`, `release`, `tail_set`, `tail_clear` and the prefetch ids, and the Promotion's `card` in byte 10. `heat()` is not recorded: it is an output. *Why:* TRACE-REPLAY's recorded mode and the property test "decisions are a function of the recorded inputs" need them; POLICY-IFACE implements them. *Rejected:* a major version (2.0 readers would refuse files they can read); the fields in the tick record's 8 reserved bytes (too few).

**`tiered`, as built** (POLICY-TIERED; `src/placement/tiered_policy.cpp`; the design is `research/policy-combination.md` § 2). One heat, the Hot tier's, ranks every expert: `strata`'s heat, observe, Results, decay and swap rule live in `detail::HotTier` (`src/placement/hot_tier.hpp`), which both policies use, so the Hot tier is shared, not copied. `placement.strata.*` drive it, `placement.tiered.*` the rest (§ 10.9). Heats, margins, bonuses and gains are float with no fused multiply-add (`-ffp-contract=off`, as `strata`); the EMA, `reserve_gain` and `reserve_max` are double; the credit and the byte counts are u64, saturating. The rules, which an independent transcription (GOLDENS' `TieredOracle`) follows:

1. **Gates.** On iff `Budgets.host.classes` is not empty and some class's `slots − reserve_floor` (0 if negative) is below its count of `record_class` entries; fixed at `initial()`, so the fill's temporary Offline Experts do not switch them on. With the gates off there are no tails, no tail prefetch and no credit, and the swaps are `strata`'s (ascending layers under `max_inflight`); rules 2-6, 8-10 and 14 still apply. A run where everything fits thus decides as `strata`, with empty tail lists (the golden replay checks it on the 17 uncapped `strata` scenarios, also under all-holding classes with a fill landing over 10 ticks).
2. **Mirror.** Per (layer, expert): none, loading (a fill or prefetch id without its Result) or resident, with each class's resident and loading counts. A done Prefetch Result makes its record resident, a failed or cancelled one none; an unknown or repeated id is `std::logic_error`. Transients are not in the mirror: they are the tick's `Tick.transients`; one out of range or repeated is `std::invalid_argument`.
3. **Fill** (`Placement.host_loads`, ids from `kFirstPrefetchId`, consecutive, all loading in the mirror): first `host_loads` (rank order, per class up to `slots − reserve_floor`) over the records that are not initial loads plus each layer's `tail_keep` coldest initial loads (by initial heat, the lower expert on ties); then the other initial loads, coldest first (ties: the lower (layer, expert)), each while its class has fewer than `slots − reserve_floor` loads. MOE's `fill_order` makes the bands.
4. **Pick marks.** `observe` marks every pick of a step whose `tokens` (rows) is at most 32, MOE's `decode_rows`; a step with more is a chunk step. The marks clear at each tick. A tick whose interval held no step of ≤ 32 rows is **chunk-only**. A step of several Sessions is one step (the union of their rows, one tick per step); `Tick.hints` are ignored.
5. **Free count** per class: `slots − resident − loading − pinned`. Resident counts this tick's admissions and not its Host evictions; the tick's unadmitted transients count as free (they linger). Pinned, with `copies_feed_promotions` only: the swaps in flight from earlier ticks whose candidate is not resident in the mirror (MOE pins that copy, § 10.3); admitting such a candidate moves it from pinned to resident. **Room** in a class means free − 1 ≥ target.
6. **Reserve target**, per class at every tick: ema ← 0.5 · ema + 0.5 · (the class's entries in `Tick.transients`), target = clamp(⌈`reserve_gain` · ema⌉, `reserve_floor`, max(`reserve_floor`, ⌊`reserve_max` · slots⌋)).
7. **Tails** (gates on): each layer's `tail_keep` coldest Hot Experts (Hot: their Promotion's Result was done), by current heat, the lowest id on ties: `strata`'s victim rule, so the first tail is the layer's next victim. Recomputed at the tick against the Policy's previous set; the changes go out as `tail_set` and `tail_clear`, each in ascending (layer, expert), so the Host Cache's tail set always equals the Policy's tails. A tail may have no Host copy (its bit waits for one, § 10.3, Flags).
8. **Eviction order** per class: the non-tail duplicates (resident and Hot), hottest first, then the uniques (resident, not Hot), coldest first; ties to the lower (layer, expert) in both. Never evicted: a tail (after this tick's `tail_set` and `tail_clear`), a loading record (not resident), an expert admitted at this tick (`check` judges `host_evict` by the states before the apply), and, with `copies_feed_promotions`, the candidate of a swap in flight.
9. **Admission.** The candidates are the tick's transients that rule 4 marked, hottest first (ties: the lower (layer, expert)). Each in turn: (1) room: admitted; (2) else the class's first non-tail duplicate is Host-evicted and it is admitted; (3) else, with u the class's first unique, admitted, u Host-evicted, iff heat_t > `host_margin` · heat_u + `host_bonus`; else released. No cap per layer or per tick. So a unique is never evicted for a colder expert.
10. **Reserve evictions**, after the admissions: per class in class order, evict by rule 8 while free < target, until nothing is evictable. None at a chunk-only tick.
11. **Credit** (gates on): 0 at `initial()`; at each tick credit = min(4R, credit + `swap_io_budget` · `Tick.tokens`), R = the largest `Budgets.cards[0].slot_bytes`.
12. **Tail prefetch** (gates on), at most one per tick: over the tails without a copy (mirror none), in ascending layer and coldest first within a layer, the first that finds a place in its class is chosen: room; else, not at a chunk-only tick, the class's first non-tail duplicate; else its first unique u if heat_tail > `strata.margin` · heat_u + `strata.bonus` (the tail is valued as a unique, and the read is not free). The chosen tail is issued only if the credit holds its class's `slot_bytes`, which it deducts, its victim (if any) Host-evicted in the same Decisions; otherwise there is no prefetch at this tick. Ids continue after the fill's. A lingering tail is charged in full: the Policy cannot know its slot still holds it.
13. **Swaps** (gates on). Each layer's swap by `strata`'s rule, with G1 (`copies_feed_promotions` only) restricting the candidates: the hottest Cold CPU hit that is resident in the mirror after the tick's Host evictions (rules 9, 10 and 12) or among this tick's transients, not only the layer's hottest hit. **G3:** the victim must be resident in the mirror after the tick's Host evictions (rules 9, 10 and 12); an empty slot passes. **G2 backlog:** no swap at all while `Tick.io.queued[1]` > `swap_backlog_records` · R. The rest are served in descending gain heat_c − (heat_v · margin + bonus) (ties: the lower layer), stopping at `max_inflight` or at the first swap whose cost exceeds the credit: that tick's later swaps wait (strict gain order). **Cost:** the layer's Coded record (`cards[0].slot_bytes[l]`) without `copies_feed_promotions`, 0 with it, plus the Host record (its class's `slot_bytes`) of each member of the layer's tails after the swap (Hot − victim + candidate) that is not a tail now and has no copy (resident or loading). Only the first term is deducted: the tail prefetch pays the record when it is issued.
14. **Release:** the transients not admitted, in `Tick.transients` order. Nothing is freed early; a released transient lingers (§ 10.3, Reserve).

**`tiered`'s tick order:**
1. Results: Promotion ids to the Hot tier, Prefetch ids to the mirror;
2. decay;
3. credit;
4. per class, the EMA, then the target;
5. tails, with `tail_set` and `tail_clear`;
6. admissions;
7. reserve evictions;
8. tail prefetch;
9. swaps;
10. release.

`admit` is in candidate order, `host_evict` in decision order (the admissions' victims, the reserve's, the tail prefetch's). *Why this order:* the swaps see the mirror after the tick's Host decisions, so G1 and G3 judge the copies that remain, and the prefetch's place is counted as the Host Cache counts it (apply order: admit, host_evict, release, prefetches). The tail prefetch goes before the swaps because G3 blocks a layer until its tail has a copy. *Settled by the user (POLICY-TIERED/CORE `plan.md` decisions 1-3):* a swap the credit cannot pay stops the tick's swaps; the tail prefetch pays for the new tail's Host record when it is issued; tail prefetches go before the swaps. *A known interaction:* with MXFP4, a swap from a transient released at the same tick pins its slot after the tail prefetch counted it free; the Host Cache may then refuse that prefetch, and its cancelled Result frees the tail for a retry at a later tick.

### 10.3 Host Cache

`ttiom::HostCache` (HOST-CACHE), `include/ttiom/hostcache/host_cache.hpp` and `src/hostcache/`: one per host, whatever the number of cards (§ 8.3).

```cpp
namespace ttiom {
struct HostCacheConfig {
    std::uint16_t layers = 0, experts = 0;  // Budgets: records, record_class and the heat copy are layers × experts
    bool lock = true;                 // memory.lock_host_variants: mlock2 the region
    std::vector<int> fill_cpus{};     // the fill thread's CPUs: reader.cpus, the service CPUs (§ 2); empty: unpinned
    // On the Step Thread, inside commit(), apply() or start_fill(); codes: host_load_failed ("layer L expert E:
    // failed|cancelled", or "…: failed (<the Reader's refusal>)" from apply, or from commit for a fill load),
    // fill_cpus_ignored.
    std::function<void(std::string_view code, std::string_view message)> warn{};
};

struct HostSlot {                     // data = the class's base + index · slot_bytes
    std::uint8_t cls;
    std::uint32_t index;
    std::byte* data;
    bool operator==(const HostSlot&) const = default;
};

class HostReads {                     // the reads it submits: reader::Reader's (an owned adapter), or a test's fake
public:
    virtual ~HostReads() = default;
    virtual reader::Ticket submit(reader::ReadRequest) = 0;
    virtual void raise(reader::Ticket, reader::Priority) = 0;
    virtual bool cancel(reader::Ticket) = 0;
    virtual int lanes(reader::Pack) const = 0;
};

struct HostCacheLoadReport {          // HOST-FILL: the fill's end, event host_cache_loaded
    double ms;
    std::uint32_t experts, failed;
    std::uint64_t bytes;
};

class HostCache {
public:
    enum class State : std::uint8_t { free, loading, transient, resident };
    enum Flag : std::uint8_t { duplicate = 1, tail = 2, pinned = 4 };

    // records: each (layer, expert)'s range in the Host Form's pack, layer-major (HostForm::locate). Maps the region,
    // locks it with cfg.lock, and faults in the reserve slots. Throws std::runtime_error ("host_cache: …") when it cannot.
    HostCache(const placement::HostBudget&, std::span<const FileRange> records, reader::Reader&,
              const HostCacheConfig&);
    HostCache(const placement::HostBudget&, std::span<const FileRange> records, HostReads&,  // tests, fakes
              const HostCacheConfig&);
    ~HostCache();  // cancels its demand and prefetch reads, waits until each one's done has run, unmaps

    // Step Thread only.
    std::optional<HostSlot> find(int layer, int expert) const;  // resident, transient, lingering or loading
    State state(const HostSlot&) const;
    std::uint8_t flags(const HostSlot&) const;
    bool failed(const HostSlot&) const;                         // its last read ended failed or cancelled
    void touch(const HostSlot&);                                // a lingering transient the split found: a transient
                                                                // of this step again, out of the lingering FIFO
    std::optional<HostSlot> lease(int layer, int expert);       // a reserve slot in reuse order; mapped, transient,
                                                                // its mark cleared, its read not yet submitted;
                                                                // nullopt: none left
    void demand(const HostSlot&);                               // submits its read at demand priority, or raises the
                                                                // read in flight into it (a join)
    reader::ReadRequest wave_read(const HostSlot&, int layer, int expert) const;  // a later wave's read (§ 10.6);
                                                                // clears the mark
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last);  // after every layer's wait:
                                                                // remap to the last wave's expert; marks the step's
                                                                // transients computed
    std::optional<HostSlot> stream_slot(std::uint8_t cls);      // a chunk step's (§ 10.7): lease's slot, unmapped,
                                                                // in no list; nullopt: none left
    void stream_head(const HostSlot&);                          // a chunk step's chain head when stream_slot gives
                                                                // none: a touched lingering transient becomes a
                                                                // stream slot, bytes and mark kept (§ 10.7)
    void end_stream(std::span<const HostSlot> slots);           // after the layer's wait: free, unmapped, to the
                                                                // back of the freed FIFO
    void set_hot(int layer, int expert, bool hot);              // after ExpertCache::commit: the duplicate flag
    struct Digest { std::uint32_t count; std::uint64_t hash; };
    Digest resident_digest() const;                             // the resident map entries (debug diag host_residents)
    std::vector<placement::Result> commit();                    // landed fill and prefetch loads become resident;
                                                                // failed or cancelled ones free
    std::span<const placement::ExpertRef> transients() const;  // in reuse order
    void check(const placement::Decisions&) const;              // § 10.2's contract; throws std::invalid_argument
    void apply(const placement::Decisions&);                    // tail_set, tail_clear, admit, host_evict, release,
                                                                // then the prefetches to the reader, then the cancels
    void set_heat(std::span<const float> heat);                 // copied; empty: the copy stays as it is
    void start_fill(std::span<const placement::Prefetch> host_loads,  // once, before any lease: maps every load to
                    std::function<void(const HostCacheLoadReport&)> done);  // a slot, loading; the fill thread
                                                                // submits their reads; done runs on it, once
    void wait_fill();                                           // until done returned, then commits; Reproducible
                                                                // Mode, ttiom-eval's runners
    void pin(const HostSlot&);                                  // an upload reads it outside the step; not a
                                                                // never-used slot
    void unpin(const HostSlot&);

    // Any thread.
    const std::atomic<bool>& landed(const HostSlot&) const;    // set with release order by every completion,
                                                                // done, failed or cancelled

    // The map, states, heat copy, FIFOs and reuse lists at their bounds: 906,869 B at 40 × 384 and 15,377 slots.
    static std::uint64_t metadata_bytes(std::uint32_t layers, std::uint32_t experts, std::uint32_t slots);
};
}  // namespace ttiom
```

**States and flags.** The map (layer, expert) → slot, the free slots and every state change are the Step Thread's, and change only where no CPU job reads the slots concerned: at startup (`start_fill`), at `begin` (`commit`), in `route` before the layer's job starts (`touch`, leases, stream slots), in `cold` after the layer's wait (`end_waves`, `end_stream`), and at the tick (`apply`, its prefetches and cancels). The fill thread only submits reads into slots `start_fill` gave it, reader threads only set a slot's landed mark, and CPU jobs read the marks, so a job always sees a stable map, as the Expert Cache's residency within a step (§ 5.3). **Landed marks:** every read into a slot clears the slot's mark before it is submitted (`lease`, a stream slot's take, a prefetch, `start_fill` on the Step Thread; the job for a wave read, § 10.6), and its completion sets it.

| State | Holds | Enters it | Leaves it |
|---|---|---|---|
| free | nothing; or, while still mapped, a **lingering transient**, which `find` returns until the slot is reused | startup; `release` (unmapped if its read was never submitted); `host_evict`; at `commit`, a failed or cancelled read | `touch` → transient, mapped as it was; `lease`, a stream slot, a prefetch or `start_fill`, each dropping a lingering map entry (a lingering expert's own prefetch keeps it) |
| loading | a fill or prefetch read into it; mapped; a demand for it joins the read | a prefetch (of a lingering expert: its own slot, no read); `start_fill`, which takes never-used slots from max(floor, the never-used cursor) up, so the reserve and the never-used slots below them stay first in reuse order | `commit` once it has landed → resident; at `commit` after a failed or cancelled read → free, with its `Result` |
| transient | a demand read's record (landed once its mark is set), or a lingering transient taken back by `touch`; mapped. Or, unmapped and in no list, a chunk step's stream slot (§ 10.7) | `lease`; `touch`; `stream_slot`, or `stream_head` of a touched one | `admit` → resident; `release` → free (lingering); reuse by a later wave or stream slot of its step, once its expert's last down block is done; a stream slot: `end_stream` → free, unmapped, at the back of the freed FIFO |
| resident | a Host Variant the Policy keeps | `commit`, `admit` | `host_evict` → free |

| Flag | Set and cleared by | Meaning |
|---|---|---|
| duplicate | `set_hot`, which MOE calls for each expert that entered or left the Expert Cache at a commit | the expert is also Hot; reclaimed first, except a tail (POLICY-TIERED) |
| tail | `apply`, from `Decisions.tail_set` and `tail_clear`, per expert | a layer's tail duplicate (the copy of its next victim); never Host-evicted. `tiered` sets them only while its gates are on: each layer's `placement.tiered.tail_keep` coldest Hot Experts (§ 10.2, `tiered`, rule 7); `static` and `strata` set none. The Host Cache keeps one tail bit per (layer, expert), and a slot's flag is its expert's bit, so an entry for an expert without a Host copy is allowed and takes effect when a prefetch, the fill or an admission gives it one; setting a set bit or clearing a clear one changes nothing |
| pinned | `pin` and `unpin` | an upload reads it (§ 5.3): its bytes stay until `unpin`, so it is never leased, taken as a stream slot, reused by a wave or read into. A Host eviction or release of it flips its state and map entry as for any slot; the slot counts as a free reserve slot only from `unpin` |

`check` refuses (§ 10.2, Contract additions) a Host eviction of a loading or tail expert. Pins are not a condition of the contract, and the Policy can derive them: MOE pins exactly the resident, transient or lingering Host copy, landed and not already pinned, of each expert promoted while `copies_feed_promotions` holds, from that tick to the commit that returns the Promotion's Result (§ 5.3, decision 15), so a `tiered` decision that Host-evicts such a copy, even in the tick that promotes it, is legal and only takes the slot out of the reserve until `unpin`.

**Reserve.** Per class, the free slots (lingering ones included) that demand reads and stream slots take. Its floor is reader lanes (`Reader::lanes` of the Host Form's pack, the pools' depth after the Engram-drive cap, § 10.4) + CPU workers (`HostClass::reserve_floor`); its target lies between the floor and max(floor, ⌊`placement.tiered.reserve_max` · the class's slots⌋), set by `tiered`'s miss EMA of the class's transients (`reserve_gain`; § 10.2, `tiered`, rule 6), and `tiered` keeps it at the tick: it admits only into room above the target or in exchange for an eviction, then evicts duplicates, then uniques, until free reaches the target (rules 9-10), never at a tick after chunk steps only. A class never has fewer free slots than its floor after a tick (a property test of POLICY-TIERED). **Reuse order** (`lease`, stream slots): never-used free slots in index order; then lingering transients, oldest release first; then, inside one step under waves, the step's computed transients (their expert's last down block done), coldest first by the heat copy (decision 3). `lease` skips pinned and loading slots and the step's transients not yet computed, among them the lingering transients the split took back by `touch` (§ 10.6), so no read lands in a slot a job is computing from; a class that leases nothing reuses those touched slots through waves, after their expert's last down block (§ 10.6 step 5.3). A lingering transient that a pick finds is thus a RAM hit that enters `Tick.transients` again, and the Policy can admit it then (the "free second chance", `research/policy-combination.md` § 2). Under `tiered`, the fill, admissions, evictions and tail prefetches of § 10.2, `tiered`; its published heat is the Hot tier's. Under `static` and `strata`, the Policy decides: the fill in profile rank (over every expert for `strata`, over the experts that are not Hot for `static`), no admission, every transient released at the tick, and the reserve at its floor. The reuse order follows their published heat: `static`'s is the scaled profile, `strata`'s its own.

**At the tick** `HostCache::check` runs first, before MOE's pins and `ExpertCache::apply`, and `HostCache::apply` right after `ExpertCache::apply`, its prefetches and cancels going to the reader after it; at `MoeStep::begin` `HostCache::commit` follows `ExpertCache::commit` (§ 10.2, Tick order).

**Decided by HOST-CACHE.** *Reuse order, tier 1:* the never-used slots in index order, then the free slots without a map entry (Host-evicted, failed, cancelled) in the order they were freed. *Prefetch:* only while its class keeps at least `reserve_floor` unpinned free slots after it; a lingering expert whose last read ended `done` takes its own slot back as loading, no read, and commits resident with 0 bytes; any other unmapped expert takes the first slot of tiers 1–2, mapped and loading, read at prefetch priority; otherwise (resident, transient, loading, or no slot above the floor) a cancelled `Result` at the next `commit`, nothing changed. *Cancel* of a pending load's Prefetch id: `cancel` of its read, the map entry dropped at once (Offline), the slot loading until the read completes, then free with a cancelled `Result` at the next `commit`; ids it does not own are ignored. *Failed reads:* every completion sets the landed mark, whatever its status, so no job waits forever; at `commit` a failed load is freed with a failed `Result` and `host_load_failed`, and a failed demand or wave read gives `host_load_failed` and, if its slot still maps that expert, frees and unmaps it, with no `Result`; what a step does with a failed demand read is OFFLINE-MISS's. *`end_waves`* runs after every layer's wait, also with no waves: it is what makes the step's transients computed (tier 3); it validates every entry before it remaps any. *Never-read transients:* a `release` of a transient whose read was never submitted (no demand, no wave) frees it unmapped, so `touch` never takes back a slot without bytes. *Refused submits:* the constructor refuses every record the Reader would (no pack, offset off 4 KiB, empty, larger than its slot); a prefetch whose submit the Reader still refuses (a range past the pack's end) fails at once inside `apply`: slot free, `host_load_failed`, a failed `Result` at the next `commit`, and `apply` goes on. *`pin`* refuses a never-used slot, which holds no bytes, so tier 1's never-used cursor needs no pinned check. *`check`* also refuses a layer or expert out of range and a Prefetch id that repeats or equals a pending load's.

**Fill.** `start_fill` takes `Placement.host_loads`, the Policy's rank in bands of 256 read in file order inside a band (`research/policy-combination.md` § 2, Fill). The Policy gives the loads in rank order, since it has no record offsets, and MOE's `fill_order` sorts each band by the Host Form's record offsets, keeping each load's id. It runs on the Step Thread at startup, once and before any `lease`, and assigns every load, in the loads' order, the first never-used slot of its class at or above the reserve floor, mapped, loading, its mark cleared; a load whose class has no such slot left, whose expert is already mapped or that repeats an expert is not assigned and gets a cancelled `Result` at the first `commit`. Then it starts the fill thread (§ 2), pinned to `HostCacheConfig::fill_cpus` before its first submit (a failed pin warns `fill_cpus_ignored` from `start_fill`, and it runs unpinned), and returns. So the fill and `lease` never take slots from one free list at the same time, and a demand for an expert the fill has not read yet finds it loading and joins. The fill thread submits the assigned reads in order at prefetch priority (byte class `fill`), with at most the reader's lanes of its own in flight; it waits for a free lane before it claims the next slot, so a claimed slot never waits unsubmitted. **The claim:** one atomic byte per slot beside its landed mark, whose owner bits (unclaimed, fill, demand, cancelled) are set once, by the first compare-exchange from unclaimed, which owns the slot's read: the fill thread before it submits; `demand`, which submits an unsubmitted fill read itself at demand priority (byte class `demand`) and raises a fill-owned one to demand priority; and a `cancel` of the load's Prefetch id, which settles an unsubmitted load at once (nothing submitted, a cancelled `Result` at the next `commit`) or cancels the read, whoever submitted it, the map entry going at once either way. So every read is submitted once. **The submit window:** `demand` and `cancel` never wait for the fill thread. One that finds the read fill-owned but its submit not yet returned leaves a request bit (raise, cancel) on the claim, which the fill thread carries out right after `submit` returns, when it publishes that bit; each request is carried out once, and a repeated `demand` raises nothing more. A fill read can complete before its submit returns, so `commit` acts on its completion only once that bit is published. A slot stays loading until a `commit` after it landed makes it resident and returns its `Result`; a failed or cancelled one becomes free at that `commit` (a failed one with `host_load_failed`). An expert not loaded yet is Offline. **The end:** when every assigned load has completed or was settled, the fill thread faults in the slots no load filled with `madvise(MADV_POPULATE_WRITE)`: those `start_fill` assigned nothing and those whose load did not end done, a set it reads from the claims (a done completion marks its slot's), not from Step Thread state; a present page stays as it is, so it is safe beside a read into the same slot, and an error is ignored (those pages fault in on first use). Then it calls `done` once with {`ms` from `start_fill`, `experts` done, `failed` failed or cancelled, `bytes` of the done ones, demand-submitted included}, and the engine writes `host_cache_loaded` once, as `cache_loaded`. `wait_fill()` blocks until `done` has returned, then commits like `commit()`, whose `Results` come with the next `commit()`; Reproducible Mode calls it before `ready`, as it waits for the Expert Cache's initial load (§ 5.3). **Destructor** during the fill: it claims every unclaimed fill slot as cancelled, cancels the fill's reads, waits for them, skips the populate and lets the fill thread run `done` if it has not run (the unfinished loads counted failed); a read the fill thread is submitting at that moment is submitted, then cancelled.

**Size classes.** A class per distinct record size of the run's Host Form; a slot is the record rounded up to 4 KiB (`docs/formats.md` § Host Pack, § Coded Pack). Slot counts at a 160 GiB cap (171,798,691,840 B, the default while RLIMIT_MEMLOCK is 160 GiB, 1 Session, no Prefill Sweep, § 10.8, column A; floor 17 = the reader lanes of the default Model Directory on `/v/data1`'s 660p, 1, its calibrated depth 1, which the cap for `engram.gguf` on the same drive (depth − 1, at least 1) keeps (§ 10.4), + 16 workers): with IQ2_XS every record is resident and each class adds its floor; with MXFP4 one class holds what fits.

| Host Form | Class | Slot bytes | 4 KiB pages | Record bytes | Layers | Slots at 160 GiB |
|---|---|---|---|---|---|---|
| MXFP4 | 0 | 18,800,640 | 4,590 | 18,800,640 (a Coded Pack expert region, while that is the MXFP4 source form, § 10.5) | all 40 | 8,853 (8,836 + 17) |
| IQ2_XS | 0 | 9,125,888 | 2,228 | 9,123,840 | 16 | 6,161 (6,144 + 17) |
| IQ2_XS | 1 | 9,494,528 | 2,318 | 9,492,480 | 6 | 2,321 |
| IQ2_XS | 2 | 9,863,168 | 2,408 | 9,861,120 | 8 | 3,089 |
| IQ2_XS | 3 | 10,231,808 | 2,498 | 10,229,760 | 4 | 1,553 |
| IQ2_XS | 4 | 10,600,448 | 2,588 | 10,598,400 | 3 | 1,169 |
| IQ2_XS | 5 | 10,969,088 | 2,678 | 10,967,040 | 1 | 401 |
| IQ2_XS | 6 | 11,337,728 | 2,768 | 11,335,680 | 2 | 785 |

With IQ2_XS at this cap the region is 150,309,363,712 B of the Host Cache entry's 166,449,840,128 B (§ 10.8): the rest is left unallocated, since nothing is Offline.

**Decision 6: `ttiom::HostCache`, one object per host, beside `ExpertCache` in the tick.** Its interface is above: lease from the reserve, `touch` for a lingering hit, landed marks, `check` and `apply` at the tick as state flips only, pin and unpin, the fill with its slots assigned by `start_fill`, and the tick and begin order of § 10.2. *Why:* it carries out the Policy's Host Cache decisions as `ExpertCache` does the Expert Cache's, and its map changes only on the Step Thread, at the five places listed under States and flags, none while a CPU job reads the slots concerned. *Rejected:* the Host Cache inside `ExpertCache` (that one is per card, the Host Cache per host); a thread-safe map (only the Step Thread changes it); `apply` taking prefetch slots in the reader's thread (the map would change off the Step Thread); the fill thread taking free slots as it goes (it would race `lease` for the free slots and the floors); a lingering hit left free (a lease in the same `route` could read into the slot its job computes from, and the Policy could never admit it).

**Decision 7: one region, 4 KiB pages, locked on fault, faulted in before the demand path needs it.** Slot bytes are the record rounded up to 4 KiB (table above). One anonymous private `mmap` holds every class, classes contiguous in class order, slot i of a class at its base + i · slot_bytes. With `memory.lock_host_variants` true (the default) it is locked by `mlock2(MLOCK_ONFAULT)`. `MoeStep::prepare` faults in the reserve slots before `ready`; the fill's O_DIRECT reads fault in the slots they fill, and the fill thread the slots the fill never reaches, after the fill. So no page fault falls on the demand path and nothing delays `ready`. The region is mapped in `MoeStep::prepare`, after `LayerStack::open`'s dense upload has freed its transient (`RSS-BASELINE/findings.md` § Startup peak), so the ledger needs no transient term (§ 10.8). **Failure:** with the lock on, a failed `mmap` or `mlock2` is `startup_failed` at step `host_cache` (inside the device backend's `layer_stack` step, so the message reads `layer_stack: host_cache: …`), naming the region's bytes and `RLIMIT_MEMLOCK`; the default cap is never above that limit (§ 10.8), so this means an explicit cap above it. With the lock off, nothing is locked. *Why 4 KiB pages:* the CPU kernels' rates were measured on them, and hugepages are built only on a measured gain of at least 5 % (`research/architecture-consult.md` § B.8). *Rejected:* `MAP_POPULATE` and `mlock` at startup (≈ 166 GB zeroed before `ready` at the default cap: ≈ 9–18 s at the 9–19 GB/s that `research/architecture-consult.md` § B.8's page-zeroing cost of 1–2 ms per 18.8 MB implies, an estimate); one mapping per class (eight mappings for nothing); the lock-failure warning of v1's lock thread (HOST-TIER § Host Forms), since running unlocked past an explicit cap would page the Host Cache out under the cap the run asked for.

### 10.4 Reader and Replicas

`ttiom::reader::Reader` (READER), `include/ttiom/reader/reader.hpp` and `src/reader/`: every O_DIRECT expert read of the engine, the Promotions', the fill's, the prefetches' and the demand reads', goes through one object per host.

```cpp
namespace ttiom::reader {
enum class Priority : std::uint8_t { demand, cache, promotion, prefetch };      // served in this order
enum class ByteClass : std::uint8_t { demand, promotion, prefetch, fill, cache };  // fill at prefetch, cache at cache
enum class Pack : std::uint32_t { coded, host };  // FileRange::file: resolved to the pack's copies
using Ticket = std::uint64_t;

struct ReadResult {
    Ticket ticket;
    enum class Status : std::uint8_t { done, failed, cancelled } status;
    std::uint64_t bytes;
    double queue_ms, read_ms;         // submit to the first part's start; that start to the last part's end
    bool during_upload = false;       // some card's upload count was > 0 at its submit (SHARED-LINK)
};
struct ReadRequest {
    FileRange range;                  // offset and size 4 KiB-aligned (the size rounded up)
    std::span<std::byte> dst;         // 4 KiB-aligned, range.size bytes: a Host Cache slot or CACHE's staging
    Priority priority;
    ByteClass cls;
    std::function<void(const ReadResult&)> done;  // on a pool thread, once, with no part in flight; must not block
};
struct ReaderConfig {                 // the reader.* keys, parsed by READER (§ 10.9)
    std::vector<int> cpus;                               // reader.cpus
    std::vector<std::pair<std::string, int>> depth;      // reader.depth: per whole disk name; empty: calibrated
    std::uint64_t part_bytes = 4 << 20;                  // reader.part_kib × 1024
    int engram_drive_depth = 0;                          // reader.engram_drive_depth; 0: "auto"
    std::vector<std::filesystem::path> replica_dirs;     // reader.replica_dirs (REPLICAS)
    bool round_robin = false;                            // reader.replica_choice
    std::vector<int> cards;                              // card index c's device.id, ≤ 32 (ENGINE: {device.id})
    std::function<void(std::string_view code, std::string_view message)> warn{};  // reader_cpus_ignored, reader_uncalibrated
};
struct PartRead { Ticket ticket; Pack pack; int drive; const io::DirectReader& file /* the copy on this drive */; std::uint64_t offset; std::span<std::byte> dst; };
struct ReaderFiles {                  // Replicas::files() gives it; host tests and CACHE's device tests too
    std::vector<std::filesystem::path> coded, host;  // each pack's copies, [0] the Model Directory's; host empty: no Host Pack
    std::filesystem::path engram;                    // engram.gguf; empty: no Engram cap
    std::filesystem::path sysfs = "/sys";            // a fake tree in tests
    std::function<void(const PartRead&)> part_io{};  // test seam: a part's I/O on its pool thread; empty: file.read
    std::function<double()> now{};                   // test seam: monotonic seconds; empty: steady_clock
    std::function<std::string(const std::filesystem::path&)> disk_of{};  // test seam: a file's whole disk, its sysfs
                                                     // directory <sysfs>/block/<name>; empty: by st_dev
};
struct ReaderStats {                  // for OFFLINE-MISS's and REPLICAS's reports
    std::array<std::uint64_t, 5> bytes{};                   // completed parts' bytes per ByteClass
    std::vector<std::array<std::uint64_t, 4>> drive_bytes;  // the same per drive
    std::vector<double> drive_rate_bps;                     // each drive's rate (calibrated seed, then measured)
    std::uint64_t demand_reads = 0;                         // demand reads ended done
    double demand_ms_sum = 0, demand_ms_max = 0;            // their latencies, submit to done
};

class Reader {
public:
    // Opens each drive's first copy of each pack, groups them in one pool per whole disk, reads the calibration and
    // starts the pools. Throws std::runtime_error.
    Reader(const ModelDir&, const ReaderConfig&);    // Replicas::open(dir, cfg.replica_dirs).files(), then delegates
    Reader(const ReaderFiles&, const ReaderConfig&);
    ~Reader();                        // cancels the unstarted parts, waits for the started ones

    // Any thread.
    Ticket submit(ReadRequest);
    Ticket submit(CacheRead);  // a Prompt Cache object file in cache_dirs[dir]: parts on that dir's drive
    void raise(Ticket, Priority);     // a join: the read's unstarted parts move up to the priority
    bool cancel(Ticket);              // drops its unstarted parts; true if a part had started (done still runs)
    void uploading(int card, bool on);  // non-blocking: card's upload count ±1 (CACHE's I/O thread, via ENGINE)
    placement::IoSnapshot snapshot() const;               // for Tick.io
    std::span<const placement::Drive> drives() const;     // for Budgets.drives: the drives holding a pack
    int lanes(Pack) const;            // "reader lanes": Σ pool depth (after the Engram-drive cap) over the
                                      // drives holding a copy of the pack
    const std::string& disk(int drive) const;  // the whole-disk name (nvme0n1)
    const std::string& model(int drive) const;    // sysfs device/model; "" without
    double calibrated_rate_bps(int drive) const;  // 0 without calibration
    bool holds(int drive, Pack) const;
    int engram_drive() const;         // -1: none
    ReaderStats stats() const;
    double record_latency_ms(int drive, std::uint64_t bytes) const;  // the calibrated single-record latency
};

struct Copy { Pack pack; std::filesystem::path path /* as listed */; std::string disk; };
class Replicas {                      // REPLICAS (include/ttiom/reader/replicas.hpp): the Replica check and the copies
public:
    // Decision 10's check over each directory in order; throws std::runtime_error("replica <file or dir>: <why>").
    static Replicas open(const ModelDir&, std::span<const std::filesystem::path> dirs,
                         const std::filesystem::path& sysfs = "/sys",
                         std::function<std::string(const std::filesystem::path&)> disk_of = {});
    std::span<const Copy> copies(Pack) const;  // the used ones, one per whole disk: the Model Directory's first
    ReaderFiles files() const;
};
namespace detail {                    // src/reader/choice.hpp: the choice of copy, pure
struct Candidate { bool holds, avoid; std::array<std::uint64_t, 3> queued; double rate_bps; };  // one per drive
int choose(std::span<const Candidate>, bool round_robin, Priority, std::uint64_t bytes, std::uint64_t& rr);
}
}  // namespace ttiom::reader
```

- **Pools.** One pread pool per drive, with as many threads as its queue depth: the calibrated depth (1 for `/v/data1`'s 660p, `docs/PERF.md` § Reader calibration; 8 for the SN3000 by `research/ssd-throughput.md`), a `reader.depth` override, or 2 without a calibration. Every pool thread runs on `reader.cpus`, the service CPUs (§ 2).
- **Priorities.** Each drive keeps one FIFO per priority; a free thread takes the head of the highest non-empty one. Demand reads go whole (one read per record, or split, below). Promotion, prefetch and fill reads go in parts of at most `reader.part_kib` (4,096 KiB, whole 4 KiB pages; a Promotion's parts are cut at whole 69,632 B staging units, 60 of them = 4,177,920 B, § 5.3), and a part starts on a drive only while no demand read is queued for that drive. A demand read thus waits at most for the parts already started there. Priority `cache` (SSD-READS), between demand and Promotion, reads the Prompt Cache's SSD Tier files (`CacheRead`: a file the caller opened in `ReaderConfig::cache_dirs[dir]`, a 4 KiB-aligned offset and destination of any size, parts of `reader.part_kib` on that dir's drive with no choice of copy, the last part possibly short). A cache dir on a disk with no pack copy gets a pool of its own after the pack drives (its calibration entry's depth, else `reader.depth`'s, else 2, no `reader_uncalibrated`); `drives()`, `snapshot().drive_rate_bps` and `snapshot().queued` leave cache-only drives and cache bytes out, since the Policy plans expert reads only (`all_drives()` lists every drive). Queued cache bytes count ahead of Promotion and prefetch parts in the choice of copy.
- **Join.** `raise` moves a read in flight to a higher priority: a demand read for an expert whose prefetch or fill is in flight raises that read instead of reading again (`HostCache::demand`), so no expert is read twice for one miss.
- **Cancel.** `cancel` drops a read's unstarted parts; its started parts finish into their destination, and `done` reports `cancelled`.
- **Engram's drive.** On the drive that holds `engram.gguf` the pool's depth is `reader.engram_drive_depth`, by default the calibrated depth − 1 (at least 1), so Engram's buffered reads keep a lane (`spec.md` § Reader and Replicas).
- **Replicas** (REPLICAS): `reader.replica_dirs` lists directories holding copies of `coded-pack.gguf`, `host-pack.gguf` or both. `Replicas::open` checks them (decision 10) and keeps one copy per whole disk, the Model Directory's first: a copy on a disk that already has one is checked, then left out. At `submit` each read, or each part, is placed one by one on the drive holding a copy whose expected completion time is lowest, (its unstarted bytes at the read's priority or higher + the read's bytes) ÷ the drive's rate (the calibrated seed, then the measured mean; an unrated drive takes the mean of the rated ones, or 1 when none is), ties to the lower drive index; each placed part counts in its drive's queued bytes before the next is placed. `reader.replica_choice` `round_robin` cycles the holding drives instead, one counter per pack, for comparison. `detail::choose` skips avoided drives while a holder that is not avoided remains, but the reader marks none: avoiding shared-link drives during uploads was measured, not adopted (decision 10), so the flag is reported only. A part stays on its drive: a ticket keeps the set of drives holding its parts, which `raise` (in place, never choosing again), `cancel`, a failed part and the destructor walk. Split demand reads (a demand read cut into parts of at least 4 MiB on distinct copies, sized by rate) were measured, not adopted (DEMAND-SPLIT, 2026-11-23): over IQ2_XS at 64 GiB with the Host Pack on nvme0n1 and nvme1n1, the decode `demand_ms_p50` rose from Ā 3.19 ms (whole reads) to B̄ 5.84 ms (split in 2), B̄ ÷ Ā 1.83 against the gate's ≤ 0.85, because the 4 MiB floor puts 44 % of the demand bytes on the 3.4× slower drive (`docs/PERF.md` § Replicas). The code is on branch `canceled/replicas-split-demand`.
- **Shared link** (SHARED-LINK, decision 10): `Drive::card_links` is computed once at construction. CACHE calls `ExpertCacheConfig::upload(true)` on its I/O thread before a job's first write call (Promotions from the SSD or a Host copy, and initial loads) and `upload(false)` once the job ends (after `ready` for a done job; the destructor ends the jobs in flight); ENGINE connects it to `uploading(0, on)`. The reader keeps a count per card, not a flag, since the one I/O thread interleaves jobs' parts. `ReadResult::during_upload` records, at `submit`, whether any card's count was > 0, and MOE's demand reads with it feed the breakdown's `demand_ms_p50_uploading` (`docs/engine.md`).
- **Calibration** (decision 9) gives each drive its depth, rate and single-record latencies: the constructor reads `.ttiom-reader-calibration.json` beside each pack copy and matches its entries by the drive's sysfs model and serial (`docs/engine.md` § Reader calibration); `reader_uncalibrated` names the drives without one.
- **Promotions** (decision 8) and the **fill** (§ 10.3) read through it like the demand path.
- **Byte counters** per class (`ByteClass`) and per drive, and the demand-read latencies, feed OFFLINE-MISS's counters (`plan.md` decision 10). `stats()` counts the bytes of every completed part, also of a cancelled or failed read; the demand count and latencies only of demand reads that ended `done`.
- **Measured rate** (`snapshot().drive_rate_bps`, per drive): at each completed part, sample = its bytes ÷ (its end − max(its start, the drive's previous part end)), mixed into the mean with weight 1 − e^(−Δt / 1 s), Δt that interval; the mean starts at the calibrated rate, or, on an uncalibrated drive, at the first sample (0 before it). At depth 1 it is bytes ÷ service time, at depth d about the drive's aggregate rate. The span points at a buffer the next `snapshot()` refreshes, so one thread (the tick) calls it.
- **`done`** runs once per ticket, on a pool thread, only when none of its parts is in flight, also for `failed` (after the failing part, once its started siblings end) and `cancelled` (a read cancelled before any start is settled by a free thread of its drive), so `dst` is free when the caller learns the outcome. `bytes` counts the completed parts; `queue_ms` and `read_ms` are 0 when no part started. `raise` and `cancel` on an unknown or finished ticket do nothing (`cancel` returns false).
- **Pinning.** Every pool thread is pinned to `reader.cpus` by the constructor; a list that cannot be set gives one `reader_cpus_ignored` per Reader, and the threads run unpinned.

**Decision 8: one reader for every expert read, which `cache::ExpertReader` uses.** `cache::ExpertReader` (`include/ttiom/cache/slot_writer.hpp`) stays CACHE's test seam; its default implementation (`make_reader_expert_reader`) submits a Promotion's parts at Promotion priority into CACHE's staging buffers, and CACHE waits for each. CACHE has one thread, which submits part i + 1 while it writes part i through CQ1 under the write gate (§§ 2, 5.3); the reader thread per I/O lane and `cache.io_threads` are gone (§ 10.9). In IQ2_XS mode a Promotion still goes Coded Pack → staging → CQ1, unchanged on the device side. *Why:* the priorities, the join, the Engram cap and the Replica choice hold only if one queue per drive sees every read. *Rejected:* io_uring (excluded by the Epic: the pread pool reaches the drives' rates at 0.017 CPU-s per GB); a second reader for the Promotions (two queues on one drive cannot honour demand > Promotion).

**Decision 9: drives are whole disks, calibrated by a command.** Two files share a pool iff they are on one whole disk: `st_dev` → `/sys/dev/block/MAJ:MIN` → its parent disk for a partition. **Calibration** is a command, never part of startup (HOST-TIER § Reader and Replicas): `ttiom --calibrate-reader` (READER-CALIBRATION), over the drives that hold the Model Directory's packs and those of `reader.replica_dirs`. Per drive it sweeps queue depths 1, 2, 4, 8 and 16 with random 4 KiB-aligned reads of 18,800,640 B and of the smallest and largest Host Pack slot (9,125,888 and 11,337,728 B), and stores the depth (the shallowest within 90 % of the peak at 18,800,640 B), the rate at that depth, and the queue-depth-1 p50 latency per size in `.ttiom-reader-calibration.json` in each directory that holds a pack, keyed by the drive's model and serial (sysfs). Without an entry for a drive the engine uses depth 2 and writes one warning `reader_uncalibrated`. **Measured rate:** an exponentially weighted mean of bytes ÷ service time over the completed parts, seeded with the calibrated rate, so it follows the SN3000's thermal throttling. **The calibrated single-record latency** (`acceptance.md` § Decode read efficiency) is the queue-depth-1 p50 latency of one record of the run's Host Form on that drive, linear between the calibrated sizes. *Why a command:* a sweep takes minutes and heats the SN3000, and the drives change rarely. *Rejected:* calibrating at every start (it would delay `ready` and disturb the fill); constant rates (the Epic measures each drive).

**Decision 10: a Replica is checked like the quick check, and a shared link is found in sysfs.** Each file of a Replica directory that the reader uses must equal the Model Directory's manifest entry in size and header checksum (bytes [0, D)): the quick check's steps 2 and 3 for that file, generic over `covers: header` entries, so REPLICAS needs no Host Pack parser. A Replica may hold any subset of `coded-pack.gguf` and `host-pack.gguf`; other files there are ignored, and the ISTA shards are never needed. A mismatch is `startup_failed` at step `reader` (ENGINE's startup step for the reader, before the device opens), naming the file. **Shared link:** bit c of `Drive::card_links` is set iff the drive's PCI device, `canonical(<sysfs>/block/<disk>/device)`, and card c's, `canonical(<sysfs>/class/tenstorrent/tenstorrent!<cards[c]>/device)`, have the same root complex (the first `pci<dddd>:<bb>` path component) and the same first PCI function below it. Here that function is the chipset's `00:02.1`, which only nvme2n1 (`/v/data2`'s 660p) shares with card 0 (`research/ssd-throughput.md` § Topology); a path that does not resolve sets no bit, and no key overrides it. The flag is reported only. Avoiding the flagged drives while their card uploads was measured, not adopted (SHARED-LINK, 2026-11-23): over MXFP4 at 64 GiB with three Coded Pack copies, one A-B-B-A round (the quieter of two, both loaded) gave an upload rate of Ā 4.208 → B̄ 3.843 GB/s (B̄ ÷ Ā 0.913, needed ≥ 1.05) and a decode `demand_ms_p50_uploading` of Ā 9.935 → B̄ 10.045 ms (1.011, needed ≤ 0.95); the other round agreed (0.924, 1.033). The "expected" choice already gives nvme2n1 only 5–15 % of the decode demand bytes, so there is little to move (`docs/PERF.md` § Replicas). The code is on branch `canceled/replicas-shared-link`. *Rejected:* ignoring a mismatched Replica with a warning (it would silently change the drive rates a run measures); a full check of every Replica at startup (a 438 GB read, an option of `ttiom-convert verify` instead).

### 10.5 Host-form seam and the row sum

`ttiom::host::HostForm` (HOSTEXP), `include/ttiom/host/host_form.hpp`: where a run's Host Variants live and the CPU kernel over them.

```cpp
namespace ttiom::host {
enum class FormKind : std::uint8_t { iq2_xs, mxfp4 };  // host.form

struct ColdPick {                         // v1's row, expert, weight, group, plus:
    std::int32_t row;
    std::int32_t expert;
    float weight;
    std::int32_t group = 0;
    const std::byte* record = nullptr;    // the expert's record in its Host Cache slot
    const std::atomic<bool>* landed = nullptr;  // its read's mark; null: the record is there already
};

struct WaveRead {                 // a read into a slot this job frees: a later wave's (§ 10.6 step 5.3) or a stream slot's (§ 10.7)
    std::int32_t after;           // the picked expert computing from the slot; its last down block frees it
    std::int32_t expert;          // the expert read into it next; after < expert; its picks' record is after's and their landed is mark
    std::atomic<bool>* mark;      // the slot's landed mark
    std::uint64_t token;          // the caller's (e.g. its HostSlot), handed back to submit
};
struct WaveReads {
    std::span<const WaveRead> reads;                             // empty: no slot is reused in this job
    void (*submit)(void* ctx, const WaveRead&) = nullptr;        // on a pool worker, once per read; must not block
    void* ctx = nullptr;
    bool downs_first = false;     // a chunk step's stream: down units claimed before gate + up (below)
};

class HostKernel {                        // the form's CPU job over slot memory; start and wait as ColdExpertFfn's
public:
    virtual ~HostKernel() = default;
    virtual void start(int layer, std::span<const float> x, int n_rows, std::span<const ColdPick> picks,
                       std::span<float> y, int spin_us, const WaveReads& waves) = 0;
    virtual JobTimes wait() = 0;          // JobTimes::resident_done: the end of the last unit that needs no arriving record
};

class HostForm {
public:
    virtual ~HostForm() = default;
    virtual FormKind kind() const = 0;
    virtual FileRange locate(int layer, int expert) const = 0;           // file: the form's reader::Pack
    virtual std::uint64_t slot_bytes(int layer, int expert) const = 0;    // locate().size rounded up to 4 KiB
    bool slots_hold_coded_form() const {              // a slot holds the expert's Coded Pack region as it is:
        return locate(0, 0).file == static_cast<std::uint32_t>(reader::Pack::coded);  // follows from locate
    }
    virtual std::uint64_t scratch_bytes(int max_rows) const = 0;  // host RAM beyond the ledger's prefill-window entry
    virtual std::unique_ptr<HostKernel> make_kernel(ThreadPool&, int max_rows) const = 0;
};

// The one choice point: host.form, once at startup, by ENGINE right after ModelDir::open. ENGINE hands the form to
// the ledger (slot_bytes, scratch_bytes), to the Host Cache (locate, in MoeStep::prepare) and to MOE's RealBackend,
// whose make_cold calls make_kernel. iq2_xs needs the Host Pack.
std::unique_ptr<HostForm> make_host_form(FormKind, const ModelDir&);
}  // namespace ttiom::host
```

- **Claim order and the all-idle time:** in a chunk step's job with waves (`WaveReads::downs_first`, set by MOE for chunk steps only), a claim loop tries a down unit first, then gate + up (a slot frees as soon as its expert is done, PREFILL-STREAM); every other job, a 32-row step's with waves included, keeps gate + up first. `JobTimes::starved` is the time every claim loop of the job found nothing claimable while units were left: an atomic count of idle loops, changed only on their idle transitions; the loop that makes it full stamps the start, the first that leaves adds the interval. It is the chunk steps' stream stall (§ 10.7); 0 in `ThreadPool::last_job` and `ColdExpertFfn`.
- **The job:** `start` refuses (`std::invalid_argument`, before y is written) a pick without `record`, two picks of one expert with different `record` or `landed`, and `WaveReads` whose `after` or `expert` is unpicked or repeated, with `after ≥ expert`, or whose expert's picks do not carry `after`'s record and `landed == mark`. When `after`'s last down block is done, the worker that ended it clears `*mark`, calls `submit`, and only then may `expert`'s gate + up start, once `*mark` is set again. `resident_done` equals `done` in a job without marks (and in `ThreadPool::last_job` and `ColdExpertFfn`); OFFLINE-MISS's stall ms is measured from it.
- **The sweep** (decision 12) is `src/host/sweep.{hpp,cpp}`, form-independent: a prologue phase (IQ2_XS: quantize) and `pool.size()` claim loops on today's `ThreadPool`, over the form's unit counts and unit functions.

- **IQ2_XS form:** `locate` is the Host Pack's off(L, E) and rec(L) (`docs/formats.md` § Host Pack), `slots_hold_coded_form()` false, `scratch_bytes` 0 (`ColdExpertFfn`'s 61.7 MB at R 2,048 is in the prefill-window entry, § 10.8). Its kernel (`src/host/iq2xs_form.cpp`) computes as `ColdExpertFfn` does, through the same units and `matmul_rows` calls, reading the layer's matrix types (`layer.types`) and its metadata from the Host Pack and each pick's slices at their offsets inside the record. HOST-CUTOVER switched `RealBackend::make_cold` to the form and deleted LOADER's mapping and locking of the shards and `ColdExpertFfn`'s ISTA constructor; `ColdExpertFfn` stays, over a `detail::ExpertSource` that carries its own tensor pointers, as the IQ2_XS kernel's test oracle (`test_hostform`, `test_ffn`, `test_determinism`); no engine path uses it.
- **MXFP4 form** (`src/host/mxfp4_form.cpp`): `locate` is the Coded Pack's expert region, off(L, E) and 18,800,640 B (`docs/formats.md` § Coded Pack), slots its size, `slots_hold_coded_form()` true; it needs no Host Pack. Its kernel is MXFP4-KERNEL-BENCH's K-BF16 (`src/host/mxfp4_kernels.cpp`, the only TU compiled with `-mavx512bf16`): the pages' E2M1 codes widened to bf16 words with the block scale folded into the exponent, `vdpbf16ps` against act_quant's bf16 values, tile prefetch 8 tiles ahead; per pick x → bf16 → act_quant, gate and up to bf16, h = bf16(weight · silu(min(g, limit)) · clamp(u, ±limit)) → act_quant, down in fp32 (as `devexp::pick_outputs`), on the sweep's units: quantize per 4 rows, gate + up per (expert, 64 columns), down per (expert, 32 outputs). Each row takes the same instruction sequence in every call, so its bits depend neither on the pool nor on the other rows. **CPU check:** `make_host_form(mxfp4)` and `make_kernel` throw `std::runtime_error` naming the first missing feature of AVX-512 F, BW, DQ, VL and AVX512_BF16 (not VNNI or VPOPCNTDQ, which only the IQ2_XS kernels use). `scratch_bytes(R)` is x and h in the kernel's form, the pick table and 64 KiB, with no per-worker term: 77,846,016 B at R 2,048 for the model's 384 experts and 6 picks per row (the alloc case of `host_hostexp_mxfp4` prints it). The prepare of picks and waves is shared with the IQ2_XS kernel as `detail::PickTable` (`src/host/sweep.hpp`). It is the only MXFP4 kernel, in every phase, with no activation-precision key (K-I8 stays on `research/mxfp4-kernel-bench`); `host.form` mxfp4 chooses it (§ 10.9), and its step `host_form` fails with the CPU check's message, before the device opens.
- **MOE** reaches a form through `moe::ColdSeam`, which keeps `start` and `wait`; its adapter `moe::make_cold_seam` in `src/moe/adapters.cpp` wraps `HostKernel` (passing the step's `WaveReads` to its `start`), so HOSTEXP never includes MOE and MOE's fakes need no form.

**Decision 11: a small interface with two implementations, chosen once.** *Why:* the record location and size, and the kernel over slot memory, are all that differ between the forms (`spec.md` § Host Forms and CPU kernels); the pool, the job's phases, the slots and the miss path are shared. *Rejected:* a plugin registry (excluded by the Epic); the form inside `moe::ColdSeam` (MOE's test fakes would carry it); a transform on read (identity for both forms, so nothing to build).

**Decision 12: ascending-id sums by an ordered sweep, with no per-pick buffers.** The job keeps today's work units (`src/host/cold_expert_ffn.cpp`): quantize per 4 rows of x; gate + up per (expert, 256 columns of N); down per 64-column block c of the 5,120 outputs, whose loop over `active`, the step's picked experts in ascending id, calls `matmul_rows` with `accumulate` into y once per expert. The sweep turns that loop into one unit per (expert, block):
- gate + up of expert e become claimable once quantize is done and e's slot has landed (its `ColdPick::landed`);
- down (e, c) becomes claimable once gate + up of e and down (e′, c) of the previous active expert e′ are done; down of the first active expert zeroes block c first, as today;
- each down unit is today's `matmul_rows` call with `accumulate`.

So every row adds its experts into y in ascending id, through the same calls in the same order as today, bit for bit, whatever the arrival order. One mechanism serves decode, 32-row steps, waves and chunk steps: a slot can be reused once its expert's last down block is done (§§ 10.6, 10.7). It needs no scratch beyond today's (the ledger is unchanged, § 10.8). Its cost: a resident expert above a missing id waits for it in its down blocks, about its own down time, 0.05–0.3 ms per layer with a miss (an estimate). *Rejected:* per-pick fp32 output buffers and an ordered sum at the end (3,932,160 B at 32 rows and 251,658,240 B at a 2,048-row chunk of scratch, and bit identity would then depend on how `matmul_rows` groups its accumulation); waiting for every arrival before any down (deadlocks waves and stream slots, whose slots free only after their down).

### 10.6 Miss path

The decode, score and 32-row miss path (OFFLINE-MISS), against today's per-layer order (`research/consult-facts.md` § 11; §§ 1.5, 3.2). Chunk steps take the same path with § 10.7's changes.

0. **`begin`:** `cold->wait()` for a leftover job, `pause_writes`, `ExpertCache::commit`, then `HostCache::commit` (landed fill and prefetch loads become resident), then `HostCache::set_hot` for the experts the Expert Cache commit made Hot or evicted.
1. Engram `upload` before layers 1 and 14 (unchanged).
2. Segment A, whose head is the previous layer's combine (unchanged).
3. The L1 readback (unchanged).
4. Top-6 on the host (unchanged).
5. **`route`:**
   1. **The split**, per distinct pick of the step (the union over its rows): Hot (`ExpertCache::slot`), Host (`HostCache::find`: resident, transient, lingering, or loading, which joins its read), Offline. A lingering pick is taken back at once by `HostCache::touch`: a transient of this step, out of the lingering FIFO, so no lease, wave or stream slot of the step can take its slot before its job is done, and it is in the tick's `Tick.transients`. The tiers go into `LayerStep::tiers`.
   2. **The skip rule** (OFFLINE-SKIP, opt-in: `moe.skip.*`, `docs/engine.md`; `src/moe/skip.{hpp,cpp}`), before any lease, read or Hot table entry, on decode and score rows only (per-row phase; never a prefill row, also not in a 32-row step). Per row, the candidates are its Offline picks (a join counts as Offline) or, with `cold`, every pick not Hot; their mass is the weight over the row's weight sum. The threshold rule (global, per-layer overrides), then the mass budget in ascending mass (ties: the later rank first), then a trim to `min_keep` picks, highest mass first. With substitution (router ranks 1-2 never candidates), each skipped pick in router order takes the highest-ranked unused alternate of the router's ranks 7 … `substitute_top` (`MoeInput::alternates`, § 3.4) that is Hot, or Host-resident in state `resident` under `offline` (looked up without side effects: no `touch`, no join), at its own weight over the picks' sum. Optional renormalisation scales the computed weights back to the row's sum. A skipped pick gets no slot, no read and no CPU pass; a stand-in joins the Hot table or the Cold job like any pick. MOE keeps the result in its own per-pick execution tiers and weights: `LayerStep` (and so `observe`, the Usage Profile and the trace) keeps the split's tiers and the router's weights, so heat counts demand. A test's hook (`moe::detail::Access::set_skip_hook`) runs after the rule and may set more execution tiers to `skipped` only. `MoeCounters::skipped_picks` and `substituted_picks` count them; the tier counters count the router picks that ran.
   3. **Leases** for the Offline Experts in ascending id (`HostCache::lease`). When a class's reserve runs out, the class's rest go in **waves**, planned per class here on the Step Thread (`moe::plan_waves`, `src/moe/waves.hpp`): wave k's slots are ordered by the heat copy of the expert each holds, coldest first, ties to the lower id (§ 10.3's reuse order), and the j-th expert of wave k + 1 takes the j-th slot, so a partial last wave goes on the coldest slots; its picks carry that slot's record and landed mark. Its read (`HostCache::wave_read`, a `host::WaveRead` of the job's `host::WaveReads`, § 10.5) is submitted by the job as soon as that slot's expert has done its last down block, without a map change: the job clears the slot's landed mark, then submits the read, and the new expert's gate + up become claimable only after that submit, once the mark is set again, so they never see the previous expert's bytes as landed. **A class that leases nothing** (its slots all hold this layer's own host picks: the lingering hits the split touched, as many as the class's non-resident slots) waves on those picks instead (LINGERING-HITS-RESERVE): its chain heads are the touched host picks of the class with a pick not skipped and no pin. A: the heads below the class's first Offline Expert are the first wave, each with its own expert, and the rest as above. B (none below): the lowest-id head h takes the first Offline Expert e₀ at once, a wave read into h's slot taken in `start_cold` before the job starts (`wave_read` clears the mark) and submitted right after its start returns (a start that throws leaves no read in flight: the mark is set again), then h follows e₀ in that chain, read again; h keeps its tier `host`, its picks wait on the slot's mark, and its re-read counts as a demand read like a wave's. At most one extra read per class and layer, and the outputs are the same bits (decision 12).
   4. **Demand reads** (`HostCache::demand`) for the leased slots, then the joins of step 1's loading picks (`Reader::raise`).
   5. **The Cold job** over the resident and the arriving picks (decision 12) starts on the pool, before the L2 write, as today's `start_cold`.
   6. The L2 write (unchanged).
6. Segment B: Shared Expert and Hot (unchanged).
7. **`cold`:** `resume_writes`, `observe`, then **the one wait, `cold->wait()`**, for the resident and arriving work alike; `pause_writes`; the failed-read check; `HostCache::end_waves`, which remaps each wave slot to its last expert, a transient, and marks the step's transients computed: on every layer, with an empty span when it has no waves, also on a layer without a Cold job (right after `observe`); the L3 write.
8. **Admit or release at `end`:** at the tick (§ 10.2, Tick order), `Policy::tick`'s `admit` and `release` name each entry of `transients()` once (`static` and `strata` release them all, `tiered` admits by its rule 9); a forced placement skips the Policy and releases them all; then `HostCache::check`, `ExpertCache::apply`, `HostCache::apply`. A step that does not tick (a chunk step, a 32-row step of prompt rows only) releases its transients the same way without the Policy and the Expert Cache, so no step leases against another step's transients.

- **The Step Thread waits** only in `cold->wait()`, in `begin`'s `cold->wait()` for a leftover job, and at the write gate's closes (§ 2). It never waits for the Policy, a Promotion, the fill or a prefetch; a demand read's latency shows up in `cold->wait()` as the stall that OFFLINE-MISS counts (beyond the resident Cold job).
- **A miss never goes to the device.**
- **Failures:** a failed demand read ends the step after the layer's wait and before its L3 write, with a `std::runtime_error` naming (layer, expert) and the cause (`failed` or `cancelled`), as a failed join does; no retry, and no release (the step's error is fatal to the engine). A failed wave read is reported the same way, as a failed demand read naming its expert; MOE records each wave read's result itself (its slot's `HostCache::failed` reflects only the slot's last read, so a leased read is judged by its own result). A class's first Offline Expert with no lease and no chain head (step 5.3) is `std::logic_error`: the reserve floor's slots are never resident or loading, so this needs every touched slot of the class pinned or skipped.
- **32 Sessions:** the split and the reads cover the union of the step's rows, so each distinct Offline Expert is read once and computed once over all its rows; waves keep the ascending-id order per row (BATCH-STREAM).
- **Reproducible Mode:** `static` in all three tiers, the fill waited for, every transient released at each tick, no prefetch; waves are planned from the reuse order alone, so the bits depend only on the Hot set and the Host Form.

**Decision 13: the miss path lives in `route` and `cold`, around today's single wait.** *Why:* the split needs the host top-6 (step 4) and must precede the L2 write; the job must start before L2 and segment B to overlap them, as today; and folding the arrivals into the same job keeps one wait per layer, so the device's idle time after B_L grows only by the stall itself. *Rejected:* a second job for the arriving experts (two waits, and the ascending-id order across two jobs needs per-pick buffers); waiting for the demand reads in `route` before starting the job (the resident work and segment B would then wait for the drive).

### 10.7 Prefill streaming

A **chunk step** is a step of more than 32 rows (DENSE's chunk shape, § 3.1); a step of up to 32 rows follows § 10.6's decode rules, whatever its phase. In a chunk step (PREFILL-STREAM):
- **Stream slots:** `prefill.stream_slots` per class (`MoeOptions::stream_slots`), by default "auto" = reader lanes (`Reader::lanes` of the Host Form's pack, § 10.4) + CPU workers, 17 here. In each layer's `route` after the split, a chunk step leases nothing: per class, `HostCache::stream_slot` hands out up to min(`stream_slots`, the class's needed Offline Experts) slots, each the slot `lease` would take (tiers 1–3 of the reuse order, § 10.3) but without a map entry (taking a lingering slot drops its entry), in state transient yet in no list, so nothing else leases, reuses or lists it and a lingering pick that the split took back by `touch` is never one. After the layer's wait, before the failed-read check (a stream slot holds no map entry, so partial bytes are safe to free), `HostCache::end_stream` returns them free and unmapped to the back of the freed FIFO, in hand-out order, so once the never-used slots ahead of them are taken, the layers and chunks cycle the same slots (tier 1's freed FIFO) and never reach a lingering one again. A class's reserve floor is at least `stream_slots` (ENGINE raises the ledger's floor to it), and `MoeStep::prepare` refuses a class with fewer slots. When fewer slots are left, the stream runs with those. A class that gets none (its whole reserve lingers with this layer's picks, all taken back by `touch`; e.g. a layer that is a size class of its own, after a decode at a cap) falls back to LINGERING-HITS-RESERVE's head chains as waves do (§ 10.6 step 5.3), with at most min(`stream_slots`, its Offline Experts) heads, the lowest below its first Offline Expert (case A) or the one case B takes; each becomes a stream slot (`HostCache::stream_head`: unmapped and out of the transient list, its bytes and mark kept, so its own expert is still computed from it), and `end_stream` frees it with the others. Those heads are the class's oldest lingering hits counted as its stream slots, so no streamed expert keeps a map entry and every other lingering slot is unchanged; with no head either it is `std::logic_error`. `end_waves` then maps the non-stream wave slots only.
- **Reads:** the chunk's Offline Experts of a class (the union over its rows) go in ascending id, which is file order in both packs: the first `stream_slots` into the stream slots, read as the job starts (taken by `wave_read` before `start`, sent after it, as § 10.6's case B early reads), the rest chained onto them by `moe::plan_waves` over a zero heat, so wave k + 1's j-th expert takes the slot of wave k's j-th lowest and the chains are ascending. Whole records, at demand priority (byte class `demand`), each read once per chunk, with at most `stream_slots` in flight: the read-ahead depth. A slot is freed when its expert's last down block is done (decision 12): the next read into it is a `host::WaveRead` of the job's `host::WaveReads` (§ 10.5), submitted by the job. **Ordered issue:** every read of a chunk-step layer, first wave and chained, is sent in ascending expert id: a read made ready (its `wave_read` taken, or refused and settled) is sent by whoever then holds a send flag and finds it next in order; one that finds the flag held leaves, and the holder checks again after it lets go, so nobody waits and no ready read is left behind. It cannot deadlock: a read only waits for reads of lower ids, and a slot frees only on its own, lower, expert. Replicas: each read goes where the reader's choice rule sends it. The first stream reads are polled by the Cold wait like leased reads (the step watchdog's progress marks); the chained ones are the layer's tail.
- **Compute:** in a chunk step's job with waves (so every chunk step with more Offline Experts than stream slots), a claim loop takes a down unit before a gate + up unit (§ 10.5; 32-row steps keep gate + up first), so slots turn over at the drives' pace; the sums keep ascending id by decision 12, whatever the landing order.
- **No displacement:** a chunk step displaces no resident, admits nothing and evicts nothing: the indirection map's resident entries and every slot outside its stream slots are unchanged, and a streamed expert leaves no map entry. Its picks keep tier Offline in `LayerStep` (never a transient, so no Policy can admit one); the Policy still sees its tiers and counts its heat (`research/policy-combination.md` § 2, Prefill), and a chunk step does not tick. Reproducible Mode takes the same path.
- **Counts:** per chunk-step layer MOE adds to the breakdown the stream reads and bytes (also counted as demand reads), the distinct Offline Experts' bytes in whole pages, the joins, the stream stall (`JobTimes::starved`) and the span from its first stream read's submit to its last one's landing (`docs/engine.md` § Request statistics).
- **Where the other prefill features act:** PREFILL-WINDOW's chunk size is chosen per chunk turn in ENGINE's scheduler (`prefill.shared_chunk_tokens`, growth past 2,048 only while no other Session has a part ready); LAYER-SKIP in DENSE's chunk loop; LAYER-MAJOR-SWEEP at the same turn as a grown chunk and in the last chunk's `route` (below). The device streaming window was not built (§ 10.1, Not built).

**Decision 14: stream slots from the reserve, in file order.** *Why:* the reserve already holds free slots per class outside the residents, so a chunk cycles a fixed set of them and the residents and the rest of the reserve survive; ascending id is both the sweep's order (decision 12) and the packs' file order, so the reads run near sequentially. *Rejected:* a separate stream pool (bytes taken from the Host Cache for prefill alone); admitting the chunk's reads (a 2,048-row chunk would flush the decode working set).

**Prefill Sweep (LAYER-MAJOR-SWEEP).** A sweep's layer (§ 3.2) is one chunk-step layer over the n rows of its W chunks; everything above applies to it, with the union over all n rows where it says "the chunk's":
- **`route(c)`, per chunk in chunk order:** the Hot side of chunk c (`ExpertCache::slot`, fixed for the call, since only `begin` commits) and its Hot picks; chunk c's `x`, converted to fp32, into rows `first_row` … of the job's input; its picks, weights and tiers into chunk c's `LayerStep`. **At the last chunk's `route`:** the split of § 10.6 step 5.1 over the union of the n rows (Host, Offline, joins, `touch`), the stream slots and the ordered issue over the union's Offline Experts, so each is read once per sweep, in ascending id, which is file order; the job's start over all n rows (`ColdSeam::start` with n rows); then the W chunks' L2 tables, each into its own table set (§ 4.4).
- **`hot(c)`, per chunk:** the Hot Experts at the R shape from chunk c's tables into chunk c's Hot sum, summed in slot order: the chunk step's work and bits.
- **`cold`, once per layer:** the write gate, the one wait, `end_stream`, the failed-read check, `end_waves`, the counters, the layer's progress mark; no L3 write.
- **`cold_sum(c)`, per chunk, before chunk c's step 6:** chunk c's valid rows of the job's Cold sum into the one L3 staging `[R, 5120]` (§ 3.7), with the staging's rule for rows that turn into padding. When no row of the sweep has a Cold pick in the layer, no write and no add, as in a chunk step.
- **Heat, profile and trace as W chunk steps.** No tick, no admission, no displacement, as a chunk step. `observe` and the Usage Profile's count run per chunk at `end`, in the order W chunk steps would call them (chunk by chunk, each over its 40 layers), from per-(layer, chunk) copies of the `LayerStep` spans (§ 10.8). The Policy's heat, the Usage Profile and the routing trace's step records are then those of the W chunk steps (`docs/formats.md`: "the step records of a step's 40 layers, then the tick"). The sweep layer's `layer_ms`, `cpu_ms` and `device_ms` go on its last chunk's record, 0 on the others, so the trace's sums stay the call's.
- **What the job's late start costs.** The job starts after A(L, W − 1)'s readback, so the CPU idles while the device runs the layer's W segments A. A chunk step idles there too, since A_{L+1} waits for layer L's Cold sum. The W segments B then overlap the job (decision 22). Reads start only with the job, so the drive idles during the layer's segments A (up to ≈ 1.6 s of a ≈ 8 s layer of a 32,768-row sweep, an estimate from run (c)'s `device_a_ms` and `dispatch_ms`); there the sweep is compute-bound (Expected cells, below), so reading earlier is left out.

**Decision 24: one Cold job per sweep layer over all its rows, started at the last chunk's `route`; the Hot side per chunk at R; the Cold sum written chunk by chunk through the one staging.** *Why:* an Offline Expert must be computed over all its rows while its record is in a stream slot, so the job needs every chunk's picks. One job keeps decision 13's single wait and decision 12's per-row ascending-id sum, whatever the tier. The Hot side per chunk keeps DEVEXP's tables, passes and bits. The per-chunk writes move the same bytes as W stagings would, in one. *Rejected:* starting the job at chunk 0 and adding later chunks' rows to it (an expert computed before all its rows are known must be read again or held past its stream slot); per-chunk jobs for the Host-resident experts plus one job for the Offline ones (two jobs, so the ascending-id order across them needs per-pick buffers, as decision 13 rejected); W L3 stagings (20,480 B a row more of device memory, ≈ 34 slots at 32,768 rows); one `observe` over all n rows per layer (another heat sequence and record order than W chunk steps, so the Placement after a sweep would differ from the chunk path's).

- **Liveness.** The marks of a chunk step (each stream slot's first read, the joins, the demand reads, each layer's end), plus each chunk's `route` in a sweep: its readback proves the device ran A(L, c). The longest stretch without a mark is then a layer's stream tail (≈ 5.4 GB of Offline Experts a layer at MXFP4 / 64 GB, ≈ 3.5–4.2 s at 1.29–1.53 GB/s) or an all-resident layer's job (≈ 13 s at 32,768 rows on 8 cores, scaled from the all-resident 8,192-row IQ2_XS chunk's 131.0 s, `docs/PERF.md` § Prefill chunk growth; it reaches 120 s only past ≈ 300,000 rows). Both are estimates, under the default `step_timeout_ms` of 120 s. ENGINE writes one `progress` per call (`prefilled` up by n) and `busy` from the marks, as for a grown chunk (`docs/ENGINE-JSONL.md` § Lifecycle, whose text LAYER-MAJOR-SWEEP updates). *Rejected:* a mark per enqueued segment (an enqueue proves nothing about the device), and a longer `step_timeout_ms` for sweeps (a second timeout to set).
- **Counters.** The breakdown's `step()` once per call; the sweep's per-layer event marks once per layer, the per-chunk ones (picks, `l2_written`, `b_enqueued`) from its last chunk; `readbacks` W per layer; the stream counts above once per sweep layer, over the union (reads, bytes, distinct Offline bytes, joins, stall, span); under `perf.sync_segments`, `perf_layers`' `a_ms[L]` and `b_ms[L]` summed over the chunks. `docs/engine.md` § Request statistics sums these per request, so their meaning is unchanged.
- **Accuracy.** Claim: in Reproducible Mode a sweep gives bit for bit the logits, KV and compressor state of the W chunk steps of the same R it replaces, and outside it whenever no Promotion or fill load commits during the prompt. Every (layer, chunk) runs the chunk step's ops on the same inputs (§ 3.2), plus the carry copies of test stacks, which move bits unchanged (§ 4.4). There are three differences, none of which reaches a value:
  1. **KV rows of later chunks** sit where a chunk step has stale rows: compressed rows and index keys past chunk c's visible counts. `sparse_sdpa` reads only listed rows, and the index lists hold visible rows only. The scorer at 24, 28, 32 and 36, which reads layer 20's keys after every chunk wrote them, scores ceil32(`valid_len`) columns with −inf past each row's visible count (`row_kv_len`); `topk_large_indices` stops at `valid_len` and the candidate ops at ceil32(`valid_len`) (§ 7 rows 13 and 16). The mask replaces a score whatever the key, so the columns' contents do not matter. The ratio-2 compressor's partial row, written by chunk c and completed by chunk c + 1 at the same layer, is never visible to chunk c.
  2. **The Cold job's row count** is n instead of R: ≈ 512 rows an expert at 32,768 rows (32,768 × 6 / 384) against 32. A row's bits do not depend on it: the IQ2_XS kernel takes the vec_dot path for every expert below `tiled_min_rows` (2³⁰, `src/host/kernels.hpp`:28) and cuts an expert's rows into windows of 256, the MXFP4 kernel computes each row's dot alone in `rows_dot` groups of 16 (`src/host/mxfp4_form.cpp`), so neither changes a row's sum, and a row's experts add in ascending id (§ 8.2.7 rows 1 and 5). LAYER-MAJOR-SWEEP's host test below checks it. The tier that supplied a record (Host or Offline, wave or stream slot) never changes the bits (decision 12).
  3. **Commits:** a chunk step's `begin` commits Promotions and fill loads that land during the prompt, a sweep's only at its start. Outside Reproducible Mode some picks may therefore run on the other tier (Device Variant against Host Variant), within the REF bounds (`docs/REFDATA.md` § Accuracy assessment), as a different chunk size already allows. In Reproducible Mode nothing promotes and the fill completes before `ready` (§ 10.6).

  Heat and the trace follow W chunk steps (above), except at layers a point sink skips (test only, § 4.4 Carry layers), so the Placement after a sweep is the chunk path's. LAYER-MAJOR-SWEEP's tests: on the device, a sweep of W chunks against W chunk steps, bit for bit (the last row's logits, KV rows, compressor state). It runs on the `kBlocksLayers` stack, whose real layers exercise the binding and whose identity layers exercise the carry copies (§ 4.4), and on an `identity_stages` stack, and with a point sink that skips layers, where the test compares logits, KV and compressor state only; on the host, a row's Cold sum in an n-row job against its own chunk's job, for both forms; the dense and MoE golden prefill checks under a sweep, within REF's bounds, which are the fallback wherever a bit-identity check fails, with the reason recorded.
- **Expected cells** (MXFP4 / 64 GB, 8 cores, one 660p; estimates from `sweep-arithmetic.md` and runs (c) and (d); measured in `docs/PERF.md` § Prefill Sweep, the 32,768-token sweep at 110.9 tok/s, 0.97 × compute-bound, on 588 slots):

  | Cell | Offline bytes read | Disk floor at 1.29–1.53 GB/s | Expected prefill | `cache_slots` | Decode |
  |---|---|---|---|---|---|
  | 32,768-token prompt, chunk 8,192, no sweep | ≈ 4 × 212–217 GB | ≈ 550–670 s | ≈ 50–58 tok/s, SSD-bound like run (d) | 533 | 0.57 tok/s |
  | 32,768-token prompt, one 32,768-row sweep at R = 2,048 | ≈ 212–220 GB, once | ≈ 140–170 s | compute-bound, ≈ 90–105 tok/s (run (c)'s compute-bound 105.3 at 8,192 tokens, lower where attention grows): ≈ 1.6–2× the chunk | ≈ 589 | ≈ 0.58 tok/s |
  | 8,192-token prompt, chunk 8,192 (run (d)) | 217.4 GB | 142–169 s | 57.6 tok/s | 533 | 0.57 tok/s |
  | 8,192-token prompt, a sweep at R = 2,048 (W = 4) | ≈ 212 GB | 139–164 s | ≈ 50–59 tok/s, SSD-bound, ≤ 2.5 % above (d) | ≈ 589 with `"auto"`'s 32,768-row store, ≈ 777 with `prefill.sweep_tokens` 8,192 | ≈ 0.58 / ≈ 0.62 tok/s (between (c)'s 0.63 at 824 and (d)'s 0.57 at 533) |

  At 32,768 rows a layer reads ≈ 5.4 GB in ≈ 3.5–4.2 s while its job computes for ≈ 6 s, so the stream should keep up and the stall stay small.

### 10.8 Host memory ledger

MEM-LEDGER (`engine::MemoryLedger`, `src/engine/memory_ledger.{hpp,cpp}`) splits the cap once at startup, before the device opens, with the entries of `RSS-BASELINE/findings.md` § Ledger table. Its inputs are the cap, the config (R, S, C, `prefill.sweep_tokens`), the slot bytes per (layer, expert), the Host Form's scratch bytes and the reserve floor, all plain numbers: ENGINE takes them from the `HostForm` it made right after `ModelDir::open` (`slot_bytes`, `scratch_bytes`, § 10.5) and from the `Reader` (`lanes`), so MEM-LEDGER includes no HOSTEXP or READER header and needs neither (HOST-TIER § Split). It calls `placement::host_classes` (§ 10.2) for the classes. R = `prefill.chunk_tokens`, S = `sessions`, C = `context_length`; A = (S 1, C 131,072, R 2,048), B = (S 32, C 4,096, R 2,048); both at a 160 GiB cap, 171,798,691,840 B (the default while RLIMIT_MEMLOCK is 160 GiB and binds), IQ2_XS, no sweep.

| Entry | Kind | Formula | A | B |
|---|---|---|---|---|
| Engram allowance | page cache (printed apart) | constant, no key | 1,000,000,000 | 1,000,000,000 |
| Dense and scratch buffers, fixed | anonymous | RSS-BASELINE's K (1,764.5 MB: the embedding table 1,323,827,200 B, fixed heap ≈ 250.9 MB, other ≈ 189.8 MB) less v1's 4 MiB of Promotion staging | 1,760,305,696 | 1,760,305,696 |
| Prefill window buffers | anonymous | 170,514 B × R | 349,212,672 | 349,212,672 |
| Prefill sweep buffers | anonymous | (`prefill.sweep_tokens` − R) × (76,485 B + the per-row kernel scratch the prefill-window slope holds: IQ2_XS 21,912 B, MXFP4 0); 0 without sweeps | 0 | 0 |
| Promotion staging | anonymous | 4 parts in flight × one Promotion part: 4 × 4,177,920 B | 16,711,680 | 16,711,680 |
| Startup transient (dense upload, before `ready`) | anonymous | 0: freed before the Host Cache region is mapped (decision 7); 1,491,599,360 B worst case before that | 0 | 0 |
| Per-Session host state | anonymous | 470,000 B × S + 239 B × S × C | 31,796,208 | 46,366,208 |
| Prompt Cache host Tier (`prompt_cache_host`) | anonymous | `prompt_cache.host.mib`: N MiB; `"auto"` below; no entry when the Prompt Cache is off (shown off here) | 0 | 0 |
| tt-metal: host sysmem | hugetlb (printed apart) | one 1 GiB page | 1,073,741,824 | 1,073,741,824 |
| tt-metal: binary and libraries (its heap, ≈ 22 MB, is in the fixed entry) | page cache, file-mapped | ≈ 81 MB | 81,000,000 | 81,000,000 |
| Kernel: page tables | kernel | Host Cache / 512, the rest of the cap | 325,100,592 | 325,071,392 |
| Kernel: slab for page cache | kernel | RSS-BASELINE's 0.16 GB at a 1 GB Engram allowance | 160,000,000 | 160,000,000 |
| glibc malloc arena slack | anonymous | a margin, estimate | 550,000,000 | 550,000,000 |
| Host Cache metadata (map, slot states, heat copy) | anonymous | layers × experts × 64 B | 983,040 | 983,040 |
| Host Form scratch (RSS-BASELINE's "MXFP4 CPU kernel scratch") | anonymous | `HostForm::scratch_bytes(max(R, prefill.sweep_tokens))` (IQ2_XS: 0) | 0 | 0 |
| **Host Cache** | anonymous, locked | ⌊(cap − the entries above but the page tables) · 512 / 513⌋, rounded down to 4 KiB | 166,449,840,128 | 166,435,299,328 |
| **Sum = the cap** | | | 171,798,691,840 | 171,798,691,840 |

- **Prefill sweep buffers** (LAYER-MAJOR-SWEEP): the host buffers that span a sweep's chunks, sized from the code: MOE's job input `x` and Cold sum `y`, fp32, 20,480 B a row each (`src/moe/moe_step.cpp`:261–262); MOE's per-pick and per-row vectors, 413 B (`moe_step.cpp`:263–277); the per-(layer, chunk) `LayerStep` copies for the deferred `observe`, 1,920 B (40 layers × 6 picks × 8 B, § 10.7); ENGRAM's Lookup buffers over the sweep's rows, 24,960 B (`src/engram/lookup.cpp`:45–53); DENSE's per-chunk host step tables, 8,232 B (`src/dense/step_tables.hpp`:36–63); and the Host Form's kernel scratch, which grows with the job's rows: IQ2_XS's 21,912 B a row (`src/host/iq2xs_form.cpp`:124–141) enters here, since the fitted prefill-window slope holds it at R and its `scratch_bytes` is 0; MXFP4's 37,968 B a row (`src/host/mxfp4_form.cpp`:277) through the Host Form scratch entry at `sweep_tokens` rows. At 32,768 rows and R = 2,048 that is 3.02 GB under IQ2_XS and 3.52 GB under MXFP4 (2.35 GB here, 1.17 GB more scratch), ≈ 6 % of a 64 GiB cap's Host Cache: ≈ 187 MXFP4 records fewer resident, read once more per sweep (≤ +1.7 % of its ≈ 217 GB) and more often in decode (an estimate). What else scales with R (DENSE's staging, embedding and `x` rows) stays at R, reused chunk by chunk (§ 3.2). The fitted prefill-window slope's parts, from the same buffers: DENSE's per-shape host buffers 42,544 B a row (`src/dense/layer_stack.cpp`:106–115) and two step tables of 8,232 B (its own and `StepTables`' last-written copy), MOE's 41,373 B, the IQ2_XS kernel's 21,912 B and ENGRAM's 24,960 B, 147,253 B in all; the other ≈ 23 KB of the 170,514 B (allocator rounding, DEVEXP's and the readers' host buffers) is not attributed.
- The page-table entry is solved with the Host Cache: the Host Cache gets 512/513 of what the other entries leave, and the page tables the remainder (8 B per 4 KiB page).
- The region is Σ slots × slot bytes of `host_classes` (§ 10.2), at most the Host Cache entry: 150,309,363,712 B with IQ2_XS here, where every record fits (§ 10.3).
- **Prompt Cache host Tier** (`resolve_prompt_cache`, after `resolve_sweep`, only while the Prompt Cache is on): a set N is N MiB (`set`); `"auto"` takes the slack, the Host Cache entry less the region of the split without it, less 1 GiB (`slack`), when that leaves at least the fallback, else the fallback, taken from the Host Cache, whose records that no longer fit go Offline (`host_cache`): 1 GiB, with or without SSD directories (`docs/adr/006-cache.md`). Then the cap is split again with it; under `"auto"` a split that fails (the Host Cache below its floors) keeps the split without the entry and the Prompt Cache is off for the run, as a cap that starts without sweeps still starts (a set N's failed split fails startup). At A under IQ2_XS: slack 16,140,476,416 B → 14,368 MiB, the region unchanged. The sweep's `"auto"` decision is made without this entry. `ready.prompt_cache.host` reports the bytes and the source.
- **Cap:** `memory.cap_mib`, by default "auto" = min(RLIMIT_MEMLOCK soft limit, MemAvailable − 8 GiB) at startup (`spec.md` § Host Cache and memory).
- **Inputs:** `ledger_inputs` (`src/engine/device_backend.cpp`, pure) fills `LedgerInputs` from the device params, the Coded Pack's dimensions, the `HostForm` (`slot_bytes` per (layer, expert), `scratch_bytes(prefill.chunk_tokens)`, the per-row sweep scratch of its kind) and the `Reader`: reserve floor = `lanes` of the form's pack (`locate(0, 0).file`) + the size of `host.cpus` (16 + 1 = 17 here: one drive of depth 1, 16 pool CPUs); `copies_feed_promotions` = `slots_hold_coded_form()`, which `split_memory` copies into `MemoryLedger::host` (true in MXFP4 mode). Startup order `model_dir`, `host_form`, `reader`, `usage profile`, `memory`.
- **Print:** event `memory_ledger` {`cap`, `cap_source` (`rlimit_memlock`, `mem_available` or `set`), `entries` [{`name`, `bytes`, `kind` (`anonymous`, `page_cache`, `hugetlb`, `kernel`)}], `host_cache` {`bytes`, `region`, `classes` [{`slot_bytes`, `slots`, `reserve_floor`}]}, `anonymous`, `sweep_tokens`}, once, before the device opens. `entries` holds every row of the table but the Host Cache, which is `host_cache.bytes`; `anonymous` is Σ the anonymous entries + `region`, the figure to compare with `VmHWM`. BENCH-HARNESS compares the anonymous entries with RSS and adds the hugetlb entry to `MemoryMax` (`plan.md` decision 13).
- **Failure:** a Host Cache below Σ reserve_floor × slot_bytes over the classes is `startup_failed` at step `memory`, naming the cap, its source and the bytes the floors need. It covers a distribution's default RLIMIT_MEMLOCK of a few MiB (RSS-BASELINE's open question), which "auto" would otherwise turn into a Host Cache of almost nothing. Above the floors every cap starts: the records that do not fit are Offline, read on demand (§ 10.6).

**Decision 16: one static table, the Host Cache last.** *Why:* every entry but the Host Cache is fixed at startup by the config, so one split suffices (no dynamic arbiter, `spec.md` § Do not overengineer), and printing it lets BENCH-HARNESS check it against RSS. Mapping the region after the dense upload removes the transient term, which would otherwise cost 0.49–1.49 GB of the Host Cache. Counting the hugetlb page keeps the cap honest: it is host RAM the engine holds, though neither `memory.current` nor MemAvailable shows it. *Rejected:* a transient entry (`RSS-BASELINE/findings.md` § Startup peak: 0.49 GB above the Engram allowance); a separate cap per component (several keys for one RAM); leaving the hugetlb page out (`MemoryMax` would then sit 1 GiB below the cap).

### 10.9 Config keys

Under § 1.1's owner-prefix rule; each key goes into `docs/engine.md` with its owner Issue. "Owner" is the component whose code parses it.

| Key | Type, default | Owner (prefix) | Owner Issue |
|---|---|---|---|
| `memory.cap_mib` | "auto" or int MiB; "auto" = min(RLIMIT_MEMLOCK soft limit, MemAvailable − 8 GiB) | ENGINE | HOST-TIER/MEM-LEDGER |
| `memory.lock_host_variants` | bool, true; now locks the Host Cache region (§ 10.3) | ENGINE (`HostCacheConfig::lock`, which HOST-CACHE takes) | HOST-TIER/HOST-CUTOVER |
| `moe.host_fill` | bool, true; false: the fill starts with no loads, `host_cache_loaded` at once with `experts` 0, every non-Hot expert Offline until read (§ 10.3 Fill) | MOE (`MoeOptions::host_fill`) | HOST-TIER/OFFLINE-MISS |
| `moe.skip.*` (eight keys: `candidates`, `threshold`, `layer_thresholds`, `mass_budget`, `min_keep`, `renormalize`, `substitute`, `substitute_top`) | the opt-in skip rule, off by default (`docs/engine.md` has each default and range) | MOE (`MoeOptions::skip`); DENSE (`dense::Config::alternates`, from `substitute_top`) | OFFLINE-SKIP |
| `host.form` | "iq2_xs" or "mxfp4", rule: hardware table (built-in "iq2_xs") | HOSTEXP | HOST-TIER/MXFP4-KERNEL |
| `reader.cpus` | cpulist, by rule the service CPUs (§ 2) | READER | HOST-TIER/READER |
| `reader.depth` | "auto" or "<disk>=<n>,…" (whole disk names, n ≥ 1): the calibrated depths, or 2 | READER | HOST-TIER/READER |
| `reader.part_kib` | int, 4,096 (≥ 68, at most 4,096) | READER | HOST-TIER/READER |
| `reader.engram_drive_depth` | "auto" or int ≥ 1; "auto" = calibrated depth − 1, at least 1 | READER | HOST-TIER/READER |
| `reader.replica_dirs` | JSON array of non-empty path strings (ENGINE's `path_list` kind), [] | READER | HOST-TIER/REPLICAS |
| `reader.replica_choice` | "expected" or "round_robin", "expected" | READER | HOST-TIER/REPLICAS |
| `prefill.stream_slots` | "auto" or int ≥ 2; "auto" = reader lanes + CPU workers | ENGINE (read by MOE) | PREFILL-STREAM; "auto"'s rule PREFILL-WINDOW |
| `prefill.sweep_tokens` | rule: hardware table (built-in "auto"); "auto" or int: a multiple of `prefill.chunk_tokens`, from it up to `context_length`; equal to it = no sweep. "auto" = 32,768 (rounded down to a multiple of R, at most `context_length`) when the memory ledger without sweeps leaves a record of the Host Form outside the Host Cache, else `prefill.chunk_tokens`; also `prefill.chunk_tokens` in Reproducible Mode at `sessions` > 1 (decision 25) | ENGINE (read by DENSE, MOE, ENGRAM and the scheduler) | LAYER-MAJOR-SWEEP |
| `placement.policy` | gains "tiered"; default "tiered" (FINAL-BENCH; the placement library's own default stays "strata", whose goldens replay it) | POLICY | POLICY-TIERED |
| `placement.tiered.host_margin` | number ≥ 1, 1.0 | POLICY | POLICY-TIERED |
| `placement.tiered.host_bonus` | number ≥ 0, 1.0 | POLICY | POLICY-TIERED |
| `placement.tiered.tail_keep` | int 0–2, 1 | POLICY | POLICY-TIERED |
| `placement.tiered.reserve_gain` | number > 0, 1.5 | POLICY | POLICY-TIERED |
| `placement.tiered.reserve_max` | number 0–1, 0.02 | POLICY | POLICY-TIERED |
| `placement.tiered.swap_io_budget` | int B per token ≥ 0, 4,194,304 (the replay's starting value) | POLICY | POLICY-TIERED |
| `placement.tiered.swap_backlog_records` | int ≥ 0, 2 | POLICY | POLICY-TIERED |
| `prefill.shared_chunk_tokens` | int, 2,048 (effective: at most `prefill.chunk_tokens`) | ENGINE (the scheduler) | PREFILL-WINDOW |
| `prefill.layer_skip` | bool, rule: hardware table (built-in false) | ENGINE (read by DENSE) | LAYER-SKIP |

- **Prefixes:** `moe.*` is new, MOE's (its first key `moe.host_fill`, OFFLINE-MISS), with `moe.skip.*` (OFFLINE-SKIP). The keys named for LOOKAHEAD (`placement.lookahead.*`) and DEVICE-WINDOW (`prefill.device_window*`) were never added (§ 10.1, Not built).
- **Retired or changed** (by READER unless named):
  - `cache.io_threads` retires (by PROMOTION-READS, as the four below): the reads run on the drive pools, and CACHE keeps one thread (decision 8).
  - `cache.io_cpus` becomes `reader.cpus`, which also pins CACHE's thread.
  - `cache.direct_io` retires: every expert read is O_DIRECT; `DirectReader`'s fallback to buffered reads stays automatic.
  - `cache.staging_mib` becomes `reader.part_kib`: a Promotion part is cut at whole 69,632 B staging units (60 = 4,177,920 B at the default), and `cache.verify_checksums` hashes a matrix across its parts with the streaming XXH3 (§ 5.3).
  - `cache.staging_buffers` becomes the parts in flight (4, fixed).
  - The `io_cpus_ignored` warning becomes `reader_cpus_ignored`, which CACHE gives once for its thread.
  - `memory.lock_host_variants` changes meaning (HOST-CUTOVER, above): a failed lock is `startup_failed`, and v1's lock-failure warning retires with the lock thread.
  - `engram.cpus` changes its default to the service CPUs (READER, with § 2's rule).
- **Defaults:** FINAL-BENCH's hardware table (decision 19; `docs/engine.md` § Hardware defaults) gives `host.form`, `prefill.chunk_tokens`, `prefill.sweep_tokens` and `prefill.layer_skip` per row; `placement.policy` `tiered` and `placement.tiered.swap_io_budget` 4 MiB are built-in defaults, since every row chose them.

**Decision 18: the keys under their owners' prefixes, with `reader.*` and `moe.*` new.** *Why:* § 1.1's rule (`002-ENGINE/plan.md` decision 19) gives each key the component that parses it, and the reader's keys cover reads that CACHE no longer makes alone. *Rejected:* keeping the `cache.*` I/O keys (they would configure the reader from the Expert Cache's prefix); a `replicas.*` prefix (REPLICAS is part of READER's namespace and pools).

**Decision 19: hardware-dependent defaults come from one compiled-in table.** ENGINE's config (`src/engine/hardware_defaults.{hpp,cpp}`) holds rows keyed by (physical cores in the startup affinity mask, resolved cap); the row is the one with the largest measured core count ≤ the cores and, among its rows, the largest measured cap ≤ the cap (the smallest where none is: 8 cores, 128 GiB). A table value replaces only a built-in default: the file, `--set` and Reproducible Mode win over it, and the `config` event gives its source as `hardware`. Values are per Host Form. Every key FINAL-BENCH tunes uses it, `prefill.chunk_tokens` included, and the CPU lists of § 2 stay a rule over the topology (`../FINAL-BENCH/spec.md` § Hardware defaults; FINAL-BENCH builds and fills it). *Why:* one lookup at config resolution keeps every key's precedence as today, and the table is reviewable in one place. *Rejected:* per-key "auto" rules (each Issue would invent its own); a defaults file in the Model Directory (the defaults belong to the build, not to the model).

**Decision 25: `prefill.sweep_tokens`, by default "auto": a 32,768-row sweep where some expert is Offline at open.** ENGINE resolves it at step `memory`: the ledger is split without the sweep's entries; if the Host Cache it leaves cannot hold every record of the Host Form, "auto" is 32,768 and the ledger is split again with them (it only shrinks the Host Cache, so experts stay Offline), else the key is `prefill.chunk_tokens`. In Reproducible Mode at `sessions` > 1 no sweep can run (§ 8.2.5), so "auto" is the chunk there too. A set int skips both splits, and its failure is the usual `startup_failed`; when the second split of "auto" fails, "auto" is the chunk with the first split, so a cap that starts without sweeps still starts. `resolve_sweep` (`src/engine/memory_ledger.cpp`) is the rule. The resolved value goes into the `memory_ledger` event, as `sweep_tokens`: that event is written at the step that resolves it, while the `config` event is written before the backend is built (`app/main.cpp`). A FINAL-BENCH hardware row may set an int for it (decision 19). At MXFP4 / 64 GB a 32,768-token prompt is then one sweep, for ≈ 230 slots (§ 4.4). *Why:* the sweep pays only where prefill reads the SSD; with every Host Variant resident it saves at most RAM reads of the same records and would cost the slots in every decode step. 32,768 is the Acceptance cell's prompt, and the device holds its store. The rule is a function of the configuration resolved before the device opens, like `prefill.stream_slots`' "auto", not a tuned hardware value, which decision 19 keeps in the table. *Rejected:* 32,768 for every configuration (an all-resident run would lose ≈ 230 slots for nothing); off by default (the MXFP4 / 64 GB cell would need a setting to gain); the whole `context_length` (131,072 rows would take ≈ 960 slots, more than the Expert Cache's 824); an int of rows that need not divide by R (the last chunk of every sweep would be short).

## Experiments

E1–E7 and E9–E11 ran on this machine's p150a on 2026-11-01; E8 was settled by reading the validation code, with no device run. They were built against the installed Debug packages `0.81.0~dev20261013+1133.962a1f71e6` (C++: `find_package(tt-nn CONFIG REQUIRED)`, like ttiom; Python: `$TT_METAL_PYTHON` with ttnn from `$TT_METAL_SRC` at the same commit), each device command under `scripts/device-run --device --timeout <s> --`. Sources, logs and full results are in the Issue Directory, `.cswd/issues/002-ENGINE/ARCH/experiments/E<n>/` (not committed); `experiments/budget.py` derives the numbers of §§ 4–5 and `experiments/estimate.py` those of § 3.8. Host-side times from Debug packages are upper bounds; device times come from Metal trace replays.

| ID | Question | Command | Shapes | Result | Conclusion |
|---|---|---|---|---|---|
| E1 | Does `sparse_sdpa` match kernel.py `sparse_attn` at decode and score shapes, and how fast is it? | `$TT_METAL_PYTHON E1/e1_e6_attention.py e1` | q `[1,64,S,512]`, S = 1/16/32; one KV group `[1,1,66304,512]` bf16; indices `[1,1,S,640]`: window, compressed, sentinel tail; sinks `[1,1,1,64]` | PCC 0.99978–0.99979, max abs error 0.0029 against a torch port; 52.5 / 79.0 / 87.8 µs per call; sentinels between valid entries give garbage | fits; valid entries first, one KV tensor per KV group (§ 3.3) |
| E2 | `sparse_matmul` over a slot tensor `[1,S,K,N]` in bfp4_b/bfp8_b at M = 32 and prefill sizes, against per-slot `matmul`; recompiles? | `$TT_METAL_PYTHON E2/e2_sparse_matmul.py {gate,down,chunk}`, `E2/e2b_grouped.py` | S = 16, 6 active slots; gate `[5120,2304]`, down `[2304,5120]`; x `[1,1,32,K]`; prefill `[1,1,512,K]` and grouped `[1,n,Mg,K]` | M = 32: indexed 185 / 268 µs (gate, bfp4_b / bfp8_b; 215–281 GB/s), scan 203 / 274 µs, 6 × `matmul` 566 µs; down 165 / 216 µs; new index or mask values: no recompile; new `num_active`: one new program; grouped prefill ≈ 25 / 17 TFLOPS; dense-A M = 512 with the 1D config 4.9 ms | scan mode for the 32-row shape (one trace for any picks), grouped rows for prefill (§ 5.2) |
| E3 | Write one slot on CQ1 from another thread while CQ0 computes and replays traces; event order? | `build/e3_cq1` | `[1,4,5120,2304]` bfp4_b slots, 6,635,520 B each; indexed `sparse_matmul` over slots {0,1}; 20-call trace; 60 writes of slot 3 | all results correct (rel-L2 0.0023 vs host fp32); CQ1 writes 6.54 GB/s alone and while CQ0 replays; replay 1.263 → 1.287 ms; write call returns in 0.5 ms; `pack_as_bfp4_tiles` wants tile-ordered input | Promotion protocol of § 5.3: CQ1 waits on CQ0's commit event, CQ0 waits on CQ1's ready event |
| E4 | Usable DRAM after open with the planned trace region | `build/e4_dram <trace_mib> <cqs> 0 1` | trace 0 / 128 / 512 MiB, 1–2 CQs; allocator statistics and an allocation probe | 4,272,341,376 B per bank allocatable; trace region costs its size; a second CQ costs nothing; grid 11×10; ETH dispatch aborts | usable 34,044,513,280 B with 128 MiB of trace (§ 4.1) |
| E5 | Latency of small reads and writes, throughput of slot-sized writes | `build/e5_pcie` | 64 B–64 KiB row-major; 6.6, 8.3, 12.5 MB and 32 MiB, tiled interleaved and one-page | event round trip 17.6 µs; small write + Finish 28–30 µs, blocking read 29 µs, write then read 36–40 µs; tiled writes 6.50–6.64 GB/s, reads 6.36–6.48 GB/s; one-page writes 2 GB/s | ≈ 35 µs per round trip in § 3.8; slots must be paged (TILE, interleaved) |
| E6 | One trace with position-dependent ops replayed at two positions | `$TT_METAL_PYTHON E1/e1_e6_attention.py e6` | RoPE by `embedding(position)` on `[32, 4096]`; `topk_large_indices(k = 512, valid_length_tensor)` over `[32, 4096]`; `sparse_sdpa` over `[1,1,4096,512]` | replays at 700, 3,001, 700 bitwise equal to eager runs; indices below the valid length; no new program after capture | per-step values as device tensors (§ 6.2) |
| E7 | Can ttiom's CMake build and run an out-of-tree TTNN device op with its own kernels? How are kernels found? | `build/E7/e7_op file` and `... source`, run from `/tmp` without `TT_METAL_KERNEL_PATH` | bf16 `[64, 2048]`, SFPU negate, 3 launches | builds against the installed headers; both absolute `FILE_PATH` and `SOURCE_CODE` exact; one program for 3 launches; `Tensor&` in `tensor_args_t` and empty attributes do not compile | ttiom device ops are out-of-tree, kernels embedded as source (§ 1.4) |
| E8 | Do `topk`/`sort` take fp32 384-wide scores? | read `reduction/topk/device/topk_device_operation.cpp` 160–260 (no device run) | — | FLOAT32 accepted (UINT32 indices), width ≥ 64, 32-row height, stable ties on Blackhole; headers not installed | top-k on the host (§ 3.4) |
| E9 | What does the per-layer write feeding the next traced segment cost on the critical path: the whole 32-row TILE tensor, or the valid row into a row-major staging tensor tilized on the device? Is the fp32 tilize exact and traceable? | `build/e9_rowwrite` | fp32 `[32, 5120]` TILE (655,360 B) and ROW_MAJOR (pages of 20,480 B); bf16 `[32, 5120]`; one iteration = write, replay, blocking read of one `[5,504]` fp32 staging row; 500 iterations, medians | baseline 37.6 µs; whole fp32 write +124.7 µs; one row + `tilize_with_zero_padding` + `add` +28–30 µs (write 14 µs, tilize 15.6 µs device time); whole bf16 write +70 µs; row writes and tilize exact (0 of 163,840 differ) | decode writes the valid rows only; round trip 0.06 ms per layer; ≈ 4 ms per token saved (§§ 3.7, 3.8) |
| E10 | Which host threads does the device open create, with which CPU mask? Does CQ1's completion reader poll during slot writes when E_ready is device-only? Does CQ0's wait on it order the next read? | `build/e10_threads`, with the default environment, `TT_METAL_INSPECTOR_RPC=0` and `TT_METAL_INSPECTOR=0` | open with 128 MiB of trace and 2 CQs, the opening thread masked to CPUs 16–31; per variant 20 Promotions of a 6,635,520 B bfp4_b slot (two paced half writes or one write; E_ready device-only or recorded to the host), each followed by CQ0's wait on E_ready and a read of the slot | the open creates 36 unnamed threads (35 without the RPC server), all with the opener's mask: 2 readers, the RPC server, 32 JIT build workers, 1 in `epoll_wait`. CQ1's reader runs 0.000 ms with a device-only E_ready, 5.4–6.8 ms (≈ 0.3 ms per Promotion) with a host-notified one; no stale read; committing at once holds CQ0 ≈ 0.31 ms (paced), ≤ 0.65 ms (one write) | open under the siblings' mask; nothing on CQ1 recorded to the host; commit with no event query (§§ 2, 5.3) |
| E11 | How long does the step thread wait for the MeshDevice's API mutex in a decode-like loop while the I/O thread writes Promotions back to back on CQ1, by write-call size, with and without a write gate? Which threads exist before `main`, and does `sched_setaffinity` move them? | `build/e11_mutex 12` | threads listed at the start of `main()`, then moved to CPUs 16–31; a step of 40 layers: replay A (0.67 ms of device work), blocking 22,016 B readback, 2 small writes, replay B (0.27 ms), a 1.121 ms spin for the Cold Experts, a 20,480 B row write; then replay H (2.6 ms) and a 128 B readback. I/O thread: 16 MiB chunks ready at 1.8 GB/s, written into a `[1,4,5120,2304]` bfp4_b slot tensor in calls of one matrix, ≤ 1 MiB or ≤ 256 KiB; 11 steps per variant, two passes | 4 threads named `Tracy` before `main`, CPUs 0–31, all moved. Step 76.8 ms without Promotions. Without a gate: +1.7–1.9 ms per step with whole-matrix calls, +1.5 ms at ≤ 1 MiB, +5.1 ms at ≤ 256 KiB, with single small CQ0 calls waiting 1.1–1.4 ms. With the gate: +0.8 ms at ≤ 256 KiB (0.11 ms of it at gate closes, each ≤ 0.025 ms), +1.4 ms at ≤ 1 MiB; no CQ0 call slower than without Promotions; the I/O thread kept 1.78–1.79 GB/s in every variant | the I/O thread calls tt-metal only while the write gate is open, in write calls of ≤ 256 KiB; ENGINE moves the threads from before `main` to `threads.aux_cpus` (§§ 2, 3.8, 5.3) |

**Assumptions left by the experiments** (each with the Sub-issue that confirms it):

| Assumption | Used in | Confirmed by |
|---|---|---|
| A 128 MiB trace region holds the 81 captures of the 32-row shape | §§ 4, 6 | DENSE (STACK): measured 102,711,296 B (98.0 MiB) at the 40-layer capture with the Padding hooks; default 160 MiB (§ 6.3) |
| Dense bf16 matmuls at M = 32 stream weights at ≈ 350 GB/s | § 3.8 | DENSE (STACK): every dense weight is bf16 on the device; at R = 32 in a trace of 100 calls, the large matmuls stream 381–410 GB/s (`wq_b` and `wo_b`, 84 MB each; Shared Expert `w2`, 24 MB; the head, 1.3 GB, 394 GB/s), `w1`/`w3` 249 GB/s, grouped `wo_a` 150 GB/s, and the small ones 56–172 GB/s (`wq_a`, `wkv`, the router gate, 4–13 MB, bound by the call, not DRAM); segment replays after a Decode step, median over the 40 layers: A_L 5.10 ms, B_L 0.32 ms, H 5.98 ms (§ 3.8: A 1.0 ms, Shared Expert 0.21 ms, head 3.8 ms). Re-deriving § 3.8 is PERF's (Breakdown) |
| Decode hit rate ≈ 0.3 with 766 Hot Experts | § 3.8 | EVAL (speed runs, `diag` hit share) and PERF |
| Scratch sizes of § 4.4 | § 4 | DENSE (RUNTIME), DEVEXP, ENGRAM: the real buffers |
| The step tables' allocated bytes follow tt-metal's bank rule for interleaved DRAM buffers (computed from the allocator code, not measured) | §§ 3.7, 4 | DENSE (RUNTIME), its memory report |
| Round trip ≈ 0.06 ms per layer: readback ≈ 30 µs, valid-row write and tilize ≈ 29 µs (Debug packages, E9) | § 3.8 | PERF, on a release build if one is used |
| The Cold rate on 14 cores equals Strata's 16-thread figure (at 14/16 of it, 10 tok/s needs h ≥ 0.36) | § 3.8 | HOSTEXP (`hostexp_bench`), PERF |
| tt-metal creates all its threads inside the open, so none starts later from the step thread pinned to CPU 0 (E10, installed build) | § 2 | DENSE (DEVICE), `dense_device_threads` |
| Back-to-back Promotions cost ≈ 1% of a decode step with the write gate, and the Cold Experts' time per layer leaves the I/O thread enough open gate to keep the SSD's pace (E11, stand-in segments on the Debug packages) | §§ 2, 3.8, 5.3 | CACHE (its Promotion throughput test, run beside a decode-like CQ0 loop) and PERF (Breakdown) |
| The only threads before ENGINE's first thread are the libraries' load-time threads (Tracy's 4 with these packages) | § 2 | DENSE (DEVICE), `dense_device_threads` |

**BATCH's experiments** (`002-ENGINE/BATCH/DESIGN`, § 8.2): B1 ran on this machine's p150a on 2026-11-13 (load 12.5), built against the installed RelWithDebInfo packages, tt-metal `ttiom/main` 21dfb03a74 (C++, `find_package(tt-nn CONFIG REQUIRED)`), under `scripts/device-run --device --timeout 600 --`; its times are not comparable one to one with the E-rows' Debug ones. Sources and logs are in `.cswd/issues/002-ENGINE/BATCH/DESIGN/experiments/B<n>/` (not committed). `experiments/B0/batch_budget.py` derives the numbers of § 8.2.1 and `batch_estimate.py` the estimates of § 8.2.5 (no device).

| ID | Question | Command | Shapes | Result | Conclusion |
|---|---|---|---|---|---|
| B1 | Does `indexer_score_dsa` scale with the scored span when one key tensor holds 32 Sessions' regions, and is a row's score independent of `kv_len` and the other rows? Does `topk_large_indices` with one valid length keep a row's picks? | `build/b1_indexer` | q `[1,32,32,128]` and keys `[1,1,524320,128]` bfp8_b (FP4 values), weights `[1,1,32,32]` bf16, the engine's arguments (HiFi2, `chunk_start_idx` T − 32, `kv_len_tensor`, `row_kv_len_tensor`); one trace of 10 calls replayed with `kv_len` 4,096 … 524,288 written between replays; top-512 over `[32,16384]` bf16 of 64 levels | score 71.0 / 150.1 / 279.1 / 512.7 / 1,002.0 / 1,950.6 / 3,851.8 µs a call at 4K / 16K / 32K / 64K / 128K / 256K / 512K columns (≈ 41 µs + 7.27 ns a column); score + top-512 92.0 … 6,076.8 µs; row 0's 4,096 scores 0 differing between `kv_len` 524,288 and 4,096 with the other 31 rows' q, weights and lengths changed; top-512 of row 0: 0 of 512 differ when the other rows change, 503 (304 as a set) when the valid length grows from 4,096 to 16,384 with row 0 −inf past 4,096 | one scorer call over the span per index source; the top-k needs a per-row range (`TTMETAL-TOPK-ROW-RANGE`, § 8.2.3) |

## Open issues

**Proposed tt-metal Issue.**

- `TTMETAL-DEV-HEADERS`: the installed `tt-nn-dev` lacks headers whose symbols `_ttnncpp.so` exports: `reduction/{topk,sampling,manual_seed,moe}`, `data_movement/{sort,gather,scatter,tilize,split,stack,squeeze,unsqueeze,view,clone,move,narrow,roll,expand,repeat_interleave,indexed_fill,non_zero_indices,reshape_on_device,moe_routing_remap,moe_expert_token_remap}`, `normalization/{rmsnorm_distributed,layernorm_distributed,groupnorm,batch_norm}` (`research/arch-planning-facts.md` § 2). Expected: every public op's header under `/usr/include/ttnn/operations/`. Proving test: a C++ program including `ttnn/operations/reduction/sampling/sampling.hpp` and calling `ttnn::sampling` builds against the packages. ttiom may need `topk.hpp` and `gather.hpp`; sampling runs on the host (§ 3.6), so it needs neither `sampling.hpp` nor `manual_seed.hpp`. Workaround meanwhile: declare the function from the same commit's source header in a ttiom compatibility header. Proposed as a sibling of DENSE.

**Changes to sibling Specs' interfaces** (ARCH decides; the Driver propagates them):

| Spec | Section | Change |
|---|---|---|
| `002-ENGINE/DENSE` | § Interfaces | `ttiom::dense::open_device(const DeviceConfig&)` opens the MeshDevice (trace region, 2 CQs) with the calling thread's CPU mask set to `DeviceConfig::metal_thread_cpus` and restored after, so every thread tt-metal creates there starts on the SMT siblings. New: `ttiom::dense::move_other_threads(std::span<const int> cpus)` sets the CPU mask of every thread of the process except the caller; ENGINE calls it at startup for the threads the libraries start when the program loads (Tracy's 4). RUNTIME's first device test calls it first, as ENGINE does, then lists the threads after the open and the warm-up and fails if a thread ttiom did not start may run on `threads.step_cpu` or `host.cpus`. `LayerStack::open` takes `ttnn::MeshDevice&` as its first parameter; ENGINE holds the device (§§ 1.3, 2). |
| `002-ENGINE/DENSE` | § Interfaces (hooks, call order) | `MoeHook::routed` becomes the phases `route` (host), `hot` (device), `cold` (host), `combine` (device); `EngramHook::apply` becomes `upload` (host) and `add` (device). `MoeInput` keeps only host data; the device phases take `MoeDeviceInput` (`layer`, `x_fp8`). Device phases enqueue device work only and are captured; host phases run between replays. Call order per block: Engram `upload`; segment A (MoE `combine` of the previous layer, Shared + routed, `hc_post`, Engram `add`, attention, router); readback and top-6; MoE `route`; segment B (Shared Expert, then MoE `hot`); MoE `cold`. The Shared Expert is enqueued after `route`, not before the MoE call (§ 1.5). |
| `002-ENGINE/DENSE` | § Interfaces, § Memory | The embedding rows are written as valid rows into a row-major bf16 staging tensor, zero-filled when it is allocated, and tilized at the head of segment A_0; rows that turn into padding are zeroed (§ 3.7, E9). |
| `002-ENGINE/DENSE` | § Memory, § TTNN ops | One row-major KV tensor per KV group (window rings + compressed rows) for `sparse_sdpa`, index lists with a sentinel tail (§ 3.3); trace capture at the end of `open`, after the hooks' `prepare`, warm-up and capture with no host phase in between, `reset()` after (§ 4.3, § 6.3). |
| `002-ENGINE/DENSE` | § Numerics (router) | Top-6, bias and weight normalization run on the host from fp32 scores read back with `x` in one staging readback (§ 3.4). |
| `002-ENGINE/DENSE` | § Modes and state | A prefill step of ≤ 32 rows runs at the 32-row shape, not padded to `prefill_rows` (§ 3.1). |
| `002-ENGINE/ENGINE` | § Configuration keys | Defaults: `prefill.chunk_tokens` 2048, `host.cpus` "2-15". New keys: `device.trace_region_mib` (160), `threads.step_cpu` (0), `threads.aux_cpus` ("16-31"; ENGINE's auxiliary threads, and through `DeviceConfig::metal_thread_cpus` every thread tt-metal creates in the open), `cache.io_cpus` ("1"), `cache.write_kib` (256), `engram.cpus` ("18-31") (§ 2). ENGINE opens the device through `dense::open_device` (§ 1.3). § Startup, step 1: once the config is read and before the stdin reader, watchdog and signal threads start, ENGINE calls `dense::move_other_threads(threads.aux_cpus)`, which moves the threads the libraries started at load (Tracy's 4) to the siblings (§ 2). |
| `002-ENGINE/CACHE` | § Slots, § Promotion pipeline | Slot tensors per (layer, matrix), DRAM-interleaved (§ 5.2); writes on CQ1 by `ttnn::copy_to_device(CQ1, bytes, tensor, BufferRegion)`; the two-event protocol of § 5.3: E_free recorded on CQ0 at commit and E_ready on CQ1 after the last write, both device-only; the commit takes every Promotion on the ready list with no event query and makes CQ0 wait for its E_ready on the device; `wait_initial_load()` waits until every initial load's writes are enqueued, then commits them; `upload_ms` ends when the last write call returns. The writes go through CQ1's issue ring from plain staging buffers, never as a pinned transfer (a non-blocking pinned write records a host event that CQ1's reader would poll), so § Promotion pipeline drops `experimental::PinnedMemory::Create`. Both queues share the MeshDevice's API mutex on the host, so the I/O thread makes every tt-metal call (writes, E_free waits, E_ready records) only while the write gate is open. The gate's methods are new: `ExpertCache::pause_writes()`, which stops new calls and returns once the current one has returned, and `resume_writes()`. Each write call carries at most `cache.write_kib` (256 KiB, whole pages; new key). The Spec's "a step never waits for a Promotion" holds for a Promotion's completion; on the host a step waits at most one write call at each gate close (§§ 2, 5.3, E11); initial loads take the slots of their layer in `Placement::loads` order (i-th load → slot i), so Reproducible Mode's slot order repeats (§§ 3.4, 5.3); new key `cache.io_cpus`. |
| `002-ENGINE/DEVEXP` | § Interfaces | `HotExpertFfn::run` splits into a host part that writes the pick tables (called from MoE `route`) and a device part that only enqueues the FFN (called from MoE `hot`, captured at the 32-row shape). The scan outputs are sized for the largest layer's slot count, allocated after `Policy::initial()` (a constructor argument or a second allocation call, plus a size query MOE uses before), § 4.3. |
| `002-ENGINE/ROUNDING` | § Interfaces, § Implementation | Ops as out-of-tree descriptor-style device operations with kernels embedded as `SOURCE_CODE`; interleaved inputs only (§ 1.4). |
| `002-ENGINE/ENGRAM` | § Interfaces, § Device add | `EngramStage::apply` becomes `upload` (host: wait for the layer's rows, write the valid rows into a row-major bf16 staging tensor, zero-filled when `prepare` allocates it, and zero the rows that turned into padding) and `add` (device only: tilize, FP8 rounding, `wkv`, gate, add; captured in segments A_1 and A_14) (§§ 1.5, 3.5). |
| `002-ENGINE/ENGRAM` | § CPU lookup | Reader threads on `engram.cpus` ("18-31") (§ 2). |
| `002-ENGINE/MOE` | § Interfaces, § Per-layer step | `routed()` becomes the four phases of § 1.5: `route` (split, pick tables), `hot` (`HotExpertFfn`'s device part into the Hot sum), `cold` (Cold Experts, then the Cold sum's valid rows into a row-major fp32 staging tensor, zero-filled when `prepare` allocates it, zeros for a row without a Cold pick; `Policy::observe`, counts), `combine` (tilize, out = Hot + Cold). No write-into-`out` shortcuts at the 32-row shape; the Cold sum is written in every 32-row step; `layer_ms` runs from `route` to `route`, and `TraceRecorder::step` for layer L runs when it ends, at layer L+1's `route` or at `end` (§§ 1.5, 3.4, 9). `prepare` leaves the pick tables zeroed and sizes the scan outputs with the repeated `Policy::initial()` of § 4.3. MOE drives CACHE's write gate: `begin` calls `pause_writes()` before the commit, `end` calls `resume_writes()` after the swap tick, and `cold` resumes it just before `ColdExpertFfn::run` and pauses it after the pool returns, before the L3 write (§ 2). |
| `002-ENGINE/LOADER` | § Scope | Headers in `include/ttiom/loader/` (§ 1.1). |

**Other open points.**

- **POLICY's leftover rule** gives layer 0 all leftover slots (26 against 20 elsewhere, § 5.1), as Strata does. A round-robin leftover would spread them, and would shrink the 32-row scan outputs, which follow the largest layer (29 MB at 26 slots, 23 MB at 21); whether that is better is POLICY's (or PLACEMENT's) question. ARCH keeps the copy of Strata.
- **`indexer_score_dsa`** on the 1×1 mesh: checked by DENSE/INDEXER (§ 7 row 13), at HiFi2 with bf16 DEST, 7.5e-3 rel. L2 to fp64.
- **Glossary:** the terms below await a Docs follow-up (`002-ENGINE/DOCS` is done); the three-tier terms that `docs/EXPERT-PLACEMENT.md` uses are in `GLOSSARY.md`.

**BATCH (§ 8.2; `002-ENGINE/BATCH/DESIGN` proposes, the Driver captures under `002-ENGINE/BATCH/ROWS`).**

- `TTMETAL-TOPK-ROW-RANGE`: `topk_large_indices` with an optional `row_range_tensor` `[R, 2]` u32 ROW_MAJOR in DRAM (start, length per row, read on the device at each dispatch, so a trace replays it), instead of `valid_length_tensor`. Expected: row r reads only columns `[start_r, start_r + length_r)` of its row, with work in proportion to its length; its k ids are absolute (start_r + j), −inf lanes `0xFFFFFFFF` as now; and its ids, order included, equal `start_r` + the ids of the same `length_r` values in a one-row input at columns `[0, length_r)` with `valid_length` `length_r`, whatever the other rows' values, ranges and the row count (the row-to-core split must not change a row's bits). Proving test: in tt-metal's `topk_large_indices` tests, 32 rows of tied bf16 values (64 levels) at distinct starts and lengths (including length 0 < k and a length past 2¹⁷), each row compared bit for bit with its one-row call, eager and replayed in a trace with the ranges rewritten between replays. ttiom needs it at k = 512 (rows of the top-512) and k = 2,048 (layer 20's blocks), § 8.2.3.
- `OP-INDEX-CANDIDATES-ROW-RANGE` (ttiom op change): `candidate_block_maxima` and `mask_candidate_blocks` take the same per-row `[start, length)` table instead of one `valid_len`; a row's output over its range equals the v1 call on that row's region alone (`test_index_candidates.cpp`).
- Not proposed (rejected in § 8.2.3): `OP-INDEX-LIST-ROW-BASE` (only the per-session fallback of the top-k would need it), `TTMETAL-INDEXER-ROW-START`, `OP-COMPRESSOR-PARTNER`.

**Changes to BATCH's sibling Specs** (DESIGN decides; the Driver propagates them):

| Spec | Section | Change |
|---|---|---|
| `002-ENGINE/BATCH/ROWS` | § Split | `OP-INDEX-LIST-ROW-BASE`, `TTMETAL-INDEXER-ROW-START` and `OP-COMPRESSOR-PARTNER` are dropped; `TTMETAL-TOPK-ROW-VALID-LEN` becomes `TTMETAL-TOPK-ROW-RANGE`; `OP-INDEX-CANDIDATES-ROW-RANGE` and a "rings and chunk ring" part are added; the parts and tests are § 8.2.9's |
| `002-ENGINE/BATCH/ROWS` | § Scope (per-session KV) | the index keys' TILE copy moves from `Runtime::shared` into `KvState`; Sessions are regions inside each KV Group tensor, rings of 160 slots plus one chunk ring at `sessions` > 1 (§ 8.2.2) |
| `002-ENGINE/BATCH/MOE-SESSIONS` | § Interfaces | the per-row fields are `Step::sessions` (`int32_t`), `positions` (`int64_t`) and `modes` (`Mode`), set together; a mixed step's `mode` and `start_pos` are row 0's (§ 8.2.4) |
| `002-ENGINE/BATCH/ENGRAM-SESSIONS` | § Interfaces | the same field names; its consecutive-rows need is `check_step` rule 3 (§ 8.2.4) |
| `002-ENGINE/BATCH/SCHEDULER` | § Request loop (Steps), § Backend seam | the step choice follows § 8.2.5: chunks and 32-row steps alternate, chunk turns round-robin among prefilling Sessions, parts oldest-ready first and never split, one part per Session per step, rows ordered score windows, short prompts, decode rows; a part is decode 1, score ≤ 16, short prompt ≤ 32 rows; `docs/engine.md`'s `prefill.chunk_tokens` row recommends 512 at `sessions` > 1 for decode latency |
| `002-ENGINE/BATCH/DEVICE-BACKEND` | § Seam calls (floor check), § engine_sessions4 | the floor is 2 slots in every layer (the Placement's smallest layer); run 3's configuration is `sessions=32` at the default `context_length` 131,072 (15.15 GB of KV allocated, 40 slots, a layer with 0); a mixed `window` step sets `modes` per row and `logit_rows` for the score parts (§§ 8.2.1, 8.2.4) |
| `002-ENGINE/BATCH/TESTS` | § The four checks, § The reports | every `sessions=32` case also sets `context_length=4096` (the default 131,072 fails at startup at 32 Sessions); `batch_bench` runs N = 1, 8, 32 at `context_length` 131,072, 16,384 and 4,096 (591, 591 and 584 slots, § 8.2.1) |

## Proposed glossary terms

**Slot**:
A place in the Expert Cache that holds one Hot Expert's gate, up and down pages.

**Spare Slot**:
The one free Slot per swapping layer that a Promotion writes into while every other Slot of the layer serves steps.

**Write Gate**:
The switch through which the Step Thread lets CACHE's Promotion thread call tt-metal only while the step makes no device call that the device waits for.

**Session**:
One of the engine's `sessions` sets of per-request device and host state (KV region, positions, compressor state, Engram look-back, MoE counters) in which one request runs from admission to its final.

**Session Limit**:
The number of Sessions the engine serves at once, the `sessions` key; further requests queue.

**Part**:
A request's rows in one shared 32-row step: a decode row, a Score Window or a prompt tail of at most 32 rows.

**Service Core**:
The core whose CPUs run the reader's pools, CACHE's Promotion thread, the Fill and the Engram readers, apart from the Step Thread's and the workers' cores.

**Drive Pool**:
The reader's pread threads of one drive, as many as its queue depth, with one queue per priority.

**Reader Calibration**:
The command that measures each drive's queue depth, rate and single-record latency and stores them beside the packs.
