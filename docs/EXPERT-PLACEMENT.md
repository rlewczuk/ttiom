# Expert placement

Where ttiom keeps DeepSeek-V4.1-Flash's Routed Experts, how they move between the card, host RAM and the SSD, and how the defaults for a machine are chosen. It is written for a reader who knows Mixture-of-Experts models but not this engine. Terms are those of `GLOSSARY.md`; the detail is in `docs/architecture.md` § 10, the keys in `docs/engine.md`, the numbers in `docs/PERF.md` § SSD-Streaming matrix.

The model has 40 MoE layers of 384 Routed Experts each, and the router picks 6 per token and layer: 15,360 experts and 240 picks per token. One 32 GB card holds about 800 of them as Hot Experts. The rest are Cold Experts, computed on the CPU from Host Variants in host RAM, and when RAM cannot hold them all (the lossless MXFP4 form is 289 GB), the remainder are Offline Experts, read from the SSD when a step needs them. The engine serves one or up to 32 Sessions this way on 64-256 GB of RAM.

## 1. Three tiers

```
            Promotion (upload over PCIe)
  ┌──────────────────┐  ───────────────▶  ┌──────────────────┐
  │   Host Cache     │                    │   Expert Cache   │
  │ (host RAM, CPU)  │  ◀───────────────  │ (card, Hot, Coded│
  │ Host Variants in │      Eviction      │  Form)           │
  │ the Host Form    │                    └──────────────────┘
  └──────────────────┘                             ▲
     ▲     │  admission (Transient → resident)     │ Promotion read
     │     │  Host eviction (resident → free)      │ (IQ2_XS mode)
     │     ▼                                       │
  Demand Read, prefetch, Fill                      │
  ┌─────────────────────────────────────────────────┴─┐
  │ SSD: Host Pack (IQ2_XS) or Coded Pack (MXFP4 and  │
  │ every Promotion read); Model Directory + Replicas │
  └───────────────────────────────────────────────────┘
```

- **Expert Cache** (device): Hot Experts in Coded Form, computed on the card by `mxfp4_matmul`. Slots are fixed per layer at startup; residency changes only at a Commit between steps.
- **Host Cache** (host RAM): Host Variants in the run's Host Form, computed on the CPU by the Host Form's kernel. One pinned region of fixed slots, sized by the Memory Ledger (§ 4).
- **Offline Experts** (disk): their Host Variant is in no Host Cache slot. Its record is read from the Host Form's pack into a free slot, then computed on the CPU like any Cold Expert.
- **Promotion:** a Cold Expert becomes Hot. Its Coded Form pages are uploaded into a free slot of its layer: read from the Coded Pack on the SSD, or, in MXFP4 mode, copied from its Host Cache slot, which holds the same bytes.
- **Eviction:** a Hot Expert becomes Cold, usually as the victim a Promotion replaces. Its RAM copy, if the Host Cache holds one, is a Duplicate and keeps it out of the Offline tier.
- **Demand Read:** a step's read of an Offline Expert it picked. It runs at the reader's highest priority, lands in a Reserve slot as a Transient, and the step's CPU job computes it as soon as it lands.
- **Admission:** at the Swap Tick the Placement Policy either admits a Transient (it becomes a resident Host Variant) or releases it. A released one lingers as a Lingering Transient until its slot is reused, so a second pick of it is still a RAM hit.
- **Commit:** finished Promotions become Hot, and their victims Cold, only at a step's begin, and the Host Cache's landed loads become resident there too, so every tier is fixed for the length of a step.
- **Why a miss never goes to the device.** Within a step the Expert Cache's residency is fixed (a slot cannot be reused before the next Commit), and a Promotion needs a victim, a slot write over PCIe and a Commit. The CPU can compute the expert as soon as its bytes are in RAM, in the same job as the step's other Cold Experts, so the device never waits for a read.
- Results are bit-identical whichever tier supplied a Cold Expert's bytes: each row sums its experts in ascending id, whatever order the reads land in.

**One layer of a decode step,** in order (the Step Thread, MOE's `route` and `cold`):

1. The router's scores come back from the card; the host takes the top 6 per row.
2. **The split:** each distinct pick is Hot (an Expert Cache slot), Host (a Host Cache slot: resident, a Transient, a Lingering Transient taken back, or still loading, whose read it joins) or Offline.
3. The opt-in skip rule may drop low-mass picks (§ 8); by default it does nothing.
4. Each Offline Expert leases a Reserve slot and gets a Demand Read; when the Reserve runs out, the rest go in Waves (§ 7).
5. One CPU job starts at once over the Host picks and the arriving ones, while the card runs the Shared Expert and the Hot Experts.
6. The step waits once, for that job; a Demand Read's latency shows as the job's **stall** beyond its resident work.
7. After the last layer, at the Swap Tick, the Policy decides; the Expert Cache and the Host Cache apply its decisions (§ 5), and finished Promotions commit at the next step's begin.

- **How the picks fall** in the matrix's decode: Hot Experts take 6-9 % of the picks under MXFP4 and at the smaller caps, and 35-38 % under IQ2_XS at the top cap, where the Policy can swap freely; the Host Cache takes most of the rest (`docs/PERF.md` § SSD-Streaming matrix, its Hot / Host / Offline column).

A request's `final.stats` counts its picks per tier (`hot_picks`, `host_picks`, `offline_picks`, `skipped_picks`), its stall (`stall_ms`) and the SSD bytes by class (`ssd_demand_bytes`, `ssd_promotion_bytes`, `ssd_prefetch_bytes`, `ssd_fill_bytes`); `timings.breakdown` splits them by phase.

More: `docs/architecture.md` § 10.1 (tiers), § 5.3 (Promotion), § 10.6 (miss path); `docs/engine.md` § Request statistics; `GLOSSARY.md` § Experts, § Host Cache and reads.

## 2. Host Forms

- A run has one Host Form, `host.form`: `iq2_xs` or `mxfp4`. Every Host Variant of the run is in it.
- The form is chosen once at startup (step `host_form`, `host::make_host_form`), before the device opens: `iq2_xs` without a Host Pack, or `mxfp4` on a CPU without its instruction set, fails the start there. The form tells the ledger its slot sizes and scratch, the Host Cache where each record is, and MOE the CPU kernel; nothing else differs between the two.
- **IQ2_XS** (lossy, small): one record per expert in the Host Pack (`host-pack.gguf`), the gate, up and down slices of the ISTA IQ2_XS quantization, back to back and 4 KiB-aligned. Records are 9,123,840-11,335,680 B, by the layer's tensor types, so its Host Cache has seven Size Classes. All 15,360 take ≈ 149 GB, which fits in a 160 GiB cap.
- **MXFP4** (lossless): the Host Variant is the expert's region of the Coded Pack, the same pages the card computes from, 18,800,640 B each, one Size Class; 289 GB in all, so part of it is always Offline here. No Host Pack is needed. Its CPU kernel is K-BF16: the E2M1 codes widened to bf16 with the block scale in the exponent and `vdpbf16ps` dot products (AVX-512 BF16 required; a CPU without it fails the start at step `host_form`).
- **The kernels share one sweep:** both forms run the same CPU job (quantize, gate + up, down per block), which starts an expert's gate and up once its record has landed and adds each expert's down blocks into the row in ascending id; the IQ2_XS kernel computes as v1's `ColdExpertFfn` did, from slot memory.
- **Bytes against quality:** IQ2_XS halves the bytes per expert, so twice as many experts fit and each read is half as long; it costs KL. On EVAL `default`, IQ2_XS gives KL about 0.080-0.094 against the Teacher and MXFP4 about 0.023-0.027 (`docs/PERF.md` § SSD-Streaming matrix). The KL limit of the defaults' rule is 0.0808 (§ 10), so IQ2_XS qualifies only where almost every pick hits a Hot Expert or a large RAM tier.
- **MXFP4 copies feed Promotions.** Since an MXFP4 slot holds Coded Form pages, a Promotion can upload a RAM copy and read nothing from the SSD (`HostBudget::copies_feed_promotions`). In IQ2_XS mode every Promotion reads the Coded Pack.
- **The lossless-only setting:** `host.form=mxfp4` with `moe.skip.candidates` `off` (its default). Hot Experts are lossless in every mode, so this run computes every expert from the checkpoint's own MXFP4 bits.
- **What the form does to the tiers,** in the matrix's decode (1 Session, one 660p):
  - at 64 GiB, about 8 % of the picks are Offline under IQ2_XS and 18-20 % under MXFP4, which reads about 4.8× the demand bytes per token;
  - at 128 GiB, under 1 % against about 7 %;
  - at the top cap, none against about 4.5 %.
  - A demand read takes about 7 ms for an IQ2_XS record and about 14.5 ms for an MXFP4 one on that drive, so MXFP4 decode stays SSD-bound wherever records are Offline.
- **Making the Host Pack:** `ttiom-convert host-pack` cuts it from the ISTA shards into an existing Model Directory. The engine never maps the shards; it opens them only for the tokenizer's metadata and their shape check.

More: `docs/architecture.md` § 10.5 (the Host-form seam); `docs/formats.md` § Host Pack, § Coded Pack; `docs/engine.md` `host.form`; `docs/PERF.md` § Host Pack records, § MXFP4 form.

## 3. Reader and Replicas

- **One reader** (`reader::Reader`) makes every expert read: Promotions, the Fill, prefetches and Demand Reads. It reads with O_DIRECT into the destination slot (a Host Cache slot, or the Expert Cache's staging buffers), never through the page cache.
- **A pread pool per drive** (whole disk). Its thread count is the drive's queue depth: from `ttiom --calibrate-reader`, which sweeps depths 1-16 and keeps the shallowest within 90 % of the peak rate, or `reader.depth`; 2 without a calibration (warning `reader_uncalibrated`). The Model Directory's 660p here calibrates at depth 1. The drive that holds `engram.gguf` runs one thread fewer (at least 1), so Engram's buffered reads keep a lane.
- **Priorities:** demand > cache > Promotion > prefetch (the Fill reads at prefetch priority; cache reads are the Prompt Cache's SSD Tier files, `docs/engine.md` § Prompt Cache, in parts on their dir's drive). Demand Reads go whole; Promotion, prefetch and Fill reads go in parts of at most 4 MiB (`reader.part_kib`), and a part starts only while no Demand Read is queued for that drive, so a Demand Read waits at most for the parts already in service.
- **Promotion reads** go through the same pools: CACHE's one Promotion thread reads each part (4,177,920 B, whole staging units) into one of 4 staging buffers and reads part i + 1 while it writes part i to the card, through the card's second command queue, only while the step makes no device call (the write gate).
- **Joins and cancels:** a Demand Read for an expert whose Fill or prefetch is in flight raises that read's priority instead of reading again. A cancel drops a read's unstarted parts; the Policy cancels prefetches it no longer wants.
- **Calibration** writes `.ttiom-reader-calibration.json` beside each pack copy, keyed by the drive's model and serial: its depth, its rate and the single-record latency per size. Run it once per machine on a quiet system (about 80 s per drive) and again after moving a pack to another drive. At run time the reader keeps a measured rate per drive, an exponentially weighted mean seeded with the calibrated one, so a drive that throttles (the SN3000 does) gets fewer reads.
- **The Prompt Cache's SSD dirs** (`prompt_cache.ssd.dirs`) belong on a drive that serves no expert reads (`packs` [] in the `reader` diag), not the Model Directory's drive nor the card's uplink drive when another is free (`docs/engine.md`, the key).
- **This machine's drives:** two 660ps at about 1.3-1.5 GB/s (the Model Directory's on `/v/data1`) and an SN3000 at 4.0-4.4 GB/s when cool; all three give about 7 GB/s together.
- **Replicas** (`reader.replica_dirs`): directories on other drives holding copies of the Coded Pack, the Host Pack or both, each checked against the manifest's size and header checksum at startup. Each read, or part, goes to the drive with the lowest expected completion time (its queued bytes at that priority or above, plus the read's, ÷ the drive's measured rate); `reader.replica_choice=round_robin` is there for comparison.
- **Replicas may hold subsets:** a drive with room for only one pack holds that one. With three Replicas, MXFP4 at 16 cores and 128 GiB decodes at 4.88 tok/s against 2.92 on one drive, and prefills at 201 against 80 tok/s; IQ2_XS gains little there, since few of its records are Offline.
- **Split Demand Reads** (one record cut over several drives) were measured and not adopted: the median demand latency rose 1.83× instead of falling by 15 %.
- **The drive shared with the card:** a drive behind the same PCIe uplink as the card is flagged in `Drive::card_links` (here `/v/data2`'s 660p, on the chipset). The flag is reported only; avoiding such drives during uploads was measured and not adopted (upload rate 0.91× against the ≥ 1.05× needed).

More: `docs/architecture.md` § 10.4; `docs/engine.md` § Reader calibration and the `reader.*` keys; `docs/PERF.md` § Reader calibration, § Replicas.

## 4. Cap and ledger

- **One cap** bounds all host RAM the engine uses, Engram's page cache included: `memory.cap_mib`, by default "auto" = min(RLIMIT_MEMLOCK, MemAvailable − 8 GiB) at startup. A set value is used as given, also above RLIMIT_MEMLOCK.
- **The cap and the lock:** "auto" is bounded by RLIMIT_MEMLOCK as well as by RAM, so it can fall short of what a machine's RAM would hold. Locking the Host Cache at a cap needs RLIMIT_MEMLOCK ≥ the cap; where the limit is lower, run with an explicit `memory.cap_mib` and `memory.lock_host_variants=false` (without swap the unlocked region stays in RAM, so the run is equivalent to a locked one). The MXFP4 "186 GB" decode floor is measured at an explicit cap of about 186 GB (173 GiB, `memory.cap_mib` 177,152): 4.17 tok/s (4.13–4.28) on 8 cores, unlocked, against 3.73 at a 160 GiB cap (the FINAL-BENCH matrix run), since every extra record removes Demand Reads. A cap below the one a cell needs is a cap gap, not an engine fault (FLOOR-MXFP4-TOP-BELOW-3-8; `docs/PERF.md` § SSD-Streaming matrix, the MXFP4 / 186 GB decode floor block).
- **The Memory Ledger** splits the cap once, before the device opens, and prints it as the `memory_ledger` event: fixed dense and scratch buffers, the prefill window and Prefill Sweep buffers (per row), Promotion staging, per-Session state, tt-metal's hugetlb page and libraries, the kernel's page tables and slab, a malloc margin, the Host Cache's metadata, the Host Form's scratch, and Engram's 1 GB page-cache allowance. The Host Cache gets what remains.
- **The split at a 160 GiB cap** (171,798,691,840 B, 1 Session, IQ2_XS, no sweep): the other entries take about 5.3 GB and the Host Cache entry is 166,449,840,128 B. IQ2_XS fills 150,309,363,712 B of it with every record plus the floors, and the rest stays unallocated; MXFP4 uses the whole entry for 8,836 records plus the floor.
- **Startup order:** the Model Directory, the Host Form, the reader (its pools and the Replica check), the Usage Profile, the ledger (the `memory_ledger` event; a cap too small fails here, before the device opens), then the device, the dense weights and the KV cache; then the Host Cache region is mapped, locked and its Reserve faulted in, and the Fill starts in the background; the Expert Cache is the last allocation and takes the card's remaining memory. After `ready` the initial Hot Experts load in the background too (`cache_loaded`).
- **Size Classes:** one per distinct record size of the Host Form (one for MXFP4, seven for IQ2_XS), with fixed slot counts. `placement::host_classes` gives each class the experts of the longest prefix of the Usage Profile's rank that fits, plus its Reserve floor. At 160 GiB, IQ2_XS holds every record, and MXFP4 8,836 of the 15,360 without a sweep (8,804 with the default 8,192-row sweep at 8 cores).
- **The Reserve:** free slots per class for Demand Reads and Stream Slots. Its floor is reader lanes + CPU workers (17 here: one drive of depth 1 and 16 workers); `tiered` keeps a target between the floor and 2 % of the class (`placement.tiered.reserve_max`), set from a moving average of the class's misses.
- **Start failures:** a cap below the other entries, or one whose Host Cache cannot hold the Reserve floors, is `startup_failed` at step `memory`, naming the bytes, `memory.cap_mib` and RLIMIT_MEMLOCK; a failed lock of the region is `startup_failed` `layer_stack: host_cache: …`. Any cap above the floors starts: what does not fit is Offline.
- **The cap is honoured:** the matrix ran every cell in a cgroup with `MemoryMax` equal to the cap; peak RSS stayed at or below 0.982 × the cap, the printed anonymous entries matched RSS within 1 %, and nothing was OOM-killed (`docs/PERF.md` § SSD-Streaming matrix).
- **Duplicates:** a Host Cache copy of a Hot Expert is reclaimed first, except each layer's Tail Duplicate, the copy of its next Eviction victim (`placement.tiered.tail_keep`, 1 per layer, so 40 in all). The tail keeps that Eviction from making the expert Offline.
- **The startup Fill:** after the region is mapped, a background thread reads the Policy's rank into the Host Cache, in bands of 256 in file order. Requests are served meanwhile; an expert not loaded yet is Offline, and a pick of one still loading joins its read. `host_cache_loaded` marks the end. Reproducible Mode waits for it before `ready`.

More: `docs/architecture.md` § 10.3 (Host Cache, Size Classes, Fill), § 10.8 (the ledger table); `docs/engine.md` `memory.cap_mib`, `memory.lock_host_variants`, § Startup; `docs/SETUP.md` § Locked-memory limit.

## 5. Placement Policy and `tiered`

- **One pure Policy decides both caches** (`placement::Policy`, `placement.policy`). MOE feeds it every layer's picks (`observe`) and, at each Swap Tick, the finished Promotions and Host loads, the tick's Transients and the reader's queue (`Tick`). Its `Decisions` hold Promotions, Evictions, Host Cache admissions, Host evictions, releases, Tail Duplicate changes, prefetches and cancels. The Host Cache and the Expert Cache only carry them out, so the whole placement replays from a routing trace and is golden-tested (ADR "The Placement Policy decides the RAM tier too").
- **What the Policy sees:** per layer and step, each row's picks, gate weights and tiers, with its Session, position and phase; per tick, the phase and token count, the Results with their measured read and upload times, the Host Cache's Transients in reuse order, and the reader's unstarted bytes per priority with each drive's measured rate. It sees no clock and no Host Cache internals, so its decisions are a function of what the trace records.
- **The Swap Tick** comes after every step with a decode or score row (one per step, whatever its Session count) and once after a Session's prompt. Chunk steps do not tick.
- **`static`:** decides nothing after the initial load and the Fill; every Transient is released. Reproducible Mode's policy.
- **`strata`:** StrataPolicy's Hot-tier swaps over a Host Cache filled in profile rank and never changed; every Transient is released. The control arm, and the policy whose goldens the others are checked against.
- **Heat:** Strata's per-expert counters, started from the Usage Profile scaled to 512 per layer (`placement.strata.heat_scale`), +1 per pick of a decode or score row (a prompt chunk adds its counts), and multiplied by 0.9 every 256 tokens (`decay`, `decay_tokens`). A swap needs the candidate's heat above the victim's × 1.25 + 1 (`margin`, `bonus`).
- **`tiered`** (the default): `strata`'s Hot tier unchanged, one heat over every expert, plus a rule per boundary. While the Host Cache holds every record, its gates are off and it decides exactly as `strata`.
- **Gates** (on while some class cannot hold all its records):
  - **G1:** in MXFP4 mode a Promotion's candidate must have a RAM copy, so a Promotion never reads the SSD after the initial load.
  - **G2:** a swap byte budget, `placement.tiered.swap_io_budget` (4 MiB per token) added to a credit capped at four records; each swap pays the SSD bytes it causes, swaps are served in descending gain, and none starts while the reader's unstarted Promotion bytes exceed two records.
  - **G3:** a Hot victim is demoted only once it holds a Host copy, which a low-priority tail prefetch supplies.
- **Host-tier admission:** a picked Transient is admitted into free room above the Reserve target, else in place of a non-tail Duplicate, else in place of the class's coldest unique resident u only if heat_t > heat_u + 1 (`host_margin` 1, `host_bonus` 1). A unique copy is never evicted for a Duplicate's sake or for a colder expert.
- **Host eviction order:** free slots first, then non-tail Duplicates (hottest first), then the coldest uniques. Tails, loading records and this tick's admissions are never evicted.
- **The tick's order:** `Policy::tick`; `HostCache::check`, which refuses an illegal decision before anything changes; in MXFP4 mode, pins on the RAM copies the tick's Promotions will upload; `ExpertCache::apply` (Promotions and Evictions to CACHE's thread); the Duplicate flags; `HostCache::apply` (Tail Duplicate flags, admissions, Host evictions, releases: state flips only); the prefetches and cancels to the reader; the Policy's heat copied for the next step's Waves. Nothing in it waits for the SSD or the card.
- **`tiered`'s own order within a tick:** Results, decay, swap credit, Reserve targets, tails, admissions, Reserve evictions, one tail prefetch, swaps, releases. The swaps come last so that G1 and G3 judge the RAM copies that remain after the tick's Host decisions.
- **Reproducible Mode** (`reproducible=true`): `static` in all three tiers, the Fill waited for, every Transient released, no prefetch, so tokens and logits repeat bit for bit and do not depend on the cap or the drives.
- **Tried and not adopted:** tuned `tiered` options (POLICY-ADOPT: best live gain +1.8 %, gate 3 %, `docs/PERF.md` § Placement Policy study); router lookahead into the Host Cache (LOOKAHEAD: +4.9 % predicted, gate 5 %); victim writeback (in replay, free swaps raised felt wait by 0.04-0.98 % and never lowered it, against a trigger of 5 % less, `docs/PERF.md` § Placement Policy study); token-scaled swap caps (TIERED-SWAPS-PER-TICK: live KL 0.08159 against 0.0808).

More: `docs/architecture.md` § 10.2 (types and `tiered`'s 14 rules), § 10.1 (Not built), § 9; `docs/engine.md` `placement.*`; `docs/PERF.md` § Placement Policy study; `docs/adr/005-ssd-streaming.md`.

## 6. Prefill streaming

- A **Chunk Step** is a step of more than 32 rows: a prompt chunk. It reads each needed Offline Expert once per chunk, in ascending expert id, which is file order in both packs, at demand priority.
- **Stream Slots:** the reads go through `prefill.stream_slots` slots per class ("auto" = reader lanes + CPU workers, 17 here), taken from the Reserve. A slot is reused as soon as its expert's last block is computed, so at most that many reads are in flight. The chunk displaces no resident, admits nothing and evicts nothing, so the decode working set survives the prompt; the Policy still counts the chunk's picks in its heat.
- **Why not admit a prompt's reads:** a 2,048-row chunk touches most experts of every layer, so admitting them would flush the decode working set. Measured, the Host Cache's decode hit rate after an 8,192-token prompt is 1.02-1.06 × the rate after a 64-token one.
- **No tick inside a prompt:** its chunks only count heat; the Session's prompt ticks once at its end, so Promotions it earns start after the prompt.
- **Chunk growth:** while no other Session has a part ready, a prompt call may take up to `prefill.sweep_tokens` rows; otherwise at most `prefill.shared_chunk_tokens` (2,048), so a decoding Session waits at most one shared-size chunk.
- **The Prefill Sweep** (built, LAYER-MAJOR-SWEEP): one call runs several chunks layer by layer, so each layer's Cold Experts run in one CPU job over all its rows and each Offline Expert is read once per sweep. Its trigger, prefill still bound by the SSD at MXFP4 / 64 GB, was met. With an 8,192-row sweep, MXFP4 prefill at 16 cores and 128 GiB goes from 26 to 82 tok/s.
- **The prefill layer-skip** (built, LAYER-SKIP, `prefill.layer_skip`): the prompt's chunks that end at least 2,414 rows before its end run layer 20's attention and nothing after it (no FFN of layer 20, no layers 21-39, so no picks and no reads there), since the prompt's last rows never read those results; the last row's logits are exact. It gave ≈ 1.33× prefill with IQ2_XS at the top cap; Prefill Sweeps never skip, so it acts only where chunks run.
- **Reading a prefill:** each phase of `timings.breakdown` gives `stream_reads`, `stream_bytes` and `stream_offline_bytes` (equal when each expert is read once per chunk or sweep), `stream_stall_ms` (CPU workers idle, waiting for stream reads) and `stream_span_ms` (the stream's time, so `stream_bytes ÷ stream_span_ms` is its rate).
- **The device streaming window** (DEVICE-WINDOW) was not built: streaming a prompt's experts through borrowed Expert Cache slots was predicted at −0.0 % and −1.0 % against a 15 % gate (PREFILL-MEASURE).

More: `docs/architecture.md` § 10.7, § 3.1 (layer-skip), § 3.2 (sweep); `docs/engine.md` § Generation and `prefill.*`; `docs/PERF.md` § Streaming prefill, § Prefill chunk growth, § Prefill Sweep, § Prefill layer-skip.

## 7. 32 Sessions

- Up to `sessions` requests run at once; decode rows, Score Windows and short prompt tails share 32-row steps.
- **Union reads:** a step's split into Hot, Host and Offline covers the union of its rows' picks, so each distinct Offline Expert is read once and computed once over all its rows.
- **Waves:** when a class has more Offline Experts in a layer than free Reserve slots, the rest go in Waves. Each later read reuses the slot of an expert of the Wave before as soon as that expert is computed, coldest slot first by the Policy's published heat. Each row still sums its experts in ascending id.
- **Per-row phase tags:** every row carries its Session, position and phase into the Policy, so a step mixing prompt and decode rows is counted correctly. A step of at most 32 rows follows the decode rules whatever its rows (its Transients are admission candidates), and a chunk step follows § 6.
- **Score Windows** (up to 16 teacher-forced rows of one request) share 32-row steps with decode rows and follow the same decode rules.
- **One tick per step,** over the step's decode and score rows.
- **Reproducible Mode at `sessions` > 1** runs every chunk at the shared size and no Prefill Sweep, so its chunk boundaries do not depend on the other Sessions.
- **What 32 Sessions cost a Session:** at IQ2_XS, 16 cores and the top cap the 32-Session aggregate is about 34 tok/s, and the median time to the first token grows from 4.9 s at 1 Session to 138.5 s at 32, as prompts queue behind each other's chunks.
- **The alternation rule:** chunks and 32-row steps alternate, prompt chunks take turns among the prefilling Sessions, and a chunk shrinks to `prefill.shared_chunk_tokens` while another Session has a part ready.

More: `docs/architecture.md` § 8.2 (batching), § 10.6 (union reads, Waves); `docs/engine.md` `sessions`, § Generation; `docs/PERF.md` § 32 Sessions.

## 8. Expert skipping

- **Opt-in and lossy, never a default** (`moe.skip.*`, off by default). No setting with skipping was a candidate for the defaults.
- **Why skip at all:** an Offline pick costs a Demand Read the step waits for, while a low-weight pick adds little to the row's output; skipping trades a measured KL loss for that wait.
- **Candidates** (`moe.skip.candidates`): `offline` (only picks that would need a Demand Read or join one) or `cold` (every pick that is not Hot).
- **Rules, per decode or score row:** a router-mass threshold, global (`moe.skip.threshold`) with per-layer overrides (`moe.skip.layer_thresholds`); then a cumulative mass budget in ascending mass (`moe.skip.mass_budget`); then a trim so the row keeps at least `moe.skip.min_keep` (2) picks. No renormalisation unless `moe.skip.renormalize`.
- **Substitution** (`moe.skip.substitute`): each skipped pick may take a stand-in from the router's ranks 7 … `moe.skip.substitute_top` that is Hot (or Host-resident under `offline`); ranks 1-2 are never skipped.
- **Never on prefill rows,** also not on prompt rows inside a 32-row step.
- A `moe.skip.*` key set while `moe.skip.candidates` is `off` gives the warning `skip_inactive` at startup and changes nothing. Reproducible Mode allows skipping, since its tiers are static.
- **What it buys:** at 8 cores and 128 GiB, MXFP4 with `offline` candidates and a mass budget of 0.30 skips 11-12 % of the picks and decodes at about 5.7 tok/s with KL 0.058, between MXFP4 without skipping (2.9 tok/s, 0.027) and IQ2_XS (8.6 tok/s, 0.093).
- **Quality** is measured by EVAL's teacher-forced NLL beside KL and top-1. The KL-matched MXFP4 + skip cell (C4) is in `docs/PERF.md` § SSD-Streaming matrix, Final checks.

More: `docs/architecture.md` § 10.6 step 5.2; `docs/engine.md` `moe.skip.*` and `stats.skipped_picks`.

## 9. Qualifying a new policy

POLICY-STUDY is the worked example: it screened candidates C1-C4, a grid of `tiered` parameters and two controls, and none passed the live gate, so `tiered` kept its defaults.

- **Prototype:** a new Policy is a class in `src/placement/` behind `make_policy` and a `placement.policy` name, with its keys under `placement.<name>.*` (`src/placement/config.cpp`). Prototype it on a branch.
- **Replay screen:** `placement_sweep` (`test/placement/placement_sweep.cpp`) replays recorded routing traces (`placement.trace`) through the engine's own Policies, with an emulated Expert Cache, Host Cache (`host.bytes`, `host.form`) and reader (calibrated drive latencies, Promotion uploads). It reports the **felt wait**: the time each layer waits for its Demand Reads beyond the work it could do without them, per decode token and per prompt chunk, and the **gate-mass share**, the share of router weight computed losslessly.
- **Commands:** record a trace with `--set placement.trace=<file>` on a `ttiom-eval` run; replay it with `build/test/placement/placement_sweep --trace T --slots N --set host.bytes=<the run's memory_ledger host_cache.bytes> --grid G.json --out F.tsv`, one row per configuration of the grid (`placement.*` keys and `host.form` among them), the base row first.
- **Replay gate,** on held-out traces: at least 5 % less predicted felt wait, no category (decode, score, 32 Sessions, a language) more than 3 % worse, and a gate-mass share at most 0.01 lower (unless a live EVAL shows the KL inside the rule).
- **Know the model's limits:** the replay over-predicts the felt wait by about 30 % at 64 GB (the engine hides part of its reads behind a layer's work), and it does not model pins, the skip rule, failed reads, queue depths above one or split reads. Compare candidates against a baseline replayed the same way, never against live numbers.
- **Live gate:** a paired A-B-B-A run (`ttiom-eval abba`) of the 2-3 best candidates against the baseline; a candidate lands only with a live gain of at least 3 % beyond noise. POLICY-STUDY's best arm gained +1.8 % (`docs/PERF.md` § Placement Policy study).
- **Landing:** an `impl` Issue moves it into `src/placement/`, extends the independent transcription in `test/placement/strata_oracle.py` (its `TieredOracle` is the model), writes its golden scenarios into `test/data/placement/` and adds property tests: unique copies protected, chunk steps never admit or evict, free slots ≥ the Reserve floor after each tick, decisions a function of the recorded inputs only. With nothing Offline at its default parameters, a policy that keeps `strata`'s Hot tier must make `strata`'s decisions, so the existing goldens hold.

More: `docs/PERF.md` § Placement sweep (commands, keys, the felt-wait model and its validation), § Placement Policy study (POLICY-STUDY's live gate); `docs/architecture.md` § 10.2 (`tiered`); `docs/formats.md` § Routing trace; `AGENTS.md` § Layout (`ttiom_placement`).

## 10. How defaults are chosen

- **The noise margin m** = max(0.002, the spread of two `quality` runs of one configuration), and that spread was 0.00133 (IQ2_XS, 16 cores, top cap), so m = 0.002. Where a row's KL sat within m of the gate, it was run four times and the gate applied to the median.
- **The rule** (per hardware config): among the measured settings, those with KL ≤ 0.0788 + m on EVAL `default` (m above), so KL ≤ 0.0808; of those, the fastest 1-Session decode; ties broken on the 32-Session aggregate. Skipping never enters the selection.
- **The key:** the physical cores in the engine's affinity mask (so `taskset` gives a pinned run the defaults of a machine of that size) and `memory.cap_mib` as resolved.
- **The row:** the largest measured core count ≤ the cores (below 8: the 8-core rows), then the largest measured cap ≤ the cap (below 128 GiB: the 128 GiB row). Rows exist at 8 and 16 cores × 128 GiB and 160 GiB, the "top" cap the matrix ran at (the "auto" cap while RLIMIT_MEMLOCK was 160 GiB); a larger cap takes the 160 GiB rows. There are no 64 GiB rows: configurations under 128 GB of RAM are no target, and the 64 GiB selection gave the 128 GiB values.
- **A row's values:** its Host Form, and for each Host Form the chunk, `prefill.sweep_tokens` and `prefill.layer_skip`. `placement.policy` `tiered` and the 4 MiB swap budget are the same everywhere, so they are built-in defaults.
- **What each row chose and why** (values in `docs/engine.md` § Hardware defaults, numbers in `docs/PERF.md` § SSD-Streaming matrix):
  - 8 cores, 128 GiB (and below): MXFP4, chunk 2,048 with an 8,192-row sweep. IQ2_XS fails the KL gate (about 0.090-0.093), because too many picks run on IQ2_XS Host Variants; the sweep is the fastest prefill that keeps decode.
  - 16 cores, 128 GiB (and below): the same, for the same reasons.
  - 16 cores, top: MXFP4, chunk 2,048 with an 8,192-row sweep. IQ2_XS fails the gate narrowly (median KL 0.0813 of four runs).
  - 8 cores, top: IQ2_XS, chunk 2,048, layer-skip on. It decodes at 9.87 tok/s against MXFP4's 3.73. **This choice sits on the gate:** the median KL of four runs is 0.0804 against 0.0808, a pass by 0.0004, one of the four runs (0.08083) is above the gate, and the same form fails at 16 cores. A small change of noise or of the build may flip this row to MXFP4.
  - Under IQ2_XS at the top cap every record is resident, so no sweep runs; chunk 4,096 was faster at 16 cores, and at 8 cores its KL sat above the gate. The layer-skip is on wherever chunks run.
- **Overrides:** `--config` and `--set` beat the table, and Reproducible Mode beats both. The `config` event (also `--print-config`) shows a table value's source as `hardware` and the row it used (`hardware` {`cores`, `cap`, `row`}).
- **Changing the table:** a new selection reruns the measurements by the rule above and edits `src/engine/hardware_defaults.cpp` and the table in `docs/engine.md` § Hardware defaults together; a value every row shares belongs in the built-in defaults instead.
- **Checking the row:** `build/ttiom --print-config` opens no device and prints the resolved keys with their sources; `taskset -c 0-7,16-23 build/ttiom --print-config --set memory.cap_mib=131072` shows the (8 cores, 128 GiB) row on this machine. "auto" selects the top rows wherever it resolves to 160 GiB or more: with a 188 GiB limit, as here, MemAvailable binds, at about 169.8 GiB on an idle machine (`cap_source` `mem_available`). Where it resolves below 160 GiB (MemAvailable or the limit binding), it selects the 128 GiB rows.
- **Lossless-only:** every row but (8 cores, top) already is (MXFP4, nothing skipped); there, `--set host.form=mxfp4`.
- **Long prompts:** with Offline experts, `--set prefill.sweep_tokens=auto` (a 32,768-row sweep) more than doubles a 32,768-token MXFP4 prefill (16 cores, 128 GiB: 81 → 201 tok/s), at up to 8 % of decode, which is why the table keeps 8,192.
- **Caveats:** the top rows were measured at a 160 GiB cap. The MXFP4 decode floor of 3.8 tok/s belongs to an explicit cap of about 186 GB (173 GiB): 4.17 tok/s there, against 3.73 at 160 GiB (§ 4; `docs/PERF.md` § SSD-Streaming matrix, the MXFP4 / 186 GB decode floor block). Every selection ran on one drive.

More: `docs/engine.md` § Hardware defaults, § Command line (precedence); `docs/PERF.md` § SSD-Streaming matrix; `docs/BENCHMARKS.md`; `docs/adr/005-ssd-streaming.md`, "Defaults are chosen per hardware config".
