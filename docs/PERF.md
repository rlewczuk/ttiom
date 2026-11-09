# Performance tools

The committed tools for measuring and profiling ttiom's speed: how to prepare and run each one and how to read its results. Speed runs and benchmarks use a build configured from the `default` preset (RelWithDebInfo; check `grep CMAKE_BUILD_TYPE build/CMakeCache.txt`), on a quiet machine (1-minute load under 16, `/proc/pressure/io` `full avg60` under 5), and take both locks.

## Breakdown

The engine splits each request's prefill, decode and score time into components measured by host-side timers on the Step Thread (`perf::Breakdown`, `include/ttiom/perf/breakdown.hpp`). They come in every `final` as `timings.breakdown` (fields: `docs/engine.md` § stdout) and in `ttiom-eval speed`'s report as `results.breakdown` and `per_run[i].breakdown` (README § Quality and speed runs).

### Running

- On by default (`perf.breakdown=true`). Its cost is ≤ 1 % of a decode step (§ Baseline). `--set perf.breakdown=false` turns the timers off; the counts stay.
- `uv run --project python ttiom-eval speed --timeout 1350`: the report's `summary.md` has the table, `summary.json` the numbers, `default/events.jsonl` every `final`.
- `--set perf.sync_segments=true` (diagnosis only): a `Finish` on CQ0 after every segment, so each segment kind's device time is exact and each readback's time is pure transfer. The engine warns `perf_sync_segments` at startup and writes one `diag` `perf_layers` per phase after each `final`, into the report's `default/engine.stderr.jsonl`: per-layer medians of A_L and B_L and the H time, in ms. Decode is slower (the Cold Experts no longer overlap B_L), so its numbers are never speed results.

### Components

Each timer is a scope on the Step Thread; an inner scope pauses the outer one, so no interval counts twice, and what no scope covers is `other_ms`.

| Component | What it times |
|---|---|
| `device_a_ms`, `device_b_ms`, `device_h_ms` | the host waiting for the device, by the segment whose output it waits for: the whole blocking L1 (staging) readback after A_L, wait and transfer together; MOE's `wait_device` with `overlap` off, or the `perf.sync_segments` Finish after B_L; the Finish before the T (argmax) readback or the logits |
| `dispatch_ms` | enqueueing a segment: the trace replay in decode; the eager ops' host dispatch in prefill chunks and score windows, which overlaps the device's execution (an op that blocks on a full queue counts here) |
| `cold_ms` | the Cold Experts' pool run and the `x` conversion before it |
| `promotion_ms` | the Expert Cache's write gate (`pause_writes`, `resume_writes`), `commit()` in `begin` and `apply()` in the tick |
| `engram_ms` | `EngramStage::begin` (starting the lookup) and `upload`'s wait for the layer's rows |
| `sync_ms` | host → device writes (P tables with their computation, E0 with the embedding gather, E, L2 pick tables, L3 Cold staging) and the T, logits and score readbacks' copies once the head's Finish has ended (under `perf.sync_segments` also the L1 readbacks, then pure transfers) |
| `routing_ms` | the router's host `pick`, MOE's Hot/Cold split, the Policy's `observe` and `tick`, `UsageProfile::count`, the routing trace |
| `sampling_ms` | host sampling (`temperature` > 0); a score request's host log-softmax and top-64 |
| `other_ms` | the rest: request handling, events, a score window's logits copy |

Counts beside them: `writes`, `readbacks` (blocking reads) and `replays`. A decode step makes 81 replays (40 A, 40 B, H), 41 readbacks (40 L1, one T), and at most 16 P + 1 E0 + 2 E + 40 × (2 L2 + 1 L3) = 139 writes (no L2 for a layer without slots); the P, L2 and L3 writes whose bytes the device already holds are skipped (§ Transfers).

### Reading the numbers

- The L1 readback's transfer is inside `device_a_ms`. Splitting it off takes an event recorded after A_L and waited on before the read; that cost 130–190 µs per readback (5–8 ms per decode step, measured by the baseline's on/off runs), against a 10 µs budget, so normal mode does not split it. At ~30 µs per small blocking read (one row of 5,504 fp32, `docs/architecture.md` § 3.7) the 40 reads hold ≈ 1.2 ms of a decode step's `device_a_ms`; the exact split is `perf.sync_segments`' (its `sync_ms` holds the pure transfers).

- Attribution: in normal mode B_L's device tail, the L3 write and layer L's combine show up in A_{L+1}'s wait, so `device_b_ms` is ≈ 0 and `device_a_ms` holds nearly all device compute. Promotion traffic on CQ1 and on the link shows up in the device and sync times, not in `promotion_ms`, which times only the Step Thread's gate calls; the Promotions' reads and uploads run off the Step Thread and are not components.
- The first sample after prefill counts in `decode`, as `decode_ms` does: per-step decode values are over 256 windows and 257 samples.
- `summary.md`'s table: one row per component, prefill ms over the whole 8,192-token prompt with its share of prefill's `total_ms`, decode ms per step with its share; then the counts (prefill: over the prompt, decode: per step). The median over runs, per component.
- `perf_layers` (sync_segments): `a_ms[L]` is A_L from its enqueue to the end of its Finish, layer L−1's combine at its head; `b_ms[L]` the Shared Expert and the Hot Experts; the gap between `device_a_ms` per step and Σ `a_ms` is what the normal mode overlaps.

### Baseline

2026-11-09, ttiom f532b88 on the RelWithDebInfo tt-metal packages 9d0df20ca0, this machine (PCIe Gen4 x4), quiet (1-min load under 8 before each engine); reports in `$TTIOM_DATA_DIR/eval/`.

- `20261109-004653-speed` (default): prefill **70.5 tok/s**, decode **3.52 tok/s**, p50 284.1 ms. Per decode step: `device_a_ms` 231.1 (81 %), `cold_ms` 46.6 (16 %), `device_h_ms` 6.1, `sync_ms` 1.3, everything else under 0.2 each, `other_ms` 0.05; 139 writes, 41 readbacks, 81 replays. Prefill (8,192 tokens, 116.2 s): `cold_ms` 92.4 s (80 %), `device_a_ms` 15.5 s, `dispatch_ms` 7.4 s.
- `20261109-003640-speed` (`perf.breakdown=false`, two engines): decode p50 284.25 ms, so the timers cost < 1 % (×0.9995).
- `20261109-005208-speed` (`perf.sync_segments=true`): A_L 4.5–8.2 ms (median 5.2; layers 1 and 14 with the Engram add are the largest), B_L 0.86–2.1 ms (median 0.96), H 6.0 ms; Σ 272 ms of device time per step, against 1.0 / 0.21 / 3.8 ms in `docs/architecture.md` § 3.8.

### Transfers

The writes by class come in a `diag` after each request's `final` (with `perf.breakdown` on, at `log.level` `info`), one per phase that ran: `{"id", "perf_writes": {"phase", "steps", "p", "l2", "l3", "e0", "e"}}`, each the mean writes per step (`docs/engine.md` § stdout/stderr events). In a speed report they are in `default/engine.stderr.jsonl` (`grep perf_writes`). The classes are `docs/architecture.md` § 3.7's: P the step tables, L2 the Hot pick tables (mask and weights), L3 the Cold sum staging, E0 the embedding rows, E the Engram rows; their sum is `writes`.

- P, L2 and L3 skip a write whose bytes the device already holds (§ 3.7), so their counts depend on the step: P ≈ 9.15 per decode step past position 1,023 (16 at a step after another shape), L2 2 per layer whose Hot picks changed since its last step, L3 one per layer with Cold picks plus one per run of layers without them.
- Most of a small write's cost is its call. A write's cost is Δ`sync_ms` ÷ Δ`writes` between two runs that differ only in the skips: ≈ 2.7 µs for the L2 writes (run 4 against run 3 below), while P's 6.85 skipped writes were under the noise (≈ 0.01 ms). Removing the host `Tensor::from_vector` of each L2 write saved ≈ 6.4 µs a write, more than skipping it.

SYNC's runs (2026-11-09, ttiom on the RelWithDebInfo packages 9d0df20ca0, one engine each; `.cswd/issues/002-ENGINE/PERF/SYNC/runs-log.md`):

| run | change | decode `sync_ms` | P | L2 | L3 | E0 | E | writes | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| `20261109-072751-speed` | base | 1.185 | 16 | 80 | 40 | 1 | 2 | 139.00 | 3.42 (`engram_ms` 7.8, slow reads) |
| `20261109-073318-speed` | P skip | 1.194 | 9.15 | 80 | 40 | 1 | 2 | 132.15 | 3.51 |
| `20261109-073759-speed` | L2 from preallocated bytes | 0.687 | 9.15 | 80 | 40 | 1 | 2 | 132.15 | 3.52 |
| `20261109-074333-speed` | L2 and L3 skip | 0.638 | 9.15 | 61.58 | 40 | 1 | 2 | 113.73 | 3.52 |

## Host kernels (`hostexp_bench`)

`hostexp_bench` (`test/host/hostexp_bench.cpp`) times `ColdExpertFfn::run()`, the Cold Experts' FFN on the CPU, on the real ISTA weights of layers 0, 17, 23 and 25 (their four gate/up–down type pairings), in turn.

- **Build and run.** `cmake --build build --target hostexp_bench`, then
  `set -a; . .cswd/machine.env; set +a; scripts/device-run --device --ram --timeout 900 -- build/test/host/hostexp_bench --cpus 2-15 --stream`.
  It opens no device, but takes both locks so no other locked job shares the machine (unlocked processes still can: check the load lines). About 1 minute per core set and kernel set at the default 2 s per case. The weights are read through the page cache (`MapMode::map`); `TTIOM_ISTA_DIR` (machine.env) names the shards.
- **Options.** `--cpus LIST` (repeatable; default `0-15` and `2-15`, the engine's `host.cpus`): one pinned pool per core set. `--seconds S`: time per case. `--kernels ggml|own|both` (default `both`): the kernels of the vec_dot path (experts with fewer than 8 rows): ggml's AVX2 vec_dots (`detail::force_ggml_vec_dots`), ttiom's AVX-512 rows (`src/host/iq_avx512.cpp`), or both in turn, so both are measured in one run on the same load; their outputs are the same bits. `--stream`: after the cases, the DRAM read ceiling of each core set.
- **Cases.** `decode`: 1 row with 6 experts, the decode shape. `R=n`: 64 experts with exactly n rows each (⌈64n/6⌉ rows). Experts with 8 or more rows take ggml's tiled path whatever `--kernels` says.
- **Reading it.** `ms per run()` is one layer's Cold FFN; `rows/s` the rows it serves; `GB/s` the expert weights it reads (the gate, up and down slices of each distinct picked expert, once per `run()`). Compare GB/s with the `stream ceiling` line: a case near it is bound by DRAM, and a faster kernel no longer helps it; a case well below it is bound by compute or by the pool's phases. The decode case can read above the ceiling: its 4 layers × 6 experts (~250 MB) partly stay in the 64 MiB L3 between passes. The `start`/`end` lines give the 1-minute load and the io pressure: a run with load ≥ 16 or io ≥ 5 is not a valid record.

Recorded table (commit `917df52`, 2026-11-09, AMD Ryzen 9 9950X, `--cpus 2-15 --cpus 0-15 --stream`, 2 s per case; load 6.90 at start and 14.76 at end, io full avg60 1.21 and 0.16):

| core set | threads | case | rows | ms ggml | ms own | rows/s ggml | rows/s own | GB/s ggml | GB/s own |
|---|---|---|---|---|---|---|---|---|---|
| 2-15 | 14 | decode | 1 | 1.253 | 1.212 | 798 | 825 | 51.2 | 52.9 |
| 2-15 | 14 | R=1 | 11 | 15.615 | 15.365 | 704 | 716 | 43.8 | 44.5 |
| 2-15 | 14 | R=2 | 22 | 16.528 | 15.430 | 1331 | 1426 | 41.4 | 44.3 |
| 2-15 | 14 | R=3 | 32 | 23.382 | 15.498 | 1369 | 2065 | 29.3 | 44.1 |
| 2-15 | 14 | R=4 | 43 | 30.962 | 15.585 | 1389 | 2759 | 22.1 | 43.9 |
| 2-15 | 14 | R=5 | 54 | 38.852 | 15.796 | 1390 | 3419 | 17.6 | 43.3 |
| 2-15 | 14 | R=6 | 64 | 46.455 | 16.089 | 1378 | 3978 | 14.7 | 42.5 |
| 2-15 | 14 | R=7 | 75 | 54.647 | 16.267 | 1372 | 4610 | 12.5 | 42.1 |
| 2-15 | 14 | R=8 | 86 | 72.886 | 72.851 | 1180 | 1180 | 9.4 | 9.4 |
| 2-15 | 14 | R=16 | 171 | 74.267 | 74.240 | 2303 | 2303 | 9.2 | 9.2 |
| 2-15 | 14 | R=64 | 683 | 173.400 | 174.212 | 3939 | 3921 | 3.9 | 3.9 |
| 2-15 | 14 | R=256 | 2731 | 580.820 | 579.782 | 4702 | 4710 | 1.2 | 1.2 |
| 0-15 | 16 | decode | 1 | 1.303 | 1.272 | 767 | 786 | 49.2 | 50.4 |
| 0-15 | 16 | R=1 | 11 | 15.625 | 15.448 | 704 | 712 | 43.8 | 44.3 |
| 0-15 | 16 | R=2 | 22 | 16.130 | 15.516 | 1364 | 1418 | 42.4 | 44.1 |
| 0-15 | 16 | R=3 | 32 | 21.784 | 15.632 | 1469 | 2047 | 31.4 | 43.8 |
| 0-15 | 16 | R=4 | 43 | 28.832 | 15.646 | 1491 | 2748 | 23.7 | 43.7 |
| 0-15 | 16 | R=5 | 54 | 36.177 | 15.813 | 1493 | 3415 | 18.9 | 43.3 |
| 0-15 | 16 | R=6 | 64 | 43.348 | 16.025 | 1476 | 3994 | 15.8 | 42.7 |
| 0-15 | 16 | R=7 | 75 | 50.993 | 16.174 | 1471 | 4637 | 13.4 | 42.3 |
| 0-15 | 16 | R=8 | 86 | 66.424 | 66.546 | 1295 | 1292 | 10.3 | 10.3 |
| 0-15 | 16 | R=16 | 171 | 67.594 | 67.619 | 2530 | 2529 | 10.1 | 10.1 |
| 0-15 | 16 | R=64 | 683 | 161.484 | 161.650 | 4230 | 4225 | 4.2 | 4.2 |
| 0-15 | 16 | R=256 | 2731 | 544.027 | 544.693 | 5020 | 5014 | 1.3 | 1.3 |

Stream ceiling (`--stream`): 44.7 GB/s on 2-15 (14 threads), 44.4 GB/s on 0-15 (16 threads).

- Decode is bound by DRAM on either kernel set: both read at about the stream ceiling, so the own kernels gain only ~3 % there.
- From 2 to 7 rows per expert the own kernels decode each weight block once for all the expert's rows, so they stay near the ceiling, where ggml's vec_dots re-read and re-decode every block per row.
- The step from R = 7 (own rows) to R = 8 (ggml's tiled path) is large: the tiled path costs the same from 8 to 16 rows (its weight unpacking dominates). Moving `detail::tiled_min_rows` would change the outputs of 8–15-row experts (the tiled path's bits differ from the vec_dots'), which the bit-identity rule forbids (`002-ENGINE/PERF` plan decision 6), so it is a user decision. Estimate from the DRAM-bound R = 7 row: the own rows at 8 rows would take two passes over the weights (7 + 1 rows) ≈ 31 ms instead of the tiled 72.9 ms (≈ 2.3×), or one pass ≈ 16–17 ms with 8-row groups (≈ 4.4×).
