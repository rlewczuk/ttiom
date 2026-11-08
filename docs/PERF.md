# Performance tools

The committed tools for measuring and profiling ttiom's speed: how to prepare and run each one and how to read its results. Speed runs and benchmarks use a build configured from the `default` preset (RelWithDebInfo; check `grep CMAKE_BUILD_TYPE build/CMakeCache.txt`), on a quiet machine (1-minute load under 16, `/proc/pressure/io` `full avg60` under 5), and take both locks.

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
