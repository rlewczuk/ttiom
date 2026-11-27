# SSD-Streaming for routed experts

## Host Variants always live in a Host Cache

_Issue: 005-SSD-STREAMING_

Amends `docs/adr/002-engine.md`, "Two variants per Routed Expert": Host Variants are read with O_DIRECT into the pinned, fixed-slot Host Cache in every configuration, also when all of them fit in RAM, and the engine no longer maps the ISTA shards (converter input only). One code path serves 64 to 256 GB of RAM and the benchmark at full RAM exercises it, at the cost of re-reading up to 148 GB at each start while requests are served. Rejected: keeping mmap + mlock when everything fits (two paths, the full-RAM run would not test the new one).

## The Placement Policy decides the RAM tier too

_Issue: 005-SSD-STREAMING_

The pure `placement::Policy` decides Host Cache admissions, evictions, prefetches and cancellations at the swap tick, as it does Promotions; a demand read of an Offline Expert is mechanism only and takes a slot from a reserve the Policy keeps. All placement logic stays in one replayable, golden-tested place. Rejected: a replacement rule built into the Host Cache with the Policy controlling VRAM only.

## Defaults are chosen per hardware config

_Issue: 005-SSD-STREAMING/FINAL-BENCH_

Each hardware config's defaults are the measured settings with KL ≤ 0.0788 + m (m = 0.002, the measured noise margin), then the fastest 1-Session decode, ties broken on the 32-Session aggregate; skipping never enters the selection, and the lossless-only setting (MXFP4, nothing skipped) stays available. They live in a compiled-in table (`src/engine/hardware_defaults.cpp`) keyed by the physical cores in the affinity mask and the resolved `memory.cap_mib`, whose values replace only built-in defaults, so `--config`, `--set` and Reproducible Mode still win. Rejected: named config files picked with `--config` (the default would not follow the hardware), and drives in the key (every selection ran on one drive; the three-Replica check only reports whether the chosen settings still hold there).
