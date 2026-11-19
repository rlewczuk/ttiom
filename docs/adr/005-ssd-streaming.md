# SSD-Streaming for routed experts

## Host Variants always live in a Host Cache

_Issue: 005-SSD-STREAMING_

Amends `docs/adr/002-engine.md`, "Two variants per Routed Expert": Host Variants are read with O_DIRECT into the pinned, fixed-slot Host Cache in every configuration, also when all of them fit in RAM, and the engine no longer maps the ISTA shards (converter input only). One code path serves 64 to 256 GB of RAM and the benchmark at full RAM exercises it, at the cost of re-reading up to 148 GB at each start while requests are served. Rejected: keeping mmap + mlock when everything fits (two paths, the full-RAM run would not test the new one).

## The Placement Policy decides the RAM tier too

_Issue: 005-SSD-STREAMING_

The pure `placement::Policy` decides Host Cache admissions, evictions, prefetches and cancellations at the swap tick, as it does Promotions; a demand read of an Offline Expert is mechanism only and takes a slot from a reserve the Policy keeps. All placement logic stays in one replayable, golden-tested place. Rejected: a replacement rule built into the Host Cache with the Policy controlling VRAM only.
