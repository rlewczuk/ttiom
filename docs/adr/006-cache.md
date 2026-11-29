# Prompt cache: tiered KV reuse across Requests for coding agents

## The Prompt Cache is content-addressed

_Issue: 006-CACHE_

Saved KV lives in immutable Cache Blocks of 512 tokens and sparse Restore Points, each named by a hash chained over the whole token prefix (token ids checked on load), and a Cache Entry is only a named head over them; a hit is decided by token content alone, never by a client key. Forks, subagents and compacted prompts share prefixes with no bookkeeping, and suffixes are evicted before prefixes. Rejected: a whole-Session snapshot per Conversation (no sharing, a full rewrite each turn, wrong KV when a key is reused after history changed) and a radix tree of variable runs (splits stored KV, cuts at odd positions).

## The engine owns the Prompt Cache; the server stays stateless

_Issue: 006-CACHE_

The engine holds the index, every Tier, all cache I/O and the Cache Entries, because matching needs token ids, KV copies run on the Step Thread, host buffers belong in its memory ledger and SSD reads share Epic 005's readers; the server only translates API identities and marks into JSONL fields and forwards management calls. Rejected: a server-side store or Entry table (needs a tokenizer and the KV format, a second memory budget, and outlives the host Tier it points to).

## The device Tier is the Sessions' own KV

_Issue: 006-CACHE_

An idle Session keeps its KV and a matching Request is placed in it with no copy; there is no separate device-DRAM pool, since its bytes would come out of the Expert Cache and save at most ~0.1 s against a host restore at PCIe speed. Rejected: a dedicated device pool for saved KV.

## The host Tier's "auto" fallback is 1 GiB

_Issue: 006-CACHE/HOST-TIER-SPEED-COST_

Where the ledger has less than 2 GiB of slack, as at this machine's 150 GiB cap under MXFP4 (17.8 MB), `"auto"` takes 1 GiB from the Host Cache, the same with or without SSD directories. Each GiB taken sends ≈ 57 of 8,224 Host Variants (18.8 MB records) Offline, which costs ≈ 1 % decode and ≈ 0.7 % cold prefill. The former 4 GiB (2 GiB with SSD dirs) took 228 (114) records: decode −3.9 %, prefill −2.9 % (PERF run H; with SSD dirs −1.2 % / −2.6 %), beyond the 2 % No slowdown bound. 1 GiB meets the bound (A-B-B-A at 150 GiB, 2 rounds: decode −1.9 % / prefill +0.05 % with noise 5.8 / 1.4 %; with SSD dirs −1.6 % / −0.3 %, noise 1.8 / 0.7 %, after a first run at −2.7 % / −0.7 % within its 5.8 % noise) and still holds ≈ 3 Cache Entries of 100K tokens (≈ 0.35 GB each), where one hit saves ≈ 18 min of cold prefill (run R: 1,104 s against a 65 ms restore). A user trades size for speed with `prompt_cache.host.mib` (0 for full speed, a larger N for more Entries; `docs/engine.md` gives the cost per GiB), so there is no separate fallback key. Rejected: never taking the Host Cache (the Prompt Cache would do nothing at 150 GiB), revising the bound to accept run H's cost, 512 MiB (one 100K Entry, a second agent context evicts the first), and keeping the halving with SSD dirs (an extra rule for ≤ 0.5 %, and its 512 MiB stages only one 100K SSD restore).
