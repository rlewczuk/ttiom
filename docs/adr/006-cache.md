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
