# ttiom

ttiom runs large Mixture-of-Experts language models on a Tenstorrent Blackhole card together with the host CPU.

## Language

### Experts

**Routed Expert**:
One of the per-layer experts that the router chooses from for each token.
_Avoid_: dynamic expert

**Shared Expert**:
The expert in each layer that every token passes through.

**Hot Expert**:
A Routed Expert currently held in device memory.
_Avoid_: cached expert, VRAM expert

**Cold Expert**:
A Routed Expert not in device memory.
_Avoid_: CPU expert

**Offline Expert**:
A Cold Expert whose Host Variant is not in host RAM, so its bytes must be read from disk before use.
_Avoid_: SSD expert, streamed expert

**Expert Cache**:
The device memory reserved for Hot Experts.

**Host Cache**:
The host RAM that holds Host Variants under the host memory cap; a Cold Expert outside it is Offline.

**Promotion**:
A Cold Expert becoming a Hot Expert.

**Eviction**:
A Hot Expert becoming a Cold Expert.

**Placement Policy**:
The component that decides Promotions and Evictions.

**Usage Profile**:
The saved per-expert usage counts that the engine starts from.
_Avoid_: heat profile

**Calibration Set**:
The texts whose routing builds the shipped Usage Profile; it never overlaps the Teacher's texts.

### Host Cache and reads

**Host Memory Cap**:
The one configured limit on all host RAM the engine uses, Engram's page cache included.

**Memory Ledger**:
The static split of the Host Memory Cap printed at startup, whose remainder is the Host Cache.

**Size Class**:
The Host Cache slots of one slot size, one per distinct record size of the run's Host Form: one for MXFP4, seven for IQ2_XS.

**Reserve**:
The free Host Cache slots of a Size Class that Demand Reads and Stream Slots take, kept between its floor (reader lanes + CPU workers) and 2 % of the class.

**Demand Read**:
A read of an Offline Expert that a step waits for, at the reader's highest priority.

**Transient**:
A Host Cache slot holding an Offline Expert that a Demand Read brought in and that the Placement Policy has not yet admitted or released.

**Lingering Transient**:
A released Transient whose bytes and map entry stay valid until its slot is reused, so a second pick of the expert is a RAM hit that makes it a Transient again.

**Wave**:
One round of a layer step's Offline Experts when they outnumber the free Reserve, reusing the slots of the round before as each finishes.

**Stream Slot**:
One of the Reserve slots through which a Chunk Step reads its Offline Experts, each once per chunk, without making them residents.

**Duplicate**:
The Host Cache copy of a Hot Expert, reclaimed first when room is needed.

**Tail Duplicate**:
The Duplicate of a layer's next Eviction victim, kept so that the Eviction leaves the expert in host RAM.

**Fill**:
The background load of the Host Cache in the Placement Policy's rank order from startup on.

### Weights and files

**Backbone**:
All model weights except Engram and the Drafter.

**Engram**:
The model's hashed n-gram lookup tables.

**Drafter**:
The model's DSpark speculative-decoding module.

**Host Variant**:
A Routed Expert's copy that the CPU computes, in IQ2_XS or MXFP4; held in host RAM unless the expert is Offline.
_Avoid_: CPU expert

**Host Form**:
The number format of every Host Variant in a run, IQ2_XS or MXFP4.

**Device Variant**:
A weight in the form the device stores, frozen in the Device Pack or the Coded Pack.
_Avoid_: tensix expert

**Native Form**:
A Device Variant in a number format the Tensix hardware reads directly, bf16 or fp32.

**Coded Form**:
A Device Variant stored as codes and scales that the matmul kernel decodes while it computes.
_Avoid_: quantized weights (the FP8 dense weights are quantized too), instant dequantization, i-quants

**Device Pack**:
The frozen file holding every weight but the Routed Experts, in Native Form.

**Coded Pack**:
The frozen file holding the Routed Experts' Device Variants in Coded Form.

**Host Pack**:
The Model Directory file holding one aligned IQ2_XS record per Routed Expert.

**Replica**:
A fingerprint-checked copy of expert packs on another drive, used to spread reads.

**Engram File**:
The Engram tables repacked so that one lookup reads one row.

**Model Directory**:
The flat directory holding every file the engine loads for one model.

### Running a step

**Step Thread**:
The engine thread that runs requests and is the only one to enqueue work on the compute command queue.

**Traced Segment**:
A part of a step's device work captured once as a Metal trace and replayed every step, between host round trips.

**Hook Phase**:
One part of a hook's per-layer work: a host phase runs between Traced Segments, a device phase only enqueues device work and is captured inside one.

**KV Group**:
A KV source layer together with the later layers that read its compressed KV; layers 0 and 1, which read none, form their own.

**Swap Tick**:
The point after a step with a decode or score row, or after a Session's whole prompt, where the Placement Policy decides for both caches.

**Commit**:
The point between steps where finished Promotions become Hot Experts and their Evictions take effect.

**Chunk Step**:
A step of more than 32 rows, which streams its Offline Experts through Stream Slots and never admits or evicts.

**Score Window**:
Up to 16 teacher-forced rows run in the decode shape, with logits for every row.
_Avoid_: window (alone; the attention window is another thing)

**Prefill Sweep**:
One prefill call that runs several chunks of a prompt layer by layer, so each layer's Cold Experts run in one job over all its rows, and each Offline Expert is read once per sweep. The Hot Experts still run chunk by chunk.
_Avoid_: window (alone), prefill window (the host memory entry), layer-major chunk

### Serving

**Session**:
One of the engine's KV sets, with its own positions, KV and look-back: `sessions`, plus `prompt_cache.device.sessions` while the Prompt Cache is on; at most `sessions` run at once, and an idle one keeps its chain. A Request runs in one Session from its admission to its end.
_Avoid_: slot, agent session

**Request**:
One API call to the server, served as one engine request.
_Avoid_: job, session

**Conversation**:
A harness's multi-turn thread, spread over many Requests; the server tracks it only through the Cache Entries bound to it.
_Avoid_: session, chat

**Output Constraint**:
The grammar a Request's output must follow after its reasoning: a tool-call block, a JSON value, or both as alternatives.
_Avoid_: guided decoding, structured output

### Prompt Cache

**Prompt Cache**:
The saved KV of earlier Requests' token prefixes, kept so a later Request with the same prefix skips their prefill.
_Avoid_: KV cache (the live KV of a Session), prefix cache, RAM cache, VRAM cache

**Cache Entry**:
One saved KV of a token prefix in the Prompt Cache.
_Avoid_: slot, snapshot, session cache

**Tier**:
Where a Cache Entry's bytes are held: `device` (device DRAM), `host` (host RAM) or `ssd` (files in configured directories).
_Avoid_: VRAM, RAM layer, level

**Cache Block**:
The immutable saved KV rows of 512 consecutive token positions, named by the token prefix that ends it.
_Avoid_: page, chunk (a prefill chunk is another thing), block (alone; the model's blocks are another thing)

**Restore Point**:
A position at which a Session can resume from the Prompt Cache: a saved window ring and the rows since the last Cache Block.
_Avoid_: checkpoint, snapshot

**Cache Group**:
The Cache Entries that share one client cache key and are kept and placed together.
_Avoid_: cache key (the client field), affinity group

### Quality

**Teacher**:
The original checkpoint's reference outputs that quality is measured against.

**Reproducible Mode**:
A run with fixed placement and sampling whose output repeats exactly.
