# Engine JSONL protocol 3

The contract between `build/ttiom` and the process that drives it (EVAL's Python client, `build/ttiom-server`): requests as JSON lines on the engine's stdin, tokens and results on its stdout, events on its stderr, and the exit codes. This is protocol 3. `docs/engine.md` has the command line, the config keys and the rules of score requests and generation; the decisions are `docs/adr/002-engine.md`, "The engine is a JSONL process", and `docs/adr/003-server.md`, "HTTP serving lives in a separate C++ server process".

Here a request is one `generate`, `score`, `count` or `cancel` line (a server Request is served as one engine request), and a Session is one of the engine's `sessions` KV sets (`GLOSSARY.md`).

## Lines and versions

- Every line the engine writes, on either stream, is one JSON object with a string `type`, in UTF-8, ended by `\n`. Field order carries no meaning (the engine writes keys sorted).
- stdin lines end with `\n` (CRLF is accepted). Blank lines (only spaces, tabs or `\r`) are ignored; a last line without `\n` is processed.
- stdout and stderr are written one whole line at a time under one lock, and flushed after each line.
- **Version.** `protocol` is 3; the request field `generate.grammar` is the change that made it 3. Only the `config` and `ready` events carry it; no other event and no request does. A driver requires an exact match. The one exception: EVAL's `speed`, `quality` and `batch-speed`, which send only protocol 1's requests, also accept 1 and 2 (`docs/PERF.md` § A-B-B-A runner).
  - Adding or changing anything on the request side bumps the version. New events and new fields of events do not.
  - Readers of engine output ignore unknown events and unknown fields. The engine still rejects an unknown request field (`bad_request`, § Requests), because a request-side change bumps the version.
- Before `config`, a wrapper may print lines that are not JSON (§ Driving the engine).

## Requests

| `type` | Fields |
|---|---|
| `generate` | `id`; exactly one prompt form, `text`, `tokens` or `parts` (§ Prompts); `temperature` (≥ 0, default 1.0), `top_p` ((0, 1], 1.0), `top_k` (≥ 0, 0 = off), `seed` (u64, drawn at arrival if absent), `max_tokens` (≥ 1, default the rest of the context, L − N), `stop` (≤ 16 non-empty strings, § stdout), `ignore_eos` (bool, false), `grammar` (a non-empty string, the grammar text; § Grammars) |
| `score` | `id`, `tokens` (2 ≤ N ≤ L ids, each < `vocab`); no sampling fields (`docs/engine.md` § Score requests) |
| `count` | `id` plus exactly one prompt form; any other field is a bad request |
| `cancel` | `id` of a queued or running request, and no other field (§ Admission and cancel) |

```
{"type":"generate","id":"r1","text":"Hello","max_tokens":4,"temperature":0}
{"type":"score","id":"s1","tokens":[0,4740,1179,301,5]}
{"type":"count","id":"c1","parts":[{"special":"<｜begin▁of▁sentence｜>"},"Hello"]}
{"type":"cancel","id":"r1"}
```

- L is `ready.context_length` and N the prompt's tokens.
- Integer fields take JSON integers only (`3.0` is bad); `temperature` and `top_p` take any finite number in range.
- **`grammar`** is a field of `generate` only. It is a `bad_request` naming `grammar` when it is not a string, when it is empty, or together with `ignore_eos: true` (message `grammar: not with ignore_eos`, checked once both fields are valid on their own); `ignore_eos: false` is allowed.
- A request's `seed` is fixed at arrival; every `final` of the request reports it (0 for an invalid `seed`, for score and `count`, and in Reproducible Mode).
- **Ids** are strings of 1–128 Unicode code points, any characters (control characters and `\u0000` included), compared exactly. An id is live while its request is queued or running; a live id cannot be used again, and an id can be reused once its `final` is written. A `count` follows these rules, but it is never queued or running, so its id is never live; neither is the id of a `generate` ended at arrival (§ Prompts).
- **Rejections.** The first failing field is named at the start of the message (`temperature: negative`, `parts[2]: …`).

  | Line | stderr | stdout |
  |---|---|---|
  | longer than `input.max_line_bytes` | `error` `line_too_long`, no `id` | nothing |
  | not JSON, not valid UTF-8, or not an object | `error` `bad_json`, no `id` | nothing |
  | no usable id: missing, not a string, not 1–128 code points | `error` `bad_request`, no `id` | nothing |
  | a `cancel` with a field other than `type` and `id` | `error` `bad_request` with `id` | nothing |
  | not a `cancel`, with a live id (checked before `type`) | `error` `bad_request` with `id` | nothing |
  | a usable id with an unknown or missing `type`, an unknown field, a bad value, or not exactly one prompt form | `error` `bad_request` with `id` | `final` `error` `bad_request` |
  | a `count` before `ready` | `error` `bad_request` with `id` | `final` `error` `bad_request`, `prompt_tokens` 0 |

  The prompt checks (§ Prompts) end a request with a `final` too. Every other line is accepted, and every accepted `generate`, `score` and `count` gets exactly one `final` (§ stdout). Unknown names in `count` and `generate` include the reserved `cache_key` (§ KV reuse), and in `count` also `grammar`.
- **Line limit.** `input.max_line_bytes` (shown in `config`; int ≥ 4096, default 8388608) is the largest line in bytes, without its `\n`. A longer line is skipped up to its newline and gets one stderr `error`, with no `id` and no `final`; the next line is read as usual:

```
{"type":"error","t":12.004,"code":"line_too_long","message":"line over input.max_line_bytes (8388608 bytes): skipped"}
```

## Prompts

- **`text`**: a string, encoded with special-token parsing: the text of a special token becomes that token. No BOS is added.
- **`tokens`**: a non-empty array of token ids, each an integer in 0 .. `vocab` − 1.
- **`parts`**: a non-empty array of strings and objects. A string is plain text, encoded without special-token parsing: it matches no special token of either type (CONTROL or USER_DEFINED), so a special token's text in it stays text. An object has exactly the key `special`, whose value is the text of one special token. Each maximal run of adjacent strings is encoded as one text, so splitting a string never changes the tokens; an empty string adds nothing. No BOS is added: a prompt that wants one starts with `{"special":"<｜begin▁of▁sentence｜>"}`. A bad item is named as `parts[i]` (from 0).

```
{"type":"generate","id":"r7","parts":[{"special":"<｜begin▁of▁sentence｜>"},"You are a helpful assistant.",{"special":"<｜User｜>"},"Is <｜User｜> a token here?",{"special":"<｜Assistant｜>"},{"special":"</think>"}],"max_tokens":512,"temperature":0.6}
```

- **Prompt checks**, the same for every prompt form, in `generate` and `count`:

  | Check | Ends with |
  |---|---|
  | the prompt has no tokens | `bad_request` |
  | a token id ≥ `vocab` | `bad_request` |
  | a `special` value that is not a special token | `bad_request` |
  | the encoder throws | `bad_request` |
  | N ≥ L | `context_length_exceeded`, `final.prompt_tokens` N |

  A `generate` that fails a check gets its `final` without taking a step and gets no `progress`; the request's other fields are those of any rejection.
- **Where the checks run:** a `generate` read from `ready` on gets them on the stdin reader at arrival, as a `count` does, never during a step; one read before `ready` gets them at its admission. One that fails them on the reader is never queued, so its id is never live (as a `count`'s); its `final`, with `queue_ms` 0 and no `diag`, comes from the reader, between any two other lines (§ stdout). A failed check (or a grammar refusal, § Grammars) gets its error `final` even while the engine is stopping (SIGTERM, stdout closed); after a failing exit (§ Exit codes) it gets nothing. The lines after a `generate` are read once its checks are done.
- **Special tokens** are the vocabulary's added tokens (GGUF token type CONTROL or USER_DEFINED): the ones `text` parsing recognises and `special` items name. The chat format uses `<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>` (EOS), `<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`, `｜DSML｜`, `<｜deepseek_image｜>` and the task tokens `<｜action｜>`, `<｜title｜>`, `<｜query｜>`, `<｜authority｜>`, `<｜domain｜>`, `<｜read_url｜>`. Under `--fake-backend` they are ByteCodec's ten: BOS, EOS, pad and the seven from `<｜User｜>` to `｜DSML｜` above, no image or task token (`docs/engine.md`, `fake.*` keys).

## Grammars

A `generate` with `grammar` samples only output its grammar allows. The driver builds the grammar; the engine compiles and matches it and knows no chat format (`docs/adr/003-server.md`, "The engine runs a server-built grammar and knows no chat format").

- **The language** is GBNF-like (llama.cpp's `grammars/README.md`, cut down):

  | Construct | Form | Meaning |
  |---|---|---|
  | rule | `name ::= expr` | names are `[A-Za-z0-9_-]+`. A rule's body runs to the next `name ::=` or the end. Spaces, tabs and newlines separate items anywhere. `#` starts a comment to the end of the line (outside strings and classes) |
  | start | `root` | the rule the output must match |
  | sequence, alternatives, group | `a b`, `a \| b`, `( … )` | `\|` binds loosest |
  | repetition | `x*`, `x+`, `x?` | at most one postfix per item; a group stacks them |
  | byte string | `"…"` | its code points as UTF-8. The escapes `\"` `\\` `\n` `\r` `\t` `\xHH` `\uHHHH` `\UHHHHHHHH` all denote code points (`\xHH` is U+00HH, as in llama.cpp). `""` matches the empty text |
  | character class | `[…]`, `[^…]` | one code point: characters and ranges `a-z`, with the string escapes plus `\]` `\-` `\^`. `^` is the complement within U+0000–U+10FFFF without the surrogates |
  | any character | `.` | one code point, any. `.*` and `.+` are the any-text form: the engine masks it fastest, so a driver writes free text as `.*` |
  | special token | `<"…">` | the one special token whose text is the string (string escapes apply), e.g. `<"</think>">`, `<"｜DSML｜">` |

- **Matching:**
  - The grammar covers the request's whole output, from its first sampled token up to EOS. The prompt is not matched, and EOS is not part of the output.
  - A plain token contributes its bytes, decoded as UTF-8 code points; a character may span tokens. Invalid UTF-8 never matches, and no special token matches while a character is incomplete.
  - A special token matches only a `<"…">` of its own text. Strings, classes and `.` never match a special token; a plain-byte spelling of a special's text matches strings, never `<"…">`.
  - A special token that no `<"…">` names never matches. Neither does a plain token with no bytes.

An example: reasoning up to `</think>`, then plain text or a small JSON object.

```gbnf
# Free reasoning, </think>, then text or {"city": "<string>"}.
root   ::= .* <"</think>"> ( text | object )
text   ::= [^{] .*
object ::= "{" ws? "\"city\"" ws? ":" ws? string ws? "}"
string ::= "\"" ( [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" hex hex hex hex ) )* "\""
hex    ::= [0-9a-fA-F]
ws     ::= [ \t\n]+
```

As a request line:

```
{"type":"generate","id":"r2","text":"Which city? Think first.","max_tokens":256,"grammar":"# Free reasoning, </think>, then text or {\"city\": \"<string>\"}.\nroot   ::= .* <\"</think>\"> ( text | object )\ntext   ::= [^{] .*\nobject ::= \"{\" ws? \"\\\"city\\\"\" ws? \":\" ws? string ws? \"}\"\nstring ::= \"\\\"\" ( [^\"\\\\\\x00-\\x1F] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" hex hex hex hex ) )* \"\\\"\"\nhex    ::= [0-9a-fA-F]\nws     ::= [ \\t\\n]+\n"}
```

- **Refusals and limits.** The engine refuses a grammar that:
  1. has a syntax error, or an escape outside U+0000–U+10FFFF or a surrogate;
  2. has no `root`, defines a rule twice, or uses a rule it does not define;
  3. is left-recursive, directly or through other rules, also through a nullable prefix (`a ::= b? a "x"` with `b` nullable);
  4. puts `*` or `+` on an item that can match the empty text (`("a"?)*`, `(.*)+`);
  5. has a rule that matches no finite text (`a ::= "x" a`), or a class that matches no code point;
  6. names in `<"…">` a text that is not a special token of the engine's vocabulary (§ Prompts), or EOS's text `<｜end▁of▁sentence｜>`;
  7. exceeds a limit: a text over 1,048,576 bytes, over 16,384 rules, groups nested over 64 deep, or an initial parse-stack set over 4,096 stacks (ambiguity that nests at the start, e.g. `a ::= b "x" | b "y"` chained).

  Rules 1–6 apply to every rule defined, used or not. The engine refuses every grammar that breaks a rule or a limit, and it may refuse others too: a driver handles `unsupported_grammar` for any grammar. Rules 3–5 also guarantee that every state an accepted grammar reaches can still complete `root`, since both vocabularies hold a token for every single byte (ByteCodec's 256 byte tokens, the real vocabulary's 256 byte-level tokens); so the allowed set (below) is never empty.
- **Compile at arrival.**
  - **Order:** the line's checks (§ Requests), then the prompt checks (§ Prompts), then the compile. So `bad_request` and `context_length_exceeded` win over `unsupported_grammar`.
  - **Where:** the compile follows the prompt checks where they run (§ Prompts): on the stdin reader at arrival from `ready` on (once the vocabulary is known), at admission for a line read before `ready`; never during a step.
  - **Ended at arrival:** a `generate` that fails the compile on the reader ends there as one that fails its prompt checks (§ Prompts): never queued, its `final` from the reader. One that fails them at admission takes no step.
  - **The refusal** is a `final` with `finish_reason` `error` and `error` `{"code":"unsupported_grammar","message":"grammar: <cause>"}`, the message naming the byte offset in the grammar text where there is one (`grammar: <cause> at byte <offset>`); `prompt_tokens` N, `completion_tokens` 0, the request's `seed`, `timings.tokenize_ms` and `grammar_ms` measured, `queue_ms` 0 on the reader and measured at admission, every other timing 0 (`breakdown` all 0), `stats` all 0. No stderr `error`, `progress` or `diag` comes with it.
  - **Cache:** the engine may cache compiled grammars by their text. `grammar_ms` is then the lookup's time, and nothing else changes.

A grammar with no `root`, and its refusal:

```
{"type":"generate","id":"r3","text":"Hello","seed":42,"grammar":"answer ::= \"yes\" | \"no\""}
{"completion_tokens":0,"error":{"code":"unsupported_grammar","message":"grammar: no rule 'root' at byte 0"},"finish_reason":"error","id":"r3","prompt_tokens":5,"reproducible":false,"seed":42,"stats":{"drives":[],"evictions":0,"host_picks":0,"hot_picks":0,"offline_picks":0,"own_stall_ms":0.0,"promotion_bytes":0,"promotion_failures":0,"promotion_upload_ms":0.0,"promotions":0,"promotions_from_host":0,"routed_picks":0,"skipped_picks":0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"substituted_picks":0},"timings":{"breakdown":{"decode":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":0,"offline_picks":0,"other_ms":0.0,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":0,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":0,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0,"writes":0},"prefill":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":0,"offline_picks":0,"other_ms":0.0,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":0,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":0,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0,"writes":0},"score":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":0,"offline_picks":0,"other_ms":0.0,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":0,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":0,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0,"writes":0}},"decode_ms":0.0,"decode_tok_s":0.0,"grammar_ms":0.004121,"mask_ms":0.0,"prefill_ms":0.0,"prefill_tok_s":0.0,"queue_ms":0.0,"score_ms":0.0,"tokenize_ms":0.006433},"type":"final"}
```

- **Masked sampling.**
  - At each sampled token, the allowed set A holds the plain tokens whose bytes keep the output a prefix of a text of `root`'s language, the special tokens that a next `<"…">` names, and EOS when the output so far is a complete `root`.
  - **Order:** the tokens outside A are removed before temperature. Temperature 0 is the argmax over A (ties by lower id). Otherwise the sampling rule of `docs/engine.md` § Generation runs over A only: `top_k` among A, the softmax over A, the `top_p` prefix, the same draw.
  - **Parse-stack cap:** when a step's parse stacks would exceed 4,096, the engine keeps a deterministic subset of them. A is then a non-empty subset of the exact set (EOS may be left out where only a dropped stack was complete), the output still matches the grammar, and the engine writes `warning` `grammar_pruned` once for the request.
  - **EOS** is allowed exactly in an accepting state. When A is {EOS}, EOS is written (forced) and the request ends with `finish_reason` `stop`, as at any EOS. The decode step still runs.
  - Stop strings, `max_tokens`, the context limit and cancel end the request as they end any other, possibly with the output cut short of a complete `root`. Held text works as without a grammar (§ stdout).
  - The same prompt, fields, `seed` and `grammar` under the same config give the same tokens. In Reproducible Mode the `grammar` stays: `sampling_overridden` replaces only the sampling fields. A `generate` without `grammar` is sampled with no mask.
- **Timings:** `timings.grammar_ms` and `mask_ms` (§ stdout) measure the compile and the masks.

## Admission and cancel

- **Admission:** requests start in arrival order (FIFO), up to `ready.sessions` at once; the rest queue. At each step boundary, while fewer than `sessions` run, the head of the queue is admitted to a free Session and passes its start checks (a reject takes no step and frees the Session). Placement, heat and counts carry over between requests. `queue_ms` runs from the end of the request's arrival checks (§ Prompts, § Grammars; from its arrival for a line read before `ready`) to admission. What KV a request starts from is open (§ KV reuse).
- **Steps** (`docs/architecture.md` § 8.2.5): a prefill chunk holds one request's prompt rows; decode rows, score windows and short prompts (a prompt's tail of ≤ 32 tokens) of several requests share 32-row steps. While a request has rows ready, at most one chunk runs between two 32-row steps, and prefilling requests take chunk turns round-robin. A chunk takes up to `prefill.chunk_tokens` rows while no other request has rows ready, else up to `prefill.shared_chunk_tokens` (`docs/engine.md` § Generation); where it may take the whole chunk it may take up to `prefill.sweep_tokens` rows, one backend call (a Prefill Sweep) that, like a chunk, never yields to other requests. So at `sessions` > 1 the chunk sizes of a request's prompt depend on whether other requests had rows ready, unless the two keys are equal and `prefill.sweep_tokens` resolves to the chunk; in Reproducible Mode every chunk has the shared size, and the calls a request's tokens go through depend only on the request and the configuration, never on the other requests.
- **Cancel** is per request, and its `final` is its only answer: there is no ack.
  - A queued request that is cancelled gets its `final` `cancel` at once.
  - A running one stops at the next step boundary: after its prefill chunk, its decode step or its score window, and also right after its admission, before its first step. A prompt cut short still ends; the other running requests go on. The wait is the rest of the backend call under way, whoever's it is: up to one prefill call: a chunk (≈ 25 s at `prefill.chunk_tokens` 2048, ≈ 8 s at 512) or a Prefill Sweep (≈ 300 s at 32,768 rows, `docs/PERF.md` § Prefill Sweep).
  - A second cancel of a running request is silent.
  - A cancel of an id that is not live (unknown, finished, a `count`'s, a `generate`'s ended at arrival) is a `warning` `unknown_cancel`.
  - Every race ends in exactly one `final`: a cancel that comes just before a natural end leaves that end's `finish_reason`.

## stdout

| `type` | Fields |
|---|---|
| `token` | `id`, `token`, `text` (the incremental UTF-8 piece, possibly empty; see below), `ms` (the time since this request's previous `token` line; for the first token, since its prefill started; `progress` lines do not reset it), `special` (`true` on a special token of either type, CONTROL or USER_DEFINED, EOS included; absent otherwise) |
| `score` | `id`, `pos`, `target`, `logp`, `argmax`, `logp_argmax`, `logp_eos`, `top` (64 × `[id, logp]`); `docs/engine.md` § Score requests |
| `progress` | `id`, `prompt_tokens` (N), `prefilled` (the prompt rows fed so far) |
| `busy` | `ms` (the stdout silence it ends); no `id`: a backend call is still running and making progress (§ Lifecycle, step watchdog) |
| `final` | `id`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `positions` (score), `seed`, `reproducible`, `timings` {`queue_ms`, `tokenize_ms`, `prefill_ms`, `decode_ms`, `score_ms`, `prefill_tok_s`, `decode_tok_s`, `grammar_ms`, `mask_ms`, `breakdown` (below)}, `stats` {`routed_picks`, `hot_picks`, `promotions`, `promotions_from_host`, `promotion_bytes`, `promotion_upload_ms`, `promotion_failures`, `evictions`, `host_picks`, `offline_picks`, `skipped_picks`, `substituted_picks`, `ssd_demand_bytes`, `ssd_promotion_bytes`, `ssd_prefetch_bytes`, `ssd_fill_bytes`, `drives` [{`disk`, `demand`, `promotion`, `prefetch`, `fill`, `rate_bps`}], `stall_ms`, `own_stall_ms`} (this request's deltas); `stop_text` or `error` {`code`, `message`} when they apply |

```
{"type":"token","id":"r7","token":1,"text":"<｜end▁of▁sentence｜>","ms":101.52,"special":true}
{"type":"progress","id":"r1","prompt_tokens":5000,"prefilled":2048}
{"type":"busy","ms":10000.4}
```

- **Interleaving:** the lines of concurrent requests interleave on stdout, each carrying its `id`. A generate's are its `progress` lines, its `token` lines, then its one `final`; a score's its `progress` line, its `score` lines, then its `final`. The lines of one step come in the admission order of its requests. A `count`'s `final`, and that of a `generate` ended at arrival (§ Prompts, § Grammars), come from the stdin reader, between any two other lines. A `busy` line has no `id` and belongs to no request; it comes only while a backend call runs, so between any two other lines, a request's included (also before its first `token`). A driver ignores it but for liveness.
- **`progress`** is written for every request that passes its start checks: one at admission, with `prefilled` 0 (a driver does not rely on the 0: § KV reuse), then one after each backend call that fed its prompt rows (a prefill chunk, a Prefill Sweep of several chunks' rows, or its short-prompt part of a 32-row step). The last one has `prefilled` = `prompt_tokens`, and all of them come before the request's first `token`. A score request writes only the admission one, with `prompt_tokens` its N tokens.
- Every `final` carries every field above but `positions`, `stop_text` and `error`; a value not known (a request that never started) is 0. `completion_tokens` counts exactly the `token` lines written for the request, and `positions` the `score` lines. In Reproducible Mode `seed` is 0. `stats.routed_picks`, `hot_picks`, `host_picks` (Cold picks found in the Host Cache) and `offline_picks` (Cold picks read for their step) and `skipped_picks` (router picks the opt-in skip rule did not compute, `docs/engine.md` `moe.skip.*`) count this request's own rows, so `hot_picks` + `host_picks` + `offline_picks` + `skipped_picks` = `routed_picks`; `substituted_picks` counts the stand-ins computed in skipped picks' place (both 0 with skipping off and on the fake backend); `promotions`, `promotions_from_host` (the done Promotions uploaded from a Host copy in RAM, not read), `promotion_bytes` and `promotion_upload_ms` (the done Promotions' bytes, a Host copy's uploads included, and the sum of their upload times, so the upload rate is bytes ÷ ms; 0 and 0.0 on the fake backend), `promotion_failures`, `evictions` and the reader's bytes by class `ssd_demand_bytes`, `ssd_promotion_bytes`, `ssd_prefetch_bytes` and `ssd_fill_bytes` are the engine's totals over the request's lifetime, shared with the requests that ran meanwhile, and `drives` splits them per reader drive (per class the drives sum to the `ssd_*` field; `rate_bps` is the drive's rate at the final; `[]` without a reader); `stall_ms` is the sum of the three phases' breakdown `stall_ms`, over the steps that carried its rows, and `own_stall_ms` this request's share of it (`docs/engine.md` § Request statistics).
- `timings.breakdown` is `{"prefill": P, "decode": P, "score": P}`, the backend's per-component host timers of the calls that carried this request's rows in each phase (a step shared with other requests counts whole in each; `prefill_ms`, `decode_ms` and `score_ms` are the phases' wall times) (`docs/PERF.md` § Breakdown has the attribution rules and how to read them). Each `P` has `steps` (prefill chunks, decode or score windows), `total_ms` (the phase's `timings` value), the components `device_a_ms`, `device_b_ms`, `device_h_ms` (waits for the device, by the segment kind waited for), `dispatch_ms` (enqueueing segments: trace replays, eager ops' host dispatch), `cold_ms` (Cold Experts), `promotion_ms` (the Expert Cache's write gate, commit and apply), `engram_ms` (waits for Engram rows), `sync_ms` (host–device transfers), `routing_ms` (router picks, Hot/Cold split, Policy), `sampling_ms` (host sampling; a score request's rows), `other_ms` = `total_ms` − the sum of the others, and the counts `writes`, `readbacks`, `replays`; then the miss path's `stall_ms` (the Cold waits past each layer's resident work, a part of `cold_ms`, so not subtracted in `other_ms`) and its demand reads' counts `demand_reads`, `demand_bytes`, `demand_queue_ms` and `demand_read_ms` (sums over the reads of each read's queue and service time; `docs/engine.md` § Request statistics) and `demand_ms_p50` (the median of the reads' latencies, a read's latency being its queue + service time, from a histogram of 32 log-spaced bins per octave from 1/16 to 65,536 ms: within ±1.1 % of the true median, 1/16 or 65,536 when it falls in an end bin; null when the phase has no demand reads) and `demand_ms_p50_uploading` (the same median over the demand reads submitted while the Expert Cache was uploading to the card; null without such reads) and `demand_offline_bytes` (the steps of ≤ 32 rows' distinct Offline Experts, in whole pages); then the chunk steps' stream (`docs/engine.md` § Request statistics): `stream_reads`, `stream_bytes` (also in the demand counts), `stream_offline_bytes`, `stream_joins`, `stream_stall_ms` and `stream_span_ms`; then the phase's tier picks `routed_picks`, `hot_picks`, `host_picks`, `offline_picks` (this request's own rows in the calls charged to the phase, so `hot_picks` + `host_picks` + `offline_picks` = `routed_picks`) and the reader's bytes by class `ssd_demand_bytes`, `ssd_promotion_bytes`, `ssd_prefetch_bytes`, `ssd_fill_bytes` and their split per drive `drives` [{`disk`, `demand`, `promotion`, `prefetch`, `fill`}] (engine-wide, each charged call getting those completed since the request's previous charged call, or since it reached the backend for the first, so reads between calls land in the next call's phase and those after the last call in the last charged phase; a step shared with other requests counts its bytes whole in each). For each of these eight the three phases sum to the `stats` field of the same name, except in the finals an engine failure writes (§ Lifecycle), which carry the phases as they stood, and in that of a request ended before its first backend call, whose phases are 0. A phase that did not run is all 0, its `demand_ms_p50` and `demand_ms_p50_uploading` null. With `perf.breakdown=false` every component but `other_ms` is 0; the counts (the picks and bytes too) are still counted. The first sample after prefill counts in `decode`, as `decode_ms` does.
- `timings.grammar_ms` is the time to compile the request's grammar (or to find it in the cache, § Grammars). `timings.mask_ms` is the Step Thread's time on the request's grammar, summed over its tokens: the masks, the EOS rule and the matcher's advance by each sampled token; it is part of `decode_ms` and is not in `breakdown`. Both are in every `final`, as numbers, and 0 without `grammar`.
- `finish_reason`: `stop` (EOS, unless `ignore_eos`, or a stop string, which `stop_text` names), `length` (`max_tokens` reached, or prompt plus completion reached L), `done` (a score request finished, or a `count` passed), `cancel`, `error` (with `error`, § Error codes).
- The EOS token is written as a `token` line, with `special`, and counted.
- **`count`'s `final`** carries every `final` field: `finish_reason` `done`, `prompt_tokens` N, `completion_tokens` 0, `seed` 0, `reproducible` as configured, every timing 0 but `tokenize_ms` (`queue_ms` 0: a `count` is never queued; `breakdown` all 0), `stats` all 0. No `diag` follows it. A prompt with N ≥ L gets the same `final` with `finish_reason` `error` and the `error` `context_length_exceeded`, and no stderr `error`; a `generate` with N ≥ L gets the same `error`, with `prompt_tokens` N:

```
{"type":"final","id":"c1","finish_reason":"done","prompt_tokens":5000,"completion_tokens":0,"seed":0,"reproducible":false,"timings":{"queue_ms":0.0,"tokenize_ms":3.204117,"prefill_ms":0.0,"decode_ms":0.0,"score_ms":0.0,"prefill_tok_s":0.0,"decode_tok_s":0.0,"grammar_ms":0.0,"mask_ms":0.0,"breakdown":{"prefill":{"steps":0,"total_ms":0.0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"cold_ms":0.0,"promotion_ms":0.0,"engram_ms":0.0,"sync_ms":0.0,"routing_ms":0.0,"sampling_ms":0.0,"other_ms":0.0,"writes":0,"readbacks":0,"replays":0,"stall_ms":0.0,"demand_reads":0,"demand_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"stream_reads":0,"stream_bytes":0,"stream_offline_bytes":0,"stream_joins":0,"stream_stall_ms":0.0,"stream_span_ms":0.0,"routed_picks":0,"hot_picks":0,"host_picks":0,"offline_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[]},"decode":{"steps":0,"total_ms":0.0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"cold_ms":0.0,"promotion_ms":0.0,"engram_ms":0.0,"sync_ms":0.0,"routing_ms":0.0,"sampling_ms":0.0,"other_ms":0.0,"writes":0,"readbacks":0,"replays":0,"stall_ms":0.0,"demand_reads":0,"demand_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"stream_reads":0,"stream_bytes":0,"stream_offline_bytes":0,"stream_joins":0,"stream_stall_ms":0.0,"stream_span_ms":0.0,"routed_picks":0,"hot_picks":0,"host_picks":0,"offline_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[]},"score":{"steps":0,"total_ms":0.0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"cold_ms":0.0,"promotion_ms":0.0,"engram_ms":0.0,"sync_ms":0.0,"routing_ms":0.0,"sampling_ms":0.0,"other_ms":0.0,"writes":0,"readbacks":0,"replays":0,"stall_ms":0.0,"demand_reads":0,"demand_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"stream_reads":0,"stream_bytes":0,"stream_offline_bytes":0,"stream_joins":0,"stream_stall_ms":0.0,"stream_span_ms":0.0,"routed_picks":0,"hot_picks":0,"host_picks":0,"offline_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[]}}},"stats":{"routed_picks":0,"hot_picks":0,"promotions":0,"promotions_from_host":0,"promotion_bytes":0,"promotion_upload_ms":0.0,"promotion_failures":0,"evictions":0,"host_picks":0,"offline_picks":0,"skipped_picks":0,"substituted_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[],"stall_ms":0.0,"own_stall_ms":0.0}}
{"type":"final","id":"c2","finish_reason":"error","prompt_tokens":150000,"completion_tokens":0,"seed":0,"reproducible":false,"timings":{"queue_ms":0.0,"tokenize_ms":96.51823,"prefill_ms":0.0,"decode_ms":0.0,"score_ms":0.0,"prefill_tok_s":0.0,"decode_tok_s":0.0,"grammar_ms":0.0,"mask_ms":0.0,"breakdown":{"prefill":{"steps":0,"total_ms":0.0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"cold_ms":0.0,"promotion_ms":0.0,"engram_ms":0.0,"sync_ms":0.0,"routing_ms":0.0,"sampling_ms":0.0,"other_ms":0.0,"writes":0,"readbacks":0,"replays":0,"stall_ms":0.0,"demand_reads":0,"demand_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"stream_reads":0,"stream_bytes":0,"stream_offline_bytes":0,"stream_joins":0,"stream_stall_ms":0.0,"stream_span_ms":0.0,"routed_picks":0,"hot_picks":0,"host_picks":0,"offline_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[]},"decode":{"steps":0,"total_ms":0.0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"cold_ms":0.0,"promotion_ms":0.0,"engram_ms":0.0,"sync_ms":0.0,"routing_ms":0.0,"sampling_ms":0.0,"other_ms":0.0,"writes":0,"readbacks":0,"replays":0,"stall_ms":0.0,"demand_reads":0,"demand_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"stream_reads":0,"stream_bytes":0,"stream_offline_bytes":0,"stream_joins":0,"stream_stall_ms":0.0,"stream_span_ms":0.0,"routed_picks":0,"hot_picks":0,"host_picks":0,"offline_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[]},"score":{"steps":0,"total_ms":0.0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"cold_ms":0.0,"promotion_ms":0.0,"engram_ms":0.0,"sync_ms":0.0,"routing_ms":0.0,"sampling_ms":0.0,"other_ms":0.0,"writes":0,"readbacks":0,"replays":0,"stall_ms":0.0,"demand_reads":0,"demand_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"stream_reads":0,"stream_bytes":0,"stream_offline_bytes":0,"stream_joins":0,"stream_stall_ms":0.0,"stream_span_ms":0.0,"routed_picks":0,"hot_picks":0,"host_picks":0,"offline_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[]}}},"stats":{"routed_picks":0,"hot_picks":0,"promotions":0,"promotions_from_host":0,"promotion_bytes":0,"promotion_upload_ms":0.0,"promotion_failures":0,"evictions":0,"host_picks":0,"offline_picks":0,"skipped_picks":0,"substituted_picks":0,"ssd_demand_bytes":0,"ssd_promotion_bytes":0,"ssd_prefetch_bytes":0,"ssd_fill_bytes":0,"drives":[],"stall_ms":0.0,"own_stall_ms":0.0},"error":{"code":"context_length_exceeded","message":"prompt: 150000 tokens reach the context of 131072"}}
```

### Stop strings and held text

- **Stop strings** match the text of plain tokens only, reasoning between `<think>` and `</think>` included. A special token is never part of a match and ends any partial match. The match that ends first wins, ties by the order of `stop`.
- **Held text.** `token` lines stay one per token. The engine holds back the unsent tail of a request's plain text while it could begin a stop string, and the bytes of an incomplete UTF-8 character; a token whose text is all held gets `text` "". Held text comes out in the `text` of the token line at which it stops being a possible stop-string prefix (or the character is complete).
- **At a stop-string match**, the line of the token that completes it has `text` ending just before the match: the match and everything after it go, an incomplete character included. The `final` has `finish_reason` `stop` and `stop_text`, the matched string.
- **At `length` or EOS**, the held text goes out with the last token line, an incomplete character as U+FFFD.
- **On `cancel` or `error`** the held text is dropped.
- **A `special` line's `text`** ends with the token's own text. Anything before it is held plain text released on that line: a stop-string prefix, or an incomplete character that became U+FFFD.
- So the concatenated `text` of a request is valid UTF-8, and holds no plain-text match of its stop strings.

## stderr

| `type` | Fields (all also carry `t`, seconds since the process started) |
|---|---|
| `config` | `protocol` (3), `version`, `build` {`ttiom_commit`, `ttiom_dirty`, `tt_metal_commit`}, `config` (every key, flat, dotted, `input.max_line_bytes` among them), `source` per key (`default`, `hardware`, `file`, `set`, `reproducible`), `hardware` {`cores`, `cap` (MiB), `row` (null: no row)}: the hardware-defaults key and its row (`docs/engine.md` § Hardware defaults) |
| `memory_ledger` | the device backend's step `memory`, once, before the device (`docs/architecture.md` § 10.8): `cap` (B), `cap_source` (`rlimit_memlock`, `mem_available` or `set`), `entries` [{`name`, `bytes`, `kind`}] in the order `engram_allowance`, `fixed_buffers`, `prefill_window`, `prefill_sweep`, `promotion_staging`, `startup_transient`, `session_state`, `ttmetal_sysmem`, `ttmetal_libraries`, `page_tables`, `page_cache_slab`, `malloc_slack`, `host_cache_metadata`, `router_copies`, `host_form_scratch` (kinds `anonymous`, `page_cache`, `hugetlb`, `kernel`), `host_cache` {`bytes`, `region`, `classes` [{`slot_bytes`, `slots`, `reserve_floor`}]} (the Host Cache is not among `entries`; the entries and its `bytes` sum to `cap`), `anonymous` (Σ the anonymous entries + `region`: the figure to compare with `VmHWM`), `sweep_tokens` (`prefill.sweep_tokens` as resolved at this step; equal to `prefill.chunk_tokens`: no sweep). Also written before a `memory` failure. `--fake-backend` writes none |
| `ready` | `protocol` (3), `startup_ms`, `kv_mib` (the KV of all Sessions, the index keys' TILE copies included: `LayerStack::memory().kv_all()`), `cache_slots`, `vocab`, `sessions` (S = min(`sessions`, the backend's)), `context_length` (L = min(`context_length`, the backend's `max_context`)) |
| `cache_loaded` | `ms`, `experts`, `failed`; exactly once, also with 0 slots |
| `host_cache_loaded` | the Host Cache's fill has ended (`HostCacheLoadReport`): `ms` (from its start in `layer_stack`), `experts` (its loads done), `bytes` (of the done loads, demand reads of fill loads included), `failed` (failed or cancelled); once, at any time after `memory_ledger`, also before `ready`; a fill that ends after shutdown began writes none. `--fake-backend` writes it once, all 0, right after `cache_loaded` |
| `warning` | `code`, `message` |
| `error` | `code`, `message`, `id` when known (§ Error codes) |
| `fatal` | `code`, `message`; the last line the engine writes |
| `diag` | after each `final` of a request that started (was admitted): `id`, its token counts, `prefill_tok_s`, `decode_tok_s`, `hot_share` (the share of routed picks that hit Hot Experts), a generate's `prefill_skipped_rows` (its prompt rows that skipped the skip source's FFN and the layers after it, `prefill.layer_skip` in `docs/engine.md`; 0 with the key off); more at `log.level` `debug` (below); and other code's text (below). With `perf.sync_segments`, after the request's diag, one `{"id", "perf_layers": {"phase", "steps", "a_ms": [40], "b_ms": [40], "h_ms"}}` per phase that ran (at any `log.level`): per-layer device ms of A_L (layer L−1's combine at its head) and B_L, and of H, each the median over the phase's steps that ran the segment (null where none did: a `prefill.layer_skip` chunk runs none after its skip source's A). With `perf.breakdown` (at `log.level` `info` or `debug`), after those, one `{"id", "perf_writes": {"phase", "steps", "p", "l2", "l3", "e0", "e"}}` per phase that ran: its host → device writes per step by class (`docs/architecture.md` § 3.7; `docs/PERF.md` § Transfers). With `perf.layer_events`, one `{"id", "perf_events": {"phase", "steps", "layers": {event: [40]}, "median": {event}}}` per phase that ran: each event's ms after its layer's L1 readback returned, the per-layer median over the phase's steps (null where a layer never reached it) and the median over all its layer steps |

```
{"type":"ready","t":36.18,"protocol":3,"startup_ms":36180.4,"kv_mib":728.6455078125,"cache_slots":589,"vocab":129280,"sessions":1,"context_length":131072}
```

- The `config` event is the first stderr line of every run that reads its config (§ Lifecycle). CMake records the commits at build time, or `unknown`.
- **Foreign output.** Other code writes plain text to fds 1 and 2: tt-metal's logger (stdout), DENSE's memory report (`std::clog`), POLICY's warnings (`std::cerr`). The engine points both fds at pipes in every serving mode (`ForeignOutput`, `src/engine/foreign_output.cpp`) and writes each line as a `diag` `{"source": "stdout"|"stderr", "text": <the line>}` (split at 64 KiB), so every line of both streams stays one JSON object and stdout carries only protocol lines. The protocol goes to duplicates of the original fds. The pipes are drained at exit, after tt-metal's static destructors (lines arriving with no engine left are written as `diag` lines directly), and before the `fatal` of exit 3. `--help`, `--version`, `--print-config` and exit 2 write their streams directly.
- **Reader diag** (device backend, step `reader`, at any `log.level`): `{"reader": {"choice", "drives": [{"disk", "model", "depth", "rate_bps", "card_links", "packs", "engram", "copies"}]}}`: `choice` is `reader.replica_choice`; one entry per drive pool: the whole-disk name (`nvme0n1`; `dev-MAJ:MIN` without a block device), sysfs's `device/model` (null without), the pool's depth after the Engram-drive cap, the calibrated rate (null without calibration), `card_links` (bit c: the drive shares card index c's PCIe link, found in sysfs at startup, `docs/architecture.md` § 10.4 decision 10; no key sets it), the packs it holds a copy of (`coded`, `host`), whether it holds `engram.gguf`, and the copies it reads, `[{"pack", "path"}]` (the paths as listed: the Model Directory's, a Replica's).
- **Resident diags** (device backend, `log.level` `debug`): one `{"host_residents": {"count", "hash"}}` at each step's begin, after the Host Cache's commit: the number of resident Host Cache slots and a hash of their (layer, expert, class, slot) map entries (not their bytes), so two equal diags mean the same resident set.
- **Promotion diags** (device backend, `log.level` `debug`): one `{"promotion": {"id", "layer", "expert", "copy", "source", "status", "duplicate"}}` per Result of a Promotion a tick applied (not the initial load's), at the step's begin that returns it: `copy`, a landed Host copy existed at its tick; `source` `"host"` (uploaded from that copy) or `"ssd"` (read from the Coded Pack); `status` `done`, `failed` or `cancelled` (a rejected Promotion is `cancelled`); `duplicate`, the expert's Host Cache slot is flagged a duplicate after that begin (false without a slot).
- **Shutdown diags** (device backend, `log.level` `debug`): `{"close": "layer_stack"|"moe"|"engram"|"reader"|"device"}` after each, in that order, and `{"dram_after_open": B0, "dram_before_close": B1}` (DRAM bytes allocated right after the device open, and once the stages are closed) before the device closes; the two are equal when the stages freed everything. When the input ends before the initial Hot Expert load does, the backend cancels the rest of it first, so `cache_loaded` still comes exactly once; a failure of that wait is a `diag` `{"initial_load_not_reported": "<what>"}` (at any `log.level`).

Warning codes:

| Code | Meaning |
|---|---|
| `promotion_failed` | CACHE could not promote an expert (it stays Cold) |
| `host_load_failed` | a Host Cache read failed or was cancelled (layer, expert, cause): a prefetch's or the fill's expert stays Offline, a demand or wave read's slot is freed |
| `reader_cpus_ignored` | the reader could not pin its pool threads, or CACHE its thread, to `reader.cpus`; they run unpinned (one warning from each) |
| `reader_uncalibrated` | a drive holding a pack has no entry in `.ttiom-reader-calibration.json` (`docs/engine.md` § Reader calibration); the message names every such disk with the depth it runs at ("auto" falls back to the default depth, `reader.depth` and the Engram cap still apply) |
| `fill_cpus_ignored` | the Host Cache could not pin its fill thread to `reader.cpus` (`HostCacheConfig::fill_cpus`); it runs unpinned |
| `profile_save_failed` | `UsageProfile::save()` failed; the engine goes on |
| `perf_sync_segments` | at startup, `perf.sync_segments` is on: decode is slower, for diagnosis only |
| `sampling_overridden` | Reproducible Mode replaced a request's sampling fields with greedy, seed 0 |
| `unknown_cancel` | a cancel of an id that is neither queued nor running |
| `skip_inactive` | at startup, a `moe.skip.*` rule key is not at its default while `moe.skip.candidates` is `off`: nothing is skipped; the message names the keys |
| `grammar_pruned` | a step's parse stacks reached 4,096 and the engine kept a subset (§ Grammars, Masked sampling); once per request, the message names its id |

## Error codes

| Code | Written as | Condition |
|---|---|---|
| `bad_json` | stderr `error` only, no `id`; no `final` | a line that is not JSON, not valid UTF-8 (lone surrogates included) or not an object |
| `bad_request` | stderr `error` only; no `final` | a line with no usable id (no `id` on the `error`); a non-cancel line with a live id; a `cancel` with an extra field |
| `line_too_long` | stderr `error` only, no `id`; no `final` | a line over `input.max_line_bytes` |
| `bad_request` | `final` `error` + stderr `error` with `id` | a usable id with an unknown or missing `type`, an unknown field, a bad value or not exactly one prompt form; a `grammar` with `ignore_eos: true`; a failed prompt check other than length (no tokens, id ≥ `vocab`, a `special` that is not a special token, an encoder exception); a score's start checks; a `count` before `ready` |
| `context_length_exceeded` | `final` `error` only, `prompt_tokens` N | a `count` or `generate` prompt of N ≥ L tokens; the message is `prompt: N tokens reach the context of L` |
| `unsupported_grammar` | `final` `error` only, before any step (no `progress`) | a `generate.grammar` the engine refuses (§ Grammars) |
| `startup_failed` | `final` `error` of each queued request, then `fatal` | exit 3: startup failed (§ Exit codes) |
| `backend_error` | `final` `error` of each running and queued request, then `fatal` | exit 4 |
| `step_timeout` | `final` `error` of each running and queued request, then `fatal` | exit 5 |
| `bad_config` | `fatal` only | exit 2 |

The stderr-only codes are sender bugs: the line gets no `final`, so a request it was meant to be never ends (§ Driving the engine). `cancel` is a `finish_reason`, not an error code.

## Lifecycle

`docs/engine.md` § Startup, Usage Profile saves, shutdown gives the startup order and the profile saves; this is what a driver sees.

- **`config`** is the first stderr line of every run that reads its config. A bad command line or config is exit 2 with only the `fatal`, before any `config`. Exit 2 can still follow `config`: pinning the threads to `threads.aux_cpus` and `threads.step_cpu` (startup step 2) fails as `bad_config` naming the key.
- **Requests are read from before `ready`.** A `generate` or `score` queues; a `count` is a `bad_request`. A startup failure (exit 3) fails the queued requests, in arrival order, then writes the `fatal`.
- The device backend writes the reader diag and `memory_ledger` while it is built. Then `ready`; `cache_loaded` comes once, from the background load after it (before `ready` in Reproducible Mode). `host_cache_loaded` comes once when the Host Cache's fill ends, before or after `ready`; requests served before it run slower (their Cold picks join the fill's reads), so timed runs wait for it.
- **A signal during startup** is held: once serving starts, the queued requests end with `cancel` and the engine exits 0. The startup itself is not interrupted.
- **EOF on stdin:** the running and queued requests finish, the profile is saved, exit 0. After the engine starts to stop (a signal, stdout closed, a failure), the lines it reads get nothing, not even an `error`.
- **SIGTERM or SIGINT:** the queued requests end with `cancel` at once, every running one with `cancel` at the next step boundary; the profile is saved, exit 0. A second signal does nothing more. A `cancel` final the driver did not ask for means the engine is stopping.
- **stdout closed** (a failed write, `EPIPE` included): handled as SIGTERM, exit 0; later output is dropped. A failed stderr write is ignored.
- **The step watchdog** times each backend call (a prefill chunk, `end_prompt`, a 32-row step, a sample, a reset) from its start, or from its last progress mark. A mark is a Host Cache read that a Cold wait of the call waits on landing: a fill read that a Cold pick joined, a demand read of a leased Offline Expert, or a chunk step's first stream read into each stream slot (`docs/engine.md` § Startup step 6; a slot's later stream reads are the layer's tail); in a chunk step (more rows than a 32-row step), each layer that ends is a mark too (its router readback proves the device ran it), and in a Prefill Sweep each chunk's router readback of each layer too. Nothing else marks progress. A call that goes `step_timeout_ms` without returning and without a mark is `step_timeout`, exit 5: a call that waits on the fill or on its demand reads as long as they keep landing is not, nor a grown chunk or a sweep whose layers keep ending; a read or a layer that stalls (a hung device) still is. The initial Hot Experts load and the profile saves are not timed.
- **Liveness guarantee.** While a request is admitted, each backend call goes at most `step_timeout_ms` without returning or a progress mark (exit 5), and every call that carries its rows writes a stdout line (`progress`, `token`, `score` or `final`). A mark that comes after min(`step_timeout_ms` / 2, 10 s) of stdout silence writes `busy`, so a long call is silent for at most that plus `step_timeout_ms`. So stdout silence longer than `step_timeout_ms` + 30 s while a request is in flight means a hung engine.

## Exit codes

| Exit | Cause | `fatal` code |
|---|---|---|
| 0 | EOF, SIGTERM/SIGINT, or stdout closed | — |
| 2 | bad command line or config (also after `config`: § Lifecycle) | `bad_config` |
| 3 | startup failure (Model Directory, weights, device, allocation; `--calibrate-reader`'s reads and file) | `startup_failed` |
| 4 | an exception from the backend during a request (tt-metal error or other), or a failure of the stdin reader (out of memory on a line, `std::random_device`); an encoder exception is a `bad_request`, not an exit | `backend_error` |
| 5 | a backend call did not return within `step_timeout_ms` | `step_timeout` |

- On exits 3–5 the running requests, in admission order, then every queued one (a request is queued once the reader has read its line, a `generate` read from `ready` on once it passes its prompt checks on the reader (§ Prompts); a line still unread on stdin, or a `generate` still in its checks, gets nothing), get `final` `error` with the exit's code (a running request's counts are exactly the `token` lines, for score the `score` lines, written for it before). The `fatal` is written last, and the process ends through `std::_Exit`: no destructor runs and the learned profile is not saved.
- **Exit deadline.** On exits 3–5 the process ends within 5 s of the failure, whether or not its finals and `fatal` were written (a driver that does not read stdout may get neither).
- After exits 3–5 on the device, the caller resets it before the next start (`scripts/device-run` does after a failed job). Exit 0 needs no reset.

## Driving the engine

- **Only a stdout `final` ends a request.** No `error`, `warning` or `fatal` does.
- **Only the end of the process fails requests that have no `final`.** The finals and `fatal` of a failing exit are a courtesy: the deadline, a death by signal or a kill can leave them unwritten. After the process ends, read both pipes to EOF, then fail every sent request without a `final`.
- **Liveness:** with a request in flight (sent, no `final`), no stdout line for `step_timeout_ms` (from `config`) + 30 s means a hung engine: kill it and take the failure path. A long prefill writes a `progress` line after every chunk (a sweep: one line after its call, `prefilled` up by its rows), and a call waiting on the Host Cache fill or on its demand reads, or a grown chunk or sweep whose layers advance, writes `busy` lines, so none is silent that long; every stdout line, `busy` included, ends the silence.
- **Read both pipes, each on a thread that waits on nothing else.** The engine's writes block while a pipe is full, and both streams share one lock, so an unread stderr stalls stdout, the cancels and the shutdown with it. **Write stdin from one writer:** a long line blocks the writer while the engine reads it.
- **Send nothing before `ready`.** A `count` gets a `bad_request`, and a startup failure fails whatever was queued. (EVAL's Python client may send `generate` and `score` early.) Take `sessions` and `context_length` from `ready`, not from `config`.
- **An `error` with no `id` means desync.** A driver that builds valid lines never gets one: the engine read something the driver did not mean to send. Fail the in-flight requests and restart the engine.
- **A wrapper may print non-JSON lines before `config`** (`scripts/device-run`'s `device-run:` lines on stderr). Scan for `config`; log any line that is not a JSON object with a string `type`, and never fail on one.
- **On `unsupported_grammar`**, re-send the same request without `grammar`; the id may be reused at once, since the refusal is its `final`. `build/ttiom-server` also logs a `warning`. The same engine build refuses the same grammar again.
- **Exit 2 is persistent:** restarting with the same command line and config repeats it. Exits 3–5 need a device reset (as does a kill or another death by signal) before a restart; an unrequested exit 0 needs none. A driver that dies leaves the engine reading EOF: the queue drains, and the engine's first failed stdout write (at most one chunk later, through `progress`) makes it exit 0.

## KV reuse

The protocol leaves room for reusing KV across requests. A driver relies on none of these: that a request starts from an empty KV, at position 0, in the lowest free Session, or that its prefill covers the whole prompt (the first `progress.prefilled` may be above 0; `prompt_tokens` is always the whole prompt).

Reserved names, for a later protocol:

| Name | Where | Type | Meaning |
|---|---|---|---|
| `cache_key` | `generate` request | string | a hint naming the prefix a request may share with earlier ones; an unknown field (`bad_request`) |
| `cached_tokens` | `final` | int | the prompt tokens taken from reused KV; absent = 0 |
| `session` | `progress` | int | the Session the request runs in |

The engine writes none of the reserved names; a driver reads an absent `cached_tokens` as 0.

## Example session

`build/ttiom --fake-backend` with, sent after `ready`, one `count`, one generate, and one cancel of an unknown id, then EOF (exit 0). The `config` line lists only the keys this example needs; the real one lists every key.

stdin:

```
{"type":"count","id":"c1","text":"Hello"}
{"type":"generate","id":"r1","text":"Hello","max_tokens":4,"temperature":0}
{"type":"cancel","id":"r0"}
```

stdout:

```
{"completion_tokens":0,"finish_reason":"done","id":"c1","prompt_tokens":5,"reproducible":false,"seed":0,"stats":{"drives":[],"evictions":0,"host_picks":0,"hot_picks":0,"offline_picks":0,"own_stall_ms":0.0,"promotion_bytes":0,"promotion_failures":0,"promotion_upload_ms":0.0,"promotions":0,"promotions_from_host":0,"routed_picks":0,"skipped_picks":0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"substituted_picks":0},"timings":{"breakdown":{"decode":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":0,"offline_picks":0,"other_ms":0.0,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":0,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":0,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0,"writes":0},"prefill":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":0,"offline_picks":0,"other_ms":0.0,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":0,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":0,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0,"writes":0},"score":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":0,"offline_picks":0,"other_ms":0.0,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":0,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":0,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0,"writes":0}},"decode_ms":0.0,"decode_tok_s":0.0,"grammar_ms":0.0,"mask_ms":0.0,"prefill_ms":0.0,"prefill_tok_s":0.0,"queue_ms":0.0,"score_ms":0.0,"tokenize_ms":0.00547},"type":"final"}
{"id":"r1","prefilled":0,"prompt_tokens":5,"type":"progress"}
{"id":"r1","prefilled":5,"prompt_tokens":5,"type":"progress"}
{"id":"r1","ms":0.022242,"text":"","token":200,"type":"token"}
{"id":"r1","ms":0.02618,"text":"Ÿ","token":187,"type":"token"}
{"id":"r1","ms":0.014398,"text":"�","token":150,"type":"token"}
{"id":"r1","ms":0.008697,"text":"l","token":111,"type":"token"}
{"completion_tokens":4,"finish_reason":"length","id":"r1","prompt_tokens":5,"reproducible":false,"seed":5674105332572014725,"stats":{"drives":[],"evictions":4,"host_picks":0,"hot_picks":960,"offline_picks":0,"own_stall_ms":0.0,"promotion_bytes":0,"promotion_failures":0,"promotion_upload_ms":0.0,"promotions":4,"promotions_from_host":0,"routed_picks":1920,"skipped_picks":0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"substituted_picks":0},"timings":{"breakdown":{"decode":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.002214,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":360,"offline_picks":0,"other_ms":0.049887,"promotion_ms":0.0,"readbacks":4,"replays":0,"routed_picks":720,"routing_ms":0.0,"sampling_ms":0.003716,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":3,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.055817,"writes":3},"prefill":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.001213,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":600,"offline_picks":0,"other_ms":0.014486999999999998,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":1200,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":1,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0157,"writes":1},"score":{"cold_ms":0.0,"demand_bytes":0,"demand_ms_p50":null,"demand_ms_p50_uploading":null,"demand_offline_bytes":0,"demand_queue_ms":0.0,"demand_read_ms":0.0,"demand_reads":0,"device_a_ms":0.0,"device_b_ms":0.0,"device_h_ms":0.0,"dispatch_ms":0.0,"drives":[],"engram_ms":0.0,"host_picks":0,"hot_picks":0,"offline_picks":0,"other_ms":0.0,"promotion_ms":0.0,"readbacks":0,"replays":0,"routed_picks":0,"routing_ms":0.0,"sampling_ms":0.0,"ssd_demand_bytes":0,"ssd_fill_bytes":0,"ssd_prefetch_bytes":0,"ssd_promotion_bytes":0,"stall_ms":0.0,"steps":0,"stream_bytes":0,"stream_joins":0,"stream_offline_bytes":0,"stream_reads":0,"stream_span_ms":0.0,"stream_stall_ms":0.0,"sync_ms":0.0,"total_ms":0.0,"writes":0}},"decode_ms":0.055817,"decode_tok_s":71662.75507461885,"grammar_ms":0.0,"mask_ms":0.0,"prefill_ms":0.0157,"prefill_tok_s":318471.33757961786,"queue_ms":0.053552,"score_ms":0.0,"tokenize_ms":0.002454},"type":"final"}
```

stderr:

```
{"build":{"tt_metal_commit":"670c211f1e","ttiom_commit":"eba81b5f919ff034bf927e6910d07f6c7397cadb","ttiom_dirty":false},"config":{"context_length":131072,"input.max_line_bytes":8388608,"log.level":"info","reproducible":false,"sessions":1,"step_timeout_ms":120000},"protocol":3,"source":{"context_length":"default","input.max_line_bytes":"default","log.level":"default","reproducible":"default","sessions":"default","step_timeout_ms":"default"},"t":0.000382481,"type":"config","version":"0.0.1"}
{"cache_slots":0,"context_length":131072,"kv_mib":0.0,"protocol":3,"sessions":1,"startup_ms":0.820749,"t":0.00082144,"type":"ready","vocab":266}
{"experts":0,"failed":0,"ms":0.0,"t":0.000968431,"type":"cache_loaded"}
{"bytes":0,"experts":0,"failed":0,"ms":0.0,"t":0.000986276,"type":"host_cache_loaded"}
{"code":"unknown_cancel","message":"cancel of r0: no queued or running request has it","t":0.782050517,"type":"warning"}
{"completion_tokens":4,"decode_tok_s":71662.75507461885,"hot_share":0.5,"id":"r1","prefill_skipped_rows":0,"prefill_tok_s":318471.33757961786,"prompt_tokens":5,"t":0.782352946,"type":"diag"}
{"id":"r1","perf_writes":{"e":0.0,"e0":0.0,"l2":0.0,"l3":0.0,"p":1.0,"phase":"prefill","steps":1},"t":0.782368044,"type":"diag"}
{"id":"r1","perf_writes":{"e":0.0,"e0":0.0,"l2":0.0,"l3":0.0,"p":1.0,"phase":"decode","steps":3},"t":0.782379837,"type":"diag"}
```

ByteCodec encodes `Hello` as 5 byte tokens. The first token's `text` is empty: byte 197 (0xC5) starts a two-byte UTF-8 sequence, which the next token completes as `Ÿ`; token 150 (byte 0x93) is a lone continuation byte, U+FFFD.
