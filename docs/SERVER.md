# The ttiom server

`build/ttiom-server` serves DeepSeek-V4.1-Flash to agent harnesses over HTTP/1.1 and HTTPS, through the OpenAI Chat Completions, Models and Responses APIs (Responses in the OpenAI and the Open Responses dialect). It is one of two processes (`docs/adr/003-server.md`): the server starts `build/ttiom` as a supervised child and drives it over the engine's JSONL protocol 4 (`docs/ENGINE-JSONL.md`); it never links the engine. The server renders each chat into a `parts` prompt, queues Requests, runs at most the engine's `sessions` of them at once, parses the engine's tokens back into reasoning, content and tool calls, and restarts the engine when it fails. The engine's own command line, keys and lifecycle are in `docs/engine.md`.

The code: `app/server_main.cpp` (command line, exit codes), `src/server/` (`ttiom_server`: HTTP and TLS, config and log, supervisor, scheduler, the API-neutral generation core, the Chat Completions, Responses and Models endpoints), `src/protocol/` (`ttiom_protocol`, the protocol's types, shared with the engine), `src/chat/` (`ttiom_chat`: the chat template and the output parser). Tests: `test/server/`.

Terms: a **Request** is one API call, served as one engine request; it runs in one **Session** of the engine; a **Conversation** spreads over many Requests; the server keeps no state of it and names it to the engine's Prompt Cache only through the Cache Entry its session headers bind (§ Prompt cache identities, `GLOSSARY.md`).

## Building and running

```sh
cmake --build build --target ttiom ttiom-server
build/ttiom-server [--config FILE] [--set KEY=VALUE]... [--print-config] [--version] [--help]
```

- `--config FILE`: one JSON object of config keys; prefixes are nested objects (`{"listen": {"http": "127.0.0.1:9000"}}` is `--set listen.http=127.0.0.1:9000`). At most once.
- `--set KEY=VALUE`: one key; the value is parsed as JSON, else taken as a plain string (`--set log.level=debug`, `--set 'engine.set=["sessions=2"]'`). Options take their value as the next argument.
- **Precedence:** the defaults, then the `--config` file, then each `--set` in command-line order (wherever `--config` stands).
- `--print-config`: writes the `config` line (§ Logs) to stdout and exits 0. It opens no socket and starts no engine; files named by keys (`tls.*`, `auth.keys_file`) are not read.
- `--version`: `ttiom-server <version> <commit>[ dirty]` on stdout, exit 0.
- `--help`: the usage on stdout, exit 0. `--help` and `--version` act after the command line's syntax check and before any config is read.
- The server runs in the foreground until SIGTERM or SIGINT (§ Health and supervision). Its log is JSON lines on stdout (§ Logs); it writes nothing else there. `engine.reset_command`'s output goes to the server's stderr.

| Exit | When |
|:--|:--|
| 0 | after SIGTERM or SIGINT and the shutdown sequence; `--help`, `--version`, `--print-config` |
| 1 | a fatal error: a listener cannot bind (`error` `bind_failed`); the engine failed for good (`engine_not_executable`, `engine_bad_config`, `engine_protocol_mismatch`, § Health and supervision); an unexpected exception at startup (`startup_failed`) |
| 2 | `bad_config`: an unknown option or key, a missing option value, `--set` without `=`, a second `--config`, a value of the wrong type or range, a config file that is not a JSON object, an unreadable `auth.keys_file`, a `tls.cert` or `tls.key` that does not load. The `error` line names the `key` |

## On this machine

The engine runs on the card under `scripts/device-run` (AGENTS.md § Build and test), which takes the device lock, applies a time limit and resets the device after a failure. Save this as `ttiom-server.json` and start the server from the checkout's root, since the paths in `engine.command` are relative to the server's working directory:

```json
{
  "listen": {"http": "127.0.0.1:8080"},
  "engine": {
    "command": ["scripts/device-run", "--device", "--ram", "--timeout", "604800", "--", "build/ttiom"],
    "reset_command": [],
    "stop_timeout_s": 360
  }
}
```

- `listen.http`: the local listener; local clients need no timeout settings (§ Clients).
- `engine.command`: the engine under device-run, for up to a week (`--timeout 604800`); `--ram`: the engine locks more than 16 GB of RAM (as `ttiom.client.build_command` does).
- `engine.reset_command` empty: device-run holds the lock and resets the device itself after a failed job; the server takes no lock.
- `engine.stop_timeout_s` 360: covers device-run's kill grace (`TTIOM_KILL_GRACE`, 30 s) plus its reset (up to 300 s). The server sends SIGTERM to the wrapper's process group, and SIGKILL only after this timeout (§ Health and supervision); a SIGKILL of device-run would skip its reset.
- The Model Directory: `TTIOM_MODEL_DIR`, which device-run exports from `.cswd/machine.env`, or an `engine.set` entry `model_dir=DIR`. Other engine keys go the same way (`"set": ["sessions=2"]`, `docs/engine.md` § Configuration keys).

The full start command:

```sh
cmake --build build --target ttiom ttiom-server
build/ttiom-server --config ttiom-server.json
```

- **The device lock** is held for as long as the server runs, from the engine's first start to the shutdown. Other device jobs wait for it.
- **A busy lock** makes device-run exit 75 after its `--wait` (`TTIOM_DEVICE_WAIT`, else 600 s) without running the engine. The server counts that as a transient engine failure: `/health` says `restarting`, queued Requests stay queued, and it retries with backoff (§ Health and supervision). The lock wait is part of the engine's startup, so a wait longer than `engine.startup_timeout_s` (600 s) is cut by the startup timeout and retried the same way.
- The engine starts in ≈ 17 s on the device (longer on a cold kernel compile); `/health` is `starting` until its `ready`. device-run's own messages (`device-run: …` on stderr) appear in the log as `engine` `text` lines.

## Production

- `engine.command` is `ttiom` (the default, `ttiom` beside `ttiom-server`, or `["ttiom"]` from `PATH`), and `engine.reset_command` the site's device reset; the server takes no device lock.
- For example, HTTPS only, with API keys:

```json
{
  "listen": {"http": "", "https": "0.0.0.0:8443"},
  "tls": {"cert": "/etc/ttiom/server.crt", "key": "/etc/ttiom/server.key"},
  "auth": {"keys_file": "/etc/ttiom/keys"},
  "engine": {
    "command": ["ttiom"],
    "set": ["model_dir=/srv/ttiom/model"],
    "reset_command": ["/usr/local/sbin/reset-tt-device"]
  }
}
```

```sh
ttiom-server --config /etc/ttiom/server.json
```

## Configuration

Every key, from `--print-config`. Seconds are numbers (fractions allowed). A list key takes a JSON array of strings, or one string as a one-element list. An address is `<IPv4>:<port>`, `[<IPv6>]:<port>`, `localhost:<port>` or `""` (off); port 0 takes a free port, which the `listening` line names.

| Key | Type, default | Effect |
|:--|:--|:--|
| `auth.keys` | list of non-empty strings, `[]` | bearer API keys (§ TLS and API keys); with none here and none in `auth.keys_file`, auth is off. The `config` line shows each as `[redacted]` |
| `auth.keys_file` | path, `""` | a file of more keys, read once at startup (§ TLS and API keys) |
| `constraints.response_format` | bool, true | the JSON constraint: a `json_object`/`json_schema` Request's content is constrained to the JSON value (§ Generation). False: best effort, the JSON-only instruction in the prompt |
| `constraints.tool_calls` | bool, true | the tool-call constraint: with tools declared, the DSML calls block is constrained to them (§ Generation). False: forced calls in chat mode with the DSML opening, `tool_choice` `none` by an instruction |
| `defaults.effort` | `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra`; `high` | the effort of a thinking-mode Request that names none (§ Generation) |
| `defaults.max_tokens.chat` | int ≥ 1, 8192 | `max_tokens` of a chat-mode Request that gives none |
| `defaults.max_tokens.max` | int ≥ 1, 131072 | the same, thinking mode at effort 100 (`max`, `ultra`) |
| `defaults.max_tokens.thinking` | int ≥ 1, 65536 | the same, thinking mode at effort 50 or 75 |
| `defaults.temperature` | number 0–2, 1.0 | `temperature` when the client gives none (in thinking mode with `sampling.thinking_overrides`, `sampling.thinking.temperature` instead) |
| `defaults.thinking` | bool, true | thinking mode for a Request that asks for neither mode nor effort |
| `defaults.top_p` | number in (0, 1], 1.0 | `top_p` when the client gives none |
| `engine.command` | list, non-empty; `ttiom` beside `ttiom-server` | the engine's argv. A bare name is looked up in `PATH`, a relative path is relative to the server's working directory. `--print-config` shows the absolute path of the default |
| `engine.config` | path, `""` | when set, `--config FILE` is appended to the engine's argv |
| `engine.reset_command` | list, `[]` | run after an engine end by a non-zero exit, a signal or a kill, before the restart; stdin `/dev/null`, output to the server's stderr; killed after 300 s. A failure is a `warning` `reset_failed`, and the restart goes on. Empty: no reset |
| `engine.set` | list of `KEY=VALUE`, `[]` | one `--set` each, appended to the engine's argv after `engine.config` |
| `engine.startup_timeout_s` | seconds > 0, 600 | an engine not `ready` this long after its start is killed and restarted (§ Health and supervision) |
| `engine.stop_timeout_s` | seconds > 0, 60 | at shutdown, the wait after closing the engine's stdin before SIGTERM, and after SIGTERM before SIGKILL; after a fault the server decided (liveness, startup timeout, desync), the wait after SIGTERM before SIGKILL |
| `limits.body_bytes` | int ≥ 1, 33554432 (32 MiB) | the largest request body; larger gets 413 |
| `limits.connections` | int 1–4096, 128 | open connections, both listeners together; one more is refused (§ Limits) |
| `limits.header_timeout_s` | seconds > 0, 10 | a request's header block (and a new connection's TLS handshake) must arrive within it; the body within it, extended by it each time 16 KiB × this many bytes arrive (at least 16 KiB/s). Else 408 |
| `limits.idle_timeout_s` | seconds > 0, 30 | an idle keep-alive connection is closed after it |
| `limits.send_timeout_s` | seconds > 0, 30 | a socket write that cannot finish within it counts as a client disconnect |
| `listen.http` | address, `127.0.0.1:8080` | the plain HTTP listener. At least one of the two listeners must be on |
| `listen.https` | address, `""` | the HTTPS listener; needs `tls.cert` and `tls.key`, and a different address than `listen.http` |
| `log.access` | bool, true | one `access` line per Request (§ Logs) |
| `log.cache` | `off`, `breaks`, `all`; `breaks` | `breaks`: a `cache_break` line when the engine reports one for a Request, and a `render_mismatch` line when a bound turn's render check finds one; `all` adds one `cache` line per Request's generate (§ Logs). The render check (§ Generation) is sent whatever `log.cache` says |
| `log.engine` | `all`, `warnings`, `off`; `warnings` | which engine stderr lines are re-emitted (§ Logs) |
| `log.level` | `warning`, `info`, `debug`; `info` | which server lines are written (§ Logs) |
| `log.traffic` | `off`, `http`, `all`; `off` | `http`: request and response bodies and SSE data; `all` adds every engine protocol line (§ Logs) |
| `model.aliases` | list of non-empty strings, `[]` | more model names the server answers to; distinct, none equal to `model.id` |
| `model.id` | non-empty string, `deepseek-v4.1-flash` | the model name; any name not this or an alias is 404 `model_not_found` |
| `nonstream.keepalive_s` | seconds > 0, 60 | non-streaming: the headers after this long without a result, then one whitespace byte each such interval (§ Scheduling and timing) |
| `prompt_cache.api` | bool, true | the `/v1/ttiom/cache` endpoints (§ Prompt cache API); false: unknown paths. The `ttiom:cache` field and the dry run work either way |
| `queue.max` | int 0–100000, 64 | the Requests that may wait (not yet sent to the engine); one more gets 429. 0 refuses every Request |
| `queue.timeout_s` | seconds ≥ 0, 0 (off) | a Request still waiting this long after its arrival gets 503 `server_is_overloaded` |
| `responses.compress_reasoning` | bool, false | `encrypted_content` of reasoning items is written as tag 1 (zlib) instead of tag 0 (§ Generation) |
| `responses.dialect` | `openai`, `openresponses`; `openai` | the reasoning event names of `/v1/responses` streams (§ Endpoints) |
| `sampling.thinking.min_top_p` | number in (0, 1], 0.95 | in thinking mode with `sampling.thinking_overrides`, the floor of `top_p` |
| `sampling.thinking.temperature` | number 0–2, 1.0 | in thinking mode with `sampling.thinking_overrides`, the `temperature` sent, whatever the client gives |
| `sampling.thinking_overrides` | bool, true | in thinking mode, the client's `temperature` is replaced by `sampling.thinking.temperature` and `top_p` is raised to at least `sampling.thinking.min_top_p` (DeepSeek's recommended thinking sampling) |
| `server.shutdown_grace_s` | seconds ≥ 0, 30 | how long running Requests may finish after the first SIGTERM or SIGINT |
| `stream.keepalive_s` | seconds > 0, 15 | streaming: the headers after this long without the count, and a keep-alive each such interval until the first output |
| `tls.cert` | path, `""` | PEM certificate chain of the HTTPS listener (read only when `listen.https` is set) |
| `tls.key` | path, `""` | its PEM private key, unencrypted |

`sessions` and `context_length` are the engine's (`engine.set`, `docs/engine.md`); the server takes them from the engine's `ready` and never from its own config.

## Endpoints

| Method and path | Answer |
|:--|:--|
| `POST /v1/chat/completions` | a `chat.completion`, or a stream of `chat.completion.chunk` |
| `POST /v1/responses` | a `response`, or a stream of Responses events |
| `POST /v1/responses/compact` | a `response.compaction` |
| `POST /v1/responses/input_tokens` | `{"object": "response.input_tokens", "input_tokens": N, "input_tokens_details": {"cached_tokens": C}}` |
| `GET /v1/ttiom/cache` | `{"object": "ttiom.cache", …}`: the Prompt Cache's store (§ Prompt cache API) |
| `GET`, `PUT`, `DELETE /v1/ttiom/cache/{entry}` | one Cache Entry: read, fork or set its TTL, delete (§ Prompt cache API) |
| `GET /v1/models` | `{"object": "list", "data": [model…]}`: `model.id`, then the aliases |
| `GET /v1/models/{id}` | the bare model `{"id", "object": "model", "created", "owned_by": "ttiom"}` (`created`: the server's start); 404 `model_not_found` for another id |
| `GET`, `DELETE /v1/responses/{id}`; `POST /v1/responses/{id}/cancel`; `GET /v1/responses/{id}/input_items` | 404 `not_found`: the server keeps no Responses |
| `GET /health` | § Health and supervision; needs no API key |
| any other method or path | 404 `not_found` |

Request fields are marked **honoured** (used as the API defines it), **mapped** (turned into the engine's terms, § Generation), **ignored** (accepted, no effect) or **rejected** (400, with its code; `param` names the field). Unknown fields are ignored; a field set to `null` counts as absent. A wrong type or a value out of range is 400 `invalid_value` with `param`.

### Chat Completions

| Field | Class | Note |
|:--|:--|:--|
| `model` | honoured | required; `model.id` or an alias, else 404 `model_not_found` |
| `messages` | mapped | roles `system`, `developer` (as `system`), `user`, `assistant` (`content`, `tool_calls`, `reasoning_content` or `reasoning`, `prefix`), `tool` (`tool_call_id`); `content` a string or `text` parts (and `refusal` parts in assistant content), joined; non-empty. `prefix: true` on the final assistant message continues it as an open prefix (DeepSeek's prefix completion); without it a trailing assistant message is a closed turn and a new one is generated; elsewhere `prefix` has no effect |
| `messages[].content` parts `image_url`, `input_audio`, `file` | rejected | 400 `unsupported_value` |
| `tools` | mapped | `function` tools; a `custom` tool becomes a function with one string parameter `input` (the description only on the function), except `apply_patch`, which gets deepseek-recipe's fixed definition; other types are dropped (debug `tool_dropped`) |
| `tool_choice` | mapped | `auto`, `none`, `required`, `{type: function|custom, …: {name}}`, `{type: allowed_tools, allowed_tools: {mode, tools}}`; another object type: 400 `unsupported_tool` |
| `parallel_tool_calls` | mapped | default true |
| `reasoning_effort` | mapped | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `ultra` |
| `thinking` | mapped | `{type: enabled|disabled}`; wins over `reasoning_effort` for the mode |
| `max_completion_tokens`, `max_tokens` | honoured | ≥ 1; `max_completion_tokens` wins |
| `temperature`, `top_p` | mapped | 0–2, 0–1; the thinking-mode rule of § Generation |
| `presence_penalty`, `frequency_penalty`, `logit_bias` | ignored | the engine has no penalties (debug `penalties_ignored`) |
| `stop` | honoured | a string or up to 16 strings (empty ones dropped); more: 400 `invalid_value` |
| `seed` | honoured | passed to the engine |
| `response_format` | mapped | `text`, `json_object`, `json_schema` (constrained decoding, § Generation) |
| `stream`, `stream_options.include_usage` | honoured | § Chat Completions output |
| `n` | rejected | > 1: 400 `unsupported_value` |
| `logprobs`, `top_logprobs` | rejected | `true`, > 0: 400 `unsupported_value` |
| `audio` | rejected | 400 `unsupported_parameter` |
| `modalities` | rejected | anything but `["text"]`: 400 `unsupported_value` |
| `prompt_cache_key`, `promptCacheKey`, `prompt_cache_retention`, `ttiom:cache.entry` | mapped | the Prompt Cache's Cache Group, lifetime and Entry (§ Prompt cache identities) |
| `ttiom:cache.ttl`, `ttiom:cache.marks` | mapped | the Entry's lifetime and the cut points, by `messages` index (§ Prompt cache API) |
| `store`, `metadata`, `user`, `service_tier`, `safety_identifier`, `verbosity` | ignored | |

**Output, non-streaming:** `{"id": "chatcmpl-…", "object": "chat.completion", "created", "model", "choices": [{"index": 0, "message": {"role": "assistant", "content", "reasoning_content", "tool_calls", "refusal": null}, "logprobs": null, "finish_reason"}], "usage"}`.

- `content` is `null` when the answer is only tool calls; `reasoning_content` is present in thinking mode only; `tool_calls` lists the complete calls (`{id: "call_…", type: "function", function: {name, arguments}}`, or `{id, type: "custom", custom: {name, input}}`); a call cut off by `length` is left out.
- `finish_reason`: `stop`, `length`, or `tool_calls` when a call completed.
- `usage`: `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_cache_hit_tokens` (C, the prompt tokens the engine took from its Prompt Cache: its `final.cached_tokens`), `prompt_cache_miss_tokens` (`prompt_tokens` − C), `prompt_tokens_details.cached_tokens` (C), `completion_tokens_details.reasoning_tokens` (the tokens before `</think>`). `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens` are DeepSeek's names, which omp reads.

**Output, streaming** (`text/event-stream`, `data:` lines):

1. Keep-alives until the first output (§ Scheduling and timing): with `include_usage`, `{"id", "object": "chat.completion.chunk", "created", "model", "choices": [], "usage": {"prompt_tokens": N, "completion_tokens": 0, "total_tokens": N}}` with the stream's own id, created and model and N from the count; else an SSE comment `: keep-alive`.
2. Output chunks `{"id", "object": "chat.completion.chunk", "created", "model", "choices": [{"index": 0, "delta", "logprobs": null, "finish_reason": null}]}`, the first delta with `role: "assistant"`. Deltas: `reasoning_content`, `content`, and `tool_calls` fragments by `index`: first `{index, id, type: "function", function: {name, arguments: ""}}`, then `{index, function: {arguments}}` as the arguments arrive. A custom call comes whole in one fragment `{index, id, type: "custom", custom: {name, input}}` when it closes.
3. A chunk with an empty `delta` and the `finish_reason`.
4. With `include_usage`: every chunk above has `"usage": null`, and then the usage chunk (`choices: []`, the full `usage`).
5. `data: [DONE]`.

### Responses

`POST /v1/responses`; stateless: every Request carries its whole input.

| Field | Class | Note |
|:--|:--|:--|
| `model` | honoured | optional (default `model.id`); another name: 404 `model_not_found` |
| `input` | mapped | a string (one user message) or items: `message` (all roles, `developer` as `system`; `phase` accepted; `input_text`, `output_text`, `refusal` parts), `function_call`, `custom_tool_call`, `function_call_output`, `custom_tool_call_output`, `reasoning` (`content` `reasoning_text`, else `encrypted_content`), `compaction` (its decoded summary as a user message). Consecutive assistant-side items fold into one assistant turn; a trailing assistant turn is always closed (Responses has no `prefix`). Other item types are ignored (debug `item_ignored`) |
| `input` parts `input_image`, `input_file`, `input_audio`; items `item_reference` | rejected | 400 `unsupported_value` |
| `instructions` | mapped | the first system message |
| `tools` | mapped | `function` and `custom` (`format` not enforced) as in Chat Completions; hosted tools are dropped (debug `tool_dropped`) |
| `tool_choice` | mapped | `auto`, `none`, `required`, `{type: function|custom, name}`, `{type: allowed_tools, mode, tools}` (hosted entries skipped); another type: 400 `unsupported_tool` |
| `parallel_tool_calls` | mapped | default true |
| `reasoning.effort` | mapped | as `reasoning_effort` |
| `reasoning.summary` | ignored | `summary` stays empty |
| `max_output_tokens` | honoured | ≥ 1 |
| `max_tool_calls` | ignored | echoed |
| `temperature`, `top_p` | mapped | as in Chat Completions |
| `presence_penalty`, `frequency_penalty` | ignored | echoed |
| `top_logprobs` | rejected | > 0: 400 `unsupported_value` |
| `text.format` | mapped | `text`, `json_object`, `json_schema` (constrained decoding, § Generation) |
| `include` | honoured | `reasoning.encrypted_content` adds `encrypted_content` to reasoning items; other values ignored |
| `stream` | honoured | |
| `previous_response_id` | rejected | 400 `previous_response_not_found` |
| `background` | rejected | `true`: 400 `unsupported_value` |
| `conversation` | rejected | 400 `unsupported_parameter` |
| `prompt_cache_key`, `promptCacheKey`, `prompt_cache_retention`, `ttiom:cache.entry` | mapped | as in Chat Completions (§ Prompt cache identities); `prompt_cache_key` is echoed as given |
| `ttiom:cache.ttl`, `ttiom:cache.marks` | mapped | as in Chat Completions, marks by `input` index (§ Prompt cache API) |
| `store`, `truncation`, `metadata`, `service_tier`, `safety_identifier`, `user`, `prompt`, `context_management`, `client_metadata` | ignored | `truncation`, `metadata` and `safety_identifier` are echoed; `store` is echoed `false` |

**Output, non-streaming:** the full response object, every key present: `id` (`resp_…`), `object: "response"`, `created_at`, `completed_at`, `status` (`completed`, `incomplete`), `incomplete_details` (`{"reason": "max_output_tokens"}` on the token limit, which is not an error), `model`, `previous_response_id: null`, `instructions`, `output`, `error`, the echoed `tools`, `tool_choice`, `truncation`, `parallel_tool_calls`, `text`, `top_p`, `presence_penalty`, `frequency_penalty`, `top_logprobs`, `temperature`, `reasoning`, `max_output_tokens`, `max_tool_calls`, `metadata`, `safety_identifier`, `prompt_cache_key`, then `store: false`, `background: false`, `service_tier: "default"`, and `usage` (`input_tokens`, `output_tokens`, `total_tokens`, `input_tokens_details.cached_tokens` (C, as in Chat Completions; also in `response.completed`, `response.incomplete` and the compact endpoint's `usage`), `output_tokens_details.reasoning_tokens`).

Output items, each with `id`, `type` and `status`: `reasoning` (`rs_…`, `summary: []`, `content: [{type: "reasoning_text", text}]`, `encrypted_content` with the include), `message` (`msg_…`, `role: "assistant"`, `content: [{type: "output_text", text, annotations: [], logprobs: []}]`), `function_call` (`fc_…`, `call_id`, `name`, `arguments`), `custom_tool_call` (`ctc_…`, `call_id`, `name`, `input`). In thinking mode a turn whose reasoning is empty still gets its `reasoning` item first, with `content: []` (and `encrypted_content` of the empty text with the include), so a client that sends it back renders the turn as generated (`<think></think>…`) instead of inserting its own placeholder reasoning. The item cut off by the token limit is last, with status `incomplete`. A call the parser ends incomplete (malformed DSML, or the token limit inside a calls block) keeps its `arguments` (or `input`) so far with status `incomplete`, in `response.output_item.done` too, and its raw text follows as a `message`; the response's `status` still follows the finish.

**Output, streaming** (`event:` = `type`, monotonic `sequence_number`, no `[DONE]`):

1. SSE comments `: keep-alive` until the first output.
2. `response.created` and `response.in_progress`, held until just before the first output.
3. Per item: `response.output_item.added`; for reasoning and messages `response.content_part.added`, the deltas, the done event, `response.content_part.done`; `response.output_item.done`.
   - reasoning: `response.reasoning_text.delta` / `.done` (`responses.dialect` `openai`) or `response.reasoning.delta` / `.done` (`openresponses`);
   - message: `response.output_text.delta` / `.done`;
   - function call: `response.function_call_arguments.delta` as the arguments arrive, then `.done`;
   - custom call: one `response.custom_tool_call_input.delta` and `.done` when it closes.
   - empty reasoning: `response.output_item.added` and `.done` only, no content part.
4. The end: `response.completed`, `response.incomplete` (token limit), or `error` then `response.failed` (§ Errors).

### Compact and input_tokens

- **`POST /v1/responses/compact`** reads `model` (required: 400 `missing_required_parameter`), `input`, `instructions` and `previous_response_id` (400 as above); every other field is ignored. It runs one Request: the input plus a summarization instruction, with the default mode and effort, and returns `{"id", "object": "response.compaction", "created_at", "output": [{"id": "cmp_…", "type": "compaction", "encrypted_content"}], "usage"}`. `encrypted_content` is the base64 of the summary text, prefixed with a line saying it summarizes the earlier conversation; sent back as an input item, it becomes that text. Reasoning is not part of it; tool calls are dropped (`warning` `compact_tool_calls_dropped`); a summary cut by the token limit is kept (`warning` `compact_summary_truncated`); an empty one is 500 `empty_summary`. Never streamed.
- **`POST /v1/responses/input_tokens`** takes the body of `/v1/responses` with the same rejections (`stream` ignored, the Prompt Cache identity and `ttiom:cache` checked too) and returns the engine's count of the rendered prompt, with `input_tokens_details.cached_tokens` the engine's estimate of the tokens a `generate` would restore (§ Prompt cache API). A count over the context is still returned (200); only a prompt line over the engine's `input.max_line_bytes` is 400 `context_length_exceeded`. It waits outside `queue.max` and needs no Session.

### Prompt cache identities

The engine's Prompt Cache (`docs/ENGINE-JSONL.md` § Prompt Cache) reuses the KV of an earlier prompt that shares a prefix with the new one; the server only names where a Request belongs. Every `generate` it sends carries `cache`: the identity below, the prompt's segment map (`segments`, each `{end, kind, message, tool}`: `kind` the chat template's name for the piece (`header`, `system`, `tools`, `tool_schema`, `user`, `tool_result`, `reasoning`, `content`, `tool_call`, …, `chat::name`), `tool` the tool's name where one applies (left out when over 256 code points), `message` the Chat Completions `messages` index, or for Responses `instructions` first, then the folded input items; left out where no message applies) and `history_end` (where the Conversation's history ends and the new turn begins). `/v1/chat/completions` and `/v1/responses` resolve the identity; `/v1/responses/compact` sends the segments with no identity (a summary must not move a Conversation's head); `/v1/responses/input_tokens` checks the identity but sends none. The identity comes from the body and the headers, checked after the rest of the body (header names are case-insensitive):

| Rank | Source | Result |
|:--|:--|:--|
| 1 | body `"ttiom:cache".entry`, else header `X-Ttiom-Cache-Entry` | the Cache Entry as given: 1–128 bytes of ASCII letters, digits, `_ . : -`; else 400 `invalid_value` with `param` `ttiom:cache.entry` or `X-Ttiom-Cache-Entry` |
| 2 | else the first present of `x-opencode-session-id`, `X-Session-Id`, `session-id` | the Entry `sid:<value>`; an empty value or one that fails the rule is ignored (debug `cache_identity_ignored`), and no later header is tried |
| 3 | `prompt_cache_key`, else `promptCacheKey`, whatever ranks 1–2 gave | the Cache Group (Entries that may share KV): a non-empty string of at most 256 bytes; empty or longer gives no group (the same debug line); not a string: 400 `invalid_value` |
| 4 | none of ranks 1–2 | no Entry: the engine's anonymous Entry |
| — | `x-opencode-parent-session-id`, else `x-parent-session-id` | the parent Entry `sid:<value>` (lineage only); an empty value or one that fails the rule is ignored |
| — | `prompt_cache_retention` | `"24h"`: the Entry lives 86,400 s; `"in_memory"`, other values and absence: the engine's `prompt_cache.ttl` |

- `x-opencode-session-id` comes first because opencode 2.3.2 sends `X-Session-Id` = its parent's id for a subagent and the source session's id for a fork; only `x-opencode-session-id` names the Conversation itself.
- `"ttiom:cache"` absent or `null` is none, not an object is 400 `invalid_value` `ttiom:cache`; `entry` `null` is none, another non-string 400. `ttl` and `marks` are § Prompt cache API's; other members are ignored.
- `promptCacheKey` is a fallback spelling; opencode and omp send `prompt_cache_key`.
- The server keeps no cache state. The Prompt Cache itself (on or off, its sizes, `prompt_cache.ttl`) is the engine's: its `prompt_cache.*` keys (`docs/engine.md`) are set with `engine.set`. With it off every `cached_tokens` is 0 and `cache` changes nothing.

### Prompt cache API

A harness (an agent that knows where its Conversations fork and end) can manage its Cache Entries directly (`docs/ENGINE-JSONL.md` § Prompt Cache for what the engine does with them).

**The request field** `"ttiom:cache": {"entry", "ttl", "marks"}` on `/v1/chat/completions`, `/v1/responses` and `/v1/responses/input_tokens` (`/v1/responses/compact` ignores it); `entry` is § Prompt cache identities'. Each bad value is 400 `invalid_value` with `param` its path (`ttiom:cache.ttl`, `ttiom:cache.marks[2]`), before anything reaches the engine.

- **`ttl`**: `"<n><unit>"`, n an integer ≥ 1 and unit `s`, `m`, `h` or `d`, at most 365 d: the Entry's lifetime (`generate.cache.ttl_s`), winning over `prompt_cache_retention`. `null` is no expiry (the one member where `null` is a value). Absent: the engine's `prompt_cache.ttl`. A number is invalid.
- **`marks`**: up to 16 distinct item indexes, into `messages` (Chat Completions) or `input` (Responses; a string `input` is item 0): the only places where the engine may later cut this prompt and restore it (`docs/ENGINE-JSONL.md` § The `cache` object). Each mark lands at the end of the message its item is part of: Responses fold reasoning, assistant text and calls into one assistant turn, and an item that renders nothing (an ignored item, empty reasoning) takes the message before it, or the Anchor (the end of the system prompt and tools) when there is none. The prompt positions go out sorted and deduplicated. Each mark keeps a Restore Point (≥ 5.3 MB on the device) while the Entry lives, hence the limit.

**The response object** `"ttiom:cache": {"entry", "tier", "dropped_tokens", "expires_at"}` comes only when the Request had `ttiom:cache` or `X-Ttiom-Cache-Entry`, never on an error: at the top level of `chat.completion` and of the stream chunk that carries `finish_reason` (with or without `include_usage`), and of the Responses response object (the body, `response.completed`, `response.incomplete`). `entry`: the Entry the engine stored to (an anonymous one's `~` name too), else the bound one, else `null`; `tier`: where the restore read from, `device`, `host`, `ssd`, or `null` for none; `dropped_tokens`: the Entry's tokens this prompt replaced; `expires_at`: Unix seconds, or `null` for no expiry.

**The endpoints**, over the engine's `cache.*` commands (answered also while Requests run, outside `queue.max`; parked while the engine is not ready and sent once more after an engine end, like a count). They need an API key, and exist only with `prompt_cache.api` (else 404 `not_found`). `{entry}` is one percent-encoded path segment: a Cache Entry name (§ Prompt cache identities' rule), or for GET and DELETE also an anonymous Entry's `~` and 32 lowercase hex digits; else 400 `invalid_value` `entry`. Each 200 body is the fields below that the server adds, followed by the command's `result` fields as the engine sent them (their content is `docs/ENGINE-JSONL.md` § Commands'):

| Endpoint | Command | 200 body |
|:--|:--|:--|
| `GET /v1/ttiom/cache` | `cache.stats` | `{"object": "ttiom.cache"}` plus the `cache.stats` result; with the cache off, its `enabled` is false |
| `GET /v1/ttiom/cache/{entry}` | `cache.get` | `{"object": "ttiom.cache.entry", "id"}` plus the `cache.get` result |
| `PUT /v1/ttiom/cache/{entry}` `{"from"?, "ttl"?}` | `cache.put` | `{"object": "ttiom.cache.entry", "id"}` plus the `cache.put` result: the Entry after the change |
| `DELETE /v1/ttiom/cache/{entry}` | `cache.delete` | `{"object": "ttiom.cache.entry.deleted", "id", "deleted": true}` plus the `cache.delete` result |

- **PUT**'s body is a JSON object: `from` an Entry name (an anonymous one allowed) to fork from, `ttl` as in the field (`null`: no expiry); `from: null` is absent, other keys are ignored, and with neither it is 400 `missing_required_parameter`. A `from` onto an existing Entry replaces it; commands on an Entry a running Request is bound to succeed. A `~` name as PUT's `{entry}` is 400 `invalid_value` (only the engine makes anonymous Entries).
- **Errors:** an Entry the store does not hold (the path's, or PUT's `from`) is 404 `cache_entry_not_found` with `param` `entry` or `from`; a PUT while the engine's Prompt Cache is off (Reproducible Mode without `prompt_cache.reproducible`, or `prompt_cache.host.mib=0`) is 400 `cache_disabled`; other engine errors and the engine's failure map as § Errors says.

**The dry run** `POST /v1/responses/input_tokens` checks `ttiom:cache` as above and returns `input_tokens_details.cached_tokens`, the engine's estimate of the restored tokens. It depends on the prompt's tokens only, so `entry` and `marks` are only checked.

## Generation

The rules both APIs share (`src/server/generation.cpp`).

- **Mode and effort.** `thinking.type` (Chat Completions) sets the mode; else `reasoning_effort` / `reasoning.effort` (`none` is chat mode, any other value thinking); else `defaults.thinking`. Effort in thinking mode: the given effort (other than `none`), else `defaults.effort`. Effort lines (`research/deepseek-api.md`): `minimal`, `low` → 50; `medium`, `high`, `xhigh` → 75; `max`, `ultra` → 100.
- **Output Constraints.** Each Request's output is constrained by a grammar sent with its `generate` (`docs/ENGINE-JSONL.md` § Grammars), built from what the Request allows (`ttiom::chat::output_grammar`): free reasoning up to `</think>` in thinking mode, the content (free text, or the JSON value of `response_format`), and a DSML calls block of the declared tools with their typed arguments. With tools declared (after the `allowed_tools` filter) and `constraints.tool_calls`, the calls block is constrained: optional for `auto`, required for `required` and named (the named tool's invoke first and the only one), none for `none`; invoke names are the tools the output parser accepts. With `response_format` `json_object`/`json_schema` and `constraints.response_format`, the content is the JSON value, when no unconstrained call can occur (no tools, `tool_choice` `none`, or the calls constrained too). A chat ending with an open assistant prefix, or a Request with neither, sends no grammar. A constrained JSON number (in the content and in `string="false"` parameters) has at most 19 integer digits and a 1–2 digit exponent, so that every one parses (a longer one would overflow a double); likewise a constrained JSON string's `\u` escapes are code points or surrogate pairs, never a lone surrogate.
- **Forced tool calls**: `tool_choice` `required`, a named tool, or `allowed_tools` with mode `required`. Under the tool-call constraint they keep the requested mode (thinking, its effort and its `max_tokens` default), and the grammar forces the calls after `</think>`. Without it (`constraints.tool_calls` false, or an open prefix) they run in chat mode (debug `forced_chat_mode`), and the prompt ends with the DSML opening (and the named tool's invoke).
- **Grammar fallback.** An engine that refuses a grammar (`final` error `unsupported_grammar`, before admission) gets the same prompt again without it, best effort; so does a `generate` line over `input.max_line_bytes` only because of its grammar (`warning` `grammar_fallback`). The client never sees the refusal.
- **Sampling.** The client's `temperature` and `top_p`, else `defaults.*`. In thinking mode with `sampling.thinking_overrides`, `temperature` is `sampling.thinking.temperature` and `top_p` at least `sampling.thinking.min_top_p`. `top_p` 0 is greedy (temperature 0). Penalties are ignored. `seed` (Chat Completions) passes through; without one the engine draws its own.
- **`max_tokens`.** The client's value, else `defaults.max_tokens.chat` (chat mode), `.max` (effort 100) or `.thinking`. It is sent as is: the engine ends with `length` when prompt plus output reach `context_length`, which caps every value at the context left.
- **`stop`**: up to 16 strings, matched by the engine in reasoning and content, the match not sent (`docs/ENGINE-JSONL.md` § Stop strings and held text).
- **`tool_choice`.** `auto`: the default. `none`: the tools are still rendered, so the prompt prefix stays the same; the grammar allows content only (without the tool-call constraint, an instruction not to call them, and a call then becomes text). `allowed_tools`: only the allowed tools are rendered; a call outside the set becomes text (`warning` `tool_not_allowed`); mode `required` with an empty set is 400 `invalid_value`. A name in `tool_choice` or `allowed_tools` that no tool declares is 400 `invalid_value`.
- **`parallel_tool_calls: false`**: under the tool-call constraint the grammar allows one invoke; calls after the first are dropped in any case (`warning` `extra_tool_call_dropped`). No instruction goes into the prompt. True or absent: every call is returned.
- **`response_format` / `text.format`** `json_object`, `json_schema`: the schema goes into the prompt's `## Response Format` block (for `json_object`, `{"type": "json_object"}`, under the JSON constraint only). Under the JSON constraint the content is decoded to the JSON value; without it (best effort) a JSON-only instruction goes into the prompt too. Either way a code fence around the output is stripped, and output that does not parse is returned as it is (`warning` `response_format_invalid`); the server does not validate against the schema.
- **Tool calls out.** The engine's DSML is parsed from flagged markers only, as the tokens arrive. A `string="true"` parameter streams as JSON-escaped argument fragments token by token (`{"k": "` with the first fragment, `"` at the close); a `string="false"` one is sent whole at its close. A repeated parameter name is kept: its pair is appended in order (`{"k": 1, "k": 2}`), and JSON readers keep the last. Call ids are `call_` plus 24 letters and digits. Malformed DSML becomes its raw text as content, `finish_reason` `stop` (`warning` `dsml_malformed`); a call it had started ends incomplete (Chat Completions leaves it out, Responses marks its item `incomplete`).
- **Reasoning out.** Chat Completions: `reasoning_content`. Responses: a `reasoning` item. `reasoning_tokens` counts the tokens before `</think>`.
- **Tools in the prompt.** Rendered as DeepSeek's toolkit (deepseek-recipe) renders them: on the first system message, or with none on an empty system message of their own (`<｜System｜>`, the effort line in thinking mode, then `\n\n## Tools…`).
- **Reasoning and tool calls back in.** Prior turns are rendered by DeepSeek's `encoding.py` rules (`ttiom_chat`): assistant `tool_calls` and the tool results that follow, reasoning from `reasoning_content`, `reasoning` or Responses reasoning items. Reasoning before the last user turn is dropped unless tools are declared. Missing or empty reasoning is never an error.
- **Render check.** A bound turn (a Request with a Cache Entry, named or `sid:`, not ending in an open assistant prefix) that ends with `stop` or `length` while the engine's Prompt Cache is on is followed, once its response has ended, by a `cache.check_render` of the turn rendered as the next prompt will hold it (the chat plus the produced message plus a user message, with no turn instruction), from its `history_end` to the turn's end; a mismatch is logged as `render_mismatch` (§ Logs). It is skipped when the client left before the response's end.
- **`encrypted_content`** (Responses, with `include: ["reasoning.encrypted_content"]`): base64 of a 1-byte tag plus the reasoning text: tag 0 (raw UTF-8) by default, tag 1 (zlib) with `responses.compress_reasoning`. Reading takes both, whatever the key. An undecodable one is skipped (debug `reasoning_undecodable`).

## Errors

The error object is OpenAI's: `{"error": {"message", "type", "param", "code"}}`. The forms:

- **Before headers:** the status with the error object (and `Retry-After` where shown).
- **After headers, Chat Completions stream:** `data: {"error": {…}}`, then the connection closes, with no `[DONE]`.
- **After headers, Responses stream:** an `error` event `{"type": "error", "sequence_number", "code", "message", "param", "error": {"type", "code", "message", "param"}}`, then `response.failed` whose `response.error` is `{code, message}`.
- **After headers, non-streaming** (§ Scheduling and timing): the connection is aborted without the last chunk.

| Condition | Before headers | After headers |
|:--|:--|:--|
| body not JSON or not an object, nested deeper than 256 levels, a bad field or value (also a tool call's `arguments` nested deeper than 256 levels) | 400 `invalid_request_error` `invalid_value` (`param` the field; null for the body) | — |
| body not valid UTF-8 | 400 `invalid_request_error` `invalid_value` | — |
| `n` > 1, `logprobs`, `top_logprobs` > 0, `background: true`, image, audio or file input, `item_reference`, `modalities` | 400 `invalid_request_error` `unsupported_value` | — |
| `audio`, `conversation` | 400 `invalid_request_error` `unsupported_parameter` | — |
| `tool_choice` forcing a hosted tool | 400 `invalid_request_error` `unsupported_tool` | — |
| `previous_response_id` | 400 `invalid_request_error` `previous_response_not_found` | — |
| prompt too long: `count`, the line pre-check, `generate` | 400 `invalid_request_error` `context_length_exceeded` (`param` `messages` or `input`) | in-stream |
| missing or wrong API key | 401 `authentication_error` `invalid_api_key` | — |
| unknown model | 404 `invalid_request_error` `model_not_found` (`param` `model`) | — |
| unknown path, `/v1/responses/{id}` | 404 `invalid_request_error` `not_found` | — |
| unknown Cache Entry (§ Prompt cache API) | 404 `invalid_request_error` `cache_entry_not_found` (`param` `entry` or `from`) | — |
| `PUT /v1/ttiom/cache/{entry}` with the engine's Prompt Cache off | 400 `invalid_request_error` `cache_disabled` | — |
| body over `limits.body_bytes` | 413 `invalid_request_error` `request_too_large` | — |
| WebSocket upgrade | 426 `invalid_request_error` `websocket_not_supported` | — |
| queue full (`queue.max`) | 429 `requests` `rate_limit_exceeded`, `Retry-After: 10` | — |
| waited over `queue.timeout_s` | 503 `server_error` `server_is_overloaded`, `Retry-After: 10` | in-stream |
| engine `backend_error`, `step_timeout`, `startup_failed`; engine end without a `final`; a `cancel` the server did not ask for; the server failed or shutting down | 503 `server_error` `engine_restarting`, `Retry-After: 10` | in-stream |
| engine `bad_request` (a server bug), an unknown engine code, a handler exception | 500 `server_error` `internal_error` | in-stream |

- The `context_length_exceeded` message is OpenAI's: "This model's maximum context length is L tokens. However, your messages resulted in N tokens. Please reduce the length of the messages." For the line pre-check it names the line's bytes and the engine's limit instead of N.
- HTTP-level errors, all `invalid_request_error`: 400 `invalid_request` (malformed request or chunked body), 408 `request_timeout` (§ Configuration, `limits.header_timeout_s`), 431 `headers_too_large`. They close the connection; 401 and 404 keep it.
- `POST /v1/responses/compact` adds 400 `missing_required_parameter` and 500 `server_error` `empty_summary`; `PUT /v1/ttiom/cache/{entry}` adds 400 `missing_required_parameter`.

## Scheduling and timing

- **On arrival**, before any header: the body is validated and the chat rendered (the 400s). Then the Request joins the FIFO: 503 `engine_restarting` when the engine has failed for good or the server is shutting down, 429 when `queue.max` Requests already wait.
- **Parking.** While the engine starts or restarts, Requests wait; once it is `ready` they are checked and counted in arrival order. Only a client disconnect and `queue.timeout_s` bound the wait. Waiting Requests survive an engine restart.
- **The count.** Each Request's `generate` line must fit the engine's `input.max_line_bytes` (else 400 `context_length_exceeded`), then a `count` gets its prompt tokens N, or `context_length_exceeded`. N feeds the keep-alive usage and the `access` line.
- **Dispatch.** The head of the FIFO goes to the engine once it is counted and a Session is free; at most `sessions` (from `ready`) run at once, so the engine's own queue stays empty. After a bound turn's `final`, no `generate` is dispatched until its render check is sent (or skipped), at most 1 s, so the check reaches the engine before the next turn can take the Session.
- **The header rule.** Headers wait for the outcome, or until the first keep-alive is due, whichever comes first. Streaming: the outcome is the count (then `200 text/event-stream` at once) or an early error; the keep-alive is due `stream.keepalive_s` after arrival. Non-streaming: the outcome is the whole response; the keep-alive is due `nonstream.keepalive_s` after arrival. So 401, 404, 429 and validation 400s always get their real status, and a `context_length_exceeded` found after a parked streaming Request's headers arrives in-stream.
- **Streaming keep-alives**, every `stream.keepalive_s` from arrival until the first output: the usage chunk (Chat Completions with `include_usage`) or `: keep-alive` (other Chat Completions streams, and Responses, whose `response.created` is held until the first output).
- **Non-streaming keep-alives:** after `nonstream.keepalive_s`, `200` with chunked `application/json`, then one `\n` every `nonstream.keepalive_s`, then the JSON. A failure after that aborts the connection without the last chunk.
- **Disconnect → cancel.** While a Request waits, the server polls its socket for EOF every 100 ms; a failed write, or one over `limits.send_timeout_s`, is a disconnect too. A waiting Request is dropped; a running one gets one engine `cancel`, and its Session stays busy until the engine's `final`.
- **Grammar fallback.** A `generate` refused with `unsupported_grammar` goes back to its place in the FIFO by arrival, without its grammar and with no new count; `queue_ms` still counts from its arrival, and the engine-end requeue below stays available.
- **Engine end.** Requests sent but not yet admitted (no `progress`) go back to their place in the FIFO, once (`warning` `requeued`); a pending count is sent again, once. Other running Requests fail with 503 `engine_restarting` (or in-stream).

## TLS and API keys

- **HTTPS:** set `listen.https`, `tls.cert` (a PEM certificate chain) and `tls.key` (a PEM private key without passphrase). TLS 1.2 or later; the handshake counts against `limits.header_timeout_s`; a failed one is a debug `tls_handshake_failed`. Both listeners may run at once and serve the same routes, keys and limits. A self-signed pair for a local test:

```sh
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 365 -subj /CN=localhost -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" -keyout server.key -out server.crt
```

- **API keys:** `auth.keys` and the lines of `auth.keys_file` together. The file has one key per line; blank lines and lines starting with `#` are skipped, and surrounding whitespace is trimmed. It is read once, at startup.
- With any key set, every path but `/health` needs `Authorization: Bearer <key>`; a missing or wrong key gets 401 `authentication_error` `invalid_api_key` (compared in constant time). With no key, auth is off and the header is ignored.
- `Authorization` and `Proxy-Authorization` headers are never logged.

```sh
curl -s -i http://127.0.0.1:8080/v1/models   # 401 with keys set: no Authorization header
```

## Logs

One JSON object per line on stdout, flushed, each `{"t": <Unix seconds, ms resolution>, "type", …}`. `log.level` filters the lines marked info and debug below (`warning` < `info` < `debug`, each adding to the one before); `warning` lines are written at every level; `config`, `error`, `access`, `cache_break`, `cache`, `render_mismatch`, `traffic`, `engine_traffic` and `engine` lines are never filtered by it.

| `type` | Level | Fields |
|:--|:--|:--|
| `config` | always | `version`, `build` (`ttiom_commit`, `ttiom_dirty`), `config` (every key, `auth.keys` redacted), `source` (each key's `default`, `file` or `set`) |
| `listening` | info | `scheme` (`http`, `https`), `address` (the bound port) |
| `engine_start` | info | `pid`, `argv`, `attempt` (from 1) |
| `engine_ready` | info | `pid`, `sessions`, `context_length`, `ms` (from the fork) |
| `engine_kill` | info | `pid`, `signal` (`SIGTERM`, `SIGKILL`, to the process group), `cause` |
| `engine_exit` | info | `pid`, `exit_t` (the exit's time), `exit` or `signal`, `cause` (`crash`, `stop`, `startup_timeout`, `liveness`, `desync`, `protocol_mismatch`), `ended` (the Requests and counts it ended) |
| `restart` | info | `delay_ms` (the backoff), `reset` (whether `engine.reset_command` ran) |
| `shutdown` | info | `phase` `signal` with `signal`, `running`, `queued`; `phase` `cancel` with `cancelled` |
| `access` | always, with `log.access` | `conn`, `id` (the engine request id, once sent), `method`, `path`, `status`, `client` (address:port), `scheme`, `ms` (from the end of the headers); when they apply: `aborted`, `queue_ms`, `prefill_ms`, `decode_ms`, `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `cached_tokens` (with `prompt_tokens`: C, § Prompt cache identities), `cache_tier` (where the reused KV came from, the engine's `progress.cache.tier`; absent on a miss), `restore_ms` (its restore time; both only when the engine reported a lookup), `finish_reason`, `error_code`. A client that disconnects before any response gets status 499 with `aborted` (nothing is written). A connection over `limits.connections` gets a line with empty `method` and `path`, status 503 |
| `cache_break` | always, with `log.cache` `breaks` or `all` | where a Request's prompt left its reference Entry's tokens (the engine's `cache_break`, `docs/ENGINE-JSONL.md` § stderr), also for a cancelled Request or a gone client: `id` (the engine request id), `entry`, `kind` (`break`, `branch`, `miss`), `cause` (`chat::classify_break` over the event and the server's render: `tools_added`, `tools_removed`, `tools_reordered`, `tools_edited`, `system_edited`, `reasoning_dropped`, `reasoning_changed`, `tool_args_reserialized`, `tool_result_edited`, `instruction_moved`, `history_compacted`, `message_inserted`, `message_removed`, `side_request` (the Request leaves its own Entry's head: it drops the reference's newest turn and appends one user message (a summary side Request), or, with `branch`, it replaces or cuts the reference's last user message after its generation (the turn after a side Request; an edited last message looks the same)), `token_merge` (B before a message join: the tokenizer merged the earlier message's last characters with the next one's start), `unknown`), `detail` (when set: `timestamp` (`system_edited`, `history_compacted`), `effort`, `pruned`, `truncated`, `branch`), `reference`, `prompt_tokens`, `reference_tokens`, `matched_tokens` (the first differing position), `dropped_tokens`, `cached_tokens`, `point` (`position`, `kind`), `old` and `new` (`message`, `kind`, `tool`, `token_offset`, `char_offset`: the segment holding the break on each side), `generated_span` (`start`, `end`), `files` (`old`, `new`, `diff`: the engine's dump files, with `prompt_cache.log.dir`); `context`, `old_text`, `new_text` (the excerpts around the break) only with `log.traffic` `http` or `all` |
| `cache` | always, with `log.cache` `all` | one per generate the engine admitted, at its final (also cancelled): `id`, `entry`, `prompt_tokens`, `matched_tokens`, `cached_tokens`, `recomputed_tokens` (matched − cached), `dropped_tokens`, `stored_tokens`, `tier`, `restore_ms` (from `progress.cache` and `final.cache`), `break` (the `cache_break` line's `kind`, when one was written for it). Counts and commands get none |
| `render_mismatch` | always, with `log.cache` `breaks` or `all` | a bound turn's render check (§ Generation) found the next-shaped render differing from the tokens the Entry holds (the engine's `cache.check_render` answer, `docs/ENGINE-JSONL.md` § Prompt Cache): `id` (the turn's engine request id), `entry`, `position` (D, the first differing position), `offset` (D − the turn's `prompt_tokens`; negative inside the prompt's trailer), `segment` (`kind`, plus `message`, `tool`, `argument` when set: where D lies in the next render, `chat::classify_render`), `cause` (`eos`, `reasoning_dropped`, `args_reserialized`, `whitespace`, `other`), `render_tokens` (the check's tokens), `generated_tokens` (the turn's `completion_tokens`), `point` (the answer's `point_status`), `files` (`old`, `new`, `diff`: the engine's dump files, with `prompt_cache.log.dir`); `context`, `old_text`, `new_text` (the excerpts around D) only with `log.traffic` `http` or `all` |
| `render_check_stale` | debug | `id`: the render check found the Entry gone or changed (`stale`, `unknown_entry`) |
| `request_error` | info | `code`, `status`, `message`, `id` (the response id, `chatcmpl-…` or `resp_…`): a Request answered with a 4xx |
| `warning` | warning | `code`, `message`, and per code: `id` (the response id) for a Request's warnings; 5xx answers (`engine_restarting`, `server_is_overloaded`, `internal_error`, `empty_summary`) with `status`; `requeued` (`id`, `new_id`: engine ids), `grammar_fallback` (`reason` `unsupported_grammar` with `id`, `new_id`: engine ids, and the engine's `message`; or `line_too_long` with `line_bytes`, `max_line_bytes`), `dsml_malformed`, `tool_not_allowed`, `extra_tool_call_dropped`, `bad_json_parameter`, `response_format_invalid` (`output`, with `log.traffic` `http` or `all`), `compact_tool_calls_dropped` (`count`), `compact_summary_truncated`, `render_check_failed` (`id`: the turn's engine id, `reason`: the answer's error code, `cancel`, a scheduler failure such as `engine_restarting`, `render_error` or `malformed`; written whatever `log.cache` says); the engine's `engine_bad_line` (`stream`, `text`: its first 256 bytes), `engine_desync`, `engine_spawn_failed`, `engine_pipe_size`, `engine_poll`, `reset_failed`; HTTP's `transport_failed`, `accept_failed`, `tls_failed` (`conn` where known) |
| `error` | always | `code`, `message`: `bad_config` (`key`), `bind_failed` (`address`), `startup_failed`, `engine_not_executable`, `engine_bad_config`, `engine_protocol_mismatch`, `handler_failed` (`conn`, `method`, `path`), `connection_failed` (`conn`), `accept_failed` (`scheme`) |
| `engine` | always, by `log.engine` | `event`: an engine stderr event as the engine wrote it; or `text`: a stderr line that is not JSON (a wrapper's, such as `device-run: …`) |
| `traffic` | always, with `log.traffic` `http` or `all` | `conn`, `dir`; in: `method`, `path`, `headers` (`[name, value]` pairs), `body`; out: `status`, `headers`, `body` (not for streams), then `data` per written piece (SSE events, keep-alives) and `end` (`finished`, `aborted`) |
| `engine_traffic` | always, with `log.traffic` `all` | `dir` (`in` to stdin, `out` from stdout, `err` from stderr), `line` |
| `tool_dropped`, `item_ignored`, `compaction_undecodable`, `reasoning_undecodable` | debug | `id`; Chat Completions `tool_type`, Responses `detail` |
| `forced_chat_mode`, `penalties_ignored` | debug | `id` |
| `cache_identity_ignored` | debug | `id` (the response id), `source` (the header or field whose value was ignored, § Prompt cache identities; the value is not logged) |
| `tls_handshake_failed` | debug | `reason`, `client` |
| `engine_unknown_id`, `engine_unrouted` | debug | `engine_unknown_id`: `id` (an engine event for no live Request); `engine_unrouted`: `cause` (`desync`: a stdout line after a desync; `unrouted`: a type with no route), the line itself only in `engine_traffic` |

- **`log.engine`:** `warnings` re-emits the engine's `warning`, `error` and `fatal` events plus `config`, `ready` and `cache_loaded`, and non-JSON lines; `all` re-emits every stderr line (`diag` too) but `cache_break`, which is never re-emitted (its excerpts are prompt text; its record is the `cache_break` line); `off` none. The engine's `unknown_cancel` warning is written at debug.
- **Text:** prompt and output text appear only with `log.traffic` `http` or `all`: in `traffic` and `engine_traffic` lines, in `response_format_invalid`'s `output` and in `cache_break`'s and `render_mismatch`'s `context`, `old_text` and `new_text` (the engine's dump files, `prompt_cache.log.dir`, are the other opt-in for prompt text). The one exception is `engine_bad_line`'s first 256 bytes, written at every setting, since the protocol asks for bad lines to be logged. `request_error` messages name fields, not their text.
- The `access` `id` is the engine's request id (`<boot>-<counter>`, also in `engine_traffic`); `request_error` and the Request warnings carry the response id.

## Health and supervision

`GET /health` (no API key): `{"status", "sessions", "running", "queued"}`, 200 when `ready`, else 503.

| `status` | When |
|:--|:--|
| `starting` | the first engine has not sent `ready` yet |
| `ready` | the engine is ready; `sessions` from its `ready`, `running` the Requests sent to it, `queued` those waiting |
| `restarting` | after an engine end, until the next `ready` |
| `failed` | the engine failed for good, or it was stopped by the shutdown |

- **Spawn.** `engine.command`, then `--config <engine.config>`, then one `--set` per `engine.set` entry. The child gets its own process group and dies with the server (`PR_SET_PDEATHSIG` SIGTERM). The server scans its stderr for the `config` event (a wrapper may print first) and is ready on `ready`, whose protocol must be this build's (`ttiom::protocol::version`, 4).
- **Startup timeout.** An engine not `ready` within `engine.startup_timeout_s` is killed (`cause` `startup_timeout`) and restarted: a transient failure.
- **Liveness.** While any Request or count is in flight, the engine must write a stdout line within its `step_timeout_ms` (from its `config`, default 120000) plus 30 s; else it is killed (`cause` `liveness`).
- **Desync.** An engine `error` without an id: the server stops trusting its output, kills it (`cause` `desync`) and restarts it. Lines that are not JSON objects, or have no `type`, are logged (`engine_bad_line`) and never fatal; stdout and stderr lines are capped at 1 MiB.
- **Kills** go to the engine's process group: SIGTERM, then SIGKILL after `engine.stop_timeout_s`.
- **The failure path:** read both pipes to EOF (at most 1 s after the exit) and log `engine_exit`; requeue Requests never admitted, once, and fail the other running ones with 503 `engine_restarting`; run `engine.reset_command` after a non-zero exit, a signal or a kill (an unrequested exit 0 restarts without a reset); restart after 1 s × 2ⁿ (n: the ends since the engine was last ready for 10 min), at most 60 s.
- **Failures that stop the server** (state `failed`, exit 1): the engine's protocol is not 2; the engine exits 2 (bad config) before `ready`; the command cannot be executed, or exits 64, 126 or 127 before its `config` event (device-run's usage and command-not-found codes). Every other failure is logged and retried, never stopping the server.
- **Shutdown** on SIGTERM or SIGINT (`shutdown` lines): stop accepting connections, and answer new Requests with 503 `engine_restarting`; let running and waiting Requests finish for `server.shutdown_grace_s`; fail the rest (one `cancel` each for those running); close the engine's stdin and wait `engine.stop_timeout_s` for it to exit; then SIGTERM, and SIGKILL after another `engine.stop_timeout_s`, followed by the reset when the engine was killed or exited non-zero; read its pipes to EOF; close the connections; exit 0. A second signal skips the rest of the grace; later ones are only logged.

## Clients

The configs were read from omp 19.0.1, opencode 1.19.6 and the openai Python SDK 3.57.0 (`research/clients.md` of the 003-SERVER Epic). They assume the server on `127.0.0.1:8080` and the API key, if any, in `TTIOM_API_KEY`.

**Local clients need no timeout settings.** Headers come as soon as the count is done (within `stream.keepalive_s` when the engine is not ready), and keep-alives flow every `stream.keepalive_s` until the first token; after that the engine writes ≈ 10 tokens/s, reasoning included.

### opencode

Tested 2026-11-22 at ttiom 43a346c with opencode 1.19.6: the agent task, the long write (a 4,586-token write call, 479 s of decode) and the long prefill (103,549 tokens, 740 s of prefill) of `tools/server-acceptance/agent_task.py` passed on the device with this config and no timeout set.

`~/.config/opencode/opencode.json` (Chat Completions through `@ai-sdk/openai-compatible`):

```json
{
  "provider": {
    "ttiom": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "ttiom",
      "options": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "{env:TTIOM_API_KEY}"},
      "models": {
        "deepseek-v4.1-flash": {"reasoning": true, "tool_call": true, "limit": {"context": 131072, "output": 32768}}
      }
    }
  }
}
```

- No timeout is needed: opencode's `headerTimeout` (300 s to headers) is met by the header rule, and its `chunkTimeout` (300 s between chunks) is reset by any byte, so the SSE comments and the usage keep-alive chunks reset it every `stream.keepalive_s`. opencode always sends `stream_options.include_usage`, and its keep-alive chunks carry the stream's own id and model, as opencode needs.
- With an id containing "deepseek" opencode resends prior reasoning as `reasoning_content`, which the server renders by DeepSeek's rules.
- A turn over the context less `limit.output` (131,072 − 32,768 = 98,304 tokens) makes opencode compact the session after its answer: one more Request that prefills the whole history again (≈ 10 min at 100k tokens).
- **Prompt cache:** add `"setCacheKey": true` to the provider's `options`. opencode then sends `prompt_cache_key`, one key for a session and its subagents (the Cache Group). Its session headers need no setting: `x-opencode-session-id` binds each session's own Entry (§ Prompt cache identities). Checked on the wire with opencode 2.3.2 (below); opencode 1.19.6, as tested above, is unverified for this. Tested 2026-11-29 at ttiom bbaa377a with opencode 2.3.2 (`tools/server-acceptance/cache_e2e.py run opencode`, 20 prompts and a `run --fork`): hit ratio 0.977, and the fork reused all of its parent's tokens (`docs/PROMPT-CACHE.md` § Tested).

  One captured request (opencode 2.3.2 with `setCacheKey: true`, the server's `log.traffic` `http` `traffic` lines; `research/opencode-request-capture.md` of the 006-CACHE/SERVER-CACHE Issue), headers without `authorization`, `b3`, `traceparent` and `Content-Length`, the body's keys with `messages` and `tools` trimmed:

  ```
  POST /v1/chat/completions
  Content-Type: application/json
  User-Agent: opencode/latest/2.3.2/cli
  x-opencode-client: cli
  x-opencode-project: a609d3dc5d4fd2352be96175790dba567eee0509
  x-opencode-session: ses_dded7a0adffeC7cbIPdXzezXb9
  x-opencode-session-id: ses_dded7a0adffeC7cbIPdXzezXb9
  x-session-affinity: ses_dded7a0adffeC7cbIPdXzezXb9
  x-session-id: ses_dded7a0adffeC7cbIPdXzezXb9

  {"model": "deepseek-v4.1-flash", "messages": [2 messages], "tools": [13 tools], "stream": true, "stream_options": {"include_usage": true}, "max_completion_tokens": 32768, "prompt_cache_key": "ses_dded7a0adffeC7cbIPdXzezXb9"}
  ```

  In a top-level session all four session headers and the key carry the session id; it resolves to the Entry `sid:ses_dded7a0adffeC7cbIPdXzezXb9` in the Cache Group `ses_dded7a0adffeC7cbIPdXzezXb9`. Its title requests (to `small_model`) carry the same key and headers. Without `setCacheKey` the headers are the same and the body has no `prompt_cache_key`.
- **Compaction:** against a local ttiom, add `"compaction": {"background": false}` at the top level of `opencode.json`. By default opencode writes the summary in the background as the session nears automatic compaction, and again as it grows; each one is a full decode at the local rate and moves the Conversation's Cache Entry. With the setting opencode summarizes only at the compaction itself. Checked 2026-11-30 with opencode 2.3.2 on `--fake-backend` (`limit.context` 45,000): by default, summary Requests from 24.6 K tokens on, with the session going on after them; with the setting, none before the compaction.

### omp

Tested 2026-11-22 at ttiom 43a346c with omp 19.0.1: the agent task, the long write (a 4,560-token write call, 488 s of decode) and the long prefill (103,012 tokens, 733 s of prefill) of `tools/server-acceptance/agent_task.py` passed on the device with this config and no timeout set; so did the long prefill of both non-local cases below, at the machine's host name with their `compat` settings (768 s of prefill each).

`~/.omp/agent/models.yml`, Chat Completions mode:

```yaml
providers:
  ttiom:
    baseUrl: http://127.0.0.1:8080/v1
    apiKey: TTIOM_API_KEY        # an environment variable's name, else the key itself
    api: openai-completions
    models:
      - id: deepseek-v4.1-flash
        reasoning: true
        input: [text]
        contextWindow: 131072
        maxTokens: 32768
```

- No timeout is needed on a local host (localhost, 127.0.0.1, 0.0.0.0, `::1`, 10.x, 192.168.x, 172.16–31.x, `*.local`), in Chat Completions or Responses mode: omp then has no timeout on headers or before its first progress event, and a 300 s idle timeout after it that only progress events reset. omp sends `stream_options.include_usage`, and it counts a chunk with a top-level `usage` as progress, so the usage keep-alive chunk resets its idle timer every `stream.keepalive_s` until the first token; SSE comments do not count.
- omp resends prior reasoning as `reasoning_content` on every assistant turn, and parses DSML leaking into content back into tool calls.
- **Prompt cache:** in the model entry, `compat: { supportsPromptCacheKey: true, promptCacheSessionHeader: x-session-id }` (merged into any other `compat` keys). `supportsPromptCacheKey` makes Chat Completions mode send `prompt_cache_key` (Responses mode always sends it); `promptCacheSessionHeader` names the header that carries the same value, omp's session id (a UUIDv7; with `--no-session` a fresh one per process), which then binds the Entry `sid:<id>` (§ Prompt cache identities). `compat.sessionHeader` is not sent at all: omp 19.0.1 copies only `compat` keys its resolved compat already has and drops it without a warning. Checked on the wire with omp 19.0.1 in both modes. Tested 2026-11-29/30 at ttiom bbaa377a with omp 19.0.1 (`tools/server-acceptance/cache_e2e.py`, 20 prompts each): hit ratio 0.970 in Chat Completions mode (with a 2-hour pause and a fork) and 0.979 in Responses mode (with a server restart and a forced `compact`), both with omp's default tool-result pruning; the settings these runs used, and what pruning cost, are in `docs/PROMPT-CACHE.md` § Harness settings.
- **Compaction:** against a local ttiom, set `compaction: { asyncEnabled: false }` in `~/.omp/agent/config.yml`. By default omp summarizes speculatively in the background as the context nears its compaction threshold, and again as the session grows; each summary is a full decode at the local rate and moves the Conversation's Cache Entry. With the setting omp compacts once, synchronously, when the threshold is crossed. Checked 2026-11-30 with omp 19.0.1 on `--fake-backend` (`contextWindow` 61,000): by default, 3 handoff Requests (`tool_choice: "none"`) before the compaction, 2 of them with the session going on after them; with the setting, 1, at the compaction.
- omp's built-in `llama.cpp` provider probes `127.0.0.1:8080` at startup with `GET /models` and `GET /props`, without a key; with `auth.keys` set these get 401 (`invalid_api_key` in the `access` lines), which is harmless. `disabledProviders: [llama.cpp]` in `~/.omp/agent/config.yml` stops the probes.

**Two non-local cases need settings.** Both use values that cover the longest prefill at the full context: 131,072 tokens at ≈ 128 tokens/s ≈ 17 min, so 1,800,000 ms. Each is set in the model's `compat` (it wins), or with the environment variables `PI_STREAM_FIRST_EVENT_TIMEOUT_MS=1800000` and `PI_STREAM_IDLE_TIMEOUT_MS=1800000` in omp's environment.

1. **Responses mode off the local host** (`api: openai-responses`, a non-local `baseUrl` as in case 2). Why: off the local host omp waits at most 300 s for its first progress event, and in Responses mode none comes during the queue wait and prefill: the server's Responses keep-alives are SSE comments, which omp drops, `response.created` is held until the first output, and Responses has no usage keep-alive chunk. A queue wait plus prefill over 300 s ends the Request. On a local host omp's local-host rule turns this timeout off in Responses mode too, so a local Responses-mode omp needs no setting. omp also always sends `include: ["reasoning.encrypted_content"]`, which the server honours. Setting, in the model entry:

   ```yaml
       api: openai-responses
       models:
         - id: deepseek-v4.1-flash
           reasoning: true
           input: [text]
           contextWindow: 131072
           maxTokens: 32768
           compat: { streamFirstEventTimeoutMs: 1800000, streamIdleTimeoutMs: 1800000 }
   ```

2. **A DNS name or a Tailscale address** (`baseUrl: http://<host>:8080/v1`, with `listen.http` on that interface). Why: off the local host omp waits at most 300 s for headers and for its first progress event, and its idle timeout of 300 s goes on. Headers come at once and the usage keep-alive chunk counts as progress, but only while omp sends `include_usage`; without it the keep-alives are SSE comments, which omp drops, and a queue wait plus prefill over 300 s ends the Request, whose retry then prefills again. Setting: the same `compat: { streamFirstEventTimeoutMs: 1800000, streamIdleTimeoutMs: 1800000 }` on the model (or the two `PI_*` variables).

### openai Python SDK

Tested 2026-11-22 at ttiom 8ae6661 with openai 3.57.0: every check of `tools/server-acceptance/sdk_check.py` passed on the device.

The defaults suffice: the SDK's read timeout (600 s, connect 5 s) also bounds the time to headers, and every byte resets it, the SSE comments and the non-streaming whitespace bytes included. Two retries on 408, 409, 429, 5xx and connection errors, honouring `Retry-After`. A timeout before the headers is retried, and the retry prefills the prompt again.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=os.environ.get("TTIOM_API_KEY", "none"))

stream = client.chat.completions.create(
    model="deepseek-v4.1-flash",
    messages=[{"role": "user", "content": "Name three prime numbers."}],
    reasoning_effort="high",
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices:
        delta = chunk.choices[0].delta
        print(getattr(delta, "reasoning_content", None) or delta.content or "", end="")
    elif chunk.usage:
        print("\n", chunk.usage)

response = client.responses.create(
    model="deepseek-v4.1-flash",
    input="Name three prime numbers.",
    reasoning={"effort": "low"},
)
print(response.output_text, response.usage)
```

### curl

Tested 2026-11-22 at ttiom 8ae6661 with curl 8.5.0: each example below, run as written against the device server (`sdk_check.py`'s `curl` stage), got the status in its comment and the shape shown.

With `--fake-backend` as the engine the text is random bytes; the shapes are as shown. Each example's comment gives the status it gets.

```sh
curl -s http://127.0.0.1:8080/health   # 200 when ready, 503 otherwise
```

```json
{"status":"ready","sessions":1,"running":0,"queued":0}
```

```sh
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer $TTIOM_API_KEY"   # 200
```

```json
{"object":"list","data":[{"id":"deepseek-v4.1-flash","object":"model","created":1795345628,"owned_by":"ttiom"}]}
```

Non-streaming Chat Completions, in chat mode:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $TTIOM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello"}],"thinking":{"type":"disabled"},"max_tokens":64}'   # 200
```

```json
{"id":"chatcmpl-…","object":"chat.completion","created":1795345634,"model":"deepseek-v4.1-flash","choices":[{"index":0,"message":{"role":"assistant","content":"Hello! How can I help?","refusal":null},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":8,"total_tokens":17,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":9,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}}}
```

Streaming Chat Completions, in thinking mode, with usage:

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $TTIOM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"low","max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'   # 200
```

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1795345634,"model":"deepseek-v4.1-flash","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"The user"},"logprobs":null,"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1795345634,"model":"deepseek-v4.1-flash","choices":[{"index":0,"delta":{"content":"Hello!"},"logprobs":null,"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1795345634,"model":"deepseek-v4.1-flash","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}],"usage":null}

data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":1795345634,"model":"deepseek-v4.1-flash","choices":[],"usage":{"prompt_tokens":60,"completion_tokens":12,"total_tokens":72,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":60,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":5}}}

data: [DONE]
```

Streaming Responses:

```sh
curl -sN http://127.0.0.1:8080/v1/responses -H "Authorization: Bearer $TTIOM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","input":"Hello","reasoning":{"effort":"none"},"max_output_tokens":64,"stream":true}'   # 200
```

```
event: response.created
data: {"type":"response.created","sequence_number":0,"response":{"id":"resp_…","object":"response","status":"in_progress",…}}

event: response.in_progress
data: {"type":"response.in_progress","sequence_number":1,"response":{…}}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg_…","type":"message","status":"in_progress","role":"assistant","content":[]}}

event: response.content_part.added
data: {"type":"response.content_part.added","sequence_number":3,"item_id":"msg_…","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}

event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":4,"item_id":"msg_…","output_index":0,"content_index":0,"delta":"Hello!","logprobs":[]}

event: response.output_text.done
…
event: response.content_part.done
…
event: response.output_item.done
…
event: response.completed
data: {"type":"response.completed","sequence_number":8,"response":{"id":"resp_…","status":"completed",…,"usage":{"input_tokens":9,"output_tokens":3,"total_tokens":12,…}}}
```

Counting a Responses input:

```sh
curl -s http://127.0.0.1:8080/v1/responses/input_tokens -H "Authorization: Bearer $TTIOM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","input":"Hello"}'   # 200
```

```json
{"object":"response.input_tokens","input_tokens":101,"input_tokens_details":{"cached_tokens":0}}
```

An unknown model:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $TTIOM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}]}'   # 404
```

```json
{"error":{"message":"The model `gpt-4o` does not exist or you do not have access to it.","type":"invalid_request_error","param":"model","code":"model_not_found"}}
```

Over HTTPS, with the self-signed pair of § TLS and API keys:

```sh
curl -s --cacert server.crt https://127.0.0.1:8443/health   # 200 when ready
```

## Troubleshooting

- **Client timeouts.** A local Chat Completions client needs none (§ Clients). A client that gives up before the output starts usually has a timeout on headers or between events shorter than the queue wait plus prefill; omp off the local host needs the settings of § omp, in either mode. A client timeout before headers makes the SDKs retry, and the retry prefills again.
- **Long prefill.** The engine prefills ≈ 128 tokens/s at 1 Session (decode ≈ 10 tokens/s), so a 45k-token prompt takes ≈ 350 s before the first token, and a full 131,072-token context ≈ 17 min. The `access` line's `prefill_ms` and `prompt_tokens` show it.
- **Requests prefill their whole prompt again** (`cached_tokens` 0). A Request reuses earlier KV only through the engine's Prompt Cache; `cached_tokens` (in `usage` and the `access` line) shows how much of its prompt was reused, and the rest is prefilled. 0 on every Request: the Prompt Cache is off (the engine's `prompt_cache.*` keys), or the client sends no identity (§ Prompt cache identities: the settings of § opencode and § omp; `log.level=debug` shows ignored values as `cache_identity_ignored`). The prefill still grows with the part not reused, so compact the Conversation (`/v1/responses/compact`, or the harness's own compaction) when it gets too long.
- **429 `rate_limit_exceeded`** with `Retry-After: 10`: `queue.max` Requests already wait. Raise `queue.max`, or run more Sessions (`engine.set` `sessions=N`, within the device's memory).
- **503 `engine_restarting`:** the engine is restarting after a failure (see `engine_exit` and its `cause`, and the `engine` lines before it), the server is shutting down, or the engine failed for good (`/health` `failed`, an `error` line). Clients retry after `Retry-After`.
- **503 `server_is_overloaded`:** a Request waited longer than `queue.timeout_s`, or an HTTP connection came over `limits.connections` (`Retry-After: 1`). On the HTTPS listener a connection over `limits.connections` is closed before the TLS handshake, with no 503: clients see a connection error, which they retry. The `access` line still says 503.
- **A busy device lock:** device-run exits 75 and the server restarts the engine with backoff (`engine_exit` with `exit` 75, `restart`); `/health` stays `restarting` while another device job holds the lock. The lock is `$TTIOM_LOCK_DIR/device.lock`; the server's own engine holds it as long as it runs, so a second server on the same card never gets ready.
- **400 `context_length_exceeded`:** the rendered prompt has `context_length` tokens or more (the message gives L and N). Shorten or compact the Conversation, or start the engine with a larger `context_length` (at most 131072). In a stream whose headers were already sent (a parked Request), it arrives in-stream.
- **No log line for a Request:** `log.access` off, or the client disconnected before its headers were complete. `log.level=debug` and `log.traffic=http` show more; `log.traffic=all` shows every engine line.

## Limits

- **Connections:** `limits.connections` (128) across both listeners; the next one gets 503 `server_is_overloaded` (HTTP) or is closed (HTTPS).
- **HTTP:** a header block of at most 64 KiB and 100 fields (431); headers within `limits.header_timeout_s`, the body at 16 KiB/s or more (408); a body of at most `limits.body_bytes` (413), valid UTF-8 (400); client JSON (the body and tool-call `arguments`) nests at most 256 levels (400); keep-alive connections idle up to `limits.idle_timeout_s`; writes within `limits.send_timeout_s`. HTTP/1.1 with keep-alive, chunked bodies and `Expect: 100-continue`.
- **Queue:** `queue.max` (64) waiting Requests (429 above it), optionally `queue.timeout_s`; `/v1/responses/input_tokens` counts are outside it.
- **Engine:** `sessions` Requests at once and `context_length` tokens of prompt plus output (from the engine's `ready`; `docs/engine.md`); the `generate` line at most the engine's `input.max_line_bytes` (8 MiB by default); `stop` at most 16 strings; engine output lines at most 1 MiB (longer ones are skipped and logged).
- **Unsupported** (the 003-SERVER Epic's exclusions): the Anthropic Messages API, legacy `/v1/completions`, embeddings and scoring over HTTP; HTTP/2, WebSocket (426), CORS; `/metrics`; image and audio input, `n` > 1, logprobs, reasoning summaries; stored Responses (`previous_response_id`, background Responses, `GET`/`DELETE`/`cancel`/`input_items`); validating output against a `json_schema` (constrained decoding covers the JSON Schema subset of `ttiom::chat::output_grammar`, and loosens what it does not support); more than one model per server and rate limits per key.
