# Inference server: OpenAI-compatible HTTP API over the engine

## HTTP serving lives in a separate C++ server process

_Issue: 003-SERVER_

The HTTP server is its own C++ executable that starts the engine as a child and drives it over the JSONL protocol, so networking and chat formatting stay out of the engine and the server survives an engine failure (exits 3–5 end in `_Exit` and need a device reset) by resetting the device and restarting the engine behind its listeners. C++ rather than the planned Go reuses the project's toolchain, nlohmann json and the shared protocol code. Rejected: linking the engine into the server (one failure takes everything down; the engine owns fds 1 and 2 and its signals) and a Go server.

## The server owns the Request queue; the engine answers `count` early

_Issue: 003-SERVER_

The server keeps its own FIFO and sends the engine at most `sessions` Requests at a time; on arrival it sends a `count` request, answered on the engine's reader thread, so an over-long prompt normally gets its HTTP 400 before any header, and queued Requests survive an engine restart. Rejected: the engine owning the queue, which needs an acceptance event, a mirror list to resend after a restart, and queue limits done by counting and cancelling, for no gain over sending one Request ahead.

## One thread per connection, not io_uring

_Issue: 003-SERVER_

The HTTP server runs one thread per connection with blocking OpenSSL reads and writes under deadlines, and cancels by `shutdown(2)` from another thread. Connections are few (≤ 128), long-lived and bound by the model's speed, so a readiness or completion loop buys nothing. Rejected: io_uring with OpenSSL memory BIOs (no working io_uring + TLS reference, liburing not installed, buffer-lifetime and close-ordering risks), an epoll loop (state-machine handlers), and vendoring cpp-httplib (24.6k lines not owned, limits fixed at compile time, streams not interruptible).

## Prompts are sent as parts, so client text never becomes control tokens

_Issue: 003-SERVER_

The server sends a rendered prompt as `parts`: plain strings that the engine encodes without special-token parsing, and explicit special-token items; the engine flags control tokens in its output. A user message or tool result containing `<｜end▁of▁sentence｜>` or `<｜User｜>` (this repository has such files) stays text, and the server reads `</think>`, DSML markers and EOS only from flagged tokens. Rejected: flat `text` scanned for special tokens (template injection, as in ds4) and a tokenizer in the server.

## The engine runs a server-built grammar and knows no chat format

_Issue: 003-SERVER/CONSTRAINED-DECODING_

Constrained decoding has to cover DSML tool calls (declared names, typed arguments, one or several invokes) as well as JSON Schema output, and it has to start after the reasoning. So the server builds one grammar per Request (JSON Schema converted, the DSML block, the free reasoning up to `</think>`) and sends it as `generate.grammar` in protocol 3. The engine only compiles and matches it, which keeps chat formatting out of the engine, as "HTTP serving lives in a separate C++ server process" intends. Rejected: a JSON Schema field with a start trigger (it cannot express tool calls), and DSML or mode knowledge in the engine.

## Our own minimal grammar engine, no vendored grammar library

_Issue: 003-SERVER/CONSTRAINED-DECODING_

The engine needs only a small GBNF-like matcher over bytes and special tokens, with a per-token mask built from a vocabulary byte trie. Decode runs at about 10 tok/s, so a mask of a few ms hardly matters, and there are no JIT or precomputed masks unless a profile shows a need. We write it in C++ ourselves and may adapt license-compatible code (such as llama.cpp's, MIT) if it brings few dependencies. Rejected: llguidance and outlines-core (Rust: no languages beyond C/C++ in the build), and XGrammar (a universal engine with its own dependencies, more than the project needs).
