// SPDX-License-Identifier: Apache-2.0

// ttiom-fake-engine: the script format reference.
//
// Command line: ttiom-fake-engine [--fake-backend] [--model-dir DIR] [--config FILE] [--set KEY=VALUE]...
// The syntax is ttiom's; --fake-backend and --model-dir are accepted and ignored. Every key is accepted and listed in
// the config event; these have an effect:
//   sessions (1), context_length (131072)   the ready values, admission and the length checks
//   step_timeout_ms (120000)                the watchdog of a hung step (exit 5); any value >= 1
//   prefill.chunk_tokens (2048)             the prefill chunks: one progress and one step each
//   input.max_line_bytes (8388608)          the line limit (line_too_long)
//   fake.step_ms (0), fake.eos_after (16)   the time per step; the reply length before the EOS
//   fake.hang_at_step, fake.throw_at_step, fake.warn_at_step (-1)
//                                           as FakeBackend's: exit 5, exit 4, the warning promotion_failed
//   fake.script                             a script file path (string), or the script inline (object)
//   fake.boot_file                          the boot counter file (see boots)
//   fake.transcript                         the JSONL transcript file
//
// Without a script the fake behaves as `ttiom --fake-backend`: ByteCodec counts (one token per byte, its three
// special texts one token each in `text`; in `parts` one per special item, ByteCodec's or DeepSeek's), a reply of
// fake.eos_after plain tokens (ids 3 + byte of a fixed ASCII text) and the EOS, stop strings with held text, steps
// numbered as FakeBackend's at sessions 1 (chunk k is step k, token j >= 2 is step chunks + j - 2). A generate's
// `grammar` does not change the reply, with one exception, which keeps the fake in step with ttiom before and after
// ENGINE-MASK: a grammar with no line matching ^[ \t]*root[ \t]*::= is refused after its prompt checks with the final
// error unsupported_grammar "grammar: no root rule" (prompt_tokens N, tokenize_ms measured, every other timing 0, no
// progress or diag), at arrival on the reader once ready (never queued, so its id is never live), at admission
// before. grammar_ms and mask_ms are 0 in every final.
//
// Transcript (fake.transcript): one appended, flushed JSON line per stdin line, before acting on it:
//   {"t": <s since start>, "boot": n, "pid": p, "line": "<raw text>"}, after the first line
//   {"t": 0, "boot": n, "pid": p, "argv": [...]}.
//
// Script: a JSON object, or {"boots": [s0, s1, ...]}: boot n runs boots[min(n, len - 1)]. n is read from
// fake.boot_file and incremented under flock at start; a missing file is 0, and without the key every start is boot
// 0. Every field is optional; what a script does not set keeps the default behaviour. A bad script is fatal
// bad_config, exit 2, naming the field ("rules[2].actions[0].at: ...").
//
//   startup.before_config  lines written raw before config: strings (stderr) or {"stream": "stdout"|"stderr", "text"}
//   startup.protocol       the protocol of config and ready (default protocol::version, 4)
//   startup.ready_ms       the delay from config to ready (default 0); null never sends ready (SIGTERM still ends
//                          the process with exit 0, cancelling what is queued)
//   startup.ready          fields overriding the computed ready (sessions, context_length, vocab, kv_mib,
//                          cache_slots, startup_ms, protocol, prompt_cache); admission, L and vocab follow them;
//                          prompt_cache (an object, written as given) tells the server the Prompt Cache is on
//   startup.exit           {"code": 2|3, "after_config": true, "message"}: exit instead of ready, with a fatal; 3
//                          fails the queued requests first (after ready_ms)
//   startup.ignore_sigterm SIGTERM and SIGINT are taken and dropped for the whole run, before ready too (false)
//   startup.ignore_eof     stdin EOF does not end the process, which stays up idle (false)
//   rules                  tried in order for each generate, count or command at arrival; the first that matches and
//                          is not spent applies; no match is the default behaviour
//
// Commands (cache.*) are answered as ttiom answers them with the Prompt Cache off, on the reader, never live: before
// ready a final bad_request "<type>: the engine is not ready" with its stderr error; then cache.stats is done with
// the off result ({"enabled": false, "ns": null, zero sizes and counters, "dirs" and "entries" []}) and the other
// four end in the final error unknown_entry "entry: no Cache Entry" ("from: no Cache Entry" for a cache.put with
// from), with no stderr error. A rule's error replaces that answer and its final patch applies to it, so a script
// gives a result as {"final": {"finish_reason": "done", "error": null, "result": {...}}}; the result is written as
// given, its nulls kept (a merge patch would drop them). generate.cache changes nothing (it is in the transcript).
// Every progress carries `session`, the lowest slot no running request holds. A final has cached_tokens 0 unless
// its rule has a cache.
//
// Rule fields:
//   type            "generate" (default), "count" or a command: "cache.stats", "cache.get", "cache.put",
//                   "cache.delete", "cache.check_render". A command rule takes only when.index, times, error, final
//                   and delay_ms, and a cache.check_render rule also when.contains; any other field is bad_config
//   when.contains   a substring of the prompt as text (parts joined, specials as their text; tokens never match)
//   when.index      the n-th line of this type in this boot, from 0
//   when.grammar    true: only a generate with grammar; false: only one without (generate rules only)
//   times           uses before the rule is spent (default unlimited)
//   prompt_tokens   P instead of the counted one: the length check, progress and the final
//   error           {"code", "message"}: the request's final is this error, at admission after its start checks
//                   (no progress, no diag); for count, its answer. Known codes only: an unknown one goes in final
//   refuse_grammar  {"message"}: a generate with grammar (implied when.grammar true) is refused as the default
//                   refusal above, with this message (the whole message), in its place and after the same prompt
//                   checks; a rule's final patch still applies. Not on a count rule or with when.grammar false
//   delay_ms        count and command rules only: the answer's delay
//   prefill_ms      the prefill time (default chunks x fake.step_ms), split evenly over the chunks
//   progress        the progress events after the admission one (default ceil(P / prefill.chunk_tokens)), evenly
//                   spaced, the last at prefilled P
//   tokens          the reply: "text" (a plain token), {"special": "</think>"} (a flagged token), or
//                   {"text"|"special", "token", "ms"}. An id is the given token, else a special's index in the fake's
//                   list (ByteCodec's 3, then DeepSeek's), else 1000 + its position. The list ends with stop; an EOS
//                   item ends it with stop too, unless ignore_eos (then it is an ordinary flagged token)
//   token_ms        the delay before each token (default: the first with the last chunk, then fake.step_ms)
//   final           fields merged (JSON merge patch) into the computed final, which carries the request's id; a
//                   merge the protocol cannot serialize (an error code or finish_reason it does not know, e.g.
//                   {"finish_reason": "error", "error": {"code": "gpu_melted", "message": "..."}}) is written as
//                   the merged JSON
//   cache           generate rules only: an object written as given as the admission progress's `cache` (the
//                   Prompt Cache's lookup, e.g. {"matched_tokens": 900, "cached_tokens": 900, "tier": "host",
//                   "restore_ms": 12.5}), whose `prefilled` is then its cached_tokens (an integer >= 0 when present,
//                   else 0); the final's cached_tokens defaults to it. A final patch still wins and can set
//                   final.cache
//   cache_break     generate rules only: an object written to stderr as a cache_break event (its fields as
//                   docs/ENGINE-JSONL.md lists them, without type, t and id, which are added), right after the
//                   admission progress and before the admission actions; it must parse as a strict cache_break
//   actions         [{"at": "admission" | n | "final", <one action>}]: at admission is right after the admission
//                   progress; n after n tokens were written (0: after the prefill); "final" in place of the final
//                   (the request then gets none unless an action ends the process)
//
// Actions:
//   "exit": {"code", "finals": true, "fatal": true}   the failure path with code 2-5, optionally without the
//                                                      courtesy finals or the fatal; code 0 exits at once
//   "signal": "SIGKILL" | "SIGSEGV" | ...              raised with its default disposition (no core dump)
//   "hang": {"scope": "step"|"all", "watchdog": false} step: no request progresses, while the reader still answers
//                                                      count and queued cancels; all: no output at all, stdin still
//                                                      read and transcribed; watchdog: exit 5 after step_timeout_ms
//   "emit": {"stream", "line": {...}}                  the JSON object written as given, not through serialize
//   "raw": {"stream", "text", "repeat": 1}             a text line that is not JSON: text written repeat times
//   "sleep_ms": n                                      a pause on this request's timeline
//   "cache_break": {...}                               as the rule field cache_break, written to stderr at the
//                                                      action's place (after the admission progress at the earliest)
// "stream" is "stdout" (default) or "stderr".
//
// Example (test_fake_engine.cpp runs it):
// example begin
// {
//   "boots": [
//     {"startup": {"exit": {"code": 3, "message": "the device is gone"}}},
//     {
//       "startup": {"before_config": ["device-run: lock taken"], "ready_ms": 10, "ready": {"sessions": 2}},
//       "rules": [
//         {"type": "count", "when": {"contains": "big"}, "prompt_tokens": 9000, "delay_ms": 5},
//         {"when": {"contains": "think"}, "times": 1, "progress": 2, "prefill_ms": 20, "token_ms": 5,
//          "tokens": [{"special": "<think>"}, "Hm", {"special": "</think>"}, "Yes", {"special":
//          "<｜end▁of▁sentence｜>"}], "final": {"stats": {"routed_picks": 7}}},
//         {"when": {"index": 3}, "error": {"code": "backend_error", "message": "scripted"}},
//         {"when": {"contains": "crash"}, "actions": [{"at": 2, "raw": {"stream": "stderr", "text": "oops"}},
//                                                     {"at": 2, "signal": "SIGKILL"}]}
//       ]
//     }
//   ]
// }
// example end

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "ttiom/protocol/version.hpp"

namespace ttiom::fake {

using nlohmann::json;

struct RawLine {
    bool to_stdout = false;
    std::string text{};
};

struct StartupExit {
    int code = 3;
    bool after_config = true;
    std::string message{};
};

struct Startup {
    std::vector<RawLine> before_config{};
    std::optional<std::int64_t> protocol{};
    std::int64_t ready_ms = 0;
    bool never_ready = false;
    json ready = json::object();
    std::optional<StartupExit> exit{};
    bool ignore_sigterm = false, ignore_eof = false;
};

struct ScriptToken {
    std::string text{};
    bool special = false;
    std::optional<std::int32_t> token{};
    std::optional<std::int64_t> ms{};
};

struct Action {
    enum class At : std::uint8_t { admission, tokens, final } at = At::admission;
    std::int64_t after = 0;  // At::tokens
    enum class Kind : std::uint8_t { exit, signal, hang, emit, raw, sleep, cache_break } kind = Kind::sleep;
    int code = 0;  // exit
    bool finals = true, fatal = true;
    int signo = 0;
    bool hang_all = false, watchdog = false;
    bool to_stdout = true;    // emit, raw
    json line{};              // emit; cache_break: its fields
    std::string text{};       // raw
    std::int64_t repeat = 1;  // raw
    std::int64_t sleep_ms = 0;
};

struct ScriptError {
    protocol::ErrorCode code{};
    std::string message{};
};

// The commands a rule's type may name.
inline const std::vector<std::string> command_types{
    "cache.stats", "cache.get", "cache.put", "cache.delete", "cache.check_render"};

struct Rule {
    std::string type = "generate";  // generate, count or a command type
    std::optional<std::string> contains{};
    std::optional<std::int64_t> index{};
    std::optional<bool> grammar{};  // when.grammar
    std::optional<std::int64_t> times{};
    std::optional<std::int64_t> prompt_tokens{};
    std::optional<ScriptError> error{};
    std::optional<std::string> refuse_grammar{};  // its message
    std::int64_t delay_ms = 0;
    std::optional<std::int64_t> prefill_ms{}, progress{};
    std::optional<std::vector<ScriptToken>> tokens{};
    std::optional<std::int64_t> token_ms{};
    json final = json::object();
    std::vector<Action> actions{};
    std::optional<json> cache{};        // the admission progress's cache, as given
    std::optional<json> cache_break{};  // the cache_break event's fields, as given
    std::int64_t cached_tokens = 0;     // cache.cached_tokens, or 0
};

struct Script {
    Startup startup{};
    std::vector<Rule> rules{};
};

// The script object of boot n (the object itself without "boots"). Throws std::invalid_argument.
json boot_script(const json& script, std::int64_t boot);
// Throws std::invalid_argument "<field>: <reason>".
Script parse_script(const json& script);

// The fake's special tokens: ByteCodec's three (ids 0-2), then DeepSeek's (ENGINE-JSONL § Prompts).
const std::vector<std::string>& specials();
inline constexpr std::size_t byte_codec_specials = 3;
inline const std::string eos_text = "<｜end▁of▁sentence｜>";

}  // namespace ttiom::fake
