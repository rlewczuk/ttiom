// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

#include "ttiom/perf/breakdown.hpp"

namespace ttiom::dense {

enum class Mode { Decode, Prefill, Score };  // NOLINT(performance-enum-size): the declaration of the Epic's Spec
enum class Logits { None, Last, All };       // NOLINT(performance-enum-size): the declaration of the Epic's Spec

// Empty per-row fields: every row is Session 0 at start_pos + i with the step's mode (v1's step). sessions,
// positions and modes are set together or not at all (docs/architecture.md § 8.2.4).
struct Step {
    Mode mode;                                   // v1; with per-row fields: row 0's mode
    std::span<const int32_t> tokens;             // the step's rows
    int64_t start_pos;                           // v1: 0 starts a sequence, else LayerStack::position(); else row 0's
    Logits logits;                               // what run() reads back; sampling needs none
    std::span<const int32_t> sessions{};         // per row: the row's Session, 0 .. sessions-1
    std::span<const int64_t> positions{};        // per row: the row's position in its Session
    std::span<const Mode> modes{};               // per row: Decode, Score or Prefill
    std::span<const std::uint8_t> logit_rows{};  // per row, with Logits::All: 1 = logits() returns the row
    // Config::layer_skip: the first row that runs the layers past the skip source; 0 = every row, or rows = none
    // (the step ends before its prompt's tail, docs/architecture.md § 3.1): a chunk step of Prefill rows only, with
    // Logits::None. Rows before it run the layers up to the source and the source's attention part.
    std::size_t full_from = 0;
};

inline constexpr int kMaxSessions = 32;  // Config::sessions' upper bound (docs/architecture.md § 8.2)

struct Config {
    int64_t context_length = 131072;
    int chunk_tokens = 2048;  // a multiple of 32 of at least 32, and of 256 when over 256 (the indexer's score blocks)
    perf::Breakdown* breakdown = nullptr;  // run(), logits() and sample() time and count into it; outlives the stack
    int sessions = 1;  // the Sessions that share the stack's KV, 1 .. kMaxSessions (docs/architecture.md § 8.2)
    // The router's alternates per row for MOE's skip-rule stand-ins (MoeInput::alternates), 0 .. 384 − k; 0: none.
    int alternates = 0;
    // A prefill Step of one Session may have up to this many rows, run as a Prefill Sweep of chunks of chunk_tokens
    // (docs/architecture.md § 3.2): a multiple of chunk_tokens, at least chunk_tokens. 0 or chunk_tokens: no sweep.
    int sweep_tokens = 0;
    // prefill.layer_skip: open resolves the skip layout (skip_layout) and a chunk step may set Step::full_from.
    bool layer_skip = false;
};

// Config::sweep_tokens resolved: chunk_tokens when 0.
inline int sweep_rows(const Config& c) { return c.sweep_tokens == 0 ? c.chunk_tokens : c.sweep_tokens; }

}  // namespace ttiom::dense
