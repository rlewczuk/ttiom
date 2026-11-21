// SPDX-License-Identifier: Apache-2.0
//
// Plans of steps over several Sessions and their runs "alone" (docs/architecture.md § 8.2.4, 8.2.7 row 4): a Plan of
// mixed steps and resets, the same plan restricted to one Session in another slot, a run recording each Session's
// logits rows, and a Session's state rows as a Snapshot. Shared by dense_sessions and the model runs.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "replay_check.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

// `rows` rows of a Session from position `first`, in one mode. Unmarked rows return no logits under Logits::All.
struct Part {
    int session;
    ttiom::dense::Mode mode;
    std::int64_t first;
    int rows;
    bool marked = true;
    int stream = -1;  // the token stream the rows carry; -1: the Session's own
};

// A token of a stream at a position.
using TokenFn = std::function<std::int32_t(int stream, std::int64_t position)>;

class Plan {
public:
    struct Entry {
        std::optional<int> reset{};  // a reset(session) entry; else a step of `parts`
        std::vector<Part> parts{};
        ttiom::dense::Logits logits = ttiom::dense::Logits::None;
        // The step's per-row fields, owned.
        std::vector<std::int32_t> tokens{}, sessions{};
        std::vector<std::int64_t> positions{};
        std::vector<ttiom::dense::Mode> modes{};
        std::vector<std::uint8_t> logit_rows{};  // set only under Logits::All with an unmarked row
    };

    explicit Plan(TokenFn tokens) : tokens_(std::move(tokens)) {}

    // One Part per Session, in row order; the per-row fields are built here, from the token function.
    Plan& step(std::vector<Part> parts, ttiom::dense::Logits);
    Plan& reset(int session);

    std::span<const Entry> entries() const { return entries_; }
    std::vector<ttiom::dense::Step> steps() const;           // the step entries', in order; they point into this Plan
    std::vector<int> resets_before(std::size_t step) const;  // the resets between step − 1 and step
    std::int64_t logit_rows_of(int session) const;           // the logits rows logits() gives the Session

    // Session `session`'s parts and resets only, in Session `slot`, its streams kept; entries left with no part are
    // dropped, and a step left with no marked row reads Logits::None.
    Plan alone(int session, int slot) const;

private:
    TokenFn tokens_;
    std::vector<Entry> entries_;
};

// The logits rows one part of a step gave, raw.
struct LogitRows {
    std::size_t step;  // the step's index among its plan's steps
    Part part;
    std::int64_t first;  // the first row's position
    std::int64_t rows;
    std::vector<std::uint32_t> bits{};
};
struct Record {
    std::map<int, std::vector<LogitRows>> sessions;  // by Session, in step order
    std::vector<double> step_ms;                     // per step: run() + logits(), wall time
    std::int64_t rows_of(int session) const;
};

// Step `step`'s logits() split by part into `record`; call it after the stack ran that step of `plan`.
void record_step(ttiom::dense::LayerStack&, const Plan&, std::size_t step, Record&);

// Runs the plan's entries in order (reset entries as reset(session)), records every step, and calls after(i) after
// step i.
Record run(ttiom::dense::LayerStack&, const Plan&, const std::function<void(std::size_t step)>& after = {});

// Session `slot`'s state rows at `position`, the rows it wrote that later steps read (docs/architecture.md § 8.2.2),
// over every layer: "ring L<l>" its small-ring slots of its last min(position, 128) positions in position order; at a
// KV source, with n = ceil(position / ratio), "compressed L<l>" rows [0, n) of its region, "index_keys L<l>" likewise,
// "tile_copy L<l>" the TILE copy's 32-row tiles wholly inside them (bf16 ROW_MAJOR), and at ratio 2 "compressor L<l>"
// its slots 2·slot, 2·slot + 1. Rows past them are stale by design (reset keeps rows).
Snapshot session_state(ttiom::dense::LayerStack&, int slot, std::int64_t position);
std::size_t bytes_of(const Snapshot&);

// CHECKs Session a's rows of `a` against Session b's of `b`, part by part, naming the step, the part and the first
// differing element.
void expect_equal(const Record& a, int session_a, const Record& b, int session_b);
// CHECKs equal names and bytes, naming the entry and its first differing byte.
void expect_equal(const Snapshot& a, const Snapshot& b);

}  // namespace ttiom::test::dense
