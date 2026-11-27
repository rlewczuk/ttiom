// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

// How far back a Session's window ring reaches (006-CACHE/KV-IO spec § Ring reach, docs/architecture.md § 8.2.10):
// the pure host rule both backends drive from their own calls, so read_point and an in-place restore are refused
// where the device's ring no longer holds the exact rows.
namespace ttiom::engine {

enum class KvRing : std::uint8_t { none, own, chunk };  // which ring holds the point at R

// One entry per KV set (today: per Session). Several sets (sessions > 1) share one chunk ring.
class KvReach {
public:
    // ring_slots: S (LayerTable::ring_slots()); lag: T − 128 with prefill.layer_skip, 0 for none.
    KvReach(std::int32_t sessions, std::int64_t ring_slots, std::int64_t lag);

    void reset(std::int32_t s);  // rule 1
    // Rule 1: position R; with a point the own ring holds max(0, R − 127) .. R − 1, else (in place, R readable, else
    // std::invalid_argument) the own ring is unchanged; either way s gives up the chunk ring.
    void restored(std::int32_t s, std::int64_t R, bool with_point);
    // One call of s from position(s): rules 2–5. At several sets, rows > 32 is a chunk or a Prefill Sweep (rule 3),
    // else a window part (rule 4); `skipped`: full_from = rows (rule 5).
    void fed(std::int32_t s, std::int64_t rows, bool skipped);

    std::int64_t position(std::int32_t s) const;
    KvRing ring(std::int32_t s, std::int64_t R) const;  // none: not readable
    // The reach bound: every even R from it up to position(s), and position(s), is readable when it is <= position(s).
    std::int64_t point_reach(std::int32_t s) const;
    void check(std::int32_t s, std::int64_t R) const;  // std::invalid_argument unless readable

private:
    struct Set {
        std::int64_t p = 0;
        std::int64_t lo = 0;  // [lo, p) exact in the own ring
        bool owns_chunk = false;
        std::int64_t lo_c = 0, e_c = 0;  // [lo_c, e_c) exact in the chunk ring
    };
    Set& set(std::int32_t s);
    const Set& set(std::int32_t s) const;

    std::vector<Set> sets_;
    std::int64_t ring_slots_, lag_;
};

}  // namespace ttiom::engine
