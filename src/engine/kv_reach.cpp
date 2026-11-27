// SPDX-License-Identifier: Apache-2.0

#include "engine/kv_reach.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ttiom::engine {

namespace {
constexpr std::int64_t kRing = 127;      // ring positions a point carries: R − 127 .. R − 1
constexpr std::int64_t kPart = 32;       // a window part's rows at most
constexpr std::int64_t kCopyOut = 128;   // the chunk ring's copy-out into the own ring (ring_copy.hpp)
constexpr std::int64_t kStepRing = 160;  // a Session's own ring at several sets

// The lowest R whose 127 ring positions all lie at or above lo.
std::int64_t bound(std::int64_t lo) { return lo == 0 ? 0 : lo + kRing; }
}  // namespace

KvReach::KvReach(std::int32_t sessions, std::int64_t ring_slots, std::int64_t lag) :
    sets_(static_cast<std::size_t>(std::max(sessions, 0))), ring_slots_(ring_slots), lag_(lag) {
    if (sessions < 1 || ring_slots < kStepRing || lag < 0) {
        throw std::invalid_argument(
            "KvReach: sessions " + std::to_string(sessions) + ", ring_slots " + std::to_string(ring_slots) + ", lag " +
            std::to_string(lag));
    }
}

KvReach::Set& KvReach::set(std::int32_t s) {
    return const_cast<Set&>(
        static_cast<const KvReach&>(*this).set(s));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

const KvReach::Set& KvReach::set(std::int32_t s) const {
    if (s < 0 || static_cast<std::size_t>(s) >= sets_.size()) {
        throw std::invalid_argument(
            "KvReach: session " + std::to_string(s) + " outside [0, " + std::to_string(sets_.size()) + ")");
    }
    return sets_[static_cast<std::size_t>(s)];
}

void KvReach::reset(std::int32_t s) { set(s) = Set{}; }

void KvReach::restored(std::int32_t s, std::int64_t R, bool with_point) {
    Set& k = set(s);
    if (R < 0) {
        throw std::invalid_argument("KvReach::restored: R " + std::to_string(R) + " below 0");
    }
    if (with_point) {
        k.lo = std::max<std::int64_t>(0, R - kRing);
    } else {
        check(s, R);
        if (ring(s, R) == KvRing::chunk) {  // the chunk ring's positions are copied into the own ring
            k.lo = std::max<std::int64_t>(0, R - kRing);
        }
    }
    k.p = R;
    k.owns_chunk = false;
}

void KvReach::fed(std::int32_t s, std::int64_t rows, bool skipped) {
    Set& k = set(s);
    if (rows < 1) {
        throw std::invalid_argument("KvReach::fed: " + std::to_string(rows) + " rows");
    }
    const std::int64_t e = k.p + rows;
    if (sets_.size() == 1) {  // rule 2
        k.lo = std::max(k.lo, e - ring_slots_);
    } else if (rows > kPart) {  // rule 3
        k.lo_c = std::max({k.lo, k.p - kRing, e - ring_slots_});
        k.lo = std::max(k.lo_c, e - kCopyOut);
        k.e_c = e;
        for (Set& other : sets_) {
            other.owns_chunk = false;
        }
        k.owns_chunk = true;
    } else {  // rule 4
        k.lo = std::max(k.lo, e - kStepRing);
    }
    if (skipped) {  // rule 5
        k.lo = std::max(k.lo, e + lag_);
        if (k.owns_chunk && k.e_c == e) {
            k.lo_c = std::max(k.lo_c, e + lag_);
        }
    }
    k.p = e;
}

std::int64_t KvReach::position(std::int32_t s) const { return set(s).p; }

KvRing KvReach::ring(std::int32_t s, std::int64_t R) const {
    const Set& k = set(s);
    if (R < 0 || R > k.p || (R % 2 != 0 && R != k.p)) {
        return KvRing::none;
    }
    const std::int64_t first = std::max<std::int64_t>(0, R - kRing);
    if (first >= k.lo) {
        return KvRing::own;
    }
    if (k.owns_chunk && first >= k.lo_c && R <= k.e_c) {
        return KvRing::chunk;
    }
    return KvRing::none;
}

std::int64_t KvReach::point_reach(std::int32_t s) const {
    const Set& k = set(s);
    const std::int64_t own = bound(k.lo);
    // The chunk ring's range [bound(lo_c), e_c] joins the own ring's [own, p] when the own one starts within it.
    if (k.owns_chunk && own <= k.e_c) {
        return std::min(own, bound(k.lo_c));
    }
    return own;
}

void KvReach::check(std::int32_t s, std::int64_t R) const {
    if (ring(s, R) == KvRing::none) {
        const Set& k = set(s);
        throw std::invalid_argument(
            "KvReach: R " + std::to_string(R) + " not readable from session " + std::to_string(s) + " at position " +
            std::to_string(k.p) + " (reach " + std::to_string(point_reach(s)) + "; odd R only at the position)");
    }
}

}  // namespace ttiom::engine
