// SPDX-License-Identifier: Apache-2.0
//
// TieredPolicy (005-SSD-STREAMING/POLICY-TIERED): research/policy-combination.md § 2 as built. The rules, their order
// at the tick and every tie are docs/architecture.md § 10.2, "`tiered`, as built"; the step numbers below are its tick
// order, the rule numbers its rules. The Hot tier is StrataPolicy's (hot_tier.hpp), not a copy: with the gates off the
// swaps are StrataPolicy's.

#include "ttiom/placement/tiered_policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

#include "hot_tier.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace ttiom::placement {

namespace {

constexpr std::uint32_t kNoRecord = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kMaxTails = 2;  // placement.tiered.tail_keep's range

std::uint64_t saturating_add(std::uint64_t a, std::uint64_t b) {
    return a > std::numeric_limits<std::uint64_t>::max() - b ? std::numeric_limits<std::uint64_t>::max() : a + b;
}
std::uint64_t saturating_mul(std::uint64_t a, std::uint64_t b) {
    return b != 0 && a > std::numeric_limits<std::uint64_t>::max() / b ? std::numeric_limits<std::uint64_t>::max()
                                                                       : a * b;
}

[[noreturn, gnu::cold, gnu::noinline]] void bad_transient(const ExpertRef& t, const char* why) {
    throw std::invalid_argument(
        "TieredPolicy: transient (" + std::to_string(t.layer) + ", " + std::to_string(t.expert) + ") " + why);
}

// The tail rule (§ 10.2, tiered, rule 7): the `keep` coldest experts of a layer that `is_hot` names, by heat `h`, the
// lowest id on ties; -1: none. Step 5 sets the tails by it and G2 charges the tails after a swap by it, so the two
// agree by construction.
template <class IsHot>
std::array<Expert, kMaxTails> coldest_hot(
    std::span<const float> h, std::uint16_t experts, std::size_t keep, IsHot is_hot) {
    std::array<Expert, kMaxTails> out{-1, -1};
    for (std::size_t j = 0; j < keep; ++j) {
        for (Expert e = 0; e < static_cast<Expert>(experts); ++e) {
            if (!is_hot(e) || (j > 0 && e == out[0])) {
                continue;
            }
            if (out[j] < 0 || h[e] < h[out[j]] || (h[e] == h[out[j]] && e < out[j])) {
                out[j] = e;
            }
        }
    }
    return out;
}

}  // namespace

struct TieredPolicy::Impl {
    enum State : std::uint8_t { none, loading, resident };  // the mirror: the Host copy the Policy knows of
    enum Mark : std::uint8_t { transient = 1, admitted = 2, inflight = 4 };  // this tick's scratch

    struct Order {  // a class's eviction order at this tick: keys (heat bits, record), ascending
        bool built = false, complete = false;
        std::size_t want = 0, dn = 0, un = 0;
        std::vector<std::uint64_t> dups, uniques;
    };
    struct Class {
        std::uint32_t slots = 0, floor = 0;
        std::uint64_t slot_bytes = 0;
        std::uint32_t resident = 0, loading = 0, pinned = 0;
        double ema = 0;
        std::int64_t target = 0;
        std::vector<std::uint32_t> members;  // its resident records, in no order
        Order order;
    };

    std::uint16_t layers = 0, experts = 0;
    bool feed = false;                      // Budgets.host.copies_feed_promotions
    std::vector<std::uint64_t> swap_bytes;  // per layer: the Coded record (Budgets.cards[0].slot_bytes)
    std::uint64_t record_max = 0;           // R: the largest Expert Cache slot
    std::vector<std::uint8_t> record_class;
    std::vector<Class> classes;
    std::vector<std::uint8_t> state;       // per record
    std::vector<std::uint32_t> pos;        // per resident record: its index in its class's members
    std::vector<std::uint32_t> id_record;  // by Prefetch id - kFirstPrefetchId: its record until its Result
    std::vector<std::uint8_t> marks;       // per record, Mark bits; cleared at the end of each tick
    std::vector<std::uint32_t> marked;

    std::vector<std::uint8_t> picked;  // per record: picked in a step of <= 32 rows since the last tick
    std::vector<std::uint32_t> picked_list;
    bool small_step = false;  // a step of <= 32 rows since the last tick

    std::vector<std::uint8_t> tail;                    // per record: a tail duplicate
    std::vector<std::array<Expert, kMaxTails>> tails;  // per layer, coldest first, -1: none
    std::vector<std::uint8_t> tails_dirty;             // per layer: recompute at the next tick
    std::uint64_t credit = 0;

    std::size_t index(std::uint16_t l, Expert e) const {
        return std::size_t{l} * experts + static_cast<std::size_t>(e);
    }
    Class& class_of(std::size_t rec) { return classes[record_class[rec]]; }
    static std::int64_t free_slots(const Class& c) { return std::int64_t{c.slots} - c.resident - c.loading - c.pinned; }
    void add(std::size_t rec) {
        Class& k = class_of(rec);
        pos[rec] = static_cast<std::uint32_t>(k.members.size());
        k.members.push_back(static_cast<std::uint32_t>(rec));
    }
    void remove(std::size_t rec) {
        Class& k = class_of(rec);
        const std::uint32_t last = k.members.back();
        k.members[pos[rec]] = last;
        pos[last] = pos[rec];
        k.members.pop_back();
    }
    void mark(std::size_t rec, Mark m) {
        if (marks[rec] == 0) {
            marked.push_back(static_cast<std::uint32_t>(rec));
        }
        marks[rec] |= m;
    }
    void clear_marks() {
        for (const std::uint32_t r : marked) {
            marks[r] = 0;
        }
        marked.clear();
    }
};

TieredPolicy::TieredPolicy(const StrataConfig& strata, const TieredConfig& tiered) :
    strata_(strata), config_(tiered), tier_(std::make_unique<detail::HotTier>(strata)), m_(std::make_unique<Impl>()) {
    if (config_.tail_keep > kMaxTails) {
        throw std::invalid_argument("TieredPolicy: tail_keep " + std::to_string(config_.tail_keep) + " above 2");
    }
}

TieredPolicy::~TieredPolicy() = default;

std::span<const float> TieredPolicy::heat() const { return tier_->heat(); }

Placement TieredPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    Placement out{.cards = {tier_->initial(budgets, profile)}};
    Impl& m = *m_;
    m = Impl{};
    m.layers = budgets.layers;
    m.experts = budgets.experts;
    const std::size_t records = std::size_t{m.layers} * m.experts;
    const HostBudget& host = budgets.host;
    m.feed = host.copies_feed_promotions;
    m.swap_bytes = budgets.cards[0].slot_bytes;
    m.record_max = m.swap_bytes.empty() ? 0 : *std::max_element(m.swap_bytes.begin(), m.swap_bytes.end());
    m.state.assign(records, Impl::none);
    m.pos.assign(records, 0);
    m.marks.assign(records, 0);
    m.picked.assign(records, 0);
    m.tail.assign(records, 0);
    m.tails.assign(m.layers, {-1, -1});
    m.tails_dirty.assign(m.layers, 1);
    gates_ = false;
    if (!host.classes.empty()) {
        if (host.record_class.size() != records) {
            throw std::invalid_argument(
                "TieredPolicy: " + std::to_string(host.record_class.size()) + " record classes for " +
                std::to_string(records) + " records");
        }
        m.record_class = host.record_class;
        std::vector<std::uint32_t> count(host.classes.size(), 0);
        for (const std::uint8_t c : m.record_class) {
            if (c >= count.size()) {
                throw std::invalid_argument("TieredPolicy: a record class out of range");
            }
            ++count[c];
        }
        for (std::size_t c = 0; c < host.classes.size(); ++c) {
            const HostClass& k = host.classes[c];
            m.classes.push_back({.slots = k.slots, .floor = k.reserve_floor, .slot_bytes = k.slot_bytes});
            // Gates on iff some class cannot hold its records above the floor (§ 10.2, tiered, rule 1).
            const std::uint32_t room = k.slots > k.reserve_floor ? k.slots - k.reserve_floor : 0;
            gates_ = gates_ || room < count[c];
        }
        // The fill (rule 3): the rank over the records that are not initial loads plus each layer's tail_keep
        // coldest initial loads, per class up to slots - floor; then the other initial loads, coldest first.
        const std::span<const float> heat = tier_->heat();
        std::vector<std::uint8_t> skip(records, 0);
        std::vector<std::vector<std::uint32_t>> loads(m.layers);
        for (const Promotion& p : out.cards[0].loads) {
            skip[m.index(p.layer, p.expert)] = 1;
            loads[p.layer].push_back(static_cast<std::uint32_t>(m.index(p.layer, p.expert)));
        }
        const auto colder = [&](std::uint32_t a, std::uint32_t b) {
            return heat[a] != heat[b] ? heat[a] < heat[b] : a < b;
        };
        std::vector<std::uint32_t> rest;
        for (std::vector<std::uint32_t>& layer : loads) {
            std::sort(layer.begin(), layer.end(), colder);
            for (std::size_t i = 0; i < layer.size(); ++i) {
                if (i < config_.tail_keep) {
                    skip[layer[i]] = 0;
                } else {
                    rest.push_back(layer[i]);
                }
            }
        }
        out.host_loads = host_loads(host, heat, skip, m.experts);
        std::vector<std::uint32_t> used(m.classes.size(), 0);
        for (const Prefetch& p : out.host_loads) {
            ++used[m.record_class[m.index(p.layer, p.expert)]];
        }
        std::sort(rest.begin(), rest.end(), colder);
        for (const std::uint32_t r : rest) {
            const std::uint8_t c = m.record_class[r];
            const Impl::Class& k = m.classes[c];
            if (used[c] + std::uint64_t{k.floor} < k.slots) {
                ++used[c];
                out.host_loads.push_back(
                    {.id = kFirstPrefetchId + static_cast<std::uint32_t>(out.host_loads.size()),
                     .layer = static_cast<std::uint16_t>(r / m.experts),
                     .expert = static_cast<Expert>(r % m.experts)});
            }
        }
        for (const Prefetch& p : out.host_loads) {
            const std::size_t r = m.index(p.layer, p.expert);
            m.state[r] = Impl::loading;
            ++m.class_of(r).loading;
            m.id_record.push_back(static_cast<std::uint32_t>(r));
        }
    }
    started_ = true;
    return out;
}

void TieredPolicy::observe(const LayerStep& step) {
    if (!started_) {
        throw std::logic_error("TieredPolicy: observe() before initial()");
    }
    tier_->observe("TieredPolicy", step);
    Impl& m = *m_;
    const bool small = step.tokens <= 32;  // MOE's decode_rows: a chunk step has more rows
    m.small_step = m.small_step || small;
    const std::size_t row = std::size_t{step.layer} * m.experts;
    for (const Expert e : step.experts) {
        if (e < 0) {
            continue;
        }
        const std::size_t r = row + static_cast<std::size_t>(e);
        if (small && m.picked[r] == 0) {
            m.picked[r] = 1;
            m.picked_list.push_back(static_cast<std::uint32_t>(r));
        }
        if (m.tail[r] != 0) {  // a tail's heat moved: its layer's tails may change
            m.tails_dirty[step.layer] = 1;
        }
    }
}

Decisions TieredPolicy::tick(const Tick& tick) {
    if (!started_) {
        throw std::logic_error("TieredPolicy: tick() before initial()");
    }
    Impl& m = *m_;
    const std::span<const float> heat = tier_->heat();
    // Rule 2: each transient names a record, once (std::invalid_argument, like a bad step), checked before any state
    // changes, with or without Host classes. A throw leaves only the scratch marks, which it clears.
    for (const ExpertRef& t : tick.transients) {
        if (t.layer >= m.layers || t.expert < 0 || t.expert >= static_cast<Expert>(m.experts)) {
            m.clear_marks();
            bad_transient(t, "out of range");
        }
        const std::size_t r = m.index(t.layer, t.expert);
        if ((m.marks[r] & Impl::transient) != 0) {
            m.clear_marks();
            bad_transient(t, "repeated");
        }
        m.mark(r, Impl::transient);
    }
    // 1. Results: Promotion ids to the Hot tier, Prefetch ids to the mirror. An unknown or repeated id is
    // std::logic_error; the transient marks above go with it, so the next tick starts clean.
    try {
        for (const Result& r : tick.results) {
            if (r.id < kFirstPrefetchId) {
                m.tails_dirty[tier_->apply("TieredPolicy", r)] = 1;
                continue;
            }
            const std::uint64_t i = r.id - kFirstPrefetchId;
            if (i >= m.id_record.size() || m.id_record[i] == kNoRecord) {
                throw std::logic_error("TieredPolicy: unknown or repeated Result id " + std::to_string(r.id));
            }
            const std::uint32_t rec = m.id_record[i];
            m.id_record[i] = kNoRecord;
            Impl::Class& c = m.class_of(rec);
            --c.loading;
            if (r.status == Result::Status::done) {
                m.state[rec] = Impl::resident;
                ++c.resident;
                m.add(rec);
            } else {
                m.state[rec] = Impl::none;
            }
        }
    } catch (...) {
        m.clear_marks();
        throw;
    }
    // 2. Decay.
    if (tier_->decay(tick.tokens)) {
        std::fill(m.tails_dirty.begin(), m.tails_dirty.end(), 1);
    }
    // 3. Credit (gates on).
    if (gates_) {
        m.credit = std::min(
            saturating_mul(4, m.record_max),
            saturating_add(m.credit, saturating_mul(config_.swap_io_budget, tick.tokens)));
    }
    Decisions out;
    const bool host = !m.classes.empty();
    if (host) {
        // 4. Per class, the EMA of the tick's transients, then the reserve target.
        std::vector<std::uint32_t> used(m.classes.size(), 0);
        for (const ExpertRef& t : tick.transients) {
            ++used[m.record_class[m.index(t.layer, t.expert)]];
        }
        for (std::size_t c = 0; c < m.classes.size(); ++c) {
            Impl::Class& k = m.classes[c];
            k.ema = 0.5 * k.ema + 0.5 * static_cast<double>(used[c]);
            const double lo = k.floor;
            const double hi = std::max(lo, std::floor(config_.reserve_max * static_cast<double>(k.slots)));
            k.target = static_cast<std::int64_t>(std::clamp(std::ceil(config_.reserve_gain * k.ema), lo, hi));
            k.pinned = 0;
            k.order.built = false;
        }
        // Pins (copies_feed_promotions): the in-flight swaps' candidates whose copy is not resident.
        if (m.feed) {
            for (const detail::HotTier::InFlight& f : tier_->inflight()) {
                const std::size_t r = m.index(f.layer, f.candidate);
                m.mark(r, Impl::inflight);
                m.class_of(r).pinned += m.state[r] == Impl::resident ? 0 : 1;
            }
        }
    }
    // 5. Tails (gates on): each layer's tail_keep coldest Hot Experts, the lowest id on ties.
    if (gates_) {
        for (std::uint16_t l = 0; l < m.layers; ++l) {
            if (m.tails_dirty[l] == 0) {
                continue;
            }
            m.tails_dirty[l] = 0;
            const std::array<Expert, kMaxTails> next =
                coldest_hot(tier_->heat(l), m.experts, config_.tail_keep, [&](Expert e) { return tier_->hot(l, e); });
            std::array<Expert, kMaxTails>& prev = m.tails[l];
            const auto in = [](const std::array<Expert, kMaxTails>& a, Expert e) {
                return e >= 0 && (a[0] == e || a[1] == e);
            };
            std::array<Expert, kMaxTails * 2> set{}, clear{};
            std::size_t ns = 0, nc = 0;
            for (const Expert e : next) {
                if (e >= 0 && !in(prev, e)) {
                    set[ns++] = e;
                }
            }
            for (const Expert e : prev) {
                if (e >= 0 && !in(next, e)) {
                    clear[nc++] = e;
                }
            }
            std::sort(set.begin(), set.begin() + static_cast<std::ptrdiff_t>(ns));
            std::sort(clear.begin(), clear.begin() + static_cast<std::ptrdiff_t>(nc));
            for (std::size_t i = 0; i < ns; ++i) {
                m.tail[m.index(l, set[i])] = 1;
                out.tail_set.push_back({l, set[i]});
            }
            for (std::size_t i = 0; i < nc; ++i) {
                m.tail[m.index(l, clear[i])] = 0;
                out.tail_clear.push_back({l, clear[i]});
            }
            prev = next;
        }
    }
    if (host) {
        // The eviction order of a class (rule 8): non-tail duplicates hottest first, then uniques coldest first, ties
        // to the lower record; never a tail, a loading slot, this tick's admission, or an in-flight candidate's copy.
        // Built on first use from the class's residents: every duplicate, and the `want` coldest uniques, rescanned
        // with 4 × want once those run out (an eviction leaves the residents).
        const std::span<const std::uint8_t> hot = tier_->hot();
        const auto scan = [&](Impl::Class& k, bool dups) {
            Impl::Order& o = k.order;
            if (dups) {
                o.dups.clear();
                o.dn = 0;
            }
            o.uniques.clear();
            o.un = 0;
            std::size_t seen = 0;
            for (const std::uint32_t r : k.members) {
                if (m.tail[r] != 0 || (m.marks[r] & (Impl::admitted | Impl::inflight)) != 0) {
                    continue;
                }
                const std::uint32_t bits = std::bit_cast<std::uint32_t>(heat[r]);  // heat >= 0: bits order as heat
                if (hot[r] != 0) {
                    if (dups) {
                        o.dups.push_back((std::uint64_t{~bits} << 32) | r);
                    }
                    continue;
                }
                ++seen;
                const std::uint64_t key = (std::uint64_t{bits} << 32) | r;
                if (o.uniques.size() < o.want) {
                    o.uniques.push_back(key);
                    std::push_heap(o.uniques.begin(), o.uniques.end());
                } else if (key < o.uniques.front()) {
                    std::pop_heap(o.uniques.begin(), o.uniques.end());
                    o.uniques.back() = key;
                    std::push_heap(o.uniques.begin(), o.uniques.end());
                }
            }
            std::sort_heap(o.uniques.begin(), o.uniques.end());
            o.complete = seen <= o.want;
            if (dups) {
                std::sort(o.dups.begin(), o.dups.end());
            }
        };
        const auto ready = [&](Impl::Class& k) {
            if (!k.order.built) {
                k.order.built = true;
                k.order.want = 16;
                scan(k, true);
            }
        };
        const auto top_dup = [&](Impl::Class& k) -> std::int64_t {
            ready(k);
            const Impl::Order& o = k.order;
            return o.dn < o.dups.size() ? std::int64_t{static_cast<std::uint32_t>(o.dups[o.dn])} : -1;
        };
        const auto top_unique = [&](Impl::Class& k) -> std::int64_t {
            ready(k);
            Impl::Order& o = k.order;
            if (o.un == o.uniques.size() && !o.complete) {
                o.want *= 4;
                scan(k, false);
            }
            return o.un < o.uniques.size() ? std::int64_t{static_cast<std::uint32_t>(o.uniques[o.un])} : -1;
        };
        // Evicts the class's first duplicate (dup) or first unique, which `r` is.
        const auto evict = [&](std::uint32_t r, bool dup) {
            Impl::Class& k = m.class_of(r);
            ++(dup ? k.order.dn : k.order.un);
            m.remove(r);
            m.state[r] = Impl::none;
            --k.resident;
            out.host_evict.push_back({static_cast<std::uint16_t>(r / m.experts), static_cast<Expert>(r % m.experts)});
        };
        // 6. Admissions: the transients picked in a step of <= 32 rows, hottest first, by cases 1-3.
        std::vector<std::uint32_t> candidates;
        for (const ExpertRef& t : tick.transients) {
            const std::size_t r = m.index(t.layer, t.expert);
            if (m.picked[r] != 0) {
                candidates.push_back(static_cast<std::uint32_t>(r));
            }
        }
        std::sort(candidates.begin(), candidates.end(), [&](std::uint32_t a, std::uint32_t b) {
            return heat[a] != heat[b] ? heat[a] > heat[b] : a < b;
        });
        for (const std::uint32_t r : candidates) {
            Impl::Class& k = m.class_of(r);
            bool admit = Impl::free_slots(k) - 1 >= k.target;  // case 1
            if (!admit) {
                if (const std::int64_t v = top_dup(k); v >= 0) {  // case 2
                    evict(static_cast<std::uint32_t>(v), true);
                    admit = true;
                } else if (const std::int64_t u = top_unique(k);
                           u >= 0 &&
                           heat[r] > config_.host_margin * heat[static_cast<std::size_t>(u)] + config_.host_bonus) {
                    evict(static_cast<std::uint32_t>(u), false);  // case 3
                    admit = true;
                }
            }
            if (admit) {
                m.state[r] = Impl::resident;
                ++k.resident;
                m.add(r);
                if ((m.marks[r] & Impl::inflight) != 0 && k.pinned > 0) {
                    --k.pinned;  // its pinned copy is now counted resident
                }
                m.mark(r, Impl::admitted);
                out.admit.push_back({static_cast<std::uint16_t>(r / m.experts), static_cast<Expert>(r % m.experts)});
            }
        }
        // 7. Reserve: evict by the order until free >= target; never at a tick after chunk steps only.
        if (m.small_step) {
            for (Impl::Class& k : m.classes) {
                while (Impl::free_slots(k) < k.target) {
                    const std::int64_t v = top_dup(k);
                    const std::int64_t u = v >= 0 ? v : top_unique(k);
                    if (u < 0) {
                        break;
                    }
                    evict(static_cast<std::uint32_t>(u), v >= 0);
                }
            }
        }
        // 8. Tail prefetch (gates on): at most one, the first tail without a copy that finds room, paid from the
        // credit.
        if (gates_) {
            bool done = false;
            for (std::uint16_t l = 0; l < m.layers && !done; ++l) {
                for (const Expert e : m.tails[l]) {
                    if (e < 0) {
                        continue;
                    }
                    const std::uint32_t r = static_cast<std::uint32_t>(m.index(l, e));
                    if (m.state[r] != Impl::none) {
                        continue;
                    }
                    Impl::Class& k = m.class_of(r);
                    std::int64_t victim = -1;
                    bool dup = false;
                    bool room = Impl::free_slots(k) - 1 >= k.target;
                    if (!room && m.small_step) {
                        victim = top_dup(k);
                        dup = victim >= 0;
                        if (victim < 0) {
                            const std::int64_t u = top_unique(k);
                            if (u >= 0 &&
                                heat[r] > strata_.margin * heat[static_cast<std::size_t>(u)] + strata_.bonus) {
                                victim = u;
                            }
                        }
                        room = victim >= 0;
                    }
                    if (!room) {
                        continue;
                    }
                    done = true;  // the chosen tail: issued only if the credit pays its record
                    if (m.credit >= k.slot_bytes) {
                        if (victim >= 0) {
                            evict(static_cast<std::uint32_t>(victim), dup);
                        }
                        m.credit -= k.slot_bytes;
                        const std::uint32_t id = kFirstPrefetchId + static_cast<std::uint32_t>(m.id_record.size());
                        m.id_record.push_back(r);
                        m.state[r] = Impl::loading;
                        ++k.loading;
                        out.prefetch.push_back({id, l, e});
                    }
                    break;
                }
            }
        }
    }
    // 9. Swaps.
    if (!gates_) {
        for (std::uint16_t l = 0; l < m.layers; ++l) {  // StrataPolicy's: ascending layers, under max_inflight
            if (const auto swap = tier_->eligible(l); swap && !tier_->inflight_full()) {
                out.promote.push_back(tier_->promote(*swap));
            }
        }
    } else {
        const auto g1 = [&](std::uint16_t l, Expert e) {
            const std::size_t r = m.index(l, e);
            return !m.feed || m.state[r] == Impl::resident || (m.marks[r] & Impl::transient) != 0;
        };
        std::vector<detail::HotTier::Swap> swaps;
        for (std::uint16_t l = 0; l < m.layers; ++l) {
            const auto s = tier_->eligible(l, [&](Expert e) { return g1(l, e); });
            if (s && (s->victim < 0 || m.state[m.index(l, s->victim)] == Impl::resident)) {  // G3
                swaps.push_back(*s);
            }
        }
        if (tick.io.queued[1] > saturating_mul(config_.swap_backlog_records, m.record_max)) {
            swaps.clear();  // G2's backlog
        }
        std::stable_sort(swaps.begin(), swaps.end(), [](const auto& a, const auto& b) { return a.gain > b.gain; });
        for (const detail::HotTier::Swap& s : swaps) {
            if (tier_->inflight_full()) {
                break;
            }
            // G2: the swap's own SSD bytes, plus the Host record of each new tail without a copy.
            const std::uint64_t own = m.feed ? 0 : m.swap_bytes[s.layer];
            std::uint64_t cost = own;
            const std::array<Expert, kMaxTails> after =
                coldest_hot(tier_->heat(s.layer), m.experts, config_.tail_keep, [&](Expert e) {
                    return e == s.candidate || (e != s.victim && tier_->hot(s.layer, e));
                });
            for (const Expert e : after) {
                if (e < 0) {
                    continue;
                }
                const std::size_t r = m.index(s.layer, e);
                if (m.tail[r] == 0 && m.state[r] == Impl::none) {
                    cost = saturating_add(cost, m.class_of(r).slot_bytes);
                }
            }
            if (cost > m.credit) {
                break;  // decision 1: strict gain order
            }
            m.credit -= own;
            out.promote.push_back(tier_->promote(s));
        }
    }
    // 10. Release: the transients not admitted, in Tick.transients order.
    for (const ExpertRef& t : tick.transients) {
        if (!host || (m.marks[m.index(t.layer, t.expert)] & Impl::admitted) == 0) {
            out.release.push_back(t);
        }
    }
    m.clear_marks();
    for (const std::uint32_t r : m.picked_list) {
        m.picked[r] = 0;
    }
    m.picked_list.clear();
    m.small_step = false;
    return out;
}

}  // namespace ttiom::placement
