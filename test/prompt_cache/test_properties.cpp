// SPDX-License-Identifier: Apache-2.0

// RetentionPolicy's properties over seeded random workloads (spec.md § Property tests): the host limit,
// the eviction order with the ranks recomputed here from the Entries, and what is never evicted.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "support.hpp"
#include "ttiom/prompt_cache/retention.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

constexpr std::uint64_t bytes = 4096;  // every object's payload
constexpr double day = 86400;
constexpr int seeds = 20, ops = 2000;
constexpr std::int32_t max_tokens = 200;

const RetentionConfig cfg{.ttl_s = 3 * day, .orphan_ttl_s = 600, .min_tokens = 24, .segment_turns = 4};

// spec.md's rank table, written apart from retention.cpp.
int row(const Entry& e, const PointRef* p, double now) {
    const double expires = e.ttl.mode == Ttl::never   ? std::numeric_limits<double>::infinity()
                           : e.ttl.mode == Ttl::fixed ? e.last_used + e.ttl.seconds
                                                      : e.last_used + cfg.ttl_s;
    if (now >= expires) {
        return expired;
    }
    const auto T = static_cast<std::int32_t>(e.turns.size());
    if (p && p->turn < T) {
        const auto& turns = e.turns;
        if (p->kind == PointKind::prompt_end) {
            for (auto u = static_cast<std::size_t>(p->turn) + 1; u < turns.size(); ++u) {
                if (turns[u].matched >= turns[static_cast<std::size_t>(p->turn)].generation_end) {
                    return unreferenced;
                }
            }
        }
        if ((p->kind == PointKind::segment || p->kind == PointKind::render) && p->turn < T - cfg.segment_turns) {
            return old_segment;
        }
    }
    return e.ttl.mode == Ttl::inherit ? kept : explicit_ttl;
}

struct Seen {
    ObjectKind kind;
    Key key;
    std::int32_t position;
    double last_used;
    int rank;
    bool pinned;
};

bool sorted(const Seen& a, const Seen& b) {  // a may come before b
    if (a.rank != b.rank) {
        return a.rank < b.rank;
    }
    if (a.last_used != b.last_used) {
        return a.last_used < b.last_used;
    }
    if (a.position != b.position) {
        return a.position > b.position;
    }
    return a.kind == ObjectKind::point || b.kind == ObjectKind::block;
}

struct Run {
    explicit Run(std::uint64_t seed) :
        rng(seed),
        capacity(std::uniform_int_distribution<std::uint64_t>(32, 128)(rng) * bytes),
        s(test_ns(), config(clock, capacity), std::make_unique<RetentionPolicy>(cfg)) {
        clock.t = 1e6;
        for (int i = 0; i < 16; ++i) {
            std::vector<std::int32_t> piece(static_cast<std::size_t>(uniform(4, 20)));
            for (std::int32_t& t : piece) {
                t = uniform(1, 1000);
            }
            pieces.push_back(std::move(piece));
        }
    }

    std::mt19937_64 rng;
    Clock clock;
    std::uint64_t capacity;
    Store s;
    std::vector<std::vector<std::int32_t>> pieces;
    std::map<std::string, std::vector<std::int32_t>> talks;  // conversation → its last KV tokens
    std::vector<Hold> holds;
    std::uint64_t allocated = 0;
    std::int64_t checked = 0;

    std::int32_t uniform(std::int32_t lo, std::int32_t hi) {
        return std::uniform_int_distribution<std::int32_t>(lo, hi)(rng);
    }
    bool chance(double p) { return std::uniform_real_distribution<double>(0, 1)(rng) < p; }
    double log_uniform(double lo, double hi) {
        return std::exp(std::uniform_real_distribution<double>(std::log(lo), std::log(hi))(rng));
    }
    const std::vector<std::int32_t>& piece() { return pieces[static_cast<std::size_t>(uniform(0, 15))]; }

    void limit() {
        if (s.stats().used_bytes[0] > capacity) {
            FAIL("used_bytes[host] above host_bytes");
        }
    }

    // The host order, checked against the table: ranks recomputed here, the list sorted by them.
    std::vector<Seen> host_order() {
        std::map<std::string, Entry> entries;
        for (EntryInfo& e : s.entries()) {
            entries.emplace(e.entry.id, std::move(e.entry));
        }
        const double now = clock.t;
        std::vector<Seen> out;
        for (const ObjectSummary& o : s.objects(Tier::host)) {
            int rank = expired;
            const std::vector<std::string> ids = s.referrers(o.object.kind, o.object.key);
            if (ids.empty()) {
                rank = now >= std::max(o.unreferenced_since, o.last_used) + cfg.orphan_ttl_s ? expired : unreferenced;
            }
            for (const std::string& id : ids) {
                const Entry& e = entries.at(id);
                if (o.object.kind == ObjectKind::block) {
                    rank = std::max(rank, row(e, nullptr, now));
                    continue;
                }
                bool named = false;
                for (const PointRef& p : e.points) {
                    if (p.position == o.object.position) {
                        rank = std::max(rank, row(e, &p, now));
                        named = true;
                    }
                }
                if (!named) {
                    FAIL("a referrer without a point at the object's position");
                }
            }
            if (rank != o.rank) {
                FAIL("rank " << o.rank << " where the table gives " << rank);
            }
            out.push_back({o.object.kind, o.object.key, o.object.position, o.last_used, rank, o.pinned});
        }
        for (std::size_t i = 1; i < out.size(); ++i) {
            if (!sorted(out[i - 1], out[i])) {
                FAIL("objects(host) out of order at " << i);
            }
        }
        return out;
    }

    std::optional<Buffer> allocate() {
        s.sweep();  // at the clock of the allocate: it sweeps nothing more
        const std::vector<Seen> before = host_order();
        std::optional<Buffer> b = s.allocate(bytes);
        limit();
        std::set<std::pair<ObjectKind, Key>> after;
        for (const ObjectSummary& o : s.objects(Tier::host)) {
            after.emplace(o.object.kind, o.object.key);
        }
        // The evicted objects are the first unpinned ones of the order, none pinned.
        bool gap = false;
        int lowest_left = std::numeric_limits<int>::max();
        for (const Seen& o : before) {
            const bool evicted = !after.contains({o.kind, o.key});
            if (evicted && o.pinned) {
                FAIL("a held object was evicted");
            }
            if (o.pinned) {
                continue;
            }
            if (evicted && gap) {
                FAIL("the evicted objects are not a prefix of the order");
            }
            if (!evicted) {
                gap = true;
                lowest_left = std::min(lowest_left, o.rank);
            }
        }
        for (const Seen& o : before) {
            if (!after.contains({o.kind, o.key}) && o.rank == explicit_ttl && lowest_left < explicit_ttl) {
                FAIL("an explicit-TTL object evicted while a lower-ranked one remains");
            }
        }
        ++checked;
        if (b) {
            allocated += b->charge();
        }
        return b;
    }

    std::string talk_id() {
        const int k = uniform(0, 9);
        return k < 5 ? "n" + std::to_string(k) : (k < 8 ? "a" : "g") + std::to_string(k);
    }

    void commit() {
        const std::string talk = talk_id();
        std::vector<std::int32_t> tokens;
        std::vector<std::int32_t> bounds;  // piece ends in the prompt
        if (const auto it = talks.find(talk); it != talks.end() && chance(0.85)) {
            tokens = it->second;
            if (chance(0.25)) {
                tokens.resize(static_cast<std::size_t>(uniform(0, static_cast<std::int32_t>(tokens.size()))));
            }
        } else {
            tokens = pieces[static_cast<std::size_t>(uniform(0, 2))];  // a shared system prompt
        }
        for (int n = uniform(1, 3); n > 0; --n) {
            tokens = concat(std::move(tokens), piece());
            bounds.push_back(static_cast<std::int32_t>(tokens.size()));
        }
        const auto prompt = static_cast<std::int32_t>(tokens.size());
        tokens = concat(std::move(tokens), piece());
        if (static_cast<std::int32_t>(tokens.size()) > max_tokens) {
            talks.erase(talk);
            return;
        }
        const auto kv = static_cast<std::int32_t>(tokens.size());
        const Chain c(test_ns(), tokens);
        Turn t{
            .id = talk.front() == 'n' ? talk : "",
            .group = talk.front() == 'g' ? "g" : "",
            .chain = &c,
            .history_end = std::max(0, prompt - uniform(0, 4)),
            .prompt_tokens = prompt,
            .kv_tokens = kv,
        };
        if (t.history_end > 0) {
            t.points.push_back({.position = t.history_end, .kind = PointKind::prompt_end});
        }
        t.points.push_back({.position = kv, .kind = PointKind::generation_end});
        for (const std::int32_t b : bounds) {
            if (chance(0.5)) {
                t.points.push_back({.position = b, .kind = PointKind::segment});
            }
        }
        if (chance(0.1)) {
            t.points.push_back({.position = uniform(1, kv), .kind = PointKind::mark});
        }
        if (chance(0.1)) {
            t.points.push_back({.position = uniform(1, prompt), .kind = PointKind::render});
        }
        if (chance(0.12)) {
            t.ttl = {.mode = Ttl::fixed, .seconds = log_uniform(60, 5 * day)};
        } else if (chance(0.05)) {
            t.ttl = {.mode = Ttl::never};
        }
        for (std::int32_t p = B; p <= kv; p += B) {
            if (!in_host(s, ObjectKind::block, c.at(p))) {
                if (auto b = allocate()) {
                    t.objects.push_back({.kind = ObjectKind::block, .position = p, .payload = std::move(*b)});
                }
            }
        }
        std::set<std::int32_t> done;
        for (const PointRef& p : t.points) {
            if (done.insert(p.position).second && !in_host(s, ObjectKind::point, c.at(p.position))) {
                if (auto b = allocate()) {
                    t.objects.push_back({.kind = ObjectKind::point, .position = p.position, .payload = std::move(*b)});
                }
            }
        }
        s.commit(std::move(t));
        talks[talk] = std::move(tokens);
    }

    void lookup() {
        if (talks.empty()) {
            return;
        }
        auto it = talks.begin();
        std::advance(it, uniform(0, static_cast<std::int32_t>(talks.size()) - 1));
        const std::vector<std::int32_t>& tokens = it->second;
        const auto n = static_cast<std::size_t>(uniform(1, static_cast<std::int32_t>(tokens.size())));
        const Chain c(test_ns(), std::span(tokens).first(n));
        const int how = uniform(0, 2);
        if (how == 0) {
            s.lookup(c, dry());
        } else if (how == 1 || holds.size() >= 3) {
            s.lookup(c, {.hold = false});
        } else if (Match m = s.lookup(c); !m.hold.empty()) {
            holds.push_back(std::move(m.hold));
        }
    }

    Ttl explicit_ttl_draw() {
        return chance(0.7) ? Ttl{.mode = Ttl::fixed, .seconds = log_uniform(60, 5 * day)} : Ttl{.mode = Ttl::never};
    }

    void step() {
        const int op = uniform(0, 99);
        if (op < 20) {
            commit();
        } else if (op < 55) {
            lookup();
        } else if (op < 65) {
            if (!holds.empty()) {
                holds.erase(holds.begin() + uniform(0, static_cast<std::int32_t>(holds.size()) - 1));
            }
        } else if (op < 69) {
            s.remove("n" + std::to_string(uniform(0, 4)));
        } else if (op < 74) {
            s.set_ttl("n" + std::to_string(uniform(0, 4)), explicit_ttl_draw());
        } else if (op < 78) {
            const std::string from = "n" + std::to_string(uniform(0, 4)), to = "n" + std::to_string(uniform(0, 4));
            const Ttl ttl = chance(0.5) ? Ttl{} : explicit_ttl_draw();
            if (s.fork(to, from, ttl) == Status::ok && talks.contains(from)) {
                talks[to] = talks[from];
            }
        } else {
            clock.t += log_uniform(1, 4 * day);
        }
        limit();
    }
};

}  // namespace

TEST_SUITE("properties") {
    TEST_CASE("properties: the host limit, the eviction order and the never-evicted objects over random workloads") {
        std::array<std::int64_t, 5> by_rank{};
        for (int seed = 1; seed <= seeds; ++seed) {
            CAPTURE(seed);
            Run run(static_cast<std::uint64_t>(seed));
            for (int i = 0; i < ops; ++i) {
                run.step();
            }
            const Stats st = run.s.stats();
            for (std::size_t r = 0; r < st.evictions_by_rank.size() && r < by_rank.size(); ++r) {
                by_rank[r] += st.evictions_by_rank[r];
            }
            MESSAGE(
                "seed " << seed << ": capacity " << run.capacity / bytes << ", filled " << run.allocated / run.capacity
                        << "x, " << run.checked << " allocates, " << st.evictions << " evictions");
            CHECK(run.allocated >= 3 * run.capacity);
        }
        // The workloads reach every rank an allocate can evict (an expired object is swept first).
        for (int r = unreferenced; r <= explicit_ttl; ++r) {
            CAPTURE(r);
            CHECK(by_rank[static_cast<std::size_t>(r)] > 0);
        }
    }

}  // TEST_SUITE
