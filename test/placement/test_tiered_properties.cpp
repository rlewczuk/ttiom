// SPDX-License-Identifier: Apache-2.0

// tiered's four properties (POLICY-TIERED/PROPERTIES spec.md § Property tests) through sweep::replay on seeded
// synthetic traces at capped budgets, gates on: unique Host copies are protected (P1), chunk steps never admit or
// evict (P2), every class keeps its reserve floor (P3), and the run's recorded trace replays with the same Decisions
// (P4). The checks keep their own bookkeeping in the terms of docs/architecture.md § 10.2, tiered (rules 2, 5, 6, 7),
// outside the code under test. Traces and profiles live in memory (memfd), so the suite writes nothing.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "placement_test.hpp"
#include "sweep.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/tiered_policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;
namespace sw = ttiom::placement::sweep;

namespace {

constexpr std::uint16_t kLayers = 8, kExperts = 64, kPicks = 6;
constexpr std::size_t kRecords = std::size_t{kLayers} * kExperts;
constexpr std::uint32_t kTicks = 2000, kSeeds = 5, kSessions = 4, kFloor = 2;
constexpr std::uint64_t kCodedRecord = 18'800'640;  // docs/architecture.md § 5.1; MXFP4's Host record too
// docs/formats.md § Host Pack: the IQ2_XS record sizes, 4 KiB-rounded; class by layer mod 7.
constexpr std::array<std::uint64_t, 7> kIq2xs = {
    9'125'888, 9'494'528, 9'863'168, 10'231'808, 10'600'448, 10'969'088, 11'337'728};

// splitmix64 with integer draws only, so a seed gives the same trace under any standard library.
struct Rng {
    std::uint64_t s;
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::uint32_t below(std::uint64_t n) { return static_cast<std::uint32_t>(next() % n); }
};

std::uint64_t zipf_weight(std::size_t rank) { return 1'000'000 / (rank + 1); }

// A seeded trace of kSessions Sessions, each looping over requests: a prompt of 64-512 rows in 128-row chunks (a
// remainder of <= 32 rows goes in a step of <= 32 rows), then 20-200 decode tokens, then 0-39 idle steps. A step is
// the union of one prompt's chunk (if any) and every decoding Session's row, so the trace has prompt-only chunk steps
// (no tick), chunk steps with decode rows (chunk-only ticks), <= 32-row steps with a prompt's tail, and 1-4-row decode
// steps. Picks: Zipf over a per-layer permutation, a quarter of them shifted by a per-Session offset, and the
// permutation drifting every 200 ticks. Writes kTicks ticks; returns the Usage Profile's counts, the undrifted Zipf.
std::vector<std::uint64_t> write_trace(std::uint64_t seed, const fs::path& path) {
    Rng rng{seed};
    std::vector<std::uint64_t> cum(kExperts);
    std::uint64_t total = 0;
    for (std::size_t r = 0; r < kExperts; ++r) {
        total += zipf_weight(r);
        cum[r] = total;
    }
    std::vector<std::vector<Expert>> perm(kLayers, std::vector<Expert>(kExperts));
    std::vector<std::uint64_t> counts(kRecords);
    for (std::uint16_t l = 0; l < kLayers; ++l) {
        std::iota(perm[l].begin(), perm[l].end(), Expert{0});
        for (std::size_t i = kExperts - 1; i > 0; --i) {
            std::swap(perm[l][i], perm[l][rng.below(i + 1)]);
        }
        for (std::size_t r = 0; r < kExperts; ++r) {
            counts[std::size_t{l} * kExperts + static_cast<std::size_t>(perm[l][r])] = zipf_weight(r);
        }
    }
    Config c;
    c.trace = path;
    c.policy = "tiered";
    const auto now = std::make_shared<std::uint64_t>(0);
    auto rec =
        open_trace(c, {kLayers, kExperts, kPicks}, TraceClock{[] { return std::uint64_t{0}; }, [now] { return *now; }});
    REQUIRE(rec);

    struct Session {
        std::uint32_t request = 0, prompt = 0, decode = 0, idle = 0;
        std::uint64_t pos = 0;
    };
    std::array<Session, kSessions> sessions{};
    std::uint32_t next_request = 1;
    const auto start = [&](Session& s) {
        s.request = next_request++;
        s.prompt = 64 + rng.below(449);
        s.decode = 20 + rng.below(181);
        s.pos = 0;
    };
    for (Session& s : sessions) {
        start(s);
        s.idle = rng.below(4);
    }
    struct Row {
        std::size_t s;
        Phase phase;
    };
    std::vector<Row> rows;
    std::vector<std::uint32_t> req;
    std::vector<std::uint64_t> pos;
    std::vector<Phase> phases;
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::uint32_t ticks = 0;
    while (ticks < kTicks) {
        std::vector<std::size_t> prompting, decoding;
        for (std::size_t i = 0; i < kSessions; ++i) {
            if (sessions[i].idle == 0) {
                (sessions[i].prompt > 0 ? prompting : decoding).push_back(i);
            }
        }
        rows.clear();
        std::uint32_t chunk = 0;
        std::size_t p = 0;
        if (!prompting.empty() && (decoding.empty() || rng.below(3) == 0)) {
            p = prompting[rng.below(prompting.size())];
            const std::uint32_t left = sessions[p].prompt;
            chunk = left > 32 ? std::min<std::uint32_t>(128, left)
                              : std::min<std::uint32_t>(left, 32 - static_cast<std::uint32_t>(decoding.size()));
            rows.insert(rows.end(), chunk, Row{p, Phase::prefill});
        }
        for (const std::size_t d : decoding) {
            rows.push_back({d, Phase::decode});
        }
        for (Session& s : sessions) {
            s.idle -= s.idle > 0 ? 1 : 0;
        }
        if (rows.empty()) {
            continue;
        }
        const auto n = static_cast<std::uint32_t>(rows.size());
        req.clear();
        pos.clear();
        phases.clear();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const Session& s = sessions[rows[i].s];
            req.push_back(s.request);
            pos.push_back(rows[i].phase == Phase::prefill ? s.pos + i : s.pos);
            phases.push_back(rows[i].phase);
        }
        weights.assign(std::size_t{n} * kPicks, 1.0f / kPicks);
        for (std::uint16_t l = 0; l < kLayers; ++l) {
            experts.clear();
            for (const Row& row : rows) {
                const std::size_t first = experts.size();
                while (experts.size() < first + kPicks) {
                    std::size_t r = static_cast<std::size_t>(
                        std::upper_bound(cum.begin(), cum.end(), rng.next() % total) - cum.begin());
                    if (rng.below(4) == 0) {
                        r = (r + 9 * (row.s + 1)) % kExperts;  // the Session's bias
                    }
                    const Expert e = perm[l][r];
                    if (std::find(experts.begin() + static_cast<std::ptrdiff_t>(first), experts.end(), e) ==
                        experts.end()) {
                        experts.push_back(e);
                    }
                }
            }
            LayerStep v{req[0], phases[0], pos[0], n, l, experts, weights, {}};
            v.sessions = req;
            v.positions = pos;
            v.phases = phases;
            rec->step(v, {0.0f, 0.0f, 1.0f});
        }
        if (chunk > 0) {
            sessions[p].prompt -= chunk;
            sessions[p].pos += chunk;
        }
        for (const std::size_t d : decoding) {
            Session& s = sessions[d];
            ++s.pos;
            if (--s.decode == 0) {
                start(s);
                s.idle = rng.below(40);
            }
        }
        *now += 10'000'000;
        if (!decoding.empty()) {
            rec->tick({Phase::decode, n, {}, {}}, Decisions{}, sessions[decoding[0]].request);
            if (++ticks % 200 == 0) {  // the drift
                for (std::uint16_t l = 0; l < kLayers; ++l) {
                    for (int i = 0; i < 6; ++i) {
                        std::swap(perm[l][rng.below(16)], perm[l][16 + rng.below(kExperts - 16)]);
                    }
                }
            }
        }
    }
    return counts;
}

UsageProfile profile_of(const std::vector<std::uint64_t>& counts, const MemFile& file) {
    ProfileFile p;
    p.layers = kLayers;
    p.experts = kExperts;
    p.k = kPicks;
    p.counts = counts;
    write_file(file.path(), p.bytes());
    return UsageProfile::load(
        {.shipped = file.path(), .learned = file.path().string() + ".learned", .shipped_only = true});
}

// About 8 Hot slots per layer at the real slot bytes; a Host budget of about half the records above the floors:
// IQ2_XS with its seven record sizes (seven classes), MXFP4 with one, copies_feed_promotions.
Budgets budgets_of(bool mxfp4, const UsageProfile& profile) {
    const std::vector<std::uint64_t> slots(kLayers, kCodedRecord);  // table_5_1()'s first 8
    Budgets b{
        .layers = kLayers,
        .experts = kExperts,
        .picks = kPicks,
        .cards = {{sw::cache_bytes_for_total(8 * kLayers, slots, profile), slots}}};
    std::vector<std::uint64_t> records(kRecords);
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < kRecords; ++i) {
        records[i] = mxfp4 ? kCodedRecord : kIq2xs[(i / kExperts) % kIq2xs.size()];
        sum += records[i];
    }
    std::vector<std::uint64_t> sizes = records;
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    const std::uint64_t floors = kFloor * std::accumulate(sizes.begin(), sizes.end(), std::uint64_t{0});
    b.host = host_classes(sum / 2 + floors, records, kFloor, profile);
    b.host.copies_feed_promotions = mxfp4;
    return b;
}

// decision 3 of plan.md: reserve_max 0.25, so the small classes' targets can rise above the floor.
Config property_config() { return parse_config({{"policy", "tiered"}, {"tiered", {{"reserve_max", 0.25}}}}); }

std::size_t index_of(const ExpertRef& r) {
    return std::size_t{r.layer} * kExperts + static_cast<std::size_t>(r.expert);
}

// Forwards every call to a TieredPolicy and keeps what it saw and decided.
class Watch final : public Policy {
public:
    struct Seen {
        std::vector<Result> results;
        std::vector<ExpertRef> transients;
        Decisions decisions;
        std::vector<float> heat;            // heat() after the tick
        std::vector<std::uint32_t> picked;  // records picked in steps of <= 32 rows since the last tick
        bool small = false;                 // such a step since the last tick: not chunk-only
    };
    explicit Watch(TieredPolicy& p) : p_(p) {}
    std::string_view name() const override { return p_.name(); }
    Placement initial(const Budgets& b, const UsageProfile& profile) override {
        Placement out = p_.initial(b, profile);
        loads = out.cards.at(0).loads;
        host_loads = out.host_loads;
        seen.clear();
        picked_.assign(kRecords, 0);
        next_ = {};
        return out;
    }
    void observe(const LayerStep& s) override {
        p_.observe(s);
        if (s.tokens > 32) {
            return;
        }
        next_.small = true;
        for (const Expert e : s.experts) {
            const std::size_t r = std::size_t{s.layer} * kExperts + static_cast<std::size_t>(e);
            if (e >= 0 && picked_[r] == 0) {
                picked_[r] = 1;
                next_.picked.push_back(static_cast<std::uint32_t>(r));
            }
        }
    }
    Decisions tick(const Tick& t) override {
        Decisions d = p_.tick(t);
        next_.results.assign(t.results.begin(), t.results.end());
        next_.transients.assign(t.transients.begin(), t.transients.end());
        next_.decisions = d;
        const std::span<const float> h = p_.heat();
        next_.heat.assign(h.begin(), h.end());
        for (const std::uint32_t r : next_.picked) {
            picked_[r] = 0;
        }
        seen.push_back(std::move(next_));
        next_ = {};
        return d;
    }
    std::span<const float> heat() const override { return p_.heat(); }

    std::vector<Promotion> loads;
    std::vector<Prefetch> host_loads;
    std::vector<Seen> seen;

private:
    TieredPolicy& p_;
    std::vector<std::uint8_t> picked_;
    Seen next_;
};

// The test's own bookkeeping (docs/architecture.md § 10.2, tiered, rules 2, 5, 6, 7), advanced tick by tick: begin()
// takes a tick's Results, transients and tail lists; end() its Host decisions and Promotions.
class Book {
public:
    enum State : std::uint8_t { none, loading, resident };
    Book(const Budgets& b, const TieredConfig& c, const Watch& w) : budgets_(b), config_(c) {
        state.assign(kRecords, none);
        hot.assign(kRecords, 0);
        tail.assign(kRecords, 0);
        resident_n.assign(b.host.classes.size(), 0);
        loading_n.assign(b.host.classes.size(), 0);
        ema_.assign(b.host.classes.size(), 0.0);
        target.assign(b.host.classes.size(), 0);
        for (const Promotion& p : w.loads) {
            swaps_[p.id] = p;
        }
        for (const Prefetch& p : w.host_loads) {
            load(p);
        }
    }
    std::uint8_t class_of(std::size_t r) const { return budgets_.host.record_class[r]; }
    const HostClass& host_class(std::size_t c) const { return budgets_.host.classes[c]; }
    bool feed() const { return budgets_.host.copies_feed_promotions; }

    void begin(const Watch::Seen& s) {
        for (const Result& r : s.results) {
            const bool done = r.status == Result::Status::done;
            if (r.id >= kFirstPrefetchId) {
                const std::uint32_t rec = loads_.at(r.id);
                loads_.erase(r.id);
                --loading_n[class_of(rec)];
                set(rec, done ? resident : none);
                continue;
            }
            const Promotion p = swaps_.at(r.id);
            swaps_.erase(r.id);
            inflight.erase(r.id);
            if (done) {
                hot[index_of({p.layer, p.expert})] = 1;
                if (p.replaces >= 0) {
                    hot[index_of({p.layer, p.replaces})] = 0;
                }
            }
        }
        std::vector<std::uint32_t> used(ema_.size(), 0);
        for (const ExpertRef& t : s.transients) {
            ++used[class_of(index_of(t))];
        }
        for (std::size_t c = 0; c < ema_.size(); ++c) {  // rule 6
            ema_[c] = 0.5 * ema_[c] + 0.5 * used[c];
            const auto slots = static_cast<double>(host_class(c).slots);
            const auto floor = static_cast<std::int64_t>(host_class(c).reserve_floor);
            const auto hi = std::max(floor, static_cast<std::int64_t>(std::floor(config_.reserve_max * slots)));
            target[c] = std::clamp(static_cast<std::int64_t>(std::ceil(config_.reserve_gain * ema_[c])), floor, hi);
        }
        for (const ExpertRef& r : s.decisions.tail_set) {
            tail[index_of(r)] = 1;
        }
        for (const ExpertRef& r : s.decisions.tail_clear) {
            tail[index_of(r)] = 0;
        }
    }
    // Rule 5's free count of class c after the tick's Host decisions: slots - resident - loading - pinned, pinned
    // (copies_feed_promotions) the in-flight swaps' candidates that are not resident.
    std::int64_t free_after(std::size_t c, const Decisions& d) const {
        std::int64_t res = resident_n[c], ld = loading_n[c], pinned = 0;
        std::unordered_set<std::size_t> admitted;
        for (const ExpertRef& r : d.admit) {
            res += class_of(index_of(r)) == c ? 1 : 0;
            admitted.insert(index_of(r));
        }
        for (const ExpertRef& r : d.host_evict) {
            res -= class_of(index_of(r)) == c ? 1 : 0;
        }
        for (const Prefetch& p : d.prefetch) {
            ld += class_of(index_of({p.layer, p.expert})) == c ? 1 : 0;
        }
        if (feed()) {
            for (const auto& [id, rec] : inflight) {
                const bool res_after = admitted.contains(rec) || state[rec] == resident;
                pinned += class_of(rec) == c && !res_after ? 1 : 0;
            }
        }
        return std::int64_t{host_class(c).slots} - res - ld - pinned;
    }
    bool candidate(std::size_t rec) const {
        return std::any_of(inflight.begin(), inflight.end(), [&](const auto& f) { return f.second == rec; });
    }
    void end(const Watch::Seen& s) {
        const Decisions& d = s.decisions;
        for (const ExpertRef& r : d.admit) {
            set(index_of(r), resident);
        }
        for (const ExpertRef& r : d.host_evict) {
            set(index_of(r), none);
        }
        for (const Prefetch& p : d.prefetch) {
            load(p);
        }
        for (const Promotion& p : d.promote) {
            swaps_[p.id] = p;
            inflight[p.id] = index_of({p.layer, p.expert});
        }
    }

    std::vector<std::uint8_t> state, hot, tail;  // per record: the mirror, Hot after the Results, the tail set
    std::vector<std::int64_t> resident_n, loading_n, target;  // per class
    std::unordered_map<std::uint32_t, std::size_t> inflight;  // swaps decided at earlier ticks: id -> candidate

private:
    void set(std::size_t rec, State to) {
        resident_n[class_of(rec)] += (to == resident ? 1 : 0) - (state[rec] == resident ? 1 : 0);
        state[rec] = to;
    }
    void load(const Prefetch& p) {
        const std::size_t rec = index_of({p.layer, p.expert});
        loads_[p.id] = static_cast<std::uint32_t>(rec);
        set(rec, loading);
        ++loading_n[class_of(rec)];
    }
    const Budgets& budgets_;
    TieredConfig config_;
    std::unordered_map<std::uint32_t, std::uint32_t> loads_;  // Prefetch id -> record, until its Result
    std::unordered_map<std::uint32_t, Promotion> swaps_;      // Promotion id -> Promotion, until its Result
    std::vector<double> ema_;
};

// Reports a broken property once per (property, tick), at most 20 times a run.
struct Report {
    std::uint64_t seed;
    std::uint32_t tick = 0;
    int failures = 0;
    void expect(bool ok, const char* property, const std::string& what) {
        if (ok || ++failures > 20) {
            return;
        }
        FAIL_CHECK(std::string(property) << " at seed " << seed << " tick " << tick << ": " << what);
    }
};

std::string ref_text(std::size_t r) {
    return "(" + std::to_string(r / kExperts) + ", " + std::to_string(r % kExperts) + ")";
}

bool colder(std::span<const float> heat, std::size_t a, std::size_t b) {
    return heat[a] != heat[b] ? heat[a] < heat[b] : a < b;
}

// P1: a unique Host copy u (resident, not Hot) leaves only (a) after every non-tail duplicate of its class, (b) after
// every colder evictable unique of its class, (c) with no room left in the class above its target, and (d) as a
// reserve eviction or for a hotter admission or tail prefetch passing its rule (plan.md decision 2). (d) per class:
// the reserve may evict at most the class's shortfall before the tick's decisions, max(0, target - free) (an
// admission keeps free >= min(free, target): case 1 needs a slot above the target, cases 2 and 3 evict one for one);
// every further unique eviction must be matched one for one by an admission t of the class with heat_t >
// host_margin · heat_u + host_bonus (rule 3) or a prefetch with heat_t > margin · heat_u + bonus (strata's). The
// reserve's share is taken from the hottest evicted uniques, which leaves the matching its best chance.
struct P1Counts {
    std::uint64_t uniques = 0, by_admission = 0, by_prefetch = 0;  // unique evictions; those matched by a rule
};
P1Counts p1_unique_copies(const Book& book, const Watch::Seen& s, const Config& c, Report& rep) {
    const Decisions& d = s.decisions;
    std::unordered_set<std::size_t> evicted;
    for (const ExpertRef& r : d.host_evict) {
        evicted.insert(index_of(r));
    }
    P1Counts n;
    std::vector<std::vector<std::size_t>> uniques(book.resident_n.size());  // per class: its evicted uniques
    for (const ExpertRef& ref : d.host_evict) {
        const std::size_t u = index_of(ref);
        if (book.state[u] != Book::resident || book.hot[u] != 0) {
            continue;
        }
        ++n.uniques;
        const std::uint8_t cls = book.class_of(u);
        uniques[cls].push_back(u);
        for (std::size_t x = 0; x < kRecords; ++x) {
            if (book.class_of(x) != cls || book.state[x] != Book::resident || book.tail[x] != 0 ||
                evicted.contains(x)) {
                continue;
            }
            if (book.hot[x] != 0) {
                rep.expect(false, "P1a", "unique " + ref_text(u) + " evicted, duplicate " + ref_text(x) + " kept");
            } else if (colder(s.heat, x, u) && !(book.feed() && book.candidate(x))) {
                rep.expect(false, "P1b", "unique " + ref_text(u) + " evicted, colder " + ref_text(x) + " kept");
            }
        }
        const std::int64_t free = book.free_after(cls, d);
        rep.expect(
            free <= book.target[cls],
            "P1c",
            "unique " + ref_text(u) + " evicted with " + std::to_string(free) + " free above target " +
                std::to_string(book.target[cls]));
    }
    for (std::size_t cls = 0; cls < uniques.size(); ++cls) {
        std::vector<std::size_t>& us = uniques[cls];
        if (us.empty()) {
            continue;
        }
        // The hottest first; the reserve's share is the first `reserve` of them.
        std::sort(us.begin(), us.end(), [&](std::size_t a, std::size_t b) { return colder(s.heat, b, a); });
        const std::int64_t before = book.free_after(cls, Decisions{});
        const auto reserve = static_cast<std::size_t>(std::min<std::int64_t>(
            static_cast<std::int64_t>(us.size()), std::max<std::int64_t>(0, book.target[cls] - before)));
        // A matcher covers u iff heat_u < (heat_t - bonus) / margin; hottest u to the largest bound (nested sets).
        struct Matcher {
            double bound;
            float heat, margin, bonus;  // the rule, evaluated as tiered does: heat > margin · heat_u + bonus
            bool prefetch;
        };
        std::vector<Matcher> ms;
        for (const ExpertRef& r : d.admit) {
            const std::size_t t = index_of(r);
            if (book.class_of(t) == cls) {
                const float h = s.heat[t], m = c.tiered.host_margin, b = c.tiered.host_bonus;
                ms.push_back({(double{h} - b) / m, h, m, b, false});
            }
        }
        for (const Prefetch& p : d.prefetch) {
            const std::size_t t = index_of({p.layer, p.expert});
            if (book.class_of(t) == cls) {
                const float h = s.heat[t], m = c.strata.margin, b = c.strata.bonus;
                ms.push_back({(double{h} - b) / m, h, m, b, true});
            }
        }
        std::sort(ms.begin(), ms.end(), [](const Matcher& a, const Matcher& b) { return a.bound > b.bound; });
        for (std::size_t i = reserve; i < us.size(); ++i) {
            const std::size_t u = us[i];
            const std::size_t j = i - reserve;
            const bool ok = j < ms.size() && ms[j].heat > ms[j].margin * s.heat[u] + ms[j].bonus;
            rep.expect(
                ok,
                "P1d",
                "unique " + ref_text(u) + " evicted beyond the reserve's " + std::to_string(reserve) +
                    " for nothing that passes its rule");
            if (ok) {
                ++(ms[j].prefetch ? n.by_prefetch : n.by_admission);
            }
        }
    }
    return n;
}

// P2: admit holds only records picked by a step of <= 32 rows since the last tick; a chunk-only tick admits and
// evicts nothing. Returns the chunk-only ticks with transients.
std::uint64_t p2_chunk_steps(const Watch::Seen& s, Report& rep) {
    for (const ExpertRef& r : s.decisions.admit) {
        rep.expect(
            std::find(s.picked.begin(), s.picked.end(), index_of(r)) != s.picked.end(),
            "P2",
            "admitted " + ref_text(index_of(r)) + ", picked by chunk steps only");
    }
    if (s.small) {
        return 0;
    }
    rep.expect(s.decisions.admit.empty() && s.decisions.host_evict.empty(), "P2", "a chunk-only tick admits or evicts");
    return s.transients.empty() ? 0 : 1;
}

// P3: every class keeps free + lingering >= its floor after the tick (HostEmu's counts). Returns the class-ticks
// whose Host evictions restored the target: free + lingering >= target, but < target without them.
std::uint64_t p3_reserve(const Book& book, const Watch::Seen& s, const sw::TickLog& log, Report& rep) {
    std::uint64_t n = 0;
    for (std::size_t c = 0; c < log.free.size(); ++c) {
        const std::int64_t room = std::int64_t{log.free[c]} + log.lingering[c];
        rep.expect(
            room >= book.host_class(c).reserve_floor,
            "P3",
            "class " + std::to_string(c) + " at " + std::to_string(room) + " free and lingering slots");
        const auto evicted = static_cast<std::int64_t>(
            std::count_if(s.decisions.host_evict.begin(), s.decisions.host_evict.end(), [&](const ExpertRef& r) {
                return book.class_of(index_of(r)) == c;
            }));
        n += room >= book.target[c] && room - evicted < book.target[c] ? 1 : 0;
    }
    return n;
}

struct Exercised {
    std::uint64_t ticks = 0, unique_evictions = 0, chunk_only = 0, restores = 0, admissions = 0;
    std::uint64_t by_admission = 0, by_prefetch = 0;  // P1d: unique evictions beyond the reserve, matched by a rule
    std::uint64_t replay_admissions = 0, replay_evictions = 0;
};

// One form over kSeeds seeds: the emulated run with P1-P3 after every tick, then P4 on its recorded trace.
Exercised run_form(bool mxfp4) {
    Exercised ex;
    const Config c = property_config();
    for (std::uint64_t seed = 1; seed <= kSeeds; ++seed) {
        CAPTURE(seed);
        const MemFile source("source"), recorded("recorded"), profile_file("profile");
        const UsageProfile profile = profile_of(write_trace(seed, source.path()), profile_file);
        const Budgets budgets = budgets_of(mxfp4, profile);
        REQUIRE(budgets.host.classes.size() == (mxfp4 ? 1u : 7u));
        TieredPolicy policy(c.strata, c.tiered);
        Watch watch(policy);
        sw::Options o;
        o.keep_detail = true;
        o.record = recorded.path();
        o.heat_scale = c.strata.heat_scale;
        const sw::Metrics m = sw::replay(sw::load_trace(source.path()), profile, budgets, watch, o);
        REQUIRE(policy.gates());
        REQUIRE(m.ticks >= kTicks);
        REQUIRE(watch.seen.size() == m.ticks);
        REQUIRE(m.tick_log.size() == m.ticks);
        Book book(budgets, c.tiered, watch);
        Report rep{seed};
        for (std::uint32_t t = 0; t < m.ticks; ++t) {
            rep.tick = t + 1;
            const Watch::Seen& s = watch.seen[t];
            book.begin(s);
            const P1Counts p1 = p1_unique_copies(book, s, c, rep);
            ex.unique_evictions += p1.uniques;
            ex.by_admission += p1.by_admission;
            ex.by_prefetch += p1.by_prefetch;
            ex.chunk_only += p2_chunk_steps(s, rep);
            ex.restores += p3_reserve(book, s, m.tick_log[t], rep);
            book.end(s);
        }
        ex.ticks += m.ticks;
        ex.admissions += m.admissions;
        // P4: the recorded trace, replayed in recorded mode by a fresh TieredPolicy, decides alike at every tick.
        TieredPolicy fresh(c.strata, c.tiered);
        const sw::Metrics r = sw::replay(
            sw::load_trace(recorded.path()),
            profile,
            budgets,
            fresh,
            {.model = sw::CacheModel::recorded, .heat_scale = c.strata.heat_scale});
        CHECK(r.diverged_tick == 0);
        CHECK(r.ticks == m.ticks);
        CHECK(r.tier_compared == r.picks);
        CHECK(r.tier_mismatches == 0);
        CHECK(r.transients_compared == r.ticks);
        CHECK(r.transients_mismatches == 0);
        ex.replay_admissions += r.admissions;
        ex.replay_evictions += r.host_evictions;
    }
    MESSAGE(
        std::string(mxfp4 ? "MXFP4" : "IQ2_XS")
        << ": " << ex.ticks << " ticks, " << ex.admissions << " admissions, " << ex.unique_evictions
        << " unique evictions (" << ex.by_admission << " matched by an admission, " << ex.by_prefetch
        << " by a prefetch), " << ex.chunk_only << " chunk-only ticks with transients, " << ex.restores
        << " reserve restores; "
        << "recorded replay: " << ex.replay_admissions << " admissions, " << ex.replay_evictions << " Host evictions");
    return ex;
}

void check_exercised(const Exercised& ex) {
    CHECK(ex.unique_evictions >= 1);  // P1
    CHECK(ex.by_admission >= 1);
    CHECK(ex.by_prefetch >= 1);
    CHECK(ex.admissions >= 1);  // P2
    CHECK(ex.chunk_only >= 1);
    CHECK(ex.restores >= 1);           // P3
    CHECK(ex.replay_admissions >= 1);  // P4
    CHECK(ex.replay_evictions >= 1);
}

}  // namespace

TEST_SUITE("properties") {
    TEST_CASE("tiered's properties, IQ2_XS: seven classes, five seeds of 2,000 ticks") {
        check_exercised(run_form(false));
    }

    TEST_CASE("tiered's properties, MXFP4: copies feed Promotions, five seeds of 2,000 ticks") {
        check_exercised(run_form(true));
    }
}
