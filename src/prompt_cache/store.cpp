// SPDX-License-Identifier: Apache-2.0

#include "ttiom/prompt_cache/store.hpp"

#include "prompt_cache/key_detail.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace ttiom::prompt_cache {

namespace {

constexpr std::uint64_t page_bytes = 4096;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double referenced = std::numeric_limits<double>::quiet_NaN();
constexpr Tiers host_bit = tier_bit(Tier::host);

struct RecKey {
    ObjectKind kind;
    Key key;
    bool operator==(const RecKey&) const = default;
};

struct RecKeyHash {
    std::size_t operator()(const RecKey& k) const noexcept {
        return KeyHash{}(k.key) ^ static_cast<std::size_t>(k.kind == ObjectKind::point ? 0x5bd1e995u : 0u);
    }
};

// One stored object, in any Tiers; tiers == 0 with the record present: a lower Tier's write is queued.
struct Record {
    ObjectKind kind = ObjectKind::block;
    Key key;
    std::int32_t position = 0;
    std::uint64_t bytes = 0;
    Tiers tiers = 0;  // host_bit set exactly when host is
    Payload host;
    std::vector<std::int32_t> ids;  // Block: [p − B, p); point: [⌊R/B⌋·B, R)
    bool has_ids = false;           // false: from insert_lower, before attach
    double last_used = 0, unreferenced_since = referenced;
    int pins = 0;
    std::uint64_t serial = 0;  // unique per record, so a Hold unpins only what it pinned
    bool anchored = false;     // a point listed under its boundary key
    Key boundary;              // a point's at(⌊R/B⌋·B)
};

// An Entry with the keys it names, parallel to its Blocks and points.
struct EntryState : Entry {
    std::vector<Key> block_keys;                // block_keys[i] = at((i + 1)·B), (i + 1)·B ≤ kv_tokens
    std::vector<Key> point_keys, point_bounds;  // per points[j]: at(R), at(⌊R/B⌋·B)
    double expires_at = inf;

    void erase_point(std::size_t j) {
        const auto at = static_cast<std::ptrdiff_t>(j);
        points.erase(points.begin() + at);
        point_keys.erase(point_keys.begin() + at);
        point_bounds.erase(point_bounds.begin() + at);
    }
};

// At most 256 code points (protocol's str(1–256)): UTF-8 lead bytes counted, continuation bytes skipped.
bool named_id(std::string_view id) {
    const auto points = std::count_if(id.begin(), id.end(), [](char c) { return (c & 0xC0) != 0x80; });
    return !id.empty() && points <= 256 && id.front() != '~';
}

double system_now() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

ObjectRef ref_of(const Record& r) {
    return {.kind = r.kind, .key = r.key, .position = r.position, .bytes = r.bytes, .tiers = r.tiers, .host = r.host};
}

}  // namespace

namespace detail {

struct State {
    Key ns;
    Config cfg;
    std::unique_ptr<Policy> policy;
    TierHooks* hooks = nullptr;
    std::shared_ptr<PoolCounter> pool = std::make_shared<PoolCounter>();
    std::uint64_t capacity = 0;

    mutable std::mutex mu;
    std::condition_variable cv;
    bool stop = false;

    std::unordered_map<RecKey, Record, RecKeyHash> records;
    std::unordered_multimap<Key, Key, KeyHash> bounds;              // boundary key → anchored point keys
    std::unordered_map<RecKey, std::vector<Ref>, RecKeyHash> refs;  // by name, whether or not stored
    std::map<std::string, std::unique_ptr<EntryState>, std::less<>> entries;
    std::uint64_t next_serial = 1;

    std::uint64_t evicted_bytes = 0;
    std::int64_t lookups = 0, hits = 0, matched_tokens = 0, cached_tokens = 0, stored_tokens = 0, evictions = 0;
    std::vector<std::int64_t> evictions_by_rank;

    double now() const { return cfg.now ? cfg.now() : system_now(); }
    std::int32_t block() const { return cfg.block_tokens; }

    // ---- references ----

    std::span<const Ref> refs_of(const RecKey& rk) const {
        const auto it = refs.find(rk);
        return it == refs.end() ? std::span<const Ref>{} : std::span<const Ref>(it->second);
    }

    ObjectFacts facts(const Record& r) const {
        return {
            .object = ref_of(r),
            .last_used = r.last_used,
            .unreferenced_since = r.unreferenced_since,
            .refs = refs_of({r.kind, r.key}),
        };
    }

    void anchor(Record& r, Key boundary) {
        if (r.kind != ObjectKind::point || r.anchored) {
            return;
        }
        r.boundary = boundary;
        r.anchored = true;
        bounds.emplace(boundary, r.key);
    }

    void ref_entry(EntryState& es) {
        const auto add = [&](RecKey rk, const PointRef* p) {
            refs[rk].push_back({.entry = &es, .point = p});
            if (const auto it = records.find(rk); it != records.end()) {
                it->second.unreferenced_since = referenced;
            }
        };
        for (const Key& k : es.block_keys) {
            add({ObjectKind::block, k}, nullptr);
        }
        for (std::size_t j = 0; j < es.points.size(); ++j) {
            const RecKey rk{ObjectKind::point, es.point_keys[j]};
            add(rk, &es.points[j]);
            if (const auto it = records.find(rk); it != records.end()) {
                anchor(it->second, es.point_bounds[j]);
            }
        }
    }

    // Removes every reference of es; an object left with none is unreferenced since t.
    void unref_entry(const EntryState& es, double t) {
        const auto drop = [&](RecKey rk) {
            const auto it = refs.find(rk);
            if (it == refs.end()) {
                return;
            }
            std::erase_if(it->second, [&](const Ref& r) { return r.entry == &es; });
            if (it->second.empty()) {
                refs.erase(it);
                if (const auto rit = records.find(rk); rit != records.end()) {
                    rit->second.unreferenced_since = t;
                }
            }
        };
        for (const Key& k : es.block_keys) {
            drop({ObjectKind::block, k});
        }
        for (const Key& k : es.point_keys) {
            drop({ObjectKind::point, k});
        }
    }

    std::vector<RecKey> named_by(const EntryState& es) const {
        std::vector<RecKey> out;
        for (const Key& k : es.block_keys) {
            out.push_back({ObjectKind::block, k});
        }
        for (const Key& k : es.point_keys) {
            out.push_back({ObjectKind::point, k});
        }
        std::sort(out.begin(), out.end(), [](const RecKey& a, const RecKey& b) {
            return std::tie(a.kind, a.key) < std::tie(b.kind, b.key);
        });
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    // ---- records ----

    // Removes the record from the index (every Tier): a point also leaves its Entries' points.
    void drop_record(const RecKey& rk) {
        const auto it = records.find(rk);
        if (it == records.end()) {
            return;
        }
        const ObjectRef dropped = ref_of(it->second);
        if (it->second.anchored) {
            auto [lo, hi] = bounds.equal_range(it->second.boundary);
            for (auto b = lo; b != hi; ++b) {
                if (b->second == rk.key) {
                    bounds.erase(b);
                    break;
                }
            }
        }
        records.erase(it);
        if (rk.kind == ObjectKind::point) {
            std::vector<EntryState*> owners;
            for (const Ref& r : refs_of(rk)) {
                auto* es = static_cast<EntryState*>(const_cast<Entry*>(r.entry));
                if (std::find(owners.begin(), owners.end(), es) == owners.end()) {
                    owners.push_back(es);
                }
            }
            for (EntryState* es : owners) {
                unref_entry(*es, now());
                for (std::size_t j = es->points.size(); j-- > 0;) {
                    if (es->point_keys[j] == rk.key) {
                        es->erase_point(j);
                    }
                }
                ref_entry(*es);
                if (hooks) {
                    hooks->entry_changed(*es);
                }
            }
        }
        if (hooks) {
            hooks->dropped(dropped);
        }
    }

    // Inserts a committed object; one already in the host Tier keeps its payload (the new Buffer is released).
    // Returns true when a new record was made.
    bool insert_object(
        ObjectKind kind,
        Key key,
        std::int32_t position,
        Buffer&& buf,
        std::span<const std::int32_t> ids,
        Key boundary) {
        const RecKey rk{kind, key};
        const auto it = records.find(rk);
        if (it != records.end()) {
            Record& r = it->second;
            if (!r.host) {
                r.bytes = buf.size();
                r.host = std::make_shared<const Buffer>(std::move(buf));
                r.tiers |= host_bit;
                r.ids.assign(ids.begin(), ids.end());
                r.has_ids = true;
                r.last_used = now();
                anchor(r, boundary);
            }
            return false;
        }
        Record r;
        r.kind = kind;
        r.key = key;
        r.position = position;
        r.bytes = buf.size();
        r.host = std::make_shared<const Buffer>(std::move(buf));
        r.tiers = host_bit;
        r.ids.assign(ids.begin(), ids.end());
        r.has_ids = true;
        r.last_used = now();
        r.unreferenced_since = refs.contains(rk) ? referenced : now();
        r.serial = next_serial++;
        anchor(r, boundary);
        records.emplace(rk, std::move(r));
        return true;
    }

    // ---- lookup ----

    struct Found {
        std::int32_t m = 0;
        std::vector<Record*> blocks;  // Blocks 1..m; null where covered and absent
        Record* point = nullptr;
    };

    static bool ids_match(const Record& r, std::span<const std::int32_t> want) {
        return !r.has_ids || std::equal(r.ids.begin(), r.ids.end(), want.begin(), want.end());
    }

    Found find(const Chain& c, std::int32_t max_position, std::int32_t covered) {
        Found f;
        const std::int32_t B = block(), n = c.size();
        const auto toks = c.tokens();
        for (std::int32_t i = 1; i * B <= n; ++i) {
            const std::int32_t p = i * B;
            const auto it = records.find({ObjectKind::block, c.at(p)});
            const bool present =
                it != records.end() && it->second.tiers != 0 &&
                ids_match(it->second, toks.subspan(static_cast<std::size_t>(p - B), static_cast<std::size_t>(B)));
            if (!present && p > covered) {
                break;
            }
            f.blocks.push_back(present ? &it->second : nullptr);  // a covered Block counts as present
            f.m = i;
        }
        for (std::int32_t k = f.m; k >= 0; --k) {
            const std::int32_t base = k * B;
            auto [lo, hi] = bounds.equal_range(c.at(base));
            for (auto b = lo; b != hi; ++b) {
                const auto it = records.find({ObjectKind::point, b->second});
                if (it == records.end()) {
                    continue;
                }
                Record& r = it->second;
                const std::int32_t R = r.position;
                if (R < 1 || R > max_position || R > n || R / B != k || r.tiers == 0) {
                    continue;
                }
                if (f.point && R <= f.point->position) {
                    continue;
                }
                if (c.at(R) != r.key) {
                    continue;
                }
                if (!ids_match(r, toks.subspan(static_cast<std::size_t>(base), static_cast<std::size_t>(R - base)))) {
                    continue;
                }
                f.point = &r;
            }
            if (f.point) {
                break;
            }
        }
        return f;
    }

    std::int32_t deepest(const Chain& c) {
        const Found f = find(c, c.size(), 0);
        return f.point ? f.point->position : 0;
    }

    // ---- eviction ----

    struct Candidate {
        int rank;
        Record* r;
    };

    std::vector<Candidate> ordered(Tiers tier, bool skip_pinned, double t) {
        std::vector<Candidate> out;
        for (auto& [rk, r] : records) {
            if ((r.tiers & tier) == 0 || (skip_pinned && r.pins > 0)) {
                continue;
            }
            out.push_back({policy->rank(facts(r), t), &r});
        }
        std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
            if (a.rank != b.rank) {
                return a.rank < b.rank;
            }
            if (a.r->last_used != b.r->last_used) {
                return a.r->last_used < b.r->last_used;
            }
            if (a.r->position != b.r->position) {
                return a.r->position > b.r->position;
            }
            if (a.r->kind != b.r->kind) {
                return a.r->kind == ObjectKind::point;
            }
            return a.r->serial < b.r->serial;
        });
        return out;
    }

    void evict_host(Record& r, int rank, double t) {
        const ObjectFacts f = facts(r);
        policy->evicting(f, rank, Tier::host, t);
        const bool queued = hooks && hooks->evicting_host(f, r.host);
        const Payload released = std::move(r.host);  // freed (and uncharged) here unless a Hold or writer keeps it
        r.host.reset();
        r.tiers &= static_cast<Tiers>(~host_bit);
        ++evictions;
        evicted_bytes += r.bytes;
        if (static_cast<std::size_t>(rank) >= evictions_by_rank.size() && rank >= 0) {
            evictions_by_rank.resize(static_cast<std::size_t>(rank) + 1);
        }
        if (rank >= 0) {
            ++evictions_by_rank[static_cast<std::size_t>(rank)];
        }
        if (r.tiers == 0 && !queued) {
            drop_record({r.kind, r.key});
        }
    }

    // Evicts unpinned host payloads in order until need more bytes fit; false when they cannot.
    bool make_room(std::uint64_t need) {
        const auto fits = [&] { return need <= capacity && pool->used.load() <= capacity - need; };
        if (fits()) {
            return true;
        }
        if (need > capacity) {
            return false;  // no eviction makes it fit
        }
        const double t = now();
        for (const Candidate& c : ordered(host_bit, true, t)) {
            evict_host(*c.r, c.rank, t);
            if (fits()) {
                return true;
            }
        }
        return fits();
    }

    // ---- Entries ----

    void remove_entry(EntryState* es, double t, bool drop_sole, std::uint64_t* freed) {
        const std::vector<RecKey> named = named_by(*es);
        unref_entry(*es, t);
        if (drop_sole) {
            for (const RecKey& rk : named) {
                if (refs.contains(rk)) {
                    continue;
                }
                const auto it = records.find(rk);
                if (it == records.end() || it->second.pins > 0) {
                    continue;  // a held one stays, unreferenced since t, for the sweep
                }
                if (freed) {
                    *freed += it->second.bytes * static_cast<std::uint64_t>(std::popcount(it->second.tiers));
                }
                drop_record(rk);
            }
        }
        const std::string id = es->id;
        entries.erase(id);
        if (hooks) {
            hooks->entry_removed(id);
        }
    }

    void sweep() {
        const double t = now();
        std::vector<EntryState*> expired;
        for (auto& [id, es] : entries) {
            if (t >= es->expires_at) {
                expired.push_back(es.get());
            }
        }
        for (EntryState* es : expired) {
            remove_entry(es, es->expires_at, false, nullptr);
        }
        std::vector<RecKey> due;
        for (auto& [rk, r] : records) {
            if (r.pins == 0 && !std::isnan(r.unreferenced_since) && t >= policy->drop_at(facts(r))) {
                due.push_back(rk);
            }
        }
        for (const RecKey& rk : due) {
            drop_record(rk);
        }
    }

    double next_deadline() const {
        double d = inf;
        for (const auto& [id, es] : entries) {
            d = std::min(d, es->expires_at);
        }
        for (const auto& [rk, r] : records) {
            if (r.pins == 0 && !std::isnan(r.unreferenced_since)) {
                d = std::min(d, policy->drop_at(facts(r)));
            }
        }
        return d;
    }

    // info() copies Entry member by member (to leave out the tokens): a new member must be added there too.
    static_assert(sizeof(Entry) == 256, "Entry changed: copy its new members in info(), then update this size");
    EntryInfo info(const EntryState& es, bool with_tokens) const {
        EntryInfo out;
        const Entry& e = es;
        out.entry = {
            .id = e.id,
            .group = e.group,
            .parent = e.parent,
            .tokens = with_tokens ? e.tokens : std::vector<std::int32_t>{},
            .prompt_tokens = e.prompt_tokens,
            .kv_tokens = e.kv_tokens,
            .segments = e.segments,
            .marks = e.marks,
            .ttl = e.ttl,
            .created = e.created,
            .last_used = e.last_used,
            .turns = e.turns,
            .points = e.points};
        out.head_tokens = static_cast<std::int32_t>(e.tokens.size());
        out.expires_at = es.expires_at;
        // Shared: another Entry names it too. The first Ref of another Entry ends the scan, so a listing over many
        // forks of one head stays linear in its objects.
        const auto shared_with = [&](const RecKey& rk) {
            const auto r = refs_of(rk);
            return std::any_of(r.begin(), r.end(), [&](const Ref& x) { return x.entry != &e; });
        };
        const auto count = [&](const RecKey& rk, bool is_block) -> std::pair<Tiers, std::uint64_t> {
            const auto it = records.find(rk);
            if (it == records.end()) {
                return {0, 0};
            }
            const Record& r = it->second;
            const bool shared = shared_with(rk);
            for (std::size_t t = 0; t < 2; ++t) {
                if ((r.tiers & (1u << t)) == 0) {
                    continue;
                }
                TierBytes& tb = out.tiers[t];
                (shared ? tb.shared : tb.exclusive) += r.bytes;
                ++(is_block ? tb.blocks : tb.points);
            }
            return {r.tiers, r.bytes};
        };
        for (const Key& k : es.block_keys) {
            out.block_tiers.push_back(count({ObjectKind::block, k}, true).first);
        }
        for (const Key& k : es.point_keys) {
            out.point_tiers.push_back(count({ObjectKind::point, k}, false));
        }
        return out;
    }

    // Keeps at most group_heads anonymous Entries in the group: the least recently used beyond go.
    void limit_group(const std::string& group, const EntryState* keep) {
        for (;;) {
            std::vector<EntryState*> heads;
            for (auto& [id, es] : entries) {
                if (es->anonymous() && es->group == group) {
                    heads.push_back(es.get());
                }
            }
            if (static_cast<int>(heads.size()) <= cfg.group_heads) {
                return;
            }
            EntryState* lru = nullptr;
            for (EntryState* es : heads) {
                if (es != keep && (!lru || es->last_used < lru->last_used)) {
                    lru = es;
                }
            }
            if (!lru) {
                return;
            }
            remove_entry(lru, now(), false, nullptr);
        }
    }

    std::uint64_t metadata_bytes() const {
        std::uint64_t b = 0;
        for (const auto& [rk, r] : records) {
            b += sizeof(Record) + 32 + r.ids.capacity() * sizeof(std::int32_t);
        }
        for (const auto& [rk, v] : refs) {
            b += 64 + v.capacity() * sizeof(Ref);
        }
        for (const auto& [id, es] : entries) {
            b += sizeof(EntryState) + id.size() + es->tokens.capacity() * sizeof(std::int32_t) +
                 (es->block_keys.capacity() + es->point_keys.capacity() + es->point_bounds.capacity()) * sizeof(Key) +
                 es->points.capacity() * sizeof(PointRef) + es->turns.capacity() * sizeof(TurnRecord) +
                 es->segments.size() * sizeof(Segment) + es->marks.capacity() * sizeof(std::int32_t);
        }
        return b;
    }

    ObjectSummary summary(const Record& r, int rank) const {
        return {
            .object = ref_of(r),
            .last_used = r.last_used,
            .unreferenced_since = r.unreferenced_since,
            .rank = rank,
            .pinned = r.pins > 0,
            .refs = static_cast<std::int32_t>(refs_of({r.kind, r.key}).size()),
        };
    }
};

}  // namespace detail

using detail::State;

// ---- Policy defaults: keep everything, pure LRU ----

bool Policy::stores(std::int32_t) const { return true; }
double Policy::expires_at(const Entry&) const { return inf; }
double Policy::drop_at(const ObjectFacts&) const { return inf; }
int Policy::rank(const ObjectFacts&, double) const { return 0; }
void Policy::evicting(const ObjectFacts&, int, Tier, double) const {}

// ---- Buffer ----

Buffer::Buffer(std::byte* data, std::uint64_t size, std::uint64_t charge, std::shared_ptr<detail::PoolCounter> pool) :
    data_(data), size_(size), charge_(charge), pool_(std::move(pool)) {}

Buffer::Buffer(Buffer&& o) noexcept :
    data_(std::exchange(o.data_, nullptr)),
    size_(std::exchange(o.size_, 0)),
    charge_(std::exchange(o.charge_, 0)),
    pool_(std::move(o.pool_)) {}

Buffer& Buffer::operator=(Buffer&& o) noexcept {
    if (this != &o) {
        release();
        data_ = std::exchange(o.data_, nullptr);
        size_ = std::exchange(o.size_, 0);
        charge_ = std::exchange(o.charge_, 0);
        pool_ = std::move(o.pool_);
    }
    return *this;
}

Buffer::~Buffer() { release(); }

void Buffer::release() noexcept {
    if (data_) {
        std::free(data_);
        data_ = nullptr;
    }
    if (pool_) {
        pool_->used.fetch_sub(charge_);
        pool_.reset();
    }
    size_ = charge_ = 0;
}

// ---- Hold ----

Hold& Hold::operator=(Hold&& o) noexcept {
    if (this != &o) {
        release();
        state_ = std::move(o.state_);
        objects_ = std::move(o.objects_);
        serials_ = std::move(o.serials_);
        ranges_ = std::move(o.ranges_);
        tokens_ = std::move(o.tokens_);
    }
    return *this;
}

Hold::~Hold() { release(); }

void Hold::release() noexcept {
    if (!state_) {
        return;
    }
    {
        const std::lock_guard lock(state_->mu);
        for (std::size_t i = 0; i < objects_.size(); ++i) {
            const auto it = state_->records.find({objects_[i].kind, objects_[i].key});
            if (it != state_->records.end() && it->second.serial == serials_[i]) {
                --it->second.pins;
            }
        }
    }
    state_->cv.notify_all();
    state_.reset();
}

std::span<const std::int32_t> Hold::tokens(std::size_t i) const {
    const auto [b, e] = ranges_.at(i);
    return std::span(tokens_).subspan(static_cast<std::size_t>(b), static_cast<std::size_t>(e - b));
}

// ---- Store ----

namespace {

struct TurnKeys {
    std::vector<Key> blocks;                  // at(iB), iB ≤ kv_tokens
    std::vector<Key> points, point_bounds;    // per Turn::points
    std::vector<Key> objects, object_bounds;  // per Turn::objects
};

TurnKeys keys_for(
    const Chain& c,
    std::int32_t B,
    std::int32_t kv_tokens,
    std::span<const PointRef> points,
    std::span<const NewObject> objects) {
    TurnKeys k;
    for (std::int32_t p = B; p <= kv_tokens; p += B) {
        k.blocks.push_back(c.at(p));
    }
    for (const PointRef& p : points) {
        k.points.push_back(c.at(p.position));
        k.point_bounds.push_back(c.at(p.position / B * B));
    }
    for (const NewObject& o : objects) {
        k.objects.push_back(c.at(o.position));
        k.object_bounds.push_back(c.at(o.position / B * B));
    }
    return k;
}

bool objects_valid(std::span<const NewObject> objects, std::int32_t B, std::int32_t limit) {
    return std::all_of(objects.begin(), objects.end(), [&](const NewObject& o) {
        if (o.kind == ObjectKind::block) {
            return o.position >= B && o.position % B == 0 && o.position <= limit;
        }
        return o.position >= 1 && o.position <= limit;
    });
}

std::span<const std::int32_t> object_ids(const Chain& c, ObjectKind kind, std::int32_t position, std::int32_t B) {
    const std::int32_t begin = kind == ObjectKind::block ? position - B : position / B * B;
    return c.tokens().subspan(static_cast<std::size_t>(begin), static_cast<std::size_t>(position - begin));
}

// Appends points (with their keys) to es, skipping positions it already names.
// Inserts a Turn's (or add_points') objects, tells the hooks of each new one, then of the Entry's change.
void insert_objects(State& st, const Chain& c, std::vector<NewObject>& objects, const TurnKeys& keys, EntryState& es) {
    std::vector<RecKey> fresh;
    for (std::size_t i = 0; i < objects.size(); ++i) {
        NewObject& o = objects[i];
        if (st.insert_object(
                o.kind,
                keys.objects[i],
                o.position,
                std::move(o.payload),
                object_ids(c, o.kind, o.position, st.block()),
                keys.object_bounds[i])) {
            fresh.push_back({o.kind, keys.objects[i]});
        }
    }
    if (st.hooks) {
        for (const RecKey& rk : fresh) {
            const Record& r = st.records.at(rk);
            st.hooks->stored(st.facts(r), r.host);
        }
        st.hooks->entry_changed(es);
    }
}

void add_entry_points(
    EntryState& es,
    std::span<const PointRef> points,
    std::span<const Key> keys,
    std::span<const Key> bounds,
    std::int32_t turn) {
    for (std::size_t j = 0; j < points.size(); ++j) {
        const bool known = std::any_of(
            es.points.begin(), es.points.end(), [&](const PointRef& p) { return p.position == points[j].position; });
        if (known) {
            continue;
        }
        es.points.push_back({.position = points[j].position, .kind = points[j].kind, .turn = turn});
        es.point_keys.push_back(keys[j]);
        es.point_bounds.push_back(bounds[j]);
    }
}

}  // namespace

Store::Store(Key ns, Config cfg, std::unique_ptr<Policy> policy) : state_(std::make_shared<State>()) {
    if (cfg.block_tokens < 1) {
        throw std::invalid_argument("prompt_cache: block_tokens must be positive");
    }
    state_->ns = ns;
    state_->capacity = cfg.host_bytes;
    state_->policy = policy ? std::move(policy) : std::make_unique<Policy>();
    state_->cfg = std::move(cfg);
    if (state_->cfg.sweeper) {
        sweeper_ = std::thread([st = state_.get()] {
            std::unique_lock lock(st->mu);
            while (!st->stop) {
                const double next = st->next_deadline(), t = st->now();
                if (t >= next) {
                    st->sweep();
                    continue;
                }
                st->cv.wait_for(lock, std::chrono::duration<double>(std::min(next - t, 60.0)));
            }
        });
        // Set from here, not inside the thread, so they hold once the Store exists; best effort, silent.
        pthread_setname_np(sweeper_.native_handle(), "pc_sweeper");
        if (!state_->cfg.sweeper_cpus.empty()) {
            cpu_set_t set;
            CPU_ZERO(&set);
            for (const int c : state_->cfg.sweeper_cpus) {
                if (c >= 0 && c < CPU_SETSIZE) {
                    CPU_SET(c, &set);
                }
            }
            pthread_setaffinity_np(sweeper_.native_handle(), sizeof set, &set);
        }
    }
}

Store::~Store() {
    {
        const std::lock_guard lock(state_->mu);
        state_->stop = true;
    }
    state_->cv.notify_all();
    if (sweeper_.joinable()) {
        sweeper_.join();
    }
}

Key Store::ns() const { return state_->ns; }
std::int32_t Store::block_tokens() const { return state_->block(); }

bool Store::stores(std::int32_t prompt_tokens) const {
    const std::lock_guard lock(state_->mu);
    return state_->policy->stores(prompt_tokens);
}

std::optional<Buffer> Store::allocate(std::uint64_t bytes) {
    if (bytes > std::numeric_limits<std::uint64_t>::max() - page_bytes) {
        return std::nullopt;  // its charge would not fit in 64 bits
    }
    const std::uint64_t charge = (std::max<std::uint64_t>(bytes, 1) + page_bytes - 1) / page_bytes * page_bytes;
    {
        const std::lock_guard lock(state_->mu);
        state_->sweep();
        if (!state_->make_room(charge)) {
            return std::nullopt;
        }
        state_->pool->used.fetch_add(charge);  // charged only here, under the lock: used ≤ capacity
    }
    auto* data = static_cast<std::byte*>(std::aligned_alloc(page_bytes, charge));
    if (!data) {
        state_->pool->used.fetch_sub(charge);
        return std::nullopt;
    }
    std::memset(data + bytes, 0, charge - bytes);
    return Buffer(data, bytes, charge, state_->pool);
}

Match Store::lookup(const Chain& c, LookupOptions o) {
    State& st = *state_;
    const std::int32_t max_position = o.max_position < 0 ? c.size() - 1 : std::min(o.max_position, c.size());
    Match m;
    const std::lock_guard lock(st.mu);
    const State::Found f = st.find(c, max_position, o.covered);
    const std::int32_t B = st.block();
    m.blocks = f.m;
    m.cached_tokens = f.point ? f.point->position : 0;
    m.matched_tokens = std::max(f.m * B, m.cached_tokens);
    if (o.touch) {
        const double t = st.now();
        for (Record* r : f.blocks) {
            if (r) {
                r->last_used = t;
            }
        }
        if (f.point) {
            f.point->last_used = t;
        }
        ++st.lookups;
        st.hits += m.cached_tokens > 0;
        st.matched_tokens += m.matched_tokens;
        st.cached_tokens += m.cached_tokens;
    }
    if (o.hold && f.point) {
        Hold& h = m.hold;
        h.state_ = state_;
        const std::int32_t R = f.point->position;
        h.tokens_.assign(c.tokens().begin(), c.tokens().begin() + R);
        const auto add = [&](Record& r, std::int32_t begin) {
            ++r.pins;
            h.objects_.push_back(ref_of(r));
            h.serials_.push_back(r.serial);
            h.ranges_.emplace_back(begin, r.position);
            if (!r.host) {
                m.tier = Tier::ssd;
            }
        };
        for (std::int32_t i = std::max(0, o.covered / B); i < R / B; ++i) {  // covered Blocks are not held
            if (f.blocks[static_cast<std::size_t>(i)]) {
                add(*f.blocks[static_cast<std::size_t>(i)], i * B);
            }
        }
        add(*f.point, R / B * B);
    }
    return m;
}

Committed Store::commit(Turn turn) {
    State& st = *state_;
    const std::int32_t B = st.block();
    if (!turn.chain) {
        throw std::invalid_argument("prompt_cache: a Turn needs its chain");
    }
    const Chain& c = *turn.chain;
    if (!turn.id.empty() && !named_id(turn.id)) {
        throw std::invalid_argument("prompt_cache: malformed Entry id '" + turn.id + "'");
    }
    if (turn.history_end < 0 || turn.history_end > turn.prompt_tokens || turn.prompt_tokens > turn.kv_tokens ||
        turn.kv_tokens > c.size()) {
        throw std::invalid_argument("prompt_cache: a Turn needs history_end ≤ prompt_tokens ≤ kv_tokens ≤ chain");
    }
    for (const PointRef& p : turn.points) {
        if (p.position < 1 || p.position > turn.kv_tokens) {
            throw std::invalid_argument("prompt_cache: a point outside [1, kv_tokens]");
        }
    }
    if (!objects_valid(turn.objects, B, turn.kv_tokens)) {
        throw std::invalid_argument("prompt_cache: an object outside the Turn's KV or a Block off its boundary");
    }
    // Hashing runs before the lock.
    const TurnKeys keys = keys_for(c, B, turn.kv_tokens, turn.points, turn.objects);
    const Key anon_key = turn.id.empty() ? c.at(turn.prompt_tokens) : Key{};

    std::unique_lock lock(st.mu);
    st.sweep();
    if (!st.policy->stores(turn.prompt_tokens)) {
        return {};
    }
    const double t = st.now();
    const std::int32_t before = st.deepest(c);
    const auto prompt = c.tokens().first(static_cast<std::size_t>(turn.prompt_tokens));

    EntryState* es = nullptr;
    if (turn.id.empty()) {
        for (auto& [id, e] : st.entries) {
            if (!e->anonymous() || e->group != turn.group || e->turns.empty()) {
                continue;
            }
            const auto pt = static_cast<std::size_t>(e->turns.back().prompt_tokens);
            if (pt > prompt.size() || !std::equal(e->tokens.begin(), e->tokens.begin() + pt, prompt.begin())) {
                continue;
            }
            if (!es || e->turns.back().prompt_tokens > es->turns.back().prompt_tokens ||
                (e->turns.back().prompt_tokens == es->turns.back().prompt_tokens && e->last_used > es->last_used)) {
                es = e.get();
            }
        }
        if (!es) {
            // A new Entry: its prompt's id, or, when another Entry has it, a fresh one derived from it.
            turn.id = "~" + anon_key.hex();
            for (std::uint32_t n = 1; st.entries.contains(turn.id); ++n) {
                turn.id = "~" + derive_key(anon_key, turn.group, n).hex();
            }
        }
    } else if (const auto it = st.entries.find(turn.id); it != st.entries.end()) {
        es = it->second.get();
    }
    const bool created = es == nullptr;
    std::int32_t lcp = -1, dropped = 0;
    if (created) {
        auto e = std::make_unique<EntryState>();
        e->id = turn.id;
        e->group = turn.group;
        e->parent = turn.parent;
        e->created = t;
        es = e.get();
        st.entries.emplace(turn.id, std::move(e));
    } else {
        const auto mismatch = std::mismatch(es->tokens.begin(), es->tokens.end(), prompt.begin(), prompt.end());
        lcp = static_cast<std::int32_t>(mismatch.first - es->tokens.begin());
        dropped = static_cast<std::int32_t>(es->tokens.size()) - lcp;
        st.unref_entry(*es, t);
        for (std::size_t j = es->points.size(); j-- > 0;) {
            if (es->points[j].position > lcp) {
                es->erase_point(j);
            }
        }
    }
    es->tokens.assign(c.tokens().begin(), c.tokens().end());
    es->prompt_tokens = turn.prompt_tokens;
    es->kv_tokens = turn.kv_tokens;
    es->segments = std::move(turn.segments);
    es->marks = std::move(turn.marks);
    if (turn.ttl.mode != Ttl::inherit) {
        es->ttl = turn.ttl;
    }
    es->last_used = t;
    es->turns.push_back(
        {.prompt_end = turn.history_end,
         .prompt_tokens = turn.prompt_tokens,
         .generation_end = turn.kv_tokens,
         .matched = lcp});
    add_entry_points(*es, turn.points, keys.points, keys.point_bounds, static_cast<std::int32_t>(es->turns.size()) - 1);
    es->block_keys = keys.blocks;
    st.ref_entry(*es);
    es->expires_at = st.policy->expires_at(*es);

    insert_objects(st, c, turn.objects, keys, *es);
    Committed out{
        .id = es->id,
        .dropped_tokens = dropped,
        .stored_tokens = 0,
        .turn = static_cast<std::int32_t>(es->turns.size()) - 1,
        .expires_at = es->expires_at};
    if (created && es->anonymous()) {
        st.limit_group(es->group, es);
    }
    out.stored_tokens = std::max(0, st.deepest(c) - before);
    st.stored_tokens += out.stored_tokens;
    lock.unlock();
    st.cv.notify_all();
    return out;
}

Status Store::add_points(
    std::string_view id, const Chain& c, std::vector<PointRef> points, std::vector<NewObject> objects) {
    State& st = *state_;
    const std::int32_t B = st.block();
    std::int32_t deepest = 0;
    for (const PointRef& p : points) {
        deepest = std::max(deepest, p.position);
    }
    for (const NewObject& o : objects) {
        deepest = std::max(deepest, o.position);
    }
    const bool positions_ok = std::all_of(
                                  points.begin(),
                                  points.end(),
                                  [&](const PointRef& p) { return p.position >= 1 && p.position <= c.size(); }) &&
                              objects_valid(objects, B, c.size());
    if (!positions_ok) {
        return Status::invalid;
    }
    const TurnKeys keys = keys_for(c, B, 0, points, objects);

    std::unique_lock lock(st.mu);
    st.sweep();
    const auto it = st.entries.find(id);
    if (it == st.entries.end()) {
        return Status::not_found;
    }
    EntryState& es = *it->second;
    const auto d = static_cast<std::size_t>(deepest);
    if (d > es.tokens.size() || !std::equal(es.tokens.begin(), es.tokens.begin() + d, c.tokens().begin())) {
        return Status::invalid;
    }
    const double t = st.now();
    st.unref_entry(es, t);
    es.last_used = t;
    add_entry_points(
        es, points, keys.points, keys.point_bounds, std::max(0, static_cast<std::int32_t>(es.turns.size()) - 1));
    st.ref_entry(es);
    es.expires_at = st.policy->expires_at(es);
    insert_objects(st, c, objects, keys, es);
    lock.unlock();
    st.cv.notify_all();
    return Status::ok;
}

Status Store::fork(std::string_view id, std::string_view from, Ttl ttl) {
    State& st = *state_;
    if (!named_id(id)) {
        return Status::invalid;
    }
    std::unique_lock lock(st.mu);
    const auto src = st.entries.find(from);
    if (src == st.entries.end()) {
        return Status::not_found;
    }
    const double t = st.now();
    EntryState& s = *src->second;
    if (id == from) {
        s.ttl = ttl;
        s.expires_at = st.policy->expires_at(s);
        if (st.hooks) {
            st.hooks->entry_changed(s);
        }
    } else {
        auto copy = std::make_unique<EntryState>(s);
        copy->id = std::string(id);
        copy->parent = std::string(from);
        copy->created = copy->last_used = t;
        copy->ttl = ttl;
        // The copy's points name the copy's own PointRefs: ref_entry builds them afresh.
        if (const auto old = st.entries.find(id); old != st.entries.end()) {
            st.unref_entry(*old->second, t);
            st.entries.erase(old);
        }
        EntryState* es = copy.get();
        st.entries.emplace(std::string(id), std::move(copy));
        st.ref_entry(*es);
        es->expires_at = st.policy->expires_at(*es);
        if (st.hooks) {
            st.hooks->entry_changed(*es);
        }
    }
    lock.unlock();
    st.cv.notify_all();
    return Status::ok;
}

Status Store::set_ttl(std::string_view id, Ttl ttl) {
    State& st = *state_;
    if (ttl.mode == Ttl::inherit) {
        return Status::invalid;
    }
    std::unique_lock lock(st.mu);
    const auto it = st.entries.find(id);
    if (it == st.entries.end()) {
        return Status::not_found;
    }
    EntryState& es = *it->second;
    es.ttl = ttl;
    es.last_used = st.now();
    es.expires_at = st.policy->expires_at(es);
    if (st.hooks) {
        st.hooks->entry_changed(es);
    }
    lock.unlock();
    st.cv.notify_all();
    return Status::ok;
}

Status Store::remove(std::string_view id, std::uint64_t* freed_bytes) {
    State& st = *state_;
    std::uint64_t freed = 0;
    {
        const std::lock_guard lock(st.mu);
        const auto it = st.entries.find(id);
        if (it == st.entries.end()) {
            return Status::not_found;
        }
        st.remove_entry(it->second.get(), st.now(), true, &freed);
    }
    st.cv.notify_all();
    if (freed_bytes) {
        *freed_bytes = freed;
    }
    return Status::ok;
}

Status Store::discard(ObjectKind kind, Key key) {
    State& st = *state_;
    {
        const std::lock_guard lock(st.mu);
        if (!st.records.contains({kind, key})) {
            return Status::not_found;
        }
        st.drop_record({kind, key});
    }
    st.cv.notify_all();
    return Status::ok;
}

std::vector<std::string> Store::referrers(ObjectKind kind, Key key) const {
    const std::lock_guard lock(state_->mu);
    std::vector<std::string> out;
    for (const Ref& r : state_->refs_of({kind, key})) {
        if (std::find(out.begin(), out.end(), r.entry->id) == out.end()) {
            out.push_back(r.entry->id);
        }
    }
    return out;
}

std::optional<EntryInfo> Store::entry(std::string_view id) const {
    const std::lock_guard lock(state_->mu);
    const auto it = state_->entries.find(id);
    if (it == state_->entries.end()) {
        return std::nullopt;
    }
    return state_->info(*it->second, true);
}

std::vector<EntryInfo> Store::entries() const {
    const std::lock_guard lock(state_->mu);
    std::vector<EntryInfo> out;
    for (const auto& [id, es] : state_->entries) {
        out.push_back(state_->info(*es, false));
    }
    return out;
}

Stats Store::stats() const {
    const State& st = *state_;
    const std::lock_guard lock(st.mu);
    Stats s;
    s.ns = st.ns;
    s.used_bytes[0] = st.pool->used.load();
    for (const auto& [rk, r] : st.records) {
        for (std::size_t t = 0; t < 2; ++t) {
            if ((r.tiers & (1u << t)) == 0) {
                continue;
            }
            ++(r.kind == ObjectKind::block ? s.blocks : s.points)[t];
            if (t == 1) {
                s.used_bytes[1] += r.bytes;
            }
        }
    }
    s.host_capacity = st.capacity;
    s.metadata_bytes = st.metadata_bytes();
    s.evicted_bytes = st.evicted_bytes;
    s.entries = static_cast<std::int64_t>(st.entries.size());
    std::unordered_set<std::string_view> groups;
    for (const auto& [id, es] : st.entries) {
        groups.insert(es->group);
    }
    s.groups = static_cast<std::int64_t>(groups.size());
    s.lookups = st.lookups;
    s.hits = st.hits;
    s.matched_tokens = st.matched_tokens;
    s.cached_tokens = st.cached_tokens;
    s.stored_tokens = st.stored_tokens;
    s.evictions = st.evictions;
    s.evictions_by_rank = st.evictions_by_rank;
    return s;
}

void Store::sweep() {
    {
        const std::lock_guard lock(state_->mu);
        state_->sweep();
    }
    state_->cv.notify_all();
}

void Store::set_host_capacity(std::uint64_t bytes) {
    const std::lock_guard lock(state_->mu);
    state_->capacity = bytes;
    state_->make_room(0);
}

void Store::set_hooks(TierHooks* hooks) {
    const std::lock_guard lock(state_->mu);
    state_->hooks = hooks;
}

void Store::insert_lower(
    Tier tier, ObjectKind kind, Key key, std::int32_t position, std::uint64_t bytes, double last_used) {
    State& st = *state_;
    {
        const std::lock_guard lock(st.mu);
        const RecKey rk{kind, key};
        if (const auto it = st.records.find(rk); it != st.records.end()) {
            it->second.tiers |= tier_bit(tier);
            return;
        }
        Record r;
        r.kind = kind;
        r.key = key;
        r.position = position;
        r.bytes = bytes;
        r.tiers = tier_bit(tier);
        r.last_used = last_used;
        r.unreferenced_since = st.refs.contains(rk) ? referenced : st.now();
        r.serial = st.next_serial++;
        // A point is reachable by lookup once an Entry naming it gives its boundary key.
        for (const Ref& ref : st.refs_of(rk)) {
            const auto* es = static_cast<const EntryState*>(ref.entry);
            for (std::size_t j = 0; j < es->points.size() && !r.anchored; ++j) {
                if (es->point_keys[j] == key) {
                    st.anchor(r, es->point_bounds[j]);
                }
            }
            if (r.anchored) {
                break;
            }
        }
        st.records.emplace(rk, std::move(r));
    }
    st.cv.notify_all();
}

void Store::restore_entry(Entry e) {
    State& st = *state_;
    const std::int32_t B = st.block();
    auto es = std::make_unique<EntryState>();
    static_cast<Entry&>(*es) = std::move(e);
    const Chain c(st.ns, es->tokens);  // before the lock: hashing
    // Nothing it names may lie past its tokens: commit indexes them by its last turn's prompt.
    es->kv_tokens = std::clamp(es->kv_tokens, 0, c.size());
    es->prompt_tokens = std::clamp(es->prompt_tokens, 0, es->kv_tokens);
    std::erase_if(es->turns, [&](const TurnRecord& t) { return t.prompt_tokens < 0 || t.prompt_tokens > c.size(); });
    const std::int32_t kv = es->kv_tokens;
    for (std::int32_t p = B; p <= kv; p += B) {
        es->block_keys.push_back(c.at(p));
    }
    std::erase_if(es->points, [&](const PointRef& p) { return p.position < 1 || p.position > c.size(); });
    for (const PointRef& p : es->points) {
        es->point_keys.push_back(c.at(p.position));
        es->point_bounds.push_back(c.at(p.position / B * B));
    }
    {
        const std::lock_guard lock(st.mu);
        const double t = st.now();
        if (const auto old = st.entries.find(es->id); old != st.entries.end()) {
            st.unref_entry(*old->second, t);
            st.entries.erase(old);
        }
        EntryState* p = es.get();
        const std::string id = es->id;
        st.entries.emplace(id, std::move(es));
        st.ref_entry(*p);
        p->expires_at = st.policy->expires_at(*p);
    }
    st.cv.notify_all();
}

Status Store::attach(Hold& hold, std::size_t i, Buffer buf) {
    if (i >= hold.objects_.size() || hold.state_ != state_) {
        return Status::invalid;
    }
    const std::lock_guard lock(state_->mu);
    ObjectRef& o = hold.objects_[i];
    const auto it = state_->records.find({o.kind, o.key});
    if (it == state_->records.end() || it->second.serial != hold.serials_[i]) {
        return Status::not_found;
    }
    Record& r = it->second;
    if (r.host) {
        o.host = r.host;
        o.tiers = r.tiers;
        o.bytes = r.bytes;
        return Status::exists;
    }
    const auto ids = hold.tokens(i);
    r.bytes = buf.size();
    r.host = std::make_shared<const Buffer>(std::move(buf));
    r.tiers |= host_bit;
    r.ids.assign(ids.begin(), ids.end());
    r.has_ids = true;
    o.host = r.host;
    o.tiers = r.tiers;
    o.bytes = r.bytes;
    return Status::ok;
}

Status Store::attach(Hold& hold, std::size_t i) {
    if (i >= hold.objects_.size() || hold.state_ != state_) {
        return Status::invalid;
    }
    const std::lock_guard lock(state_->mu);
    ObjectRef& o = hold.objects_[i];
    const auto it = state_->records.find({o.kind, o.key});
    if (it == state_->records.end() || it->second.serial != hold.serials_[i] || !it->second.host) {
        return Status::not_found;
    }
    o.host = it->second.host;
    o.tiers = it->second.tiers;
    o.bytes = it->second.bytes;
    return Status::ok;
}

Status Store::mark(Tier tier, ObjectKind kind, Key key, bool present) {
    State& st = *state_;
    {
        const std::lock_guard lock(st.mu);
        const auto it = st.records.find({kind, key});
        if (it == st.records.end()) {
            return Status::not_found;
        }
        if (present) {
            it->second.tiers |= tier_bit(tier);
        } else {
            it->second.tiers &= static_cast<Tiers>(~tier_bit(tier));
            if (it->second.tiers == 0) {
                st.drop_record({kind, key});
            }
        }
    }
    st.cv.notify_all();
    return Status::ok;
}

std::optional<ObjectSummary> Store::object(ObjectKind kind, Key key) const {
    const State& st = *state_;
    const std::lock_guard lock(st.mu);
    const auto it = st.records.find({kind, key});
    if (it == st.records.end()) {
        return std::nullopt;
    }
    return st.summary(it->second, st.policy->rank(st.facts(it->second), st.now()));
}

std::vector<ObjectSummary> Store::objects(Tier tier) const {
    State& st = *state_;
    const std::lock_guard lock(st.mu);
    std::vector<ObjectSummary> out;
    for (const auto& c : st.ordered(tier_bit(tier), false, st.now())) {
        out.push_back(st.summary(*c.r, c.rank));
    }
    return out;
}

}  // namespace ttiom::prompt_cache
