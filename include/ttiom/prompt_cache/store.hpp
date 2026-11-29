// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "ttiom/prompt_cache/key.hpp"

// The Prompt Cache's in-process store (GLOSSARY.md: Cache Entry, Cache Block, Restore Point, Cache Group, Tier):
// the index of Blocks and Restore Points with their payload bytes, the Entries naming them, lookup, and the host
// pool. Payloads are opaque bytes; this library knows nothing of the device, the engine or the protocol.
namespace ttiom::prompt_cache {

enum class Tier : std::uint8_t { host, ssd };  // device = the Sessions, not here
using Tiers = std::uint8_t;                    // bit (1 << Tier)
constexpr Tiers tier_bit(Tier t) { return static_cast<Tiers>(1u << static_cast<unsigned>(t)); }

enum class ObjectKind : std::uint8_t { block, point };
enum class PointKind : std::uint8_t { segment, mark, prompt_end, generation_end, render };

namespace detail {
struct PoolCounter {
    std::atomic<std::uint64_t> used{0};
};
struct State;
}  // namespace detail

// A host pool allocation: 4 KiB aligned, charged round_up(size, 4096) until it is freed (dropped uncommitted, or
// its last Payload reference gone), bytes [size, charge) zero. Move-only; may outlive the Store.
class Buffer {
public:
    Buffer(Buffer&& o) noexcept;
    Buffer& operator=(Buffer&& o) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer();
    std::span<std::byte> span() { return {data_, size_}; }
    std::span<const std::byte> span() const { return {data_, size_}; }
    std::uint64_t size() const { return size_; }
    std::uint64_t charge() const { return charge_; }
    // The charged bytes: span() and its zero tail, a 4 KiB multiple for O_DIRECT I/O.
    std::span<std::byte> padded() { return {data_, charge_}; }
    std::span<const std::byte> padded() const { return {data_, charge_}; }

private:
    friend class Store;
    Buffer(std::byte* data, std::uint64_t size, std::uint64_t charge, std::shared_ptr<detail::PoolCounter> pool);
    void release() noexcept;
    std::byte* data_ = nullptr;
    std::uint64_t size_ = 0, charge_ = 0;
    std::shared_ptr<detail::PoolCounter> pool_;
};

using Payload = std::shared_ptr<const Buffer>;  // a stored object's immutable bytes

struct ObjectRef {
    ObjectKind kind = ObjectKind::block;
    Key key;
    std::int32_t position = 0;  // a Block's end p; a point's R
    std::uint64_t bytes = 0;    // payload bytes
    Tiers tiers = 0;
    Payload host;  // null when the host Tier does not hold it
};

// The objects a lookup restores, pinned in every Tier until destroyed. Move-only; may outlive the Store.
class Hold {
public:
    Hold() = default;
    Hold(Hold&&) noexcept = default;
    Hold& operator=(Hold&& o) noexcept;
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;
    ~Hold();
    std::span<const ObjectRef> objects() const { return objects_; }  // Blocks by position, then the point
    std::span<const std::int32_t> tokens(std::size_t i) const;       // the ids object i must hold
    bool empty() const { return objects_.empty(); }

private:
    friend class Store;
    void release() noexcept;
    std::shared_ptr<detail::State> state_;
    std::vector<ObjectRef> objects_;
    std::vector<std::uint64_t> serials_;
    std::vector<std::pair<std::int32_t, std::int32_t>> ranges_;  // [begin, end) into tokens_
    std::vector<std::int32_t> tokens_;
};

struct Match {
    std::int32_t blocks = 0, cached_tokens = 0, matched_tokens = 0;
    Tier tier = Tier::host;  // ssd when a held object has no host payload
    Hold hold;
};

struct LookupOptions {
    std::int32_t max_position = -1;  // -1: size() − 1
    std::int32_t covered = 0;        // the caller's resident rows [0, covered): Blocks ending there are not needed
    bool touch = true, hold = true;
};

struct Segment {
    std::int32_t begin = 0, end = 0, message = 0;  // token offsets [begin, end)
    std::string kind, tool;
};

struct Ttl {
    enum Mode : std::uint8_t { inherit, fixed, never } mode = inherit;
    double seconds = 0;
};

struct PointRef {
    std::int32_t position = 0;
    PointKind kind = PointKind::prompt_end;
    std::int32_t turn = 0;
};

struct TurnRecord {
    std::int32_t prompt_end = 0, prompt_tokens = 0, generation_end = 0, matched = -1;  // matched −1: first turn
};

struct Entry {
    std::string id, group, parent;
    std::vector<std::int32_t> tokens;
    std::int32_t prompt_tokens = 0, kv_tokens = 0;
    std::vector<Segment> segments;
    std::vector<std::int32_t> marks;
    Ttl ttl;
    double created = 0, last_used = 0;
    std::vector<TurnRecord> turns;
    std::vector<PointRef> points;
    bool anonymous() const { return !id.empty() && id.front() == '~'; }
};

struct NewObject {
    ObjectKind kind = ObjectKind::block;
    std::int32_t position = 0;
    Buffer payload;
};

struct Turn {
    std::string id, group, parent;  // id "": anonymous
    const Chain* chain = nullptr;
    std::int32_t history_end = 0, prompt_tokens = 0, kv_tokens = 0;
    std::vector<Segment> segments;
    std::vector<std::int32_t> marks;
    Ttl ttl;
    std::vector<PointRef> points;  // PointRef::turn ignored
    std::vector<NewObject> objects;
};

struct Committed {
    std::string id;
    std::int32_t dropped_tokens = 0, stored_tokens = 0;
    std::int32_t turn = 0;  // the index of its TurnRecord in Entry::turns
    double expires_at = 0;
};

struct TierBytes {
    std::uint64_t shared = 0, exclusive = 0;
    std::int32_t blocks = 0, points = 0;
};

struct EntryInfo {
    Entry entry;
    std::int32_t head_tokens = 0;  // the head's length, also where entries() leaves Entry::tokens empty
    double expires_at = 0;
    std::array<TierBytes, 2> tiers{};
    std::vector<Tiers> block_tiers;                            // per Block i (0: missing)
    std::vector<std::pair<Tiers, std::uint64_t>> point_tiers;  // per point: Tiers, bytes
};

struct Ref {
    const Entry* entry = nullptr;
    const PointRef* point = nullptr;  // null: a Block
};

struct ObjectFacts {
    ObjectRef object;
    double last_used = 0, unreferenced_since = 0;  // NaN: referenced
    std::span<const Ref> refs;
};

struct ObjectSummary {
    ObjectRef object;
    double last_used = 0, unreferenced_since = 0;
    int rank = 0;
    bool pinned = false;
    std::int32_t refs = 0;
};

struct Stats {  // counters since start
    Key ns;
    std::array<std::uint64_t, 2> used_bytes{};
    std::array<std::int64_t, 2> blocks{}, points{};
    std::uint64_t host_capacity = 0, metadata_bytes = 0, evicted_bytes = 0;
    std::int64_t entries = 0, groups = 0, lookups = 0, hits = 0, matched_tokens = 0, cached_tokens = 0,
                 stored_tokens = 0, evictions = 0;
    std::vector<std::int64_t> evictions_by_rank;
};

// Retention decisions (006-CACHE/RETENTION). Called under the Store's lock: must not block or call the Store.
class Policy {
public:
    virtual ~Policy() = default;
    virtual bool stores(std::int32_t prompt_tokens) const;
    virtual double expires_at(const Entry&) const;           // default +inf
    virtual double drop_at(const ObjectFacts&) const;        // an unreferenced object's drop time; default +inf
    virtual int rank(const ObjectFacts&, double now) const;  // default 0; lower is evicted first
    virtual void evicting(const ObjectFacts&, int rank, Tier, double now) const;  // logs only
};

// The lower Tiers (006-CACHE/SSD-STORE). Called under the Store's lock: must queue, never block or call the Store.
class TierHooks {
public:
    virtual ~TierHooks() = default;
    virtual void stored(const ObjectFacts&, const Payload&) = 0;         // commit or add_points inserted it
    virtual bool evicting_host(const ObjectFacts&, const Payload&) = 0;  // true: a lower Tier takes it
    virtual void dropped(const ObjectRef&) = 0;                          // it left the index
    virtual void entry_changed(const Entry&) = 0;
    virtual void entry_removed(std::string_view id) = 0;
};

struct Config {
    std::uint64_t host_bytes = 0;
    std::int32_t block_tokens = 512;
    int group_heads = 8;              // anonymous Entries kept per Cache Group
    std::function<double()> now{};    // unix seconds; empty: system_clock
    bool sweeper = true;              // own thread runs sweep() at each deadline
    std::vector<int> sweeper_cpus{};  // the sweeper's affinity, best effort; empty: the creating thread's
    std::function<void(std::string_view code, std::string_view message)> warn{};
};

enum class Status : std::uint8_t { ok, not_found, exists, invalid };

// Every method may be called from any thread; one mutex guards the index and the Entries.
class Store {
public:
    Store(Key ns, Config, std::unique_ptr<Policy> = nullptr);  // null: the default Policy
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    Key ns() const;
    std::int32_t block_tokens() const;
    bool stores(std::int32_t prompt_tokens) const;
    std::optional<Buffer> allocate(std::uint64_t bytes);
    Match lookup(const Chain&, LookupOptions = {});
    Committed commit(Turn);
    Status add_points(std::string_view id, const Chain&, std::vector<PointRef>, std::vector<NewObject>);
    Status fork(std::string_view id, std::string_view from, Ttl);
    Status set_ttl(std::string_view id, Ttl);
    Status remove(std::string_view id, std::uint64_t* freed_bytes = nullptr);
    Status discard(ObjectKind, Key);  // a copy failed its check: drop it everywhere
    std::vector<std::string> referrers(ObjectKind, Key) const;
    std::optional<EntryInfo> entry(std::string_view id) const;
    std::vector<EntryInfo> entries() const;  // Entry::tokens left empty
    Stats stats() const;
    void sweep();
    void set_host_capacity(std::uint64_t bytes);

    // Lower-Tier calls (006-CACHE/SSD-STORE):
    void set_hooks(TierHooks*);
    void insert_lower(Tier, ObjectKind, Key, std::int32_t position, std::uint64_t bytes, double last_used);
    void restore_entry(Entry);
    Status attach(Hold&, std::size_t i, Buffer);       // a held object's loaded payload; exists: the Hold gets it
    Status attach(Hold&, std::size_t i);               // the payload another Hold loaded; not_found: none
    Status mark(Tier, ObjectKind, Key, bool present);  // not_found: no such record
    std::optional<ObjectSummary> object(ObjectKind, Key) const;
    std::vector<ObjectSummary> objects(Tier) const;  // in eviction order

private:
    std::shared_ptr<detail::State> state_;
    std::thread sweeper_;
};

}  // namespace ttiom::prompt_cache
