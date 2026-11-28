// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "ttiom/prompt_cache/store.hpp"

namespace ttiom::prompt_cache::test {

constexpr std::int32_t B = 8;           // block_tokens in the tests
constexpr std::uint64_t payload = 64;   // every test object's payload bytes
constexpr std::uint64_t charge = 4096;  // what one of them is charged

inline Key test_ns() { return namespace_key({.files = {{"m", "00"}}, .host_form = "test", .block_tokens = B}); }

struct Clock {
    std::atomic<double> t{1000};  // atomic: the SSD Tier's writer reads it
    std::function<double()> fn() {
        return [this] { return t.load(); };
    }
};

inline Config config(Clock& clock, std::uint64_t host_bytes = 1u << 24) {
    return {.host_bytes = host_bytes, .block_tokens = B, .now = clock.fn(), .sweeper = false};
}

// n ids from base, base + 1, ...
inline std::vector<std::int32_t> ids(std::int32_t n, std::int32_t base = 1) {
    std::vector<std::int32_t> v(static_cast<std::size_t>(n));
    std::iota(v.begin(), v.end(), base);
    return v;
}

inline std::vector<std::int32_t> concat(std::vector<std::int32_t> a, const std::vector<std::int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

inline Buffer buffer(Store& s, std::uint64_t bytes = payload) {
    auto b = s.allocate(bytes);
    REQUIRE(b.has_value());
    return std::move(*b);
}

// A Turn over the chain's first kv tokens (all prompt), with every Block up to kv and the given points saved.
inline Turn turn(
    Store& s,
    const Chain& c,
    std::string id,
    std::vector<std::int32_t> points,
    std::int32_t kv = -1,
    std::string group = "") {
    if (kv < 0) {
        kv = c.size();
    }
    Turn t{.id = std::move(id), .group = std::move(group), .chain = &c, .prompt_tokens = kv, .kv_tokens = kv};
    for (std::int32_t p = B; p <= kv; p += B) {
        t.objects.push_back({.kind = ObjectKind::block, .position = p, .payload = buffer(s)});
    }
    for (const std::int32_t r : points) {
        t.points.push_back({.position = r, .kind = PointKind::prompt_end});
        t.objects.push_back({.kind = ObjectKind::point, .position = r, .payload = buffer(s)});
    }
    return t;
}

inline Committed save(
    Store& s,
    const Chain& c,
    std::string id,
    std::vector<std::int32_t> points,
    std::int32_t kv = -1,
    std::string group = "") {
    return s.commit(turn(s, c, std::move(id), std::move(points), kv, std::move(group)));
}

inline LookupOptions dry() { return {.touch = false, .hold = false}; }

inline bool in_host(const Store& s, ObjectKind kind, Key key) {
    const auto o = s.object(kind, key);
    return o && (o->object.tiers & tier_bit(Tier::host)) != 0;
}

// A Turn with a prompt/completion split: prompt [0, prompt), KV [0, kv), kinded points (PointRef::turn ignored).
// Payloads are allocated only for the Blocks up to kv and the points that the host Tier does not hold yet.
struct TurnSpec {
    std::string id, group;
    std::int32_t history_end = -1, prompt = -1, kv = -1;  // -1: kv = the chain, prompt = kv, history_end = prompt
    std::vector<PointRef> points;
    Ttl ttl;
};

inline Turn turn_of(Store& s, const Chain& c, TurnSpec spec, std::uint64_t bytes = payload) {
    const std::int32_t kv = spec.kv < 0 ? c.size() : spec.kv;
    const std::int32_t prompt = spec.prompt < 0 ? kv : spec.prompt;
    Turn t{
        .id = std::move(spec.id),
        .group = std::move(spec.group),
        .chain = &c,
        .history_end = spec.history_end < 0 ? prompt : spec.history_end,
        .prompt_tokens = prompt,
        .kv_tokens = kv,
        .ttl = spec.ttl,
        .points = std::move(spec.points),
    };
    for (std::int32_t p = B; p <= kv; p += B) {
        if (!in_host(s, ObjectKind::block, c.at(p))) {
            t.objects.push_back({.kind = ObjectKind::block, .position = p, .payload = buffer(s, bytes)});
        }
    }
    std::vector<std::int32_t> done;
    for (const PointRef& p : t.points) {
        if (std::find(done.begin(), done.end(), p.position) == done.end() &&
            !in_host(s, ObjectKind::point, c.at(p.position))) {
            t.objects.push_back({.kind = ObjectKind::point, .position = p.position, .payload = buffer(s, bytes)});
            done.push_back(p.position);
        }
    }
    return t;
}

}  // namespace ttiom::prompt_cache::test
