// SPDX-License-Identifier: Apache-2.0

#include "engine/cache_commands.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "engine/prompt_cache.hpp"

namespace ttiom::engine::detail {

namespace pc = ttiom::prompt_cache;
using nlohmann::json;

namespace {

// The fastest Tier holding a copy: host over ssd, "missing" for none.
const char* tier_name(pc::Tiers t) {
    if ((t & pc::tier_bit(pc::Tier::host)) != 0) {
        return "host";
    }
    return (t & pc::tier_bit(pc::Tier::ssd)) != 0 ? "ssd" : "missing";
}

json name_or_null(const std::string& s) { return s.empty() ? json(nullptr) : json(s); }

json time_or_null(double t) { return std::isfinite(t) ? json(std::llround(t)) : json(nullptr); }

pc::Ttl store_ttl(const std::optional<protocol::Ttl>& ttl_s) {
    if (!ttl_s) {
        return {};
    }
    if (!*ttl_s) {
        return {.mode = pc::Ttl::never};
    }
    return {.mode = pc::Ttl::fixed, .seconds = static_cast<double>(**ttl_s)};
}

protocol::FinalError unknown(const char* field) {
    return {.code = protocol::ErrorCode::unknown_entry, .message = std::string(field) + ": no Cache Entry"};
}

}  // namespace

json off_stats_result() {
    return json::parse(R"({"enabled":false,"ns":null,
        "tiers":{"device":{"sessions":0},"host":{"capacity_bytes":0,"used_bytes":0,"blocks":0,"points":0},
                 "ssd":{"capacity_bytes":0,"used_bytes":0,"blocks":0,"points":0,"dirs":[]}},
        "counters":{"lookups":0,"hits":0,"matched_tokens":0,"cached_tokens":0,"stored_tokens":0,"evictions":0,
                    "evicted_bytes":0},
        "entries":[]})");
}

json stats_result(
    const pc::Stats& s,
    std::vector<pc::EntryInfo> entries,
    std::int32_t device_sessions,
    const std::optional<pc::SsdStats>& ssd) {
    std::sort(entries.begin(), entries.end(), [](const pc::EntryInfo& a, const pc::EntryInfo& b) {
        return a.entry.id < b.entry.id;
    });
    json list = json::array();
    for (const pc::EntryInfo& e : entries) {
        list.push_back({
            {"entry", e.entry.id},
            {"group", name_or_null(e.entry.group)},
            {"tokens", e.head_tokens},
            {"created", std::llround(e.entry.created)},
            {"last_used", std::llround(e.entry.last_used)},
            {"expires_at", time_or_null(e.expires_at)},
        });
    }
    const auto host = static_cast<std::size_t>(pc::Tier::host), ssd_tier = static_cast<std::size_t>(pc::Tier::ssd);
    std::uint64_t ssd_capacity = 0;
    json dirs = json::array();
    if (ssd) {
        for (const pc::SsdDirStats& d : ssd->dirs) {
            ssd_capacity += d.limit;
            dirs.push_back({{"path", d.path.string()}, {"capacity_bytes", d.limit}, {"used_bytes", d.used}});
        }
    }
    return {
        {"enabled", true},
        {"ns", s.ns.hex()},
        {"tiers",
         {{"device", {{"sessions", device_sessions}}},
          {"host",
           {{"capacity_bytes", s.host_capacity},
            {"used_bytes", s.used_bytes[host]},
            {"blocks", s.blocks[host]},
            {"points", s.points[host]}}},
          {"ssd",
           {{"capacity_bytes", ssd_capacity},
            {"used_bytes", s.used_bytes[ssd_tier]},
            {"blocks", s.blocks[ssd_tier]},
            {"points", s.points[ssd_tier]},
            {"dirs", std::move(dirs)}}}}},
        {"counters",
         {{"lookups", s.lookups},
          {"hits", s.hits},
          {"matched_tokens", s.matched_tokens},
          {"cached_tokens", s.cached_tokens},
          {"stored_tokens", s.stored_tokens},
          {"evictions", s.evictions},
          {"evicted_bytes", s.evicted_bytes}}},
        {"entries", std::move(list)},
    };
}

json entry_result(const pc::EntryInfo& info, std::optional<std::int32_t> resident, std::int32_t block_tokens) {
    const pc::Entry& e = info.entry;
    json blocks = json::array();
    for (std::size_t i = 0; i < info.block_tiers.size();) {
        std::size_t j = i;
        while (j + 1 < info.block_tiers.size() &&
               std::string_view(tier_name(info.block_tiers[j + 1])) == tier_name(info.block_tiers[i])) {
            ++j;
        }
        blocks.push_back({
            {"start", static_cast<std::int64_t>(i) * block_tokens},
            {"end", static_cast<std::int64_t>(j + 1) * block_tokens},
            {"tier", tier_name(info.block_tiers[i])},
        });
        i = j + 1;
    }
    std::vector<std::size_t> order(e.points.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return std::pair(e.points[a].position, e.points[a].kind) < std::pair(e.points[b].position, e.points[b].kind);
    });
    json points = json::array();
    for (const std::size_t k : order) {
        const auto [tiers, bytes] =
            k < info.point_tiers.size() ? info.point_tiers[k] : std::pair<pc::Tiers, std::uint64_t>{};
        points.push_back({
            {"position", e.points[k].position},
            {"kind", point_kind_name(e.points[k].kind)},
            {"tier", tier_name(tiers)},
            {"bytes", bytes},
        });
    }
    std::uint64_t shared = 0, exclusive = 0;
    for (const pc::TierBytes& t : info.tiers) {
        shared += t.shared;
        exclusive += t.exclusive;
    }
    return {
        {"entry", e.id},
        {"group", name_or_null(e.group)},
        {"parent", name_or_null(e.parent)},
        {"tokens", info.head_tokens},
        {"created", std::llround(e.created)},
        {"last_used", std::llround(e.last_used)},
        {"expires_at", time_or_null(info.expires_at)},
        {"explicit_ttl", e.ttl.mode != pc::Ttl::inherit},
        {"marks", e.marks},
        {"bytes", {{"shared", shared}, {"exclusive", exclusive}}},
        {"blocks", std::move(blocks)},
        {"points", std::move(points)},
        {"resident", resident ? json{{"session", *resident}} : json(nullptr)},
    };
}

std::variant<json, protocol::FinalError> answer_cache(const protocol::Request& request, const PromptCache& cache) {
    pc::Store& store = *cache.store();
    const auto get = [&](const std::string& id, const char* field) -> std::variant<json, protocol::FinalError> {
        const std::optional<pc::EntryInfo> info = store.entry(id);
        if (!info) {
            return unknown(field);
        }
        return entry_result(*info, cache.resident(info->entry.tokens, info->entry.kv_tokens), store.block_tokens());
    };
    if (std::holds_alternative<protocol::CacheStats>(request)) {
        return stats_result(store.stats(), store.entries(), cache.device_sessions(), cache.ssd_stats());
    }
    if (const auto* g = std::get_if<protocol::CacheGet>(&request)) {
        return get(g->entry, "entry");
    }
    if (const auto* d = std::get_if<protocol::CacheDelete>(&request)) {
        std::uint64_t freed = 0;
        if (store.remove(d->entry, &freed) != pc::Status::ok) {
            return unknown("entry");
        }
        return json{{"entry", d->entry}, {"freed_bytes", freed}};
    }
    if (const auto* p = std::get_if<protocol::CachePut>(&request)) {
        // STORE § fork: a fork from the Entry itself only resets its TTL to the default; set_ttl is a use.
        pc::Status st = pc::Status::ok;
        if (!p->from || (*p->from == p->entry && p->ttl_s)) {
            st = store.set_ttl(p->entry, store_ttl(p->ttl_s));
        } else {
            st = store.fork(p->entry, *p->from, store_ttl(p->ttl_s));
        }
        const char* field = p->from ? "from" : "entry";
        if (st == pc::Status::not_found) {
            return unknown(field);
        }
        if (st != pc::Status::ok) {  // parse() already refuses the names fork() would
            return protocol::FinalError{
                .code = protocol::ErrorCode::bad_request, .message = "entry: not a Cache Entry name"};
        }
        return get(p->entry, "entry");  // a delete in between: gone again
    }
    throw std::logic_error("answer_cache: cache.check_render runs on the Step Thread");
}

}  // namespace ttiom::engine::detail
