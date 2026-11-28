// SPDX-License-Identifier: Apache-2.0

#include "engine/prompt_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "engine/request.hpp"

namespace ttiom::engine::detail {

namespace pc = ttiom::prompt_cache;

namespace {

constexpr std::int32_t kBlock = 512;

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

pc::PointKind store_kind(PointKind k) {
    switch (k) {
        case PointKind::segment: return pc::PointKind::segment;
        case PointKind::prompt_end: return pc::PointKind::prompt_end;
        case PointKind::mark: return pc::PointKind::mark;
        case PointKind::generation_end: return pc::PointKind::generation_end;
    }
    return pc::PointKind::segment;
}

// Ascending, unique, each in (start, P].
std::vector<std::int64_t> clean(std::vector<std::int64_t> v, std::int64_t start, std::int64_t prompt) {
    std::erase_if(v, [&](std::int64_t p) { return p <= start || p > prompt; });
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

}  // namespace

prompt_cache::Key prompt_cache_ns(std::string_view kv_identity, std::string_view salt, std::uint32_t kv_format) {
    pc::NamespaceInputs in{.kv_format = kv_format, .block_tokens = kBlock, .salt = std::string(salt)};
    constexpr std::string_view form = "host.form=";
    while (!kv_identity.empty()) {
        const std::size_t end = kv_identity.find('\n');
        const std::string_view line = kv_identity.substr(0, end);
        kv_identity = end == std::string_view::npos ? std::string_view() : kv_identity.substr(end + 1);
        if (line.starts_with(form)) {
            in.host_form = std::string(line.substr(form.size()));
        } else if (const std::size_t colon = line.rfind(':'); colon != std::string_view::npos) {
            in.files.emplace_back(std::string(line.substr(0, colon)), std::string(line.substr(colon + 1)));
        } else {
            in.files.emplace_back(std::string(line), "");
        }
    }
    return pc::namespace_key(in);
}

std::vector<std::int64_t> boundary_positions(
    const protocol::Prompt& prompt, std::span<const std::int32_t> ids, const Codec& codec) {
    std::vector<std::int64_t> out;
    if (const auto* t = std::get_if<protocol::Tokens>(&prompt)) {
        for (std::size_t b = 0; b <= t->ids.size(); ++b) {
            out.push_back(static_cast<std::int64_t>(b));
        }
        return out;
    }
    const auto* parts = std::get_if<protocol::Parts>(&prompt);
    if (parts == nullptr) {
        return out;
    }
    // Each item's end as a byte offset of the prompt's bytes, and each token's end.
    std::vector<std::uint64_t> item_end;
    std::uint64_t bytes = 0;
    for (const protocol::Part& p : parts->parts) {
        bytes += std::holds_alternative<std::string>(p) ? std::get<std::string>(p).size()
                                                        : std::get<protocol::Special>(p).name.size();
        item_end.push_back(bytes);
    }
    std::vector<std::uint64_t> token_end;
    token_end.reserve(ids.size());
    std::uint64_t at = 0;
    for (const std::int32_t id : ids) {
        at += codec.token_bytes(id).size();
        token_end.push_back(at);
    }
    if (at != bytes) {
        return out;
    }
    out.push_back(0);
    std::size_t k = 0;  // tokens ending at or before the item's end
    for (const std::uint64_t e : item_end) {
        while (k < token_end.size() && token_end[k] <= e) {
            ++k;
        }
        out.push_back(static_cast<std::int64_t>(k));
    }
    return out;
}

const char* point_kind_name(pc::PointKind k) {
    switch (k) {
        case pc::PointKind::segment: return "segment";
        case pc::PointKind::mark: return "mark";
        case pc::PointKind::prompt_end: return "prompt_end";
        case pc::PointKind::generation_end: return "generation_end";
        case pc::PointKind::render: return "render";
    }
    return "?";
}

std::uint64_t point_payload_bytes(const KvLayout& layout, std::int64_t R, std::int32_t block_tokens) {
    const std::int64_t tail = R / block_tokens * block_tokens;
    return point_bytes(layout, R) + (tail < R ? rows_bytes(layout, tail, R) : 0);
}

PromptCache::PromptCache(Options o, const KvLayout& layout) :
    layout_(layout),
    warn_(o.warn),
    pending_(static_cast<std::size_t>(o.sessions)),
    chains_(static_cast<std::size_t>(o.sessions)) {
    store_ = std::make_shared<pc::Store>(
        o.ns,
        pc::Config{.host_bytes = o.host_bytes, .block_tokens = kBlock, .warn = o.warn},
        std::make_unique<pc::RetentionPolicy>(o.retention, o.warn));
}

CacheTargets PromptCache::targets(const Running& r, std::span<const std::int32_t> ids) {
    Pending& p = pending_.at(static_cast<std::size_t>(r.session));
    p = Pending{};
    p.prompt.assign(ids.begin(), ids.end());
    const auto P = static_cast<std::int64_t>(ids.size());
    if (!store_->stores(static_cast<std::int32_t>(P))) {
        return {};  // under min_tokens: off for this request
    }
    p.chain.emplace(store_->ns(), ids);
    CacheTargets& t = p.targets;
    t.on = true;
    t.start = 0;
    const auto& cache = r.request.cache;
    if (!cache) {
        return t;
    }
    const std::vector<std::int64_t> pos = boundary_positions(r.request.prompt, ids, r.codec);
    if (pos.empty()) {
        return t;
    }
    const auto at = [&](std::int64_t b) { return pos.at(static_cast<std::size_t>(b)); };
    if (cache->history_end && at(*cache->history_end) > t.start) {
        t.prompt_end = at(*cache->history_end);
    }
    std::vector<std::int64_t> marks, ends;
    for (const std::int64_t b : cache->marks) {
        marks.push_back(at(b));
    }
    std::int64_t begin = 0;
    for (const protocol::Segment& s : cache->segments) {
        const std::int64_t end = at(s.end);
        ends.push_back(end);
        p.segments.push_back(
            {.begin = static_cast<std::int32_t>(begin),
             .end = static_cast<std::int32_t>(end),
             .message = s.message ? static_cast<std::int32_t>(*s.message) : -1,
             .kind = s.kind,
             .tool = s.tool.value_or("")});
        begin = end;
    }
    t.marks = clean(std::move(marks), t.start, P);
    t.segments = clean(std::move(ends), t.start, P);
    return t;
}

void PromptCache::begin(std::int32_t session) {
    const std::lock_guard lock(chains_mutex_);
    chains_.at(static_cast<std::size_t>(session)) = {};
}

bool PromptCache::read_point(const Running& r, Pending& p, const pc::Chain& c, PlannedPoint point) {
    const std::int64_t R = point.position;
    if (std::any_of(p.points.begin(), p.points.end(), [&](const pc::PointRef& q) { return q.position == R; })) {
        return true;  // one point per position
    }
    // A point the store holds already (a repeated prompt) is named by the Turn, not read again.
    if (const auto o = store_->object(pc::ObjectKind::point, c.at(static_cast<std::int32_t>(R)));
        o && o->object.tiers != 0) {
        p.points.push_back({.position = static_cast<std::int32_t>(R), .kind = store_kind(point.kind)});
        return true;
    }
    const std::uint64_t ring = point_bytes(layout_, R);
    std::optional<pc::Buffer> buf = store_->allocate(point_payload_bytes(layout_, R, kBlock));
    if (!buf) {
        p.dropped.push_back(std::string("the point at ") + std::to_string(R));
        return false;
    }
    const std::span<std::byte> bytes = buf->span();
    r.backend.read_point(r.session, R, bytes.first(ring));
    const std::int64_t tail = R / kBlock * kBlock;
    if (tail < R) {
        r.backend.read_rows(r.session, tail, R, bytes.subspan(ring));
    }
    p.stored_bytes += buf->size();
    p.points.push_back({.position = static_cast<std::int32_t>(R), .kind = store_kind(point.kind)});
    p.objects.push_back(
        {.kind = pc::ObjectKind::point, .position = static_cast<std::int32_t>(R), .payload = std::move(*buf)});
    return true;
}

void PromptCache::after_call(const Running& r, std::span<const PlannedPoint> points) {
    Pending& p = pending_.at(static_cast<std::size_t>(r.session));
    if (!p.targets.on || points.empty()) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (const PlannedPoint& point : points) {
        read_point(r, p, *p.chain, point);
    }
    p.snapshot_ms += ms_since(t0);
}

PromptCache::End PromptCache::end(const Running& r) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto s = static_cast<std::size_t>(r.session);
    Pending p = std::move(pending_.at(s));
    pending_.at(s) = Pending{};
    const std::int64_t F = r.backend.position(r.session);
    std::vector<std::int32_t> head = p.prompt;
    head.insert(head.end(), r.completion_ids.begin(), r.completion_ids.end());
    SessionChain& chain = chains_.at(s);
    {
        const std::lock_guard lock(chains_mutex_);
        chain.ids.assign(
            head.begin(), head.begin() + std::min<std::int64_t>(F, static_cast<std::int64_t>(head.size())));
        chain.stored = 0;
    }
    End out;
    const auto kv = static_cast<std::int32_t>(F);
    const std::int32_t prompt = std::min(static_cast<std::int32_t>(p.prompt.size()), kv);
    // Under min_tokens, nothing computed, or cut short before min_tokens rows (the commit would store nothing).
    if (!p.targets.on || F == 0 || !store_->stores(prompt)) {
        out.diag = {
            {"points", nlohmann::json::array()},
            {"snapshot_ms", 0},
            {"save_ms", ms_since(t0)},
            {"stored_bytes", 0},
            {"dropped", 0}};
        return out;
    }
    const pc::Chain c(store_->ns(), head);
    if (const auto point = final_point(p.targets, F, r.backend.point_reach(r.session))) {
        read_point(r, p, c, *point);
    }
    for (std::int64_t end = kBlock; end <= F; end += kBlock) {
        const auto key = c.at(static_cast<std::int32_t>(end));
        if (const auto o = store_->object(pc::ObjectKind::block, key); o && o->object.tiers != 0) {
            continue;
        }
        std::optional<pc::Buffer> buf = store_->allocate(rows_bytes(layout_, end - kBlock, end));
        if (!buf) {
            p.dropped.push_back("the Block at " + std::to_string(end));
            continue;
        }
        r.backend.read_rows(r.session, end - kBlock, end, buf->span());
        p.stored_bytes += buf->size();
        p.objects.push_back(
            {.kind = pc::ObjectKind::block, .position = static_cast<std::int32_t>(end), .payload = std::move(*buf)});
    }
    std::sort(p.points.begin(), p.points.end(), [](const pc::PointRef& a, const pc::PointRef& b) {
        return a.position < b.position;
    });
    const auto& cache = r.request.cache;
    pc::Turn turn{
        .id = cache && cache->entry ? *cache->entry : "",
        .group = cache && cache->group ? *cache->group : "",
        .parent = cache && cache->parent ? *cache->parent : "",
        .chain = &c,
        .history_end = std::min(static_cast<std::int32_t>(p.targets.prompt_end.value_or(prompt)), prompt),
        .prompt_tokens = prompt,
        .kv_tokens = kv,
        .segments = p.segments,
        .marks = {},
        .ttl = {},
        .points = p.points,
        .objects = std::move(p.objects)};
    for (const std::int64_t m : p.targets.marks) {
        turn.marks.push_back(static_cast<std::int32_t>(m));
    }
    if (cache && cache->ttl_s) {
        turn.ttl = *cache->ttl_s ? pc::Ttl{.mode = pc::Ttl::fixed, .seconds = static_cast<double>(**cache->ttl_s)}
                                 : pc::Ttl{.mode = pc::Ttl::never};
    }
    const pc::Committed done = store_->commit(std::move(turn));
    nlohmann::json points = nlohmann::json::array();
    if (!done.id.empty()) {
        out.cache.entry = done.id;
        std::int64_t stored = 0;
        for (const pc::PointRef& q : p.points) {
            points.push_back({q.position, point_kind_name(q.kind)});
            stored = std::max<std::int64_t>(stored, q.position);
        }
        const std::lock_guard lock(chains_mutex_);
        chain.stored = stored;
    }
    out.cache.dropped_tokens = done.dropped_tokens;
    out.cache.stored_tokens = done.stored_tokens;
    if (!done.id.empty() && std::isfinite(done.expires_at)) {
        out.cache.expires_at = std::llround(done.expires_at);
    }
    if (!p.dropped.empty() && warn_) {
        std::string what;
        for (const std::string& d : p.dropped) {
            what += (what.empty() ? "" : ", ") + d;
        }
        warn_("prompt_cache_save_failed", r.request.id + ": the host Tier is full; not stored: " + what);
    }
    out.diag = {
        {"points", std::move(points)},
        {"snapshot_ms", p.snapshot_ms},
        {"save_ms", ms_since(t0)},
        {"stored_bytes", done.id.empty() ? 0 : p.stored_bytes},
        {"dropped", p.dropped.size()}};
    return out;
}

const SessionChain& PromptCache::chain(std::int32_t session) const {
    return chains_.at(static_cast<std::size_t>(session));
}

std::optional<std::int32_t> PromptCache::resident(std::span<const std::int32_t> tokens, std::int32_t kv_tokens) const {
    if (kv_tokens <= 0 || static_cast<std::size_t>(kv_tokens) > tokens.size()) {
        return std::nullopt;
    }
    const auto kv = tokens.first(static_cast<std::size_t>(kv_tokens));
    const std::lock_guard lock(chains_mutex_);
    for (std::size_t s = 0; s < chains_.size(); ++s) {
        if (std::ranges::equal(chains_[s].ids, kv)) {
            return static_cast<std::int32_t>(s);
        }
    }
    return std::nullopt;
}

}  // namespace ttiom::engine::detail
