// SPDX-License-Identifier: Apache-2.0

#include "engine/prompt_cache.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "engine/cache_reads.hpp"
#include "engine/request.hpp"
#include "ttiom/tokenizer.hpp"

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
        case PointKind::render: return pc::PointKind::render;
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

std::vector<pc::Segment> segment_map(std::span<const protocol::Segment> segments, std::span<const std::int64_t> pos) {
    std::vector<pc::Segment> out;
    if (pos.empty()) {
        return out;
    }
    std::int64_t begin = 0;
    for (const protocol::Segment& s : segments) {
        const std::int64_t end = pos[static_cast<std::size_t>(s.end)];
        out.push_back(
            {.begin = static_cast<std::int32_t>(begin),
             .end = static_cast<std::int32_t>(end),
             .message = s.message ? static_cast<std::int32_t>(*s.message) : -1,
             .kind = s.kind,
             .tool = s.tool.value_or("")});
        begin = end;
    }
    return out;
}

std::vector<std::int64_t> kept_points(std::span<const pc::Segment> map, std::int64_t H) {
    std::vector<std::int64_t> out;
    bool lead_other = false;  // the kinds of chat::marks' Anchor rule; keep the two lists the same
    std::optional<std::int64_t> anchor;
    for (const pc::Segment& s : map) {
        if (s.kind != "header" && s.kind != "system" && s.kind != "tools" && s.kind != "tool_schema") {
            break;
        }
        lead_other = lead_other || s.kind != "header";
        if (lead_other) {
            anchor = s.end;
        }
    }
    if (anchor) {
        out.push_back(*anchor);
    }
    const auto last =
        std::find_if(map.rbegin(), map.rend(), [&](const pc::Segment& s) { return s.message >= 0 && s.end <= H; });
    if (last != map.rend()) {
        const auto first =
            std::find_if(map.begin(), map.end(), [&](const pc::Segment& s) { return s.message == last->message; });
        out.push_back(first->begin);
    }
    return out;
}

std::optional<std::int64_t> pre_token_point(
    const protocol::Prompt& prompt,
    std::span<const std::int32_t> ids,
    std::span<const std::int64_t> pos,
    const Codec& codec,
    std::int64_t b) {
    const auto* parts = std::get_if<protocol::Parts>(&prompt);
    if (parts == nullptr || pos.empty() || b < 1 || b > static_cast<std::int64_t>(parts->parts.size())) {
        return std::nullopt;
    }
    const auto end = static_cast<std::size_t>(b);
    std::size_t a = end;
    while (a > 0 && std::holds_alternative<std::string>(parts->parts[a - 1])) {
        --a;
    }
    if (a == end) {
        return std::nullopt;  // a special before H
    }
    std::string run;
    for (std::size_t i = a; i < end; ++i) {
        run += std::get<std::string>(parts->parts[i]);
    }
    // pos[a] is exact: a special or the prompt start comes before item a. s is a pre-token boundary, so with a
    // canonical encoding a token ends there.
    const std::size_t s = ttiom::join_start(run);
    auto q = static_cast<std::size_t>(pos[a]);
    for (std::size_t bytes = 0; q < ids.size();) {
        bytes += codec.token_bytes(ids[q]).size();
        if (bytes > s) {
            break;
        }
        ++q;
    }
    return static_cast<std::int64_t>(q);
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
    cpus_(o.cpus),
    device_sessions_(o.device_sessions),
    pending_(static_cast<std::size_t>(o.sessions)),
    residents_(static_cast<std::size_t>(o.sessions)) {
    store_ = std::make_shared<pc::Store>(
        o.ns,
        pc::Config{.host_bytes = o.host_bytes, .block_tokens = kBlock, .sweeper_cpus = o.cpus, .warn = o.warn},
        std::make_unique<pc::RetentionPolicy>(o.retention, o.warn));
}

CacheTargets PromptCache::targets(const Running& r, std::span<const std::int32_t> ids, std::int64_t R) {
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
    t.start = R;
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
    p.segments = segment_map(cache->segments, pos);
    for (const pc::Segment& s : p.segments) {
        ends.push_back(s.end);
    }
    p.marks = clean(marks, 0, P);
    t.marks = clean(std::move(marks), t.start, P);
    t.segments = clean(std::move(ends), t.start, P);
    t.keep = clean(kept_points(p.segments, cache->history_end ? at(*cache->history_end) : P), t.start, P);
    const auto b = cache->history_end.value_or(static_cast<std::int64_t>(pos.size()) - 1);
    if (const auto q = pre_token_point(r.request.prompt, ids, pos, r.codec, b); q && *q > t.start && *q <= P) {
        t.pre_token = q;
        std::erase(t.keep, *q);  // read exactly, one point per position
    }
    return t;
}

std::vector<Resident> PromptCache::residents() const {
    const std::lock_guard lock(resident_mutex_);
    return residents_;
}

const Resident& PromptCache::resident(std::int32_t session) const {
    return residents_.at(static_cast<std::size_t>(session));
}

void PromptCache::publish(std::int32_t session, const Resident& r) {
    const std::lock_guard lock(resident_mutex_);
    residents_.at(static_cast<std::size_t>(session)) = r;
}

// The records as the Step Thread sees them now: the idle ones' reach from the backend (another Session's chunk may
// have taken the shared chunk ring since a request ended). busy is begin()'s, cleared by end() or idle().
std::vector<Resident> PromptCache::residents_for(const Backend& backend) {
    const std::lock_guard lock(resident_mutex_);
    for (std::size_t s = 0; s < residents_.size(); ++s) {
        Resident& r = residents_[s];
        if (!r.busy) {
            r.reach = backend.point_reach(static_cast<std::int32_t>(s));
        }
    }
    return residents_;
}

CacheMatch PromptCache::lookup_for(
    std::span<const std::int32_t> prompt, const Request& q, std::span<const Resident> residents) {
    std::optional<std::string_view> entry;
    if (q.cache && q.cache->entry) {
        entry = *q.cache->entry;
    }
    return lookup(prompt, *store_, residents, LookupMode::admission, entry);
}

CacheMatch PromptCache::admit(std::span<const std::int32_t> prompt, const Request& q, Backend& backend) {
    return lookup_for(prompt, q, residents_for(backend));
}

std::int32_t PromptCache::free_session() const { return choose_session(CacheMatch{}, residents()); }

void PromptCache::open_ssd(const SsdSettings& o, std::unique_ptr<pc::ObjectReader> reads) {
    pc::SsdConfig cfg{
        .persist = o.persist,
        .fsync = o.fsync,
        .write_bytes_per_s = o.write_bytes_per_s,
        .writer_cpus = cpus_,
        .warn = warn_};
    for (const PromptCacheDir& d : o.dirs) {
        cfg.dirs.push_back({.path = d.path, .max_bytes = d.max_bytes});
    }
    ssd_reads_ = std::move(reads);
    fake_reads_ = dynamic_cast<const DelayedPreadReader*>(ssd_reads_.get());
    try {
        ssd_ = std::make_unique<pc::SsdTier>(*store_, std::move(cfg), *ssd_reads_);
        const std::lock_guard lock(link_->mutex);
        link_->tier = ssd_.get();
    } catch (const std::exception& e) {
        if (warn_) {
            for (const PromptCacheDir& d : o.dirs) {
                warn_(
                    "prompt_cache_dir_unusable",
                    "prompt_cache.ssd.dirs " + d.path.string() + ": " + e.what() + "; no SSD Tier");
            }
        }
        ssd_.reset();
    }
}

nlohmann::json PromptCache::ssd_ready() const {
    const pc::SsdStats st = ssd_->stats();
    std::uint64_t total = 0;
    nlohmann::json dirs = nlohmann::json::array();
    for (const pc::SsdDirStats& d : st.dirs) {
        total += d.limit;
        dirs.push_back({{"path", d.path.string()}, {"bytes", d.limit}});
    }
    return {{"bytes", total}, {"dirs", std::move(dirs)}};
}

std::optional<pc::SsdStats> PromptCache::ssd_stats() const {
    return ssd_ ? std::optional<pc::SsdStats>(ssd_->stats()) : std::nullopt;
}

pc::FlushResult PromptCache::flush_ssd() { return ssd_ ? ssd_->flush() : pc::FlushResult{}; }

void PromptCache::close_ssd() {
    {
        // Held across the destruction, which joins the writer before it cancels the fetches: a handle destroyed
        // meanwhile waits, and one that sees tier null only releases its Hold (SSD-STORE R2-1). No deadlock: the
        // dones take only their own mutex, and no holder of this one waits for queue_mutex or out_mutex.
        const std::lock_guard lock(link_->mutex);
        link_->tier = nullptr;
        ssd_.reset();
    }
    if (fake_reads_ == nullptr) {
        ssd_reads_.reset();
    }
}

Prefetch::Prefetch(std::shared_ptr<Link> link, pc::Hold hold) : link_(std::move(link)), hold_(std::move(hold)) {}

Prefetch::~Prefetch() { cancel(); }

void Prefetch::cancel() {
    if (!started_) {
        return;
    }
    {
        const std::lock_guard lock(state_->mutex);
        if (state_->done) {
            return;
        }
    }
    const std::lock_guard lock(link_->mutex);  // never the state's: the done takes it
    if (link_->tier != nullptr) {
        link_->tier->cancel(fetch_);  // on return its done has run
    }
}

const pc::FetchResult& Prefetch::finish() {
    if (!finished_) {
        cancel();
        finished_ = true;
    }
    const std::lock_guard lock(state_->mutex);
    return state_->result;
}

std::shared_ptr<Prefetch> PromptCache::prefetch(std::span<const std::int32_t> ids) {
    if (!ssd_ || ids.empty()) {
        return nullptr;
    }
    const pc::Chain c(store_->ns(), ids);
    pc::Match m = store_->lookup(c, {.max_position = -1, .covered = 0, .touch = false, .hold = true});
    if (m.hold.empty()) {
        return nullptr;
    }
    auto p = std::make_shared<Prefetch>(link_, std::move(m.hold));
    const auto objects = p->hold_.objects();
    if (std::all_of(objects.begin(), objects.end(), [](const pc::ObjectRef& o) { return o.host != nullptr; })) {
        return p;  // held only: all in the host Tier
    }
    // The done only records: it never takes queue_mutex or out_mutex, nor calls fetch or cancel (SSD-STORE R3-2,
    // R3-4).
    p->started_ = true;
    p->fetch_ = ssd_->fetch(p->hold_, [state = p->state_](const pc::FetchResult& r) {
        const std::lock_guard lock(state->mutex);
        state->result = r;
        state->done = true;
    });
    return p;
}

namespace {

const char* failure_name(pc::FetchFailure f) {
    switch (f) {
        case pc::FetchFailure::failed: return "failed";
        case pc::FetchFailure::corrupt: return "corrupt";
        case pc::FetchFailure::missing: return "missing";
    }
    return "failed";
}

std::string object_name(const pc::ObjectRef& o) {
    return std::string(o.kind == pc::ObjectKind::block ? "block" : "point") + " at " + std::to_string(o.position);
}

}  // namespace

void PromptCache::load(
    const Running& r,
    CacheMatch& m,
    std::span<const std::int32_t> prompt,
    std::chrono::steady_clock::time_point deadline,
    Prefetch* arrival) {
    const auto missing = [](const pc::Hold& h) {
        const auto o = h.objects();
        return static_cast<std::size_t>(
            std::find_if(o.begin(), o.end(), [](const pc::ObjectRef& x) { return !x.host; }) - o.begin());
    };
    const bool stored = m.cached_tokens > 0 && m.source != MatchSource::in_place;
    std::vector<pc::Key> loaded;  // the keys read from SSD for this Request, at arrival or now
    std::vector<pc::Key> bad;     // the objects not read: failed, corrupt, missing, timed out
    std::string first;            // the first one's file (or object) and cause
    const auto add_bad = [&](const pc::Key& key, const std::string& what) {
        if (std::find(bad.begin(), bad.end(), key) == bad.end()) {
            if (bad.empty()) {
                first = what;
            }
            bad.push_back(key);
        }
    };
    const auto add_result = [&](const pc::Hold& hold, const pc::FetchResult& res, bool timed_out) {
        const auto objects = hold.objects();
        for (const std::size_t i : res.loaded) {
            loaded.push_back(objects[i].key);
        }
        for (const auto& [i, f] : res.failed) {
            add_bad(
                objects[i].key,
                (res.first_failed_file.empty() ? object_name(objects[i]) : res.first_failed_file.string()) + " (" +
                    failure_name(f) + ")");
        }
        if (timed_out) {
            // FetchResult::skipped holds the late objects and those the host pool had no room for: one cause.
            for (const std::size_t i : res.skipped) {
                add_bad(objects[i].key, object_name(objects[i]) + " (timeout or no room)");
            }
        }
    };
    if (ssd_ && stored && missing(m.upload.hold) < m.upload.hold.objects().size()) {
        // The chain's objects still only on SSD; a read started at arrival is joined.
        struct Wait {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            pc::FetchResult result;
        };
        const auto w = std::make_shared<Wait>();
        const std::uint64_t id = ssd_->fetch(m.upload.hold, [w](const pc::FetchResult& res) {
            const std::lock_guard lock(w->mu);
            w->result = res;
            w->done = true;
            w->cv.notify_all();
        });
        bool timed_out = false;
        {
            std::unique_lock lock(w->mu);
            timed_out = !w->cv.wait_until(lock, deadline, [&] { return w->done; });
        }
        if (timed_out) {
            ssd_->cancel(id);  // on return its done has run
        }
        const std::lock_guard lock(w->mu);
        add_result(m.upload.hold, w->result, timed_out);
    }
    if (arrival != nullptr) {  // its reads this admission did not join end here
        add_result(arrival->hold(), arrival->finish(), false);
    }
    // The redo: the deepest match below the first held object without its payload, from what is present.
    const std::int64_t matched = m.matched_tokens;
    std::optional<Reference> reference = m.reference;
    const std::int32_t s = m.session;
    bool redone = false;
    while (m.cached_tokens > 0 && m.source != MatchSource::in_place) {
        const auto objects = m.upload.hold.objects();
        const std::size_t at = missing(m.upload.hold);
        if (at == objects.size()) {
            break;
        }
        const std::int64_t max_R = objects[at].position - 1;
        std::vector<Resident> rs = residents();
        for (std::size_t k = 0; k < rs.size(); ++k) {
            rs[k].busy = static_cast<std::int32_t>(k) != s;
        }
        std::optional<std::string_view> entry;
        if (r.request.cache && r.request.cache->entry) {
            entry = *r.request.cache->entry;
        }
        CacheMatch next = lookup(prompt, *store_, rs, LookupMode::admission, entry, max_R);
        m = std::move(next);  // the old Hold is released after the new one is taken
        redone = true;
    }
    if (redone) {
        m.matched_tokens = std::max(matched, m.matched_tokens);
        if (reference) {
            m.reference = std::move(reference);
        }
    }
    if (m.cached_tokens > 0 && m.source != MatchSource::in_place) {
        for (const pc::ObjectRef& o : m.upload.hold.objects()) {
            if (std::find(loaded.begin(), loaded.end(), o.key) != loaded.end()) {
                m.tier = protocol::Tier::ssd;
                break;
            }
        }
    }
    if (!bad.empty() && warn_) {
        warn_(
            "prompt_cache_read_failed",
            r.request.id + ": " + std::to_string(bad.size()) + " Prompt Cache object" + (bad.size() == 1 ? "" : "s") +
                " not read from SSD, the first " + first + "; restored from position " +
                std::to_string(m.cached_tokens));
    }
}

bool PromptCache::restore(const Running& r, const CacheMatch& m, std::span<const std::int32_t> prompt) {
    const std::int64_t R = m.cached_tokens;
    const std::int64_t from = std::max<std::int64_t>(0, R - 3);
    const auto tail = prompt.subspan(static_cast<std::size_t>(from), static_cast<std::size_t>(R - from));
    if (m.source == MatchSource::in_place) {
        r.backend.restore(r.session, R, tail, {});
        return true;
    }
    // A second guard (the Tier checked the headers): each payload's size (the store compared the token ids at lookup).
    const auto objects = m.upload.hold.objects();
    for (const pc::ObjectRef& o : objects) {
        const std::uint64_t want = o.kind == pc::ObjectKind::block
                                       ? rows_bytes(layout_, o.position - kBlock, o.position)
                                       : point_payload_bytes(layout_, o.position, kBlock);
        if (!o.host || o.host->size() != want) {
            store_->discard(o.kind, o.key);
            if (warn_) {
                warn_(
                    "prompt_cache_restore_failed",
                    r.request.id + ": the " + (o.kind == pc::ObjectKind::block ? "Block" : "point") + " at " +
                        std::to_string(o.position) + " failed its check (" +
                        std::to_string(o.host ? o.host->size() : 0) + " bytes, not " + std::to_string(want) +
                        "); dropped");
            }
            return false;
        }
    }
    const std::int64_t e = m.upload.from;
    const auto write = [&](std::int64_t begin, std::int64_t end, std::span<const std::byte> rows) {
        const std::int64_t first = std::max(begin, e);
        if (first >= end) {
            return;
        }
        if (first == begin) {
            r.backend.write_rows(r.session, first, end, rows);
        } else {
            r.backend.write_rows(r.session, first, end, slice_rows(layout_, begin, end, first, rows));
        }
    };
    std::span<const std::byte> ring;
    for (const pc::ObjectRef& o : objects) {
        const std::span<const std::byte> bytes = o.host->span();
        if (o.kind == pc::ObjectKind::block) {
            write(o.position - kBlock, o.position, bytes);
            continue;
        }
        const std::size_t ring_bytes = point_bytes(layout_, R);
        ring = bytes.first(ring_bytes);
        write(R / kBlock * kBlock, R, bytes.subspan(ring_bytes));
    }
    r.backend.restore(r.session, R, tail, ring);
    return true;
}

std::chrono::steady_clock::time_point PromptCache::begin(
    const Running& r, CacheMatch* m, std::uint64_t admission, std::span<const std::int32_t> prompt) {
    const std::int32_t s = r.session;
    {  // first: the reader must never see the Session resident once its KV changes
        const std::lock_guard lock(resident_mutex_);
        residents_.at(static_cast<std::size_t>(s)).busy = true;
    }
    if (m && m->cached_tokens > 0 && !restore(r, *m, prompt)) {
        // One more lookup without the dropped object, for this Session alone.
        std::vector<Resident> rs = residents();
        for (std::size_t k = 0; k < rs.size(); ++k) {
            rs[k].busy = k != static_cast<std::size_t>(s);
        }
        const std::int64_t matched = m->matched_tokens;
        *m = lookup_for(prompt, r.request, rs);
        m->matched_tokens = std::max(matched, m->matched_tokens);
        if (m->cached_tokens > 0 && !restore(r, *m, prompt)) {
            CacheMatch none{.prompt_tokens = m->prompt_tokens, .blocks = m->blocks, .session = s};
            none.matched_tokens = m->matched_tokens;
            none.reference = std::move(m->reference);
            *m = std::move(none);
        }
    }
    const std::int64_t R = m ? m->cached_tokens : 0;
    if (R == 0) {
        r.backend.reset(s);
    }
    const auto restored = std::chrono::steady_clock::now();
    const auto tokens = prompt.first(static_cast<std::size_t>(R));
    publish(
        s,
        {.tokens = std::make_shared<const std::vector<std::int32_t>>(tokens.begin(), tokens.end()),
         .position = R,
         .reach = r.backend.point_reach(s),
         .busy = true,
         .last_used = static_cast<std::int64_t>(admission),
         .stored = 0});
    return restored;
}

void PromptCache::idle(std::int32_t session) {
    const std::lock_guard lock(resident_mutex_);
    residents_.at(static_cast<std::size_t>(session)).busy = false;
}

std::optional<PromptCache::PointRead> PromptCache::read_point(
    Backend& backend, std::int32_t session, const pc::Chain& c, PlannedPoint point) {
    const std::int64_t R = point.position;
    PointRead out{.ref = {.position = static_cast<std::int32_t>(R), .kind = store_kind(point.kind)}};
    // A point the store holds already (a repeated prompt) is named by the Turn, not read again.
    if (const auto o = store_->object(pc::ObjectKind::point, c.at(static_cast<std::int32_t>(R)));
        o && o->object.tiers != 0) {
        return out;
    }
    const std::uint64_t ring = point_bytes(layout_, R);
    std::optional<pc::Buffer> buf = store_->allocate(point_payload_bytes(layout_, R, kBlock));
    if (!buf) {
        return std::nullopt;
    }
    const std::span<std::byte> bytes = buf->span();
    backend.read_point(session, R, bytes.first(ring));
    const std::int64_t tail = R / kBlock * kBlock;
    if (tail < R) {
        backend.read_rows(session, tail, R, bytes.subspan(ring));
    }
    out.object.emplace(pc::NewObject{
        .kind = pc::ObjectKind::point, .position = static_cast<std::int32_t>(R), .payload = std::move(*buf)});
    return out;
}

void PromptCache::save_point(const Running& r, Pending& p, const pc::Chain& c, PlannedPoint point) {
    const std::int64_t R = point.position;
    if (std::any_of(p.points.begin(), p.points.end(), [&](const pc::PointRef& q) { return q.position == R; })) {
        return;  // one point per position
    }
    std::optional<PointRead> read = read_point(r.backend, r.session, c, point);
    if (!read) {
        p.dropped.push_back(std::string("the point at ") + std::to_string(R));
        return;
    }
    p.points.push_back(read->ref);
    if (read->object) {
        p.stored_bytes += read->object->payload.size();
        p.objects.push_back(std::move(*read->object));
    }
}

void PromptCache::after_call(const Running& r, std::span<const PlannedPoint> points) {
    Pending& p = pending_.at(static_cast<std::size_t>(r.session));
    if (!p.targets.on || points.empty()) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (const PlannedPoint& point : points) {
        save_point(r, p, *p.chain, point);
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
    const std::int64_t fed = std::min<std::int64_t>(F, static_cast<std::int64_t>(head.size()));
    // Its KV is final here: idle (resident for cache commands) from now on; last_used is its admission.
    Resident chain = resident(r.session);
    chain.busy = false;
    chain.tokens = std::make_shared<const std::vector<std::int32_t>>(head.begin(), head.begin() + fed);
    chain.position = fed;
    chain.reach = r.backend.point_reach(r.session);
    chain.stored = 0;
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
        publish(r.session, chain);
        return out;
    }
    const pc::Chain c(store_->ns(), head);
    if (const auto point = final_point(p.targets, F, r.backend.point_reach(r.session))) {
        save_point(r, p, c, *point);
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
    for (const std::int64_t m : p.marks) {
        if (m <= prompt) {  // a request cut short keeps only the marks inside its stored tokens
            turn.marks.push_back(static_cast<std::int32_t>(m));
        }
    }
    if (cache && cache->ttl_s) {
        turn.ttl = *cache->ttl_s ? pc::Ttl{.mode = pc::Ttl::fixed, .seconds = static_cast<double>(**cache->ttl_s)}
                                 : pc::Ttl{.mode = pc::Ttl::never};
    }
    const pc::TurnRecord record{.prompt_end = turn.history_end, .prompt_tokens = prompt, .generation_end = kv};
    const pc::Committed done = store_->commit(std::move(turn));
    if (!done.id.empty() && cache && cache->entry) {
        remember(
            done.id,
            {.request = r.request.id,
             .session = r.session,
             .admission = chain.last_used,
             .turn = done.turn,
             .record = record});
    }
    nlohmann::json points = nlohmann::json::array();
    if (!done.id.empty()) {
        out.cache.entry = done.id;
        std::int64_t stored = 0;
        for (const pc::PointRef& q : p.points) {
            points.push_back({q.position, point_kind_name(q.kind)});
            stored = std::max<std::int64_t>(stored, q.position);
        }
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
    publish(r.session, chain);
    return out;
}

void PromptCache::remember(const std::string& entry, LastTurn last) {
    last_turns_.insert_or_assign(entry, std::move(last));
    if (last_turns_.size() <= prune_at_) {
        return;
    }
    std::set<std::string, std::less<>> live;
    for (const pc::EntryInfo& e : store_->entries()) {
        live.insert(e.entry.id);
    }
    std::erase_if(last_turns_, [&](const auto& kv) { return !live.contains(kv.first); });
    prune_at_ = std::max<std::size_t>(64, 2 * last_turns_.size());
}

const PromptCache::LastTurn* PromptCache::last_turn(const pc::EntryInfo& info, std::string_view request) const {
    const auto it = last_turns_.find(info.entry.id);
    if (it == last_turns_.end()) {
        return nullptr;
    }
    const LastTurn& last = it->second;
    const std::vector<pc::TurnRecord>& turns = info.entry.turns;
    if (last.request != request || turns.size() != static_cast<std::size_t>(last.turn) + 1) {
        return nullptr;
    }
    const pc::TurnRecord& t = turns.back();
    const bool same = t.prompt_end == last.record.prompt_end && t.prompt_tokens == last.record.prompt_tokens &&
                      t.generation_end == last.record.generation_end;
    return same ? &last : nullptr;
}

PromptCache::RenderPoint PromptCache::render_point(
    const LastTurn& last, const pc::EntryInfo& info, std::int64_t D, Backend& backend) {
    const pc::Entry& e = info.entry;
    const std::int64_t H = last.record.prompt_end, F = e.kv_tokens;
    // The position used: H for a D at or before it, F (the Session's position) for one at or past it, else D. A point
    // the Entry holds there is the answer, at any parity (prompt_end sits at an odd H when the history ends there).
    // Backend::read_point takes an odd R only at the Session's position (POINTS' parity rule), so a point still to be
    // read at an odd position below F is read at the even one before it.
    const auto held = [&](std::int64_t at) {
        return std::any_of(e.points.begin(), e.points.end(), [&](const pc::PointRef& p) { return p.position == at; });
    };
    std::int64_t u = std::clamp(D, H, F);
    if (u % 2 != 0 && u != F && !held(u)) {
        --u;
    }
    if (held(u)) {
        return {.status = PointStatus::exists, .point = u};
    }
    const Resident chain = resident(last.session);
    const auto kv = std::span<const std::int32_t>(e.tokens).first(static_cast<std::size_t>(F));
    if (chain.busy || chain.last_used != last.admission || !std::ranges::equal(chain.ids(), kv)) {
        return {.status = PointStatus::session_reused};
    }
    if (u < backend.point_reach(last.session)) {
        return {.status = PointStatus::out_of_reach};
    }
    const pc::Chain c(store_->ns(), e.tokens);
    std::optional<PointRead> read = read_point(backend, last.session, c, {.position = u, .kind = PointKind::render});
    if (!read) {
        if (warn_) {
            warn_(
                "prompt_cache_save_failed",
                last.request + ": the host Tier is full; not stored: the render point at " + std::to_string(u));
        }
        return {.status = PointStatus::dropped};
    }
    std::vector<pc::NewObject> objects;
    if (read->object) {
        objects.push_back(std::move(*read->object));
    }
    const pc::Status st = store_->add_points(e.id, c, {read->ref}, std::move(objects));
    if (st != pc::Status::ok) {
        return {.status = PointStatus::stale};
    }
    return {.status = PointStatus::saved, .point = u};
}

std::optional<std::int32_t> PromptCache::resident(std::span<const std::int32_t> tokens, std::int32_t kv_tokens) const {
    if (kv_tokens <= 0 || static_cast<std::size_t>(kv_tokens) > tokens.size()) {
        return std::nullopt;
    }
    const auto kv = tokens.first(static_cast<std::size_t>(kv_tokens));
    const std::lock_guard lock(resident_mutex_);
    for (std::size_t s = 0; s < residents_.size(); ++s) {
        if (!residents_[s].busy && std::ranges::equal(residents_[s].ids(), kv)) {
            return static_cast<std::int32_t>(s);
        }
    }
    return std::nullopt;
}

}  // namespace ttiom::engine::detail
