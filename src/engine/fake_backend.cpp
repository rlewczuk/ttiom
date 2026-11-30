// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/fake_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "dense/sampling.hpp"
#include "engine/cache_reads.hpp"
#include "engine/kv_reach.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/hostcache/host_cache.hpp"

namespace ttiom::engine {

namespace {

// The first output of the standard splitmix64 generator seeded with x (as src/dense/sampling.cpp's).
std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Per row fed and per tick (spec § FakeBackend, Counters).
constexpr std::uint64_t routed_per_row = 240;
constexpr std::uint64_t hot_per_row = 120;
constexpr std::size_t max_part = 16;    // decode and score parts
constexpr std::size_t max_prompt = 32;  // a short prompt's part
constexpr std::size_t max_rows = 32;    // a window's rows

// The ids fake.markup_logit sets: the bytes '<', '/', '"' (byte b is id 3 + b) and ｜DSML｜.
constexpr std::array<std::size_t, 4> markup_ids{3 + '<', 3 + '/', 3 + '"', 265};

std::optional<float> read_markup_logit(const Config& config) {
    const auto& v = config.value("fake.markup_logit");
    if (v.is_null()) {
        return std::nullopt;
    }
    return static_cast<float>(v.get<double>());
}

// The KV layout (006-CACHE/KV-IO spec § FakeBackend): the device's sources, every row and state 16 B.
struct KvSrc {
    std::int32_t layer, ratio;
};
constexpr std::array<KvSrc, 4> kSources{{{2, 2}, {8, 2}, {14, 2}, {20, 1}}};
constexpr std::size_t kRatio1 = 3;  // the source whose rows give every digest
constexpr std::int32_t kRingLayers = 40;
constexpr std::int64_t kRingPositions = 127;
constexpr std::size_t kRow = 16;
enum class RowKind : std::uint64_t { kv = 1, key = 2, ring = 3, state = 4 };

std::uint64_t tag(RowKind kind, std::int32_t layer) {
    return (static_cast<std::uint64_t>(kind) << 32) | static_cast<std::uint64_t>(layer);
}

// A row [d, splitmix64(d ⊕ tag)].
void put_row(std::span<std::byte> out, std::uint64_t d, std::uint64_t t) {
    const std::uint64_t mac = splitmix64(d ^ t);
    std::memcpy(out.data(), &d, 8);
    std::memcpy(out.data() + 8, &mac, 8);
}

// The row's d when it has the form of a row of tag t.
std::optional<std::uint64_t> get_row(std::span<const std::byte> in, std::uint64_t t) {
    std::uint64_t d = 0;
    std::uint64_t mac = 0;
    std::memcpy(&d, in.data(), 8);
    std::memcpy(&mac, in.data() + 8, 8);
    if (mac != splitmix64(d ^ t)) {
        return std::nullopt;
    }
    return d;
}

std::size_t read_sweep_tokens(const Config& config, std::size_t chunk) {
    const auto& v = config.value("prefill.sweep_tokens");
    return v.is_string() ? chunk : v.get<std::size_t>();
}

}  // namespace

FakeBackend::FakeBackend(const Config& config, Notices& notices) :
    notices_(notices),
    salt_(static_cast<std::uint64_t>(config.get_int("fake.salt"))),
    eos_after_(config.get_int("fake.eos_after")),
    tie_(config.get_bool("fake.tie_logits")),
    kv_logits_(config.get_bool("fake.kv_logits")),
    special_logit_(static_cast<float>(config.get_number("fake.special_logit"))),
    markup_logit_(read_markup_logit(config)),
    step_ms_(config.get_int("fake.step_ms")),
    hang_at_(config.get_int("fake.hang_at_step")),
    throw_at_(config.get_int("fake.throw_at_step")),
    warn_at_(config.get_int("fake.warn_at_step")),
    join_at_(config.get_int("fake.join_at_step")),
    join_marks_(config.get_int("fake.join_marks")),
    join_every_ms_(config.get_int("fake.join_every_ms")),
    join_stall_(config.get_bool("fake.join_stall")),
    chunk_(static_cast<std::size_t>(config.get_int("prefill.chunk_tokens"))),
    sweep_(read_sweep_tokens(config, chunk_)),
    max_context_(config.get_int("context_length")),
    sessions_(kv_sets(config)),
    running_(static_cast<std::int32_t>(config.get_int("sessions"))),
    profile_writes_(!config.placement().profile.read_only && !config.placement().profile.shipped_only),
    prompt_cache_bytes_(!prompt_cache_wanted(config) ? 0 : config.prompt_cache_host_mib().value_or(4096) << 20),
    prompt_cache_source_(config.prompt_cache_host_mib() ? "set" : "host_cache"),
    prompt_cache_dirs_(
        prompt_cache_wanted(config)
            ? prepare_cache_dirs(
                  config.prompt_cache_ssd_dirs(),
                  [&notices](std::string_view code, std::string_view message) { notices.warning(code, message); })
            : std::vector<PromptCacheDir>{}),
    aux_cpus_(config.get_cpus("threads.aux_cpus")),
    seqs_(static_cast<std::size_t>(sessions_)),
    breakdown_(perf::Breakdown::Options{
        .timed = config.get_bool("perf.breakdown"),
        .sync_segments = config.get_bool("perf.sync_segments"),
        .layer_events = config.get_bool("perf.layer_events")}),
    picks_(static_cast<std::size_t>(sessions_)) {
    reach_ =
        std::make_unique<KvReach>(sessions_, 128 + std::max<std::int64_t>(32, static_cast<std::int64_t>(chunk_)), 0);
}

FakeBackend::~FakeBackend() {
    std::vector<std::thread> loaders;
    {
        const std::lock_guard lock(mutex_);
        loaders.swap(loaders_);
    }
    for (auto& t : loaders) {
        t.join();
    }
}

void FakeBackend::logits(
    std::uint64_t salt,
    std::int64_t eos_after,
    bool tie,
    std::int64_t p,
    std::int32_t x,
    std::uint64_t g,
    std::span<float> row,
    float special_logit,
    std::optional<float> markup_logit) {
    if (row.size() != static_cast<std::size_t>(vocab)) {
        throw std::invalid_argument(
            "FakeBackend::logits: the row has " + std::to_string(row.size()) + " values, not " + std::to_string(vocab));
    }
    const std::uint64_t base =
        splitmix64(splitmix64(splitmix64(salt) ^ static_cast<std::uint64_t>(p)) ^ static_cast<std::uint64_t>(x));
    constexpr std::int32_t first_byte = 3;
    constexpr std::int32_t end_byte = first_byte + 256;
    for (std::int32_t id = first_byte; id < end_byte; ++id) {
        const std::uint64_t h = splitmix64(base ^ static_cast<std::uint64_t>(id));
        // 24 bits times 2^-20 minus 8: exact in fp32.
        const float v = static_cast<float>(static_cast<double>(h >> 40) * 0x1p-24 * 16 - 8);
        row[static_cast<std::size_t>(id)] = tie ? std::round(v) : v;
    }
    row[0] = -30.0f;
    row[1] = eos_after >= 0 && g >= static_cast<std::uint64_t>(eos_after) ? 30.0f : -30.0f;
    row[2] = -30.0f;
    std::fill(row.begin() + end_byte, row.end(), special_logit);  // the chat template's special tokens
    if (markup_logit) {
        for (const std::size_t id : markup_ids) {
            row[id] = tie ? std::round(*markup_logit) : *markup_logit;
        }
    }
}

ModelInfo FakeBackend::info() const {
    return {
        .vocab = vocab,
        .bos = 0,
        .eos = 1,
        .max_context = max_context_,
        .kv_mib = 0,
        .cache_slots = 0,
        .sessions = running_,
        .chunk_tokens = static_cast<std::int64_t>(chunk_),
        .sweep_tokens = static_cast<std::int64_t>(sweep_),
        .kv_identity = "fake\nfake.salt=" + std::to_string(salt_),
        .prompt_cache_host_bytes = prompt_cache_bytes_,
        .prompt_cache_host_source = prompt_cache_bytes_ == 0 ? "" : prompt_cache_source_,
        .kv_sets = sessions_,
        .prompt_cache_ssd_dirs = prompt_cache_dirs_};
}

void FakeBackend::load_initial_experts(bool wait) {
    {
        const std::lock_guard lock(mutex_);
        record_.initial_loads.push_back(wait);
        if (!wait) {
            loaders_.emplace_back([this] {
                notices_.cache_loaded(0, 0, 0);
                notices_.host_cache_loaded({.ms = 0, .experts = 0, .failed = 0, .bytes = 0});
            });
            // Started on the Step Thread (Engine::run): pinned from here, so it never runs on threads.step_cpu.
            dense::detail::name_and_pin(loaders_.back(), "fake_loads", aux_cpus_);
            return;
        }
    }
    notices_.cache_loaded(0, 0, 0);
    notices_.host_cache_loaded({.ms = 0, .experts = 0, .failed = 0, .bytes = 0});
}

FakeBackend::Sequence& FakeBackend::seq(std::int32_t session) {
    return const_cast<Sequence&>(std::as_const(*this).seq(session));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
}

const FakeBackend::Sequence& FakeBackend::seq(std::int32_t session) const {
    if (session < 0 || session >= sessions_) {
        throw std::invalid_argument(
            "FakeBackend: session " + std::to_string(session) + " outside [0, " + std::to_string(sessions_) + ")");
    }
    return seqs_[static_cast<std::size_t>(session)];
}

void FakeBackend::reset(std::int32_t session) {
    Sequence& s = seq(session);
    s.position = 0;
    s.generated = 0;
    s.has_row = false;
    s.prompt_open = false;
    s.prompt_chunks = 0;
    s.digests.clear();
    s.write_pending = false;
    s.written.clear();
    reach_->reset(session);
    const std::lock_guard lock(mutex_);
    ++record_.resets;
    record_.reset_log.push_back({.session = session, .after_step = next_step_});
    picks_[static_cast<std::size_t>(session)] = {};
}

std::int64_t FakeBackend::position(std::int32_t session) const { return seq(session).position; }

void FakeBackend::check_feed(const Sequence& s, std::span<const std::int32_t> ids) const {
    if (ids.empty()) {
        throw std::invalid_argument("FakeBackend: no ids to feed");
    }
    if (s.position + static_cast<std::int64_t>(ids.size()) > max_context_) {
        throw std::invalid_argument(
            "FakeBackend: feeding " + std::to_string(ids.size()) + " ids at position " + std::to_string(s.position) +
            " passes context_length " + std::to_string(max_context_));
    }
}

// Decision 4: the step number is taken when the step starts, so each *_at_step fires once.
std::uint64_t FakeBackend::begin_step() {
    const std::uint64_t step = next_step_++;
    const auto n = static_cast<std::int64_t>(step);
    if (n == hang_at_) {
        std::unique_lock lock(mutex_);
        hang_cv_.wait(lock, [this] { return hang_released_; });
    }
    if (n == join_at_) {  // joined reads landing every join_every_ms, each a progress mark; then a stall, if asked
        for (std::int64_t k = 0; k < join_marks_; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(join_every_ms_));
            notices_.step_progress();
        }
        if (join_stall_) {
            std::unique_lock lock(mutex_);
            hang_cv_.wait(lock, [this] { return hang_released_; });
        }
    }
    if (n == throw_at_) {
        throw DeviceError("fake.throw_at_step " + std::to_string(n));
    }
    if (n == warn_at_) {
        {
            const std::lock_guard lock(mutex_);
            ++counters_.promotion_failures;
        }
        notices_.warning("promotion_failed", "fake.warn_at_step " + std::to_string(n));
    }
    {
        const std::lock_guard lock(mutex_);
        ++record_.steps;
    }
    breakdown_.step();
    breakdown_.writes(perf::Write::p, 1);
    if (step_ms_ > 0) {
        const auto t0 = breakdown_.now();
        {
            const perf::Scope s(&breakdown_, perf::Part::device_a);
            std::this_thread::sleep_for(std::chrono::milliseconds(step_ms_));
        }
        if (breakdown_.sync_segments()) {
            const double each =
                std::chrono::duration<double, std::milli>(breakdown_.now() - t0).count() / (2 * perf::kLayers + 1);
            perf::SegmentTimes& seg = breakdown_.segments();
            seg.a_ms.fill(each);
            seg.b_ms.fill(each);
            seg.h_ms = each;
        }
    }
    if (breakdown_.layer_events()) {
        // Event e of layer L at e + L / 100 ms: increasing in the order of perf::Event, one value per layer.
        for (std::size_t l = 0; l < perf::kLayers; ++l) {
            for (std::size_t e = 0; e < perf::kEvents; ++e) {
                breakdown_.segments().events[l][e] = static_cast<float>(e) + (static_cast<float>(l) / 100.0F);
            }
        }
    }
    return step;
}

void FakeBackend::row(const Sequence& s, std::int64_t p, std::int32_t x, std::span<float> out) const {
    const std::uint64_t salt = kv_logits_ ? salt_ ^ s.digests[static_cast<std::size_t>(p)] : salt_;
    logits(salt, eos_after_, tie_, p, x, s.generated, out, special_logit_, markup_logit_);
}

void FakeBackend::extend(Sequence& s, std::span<const std::int32_t> ids) const {
    std::uint64_t d = s.digests.empty() ? splitmix64(salt_) : s.digests.back();
    auto q = static_cast<std::uint64_t>(s.digests.size());
    for (const std::int32_t x : ids) {
        d = splitmix64(d + static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL + q++);
        s.digests.push_back(d);
    }
}

void FakeBackend::count_rows(std::int32_t session, std::size_t rows) {
    const std::lock_guard lock(mutex_);
    counters_.routed_picks += routed_per_row * rows;
    counters_.hot_picks += hot_per_row * rows;
    Picks& p = picks_[static_cast<std::size_t>(session)];
    p.routed_picks += routed_per_row * rows;
    p.hot_picks += hot_per_row * rows;
}

void FakeBackend::tick() {
    const std::lock_guard lock(mutex_);
    ++record_.ticks;
    ++counters_.promotions;
    ++counters_.evictions;
}

// The prompt opens at its first chunk or part.
void FakeBackend::feed_prompt(Sequence& s, std::uint64_t step) {
    if (!s.prompt_open) {
        s.prompt_open = true;
        s.prompt_start = s.position;
        s.prompt_chunks = 0;
    }
    s.prompt_step = step;
}

void FakeBackend::prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) {
    Sequence& s = seq(session);
    check_feed(s, ids);
    if (full_from != 0) {  // it reports layer_skip_tail 0
        throw std::invalid_argument("FakeBackend::prefill: full_from " + std::to_string(full_from) + ", not 0");
    }
    if (ids.size() > sweep_) {
        throw std::invalid_argument(
            "FakeBackend::prefill: a chunk of " + std::to_string(ids.size()) + " ids, more than " +
            std::to_string(sweep_));
    }
    check_not_written(s, "prefill");
    const std::uint64_t step = begin_step();
    feed_prompt(s, step);
    ++s.prompt_chunks;
    extend(s, ids);
    reach_->fed(session, static_cast<std::int64_t>(ids.size()), false);
    s.position += static_cast<std::int64_t>(ids.size());
    count_rows(session, ids.size());
    // Only the last fed row is ever read (by sample): the inner rows are not computed.
    {
        const perf::Scope d(&breakdown_, perf::Part::dispatch);
        row(s, s.position - 1, ids.back(), s.last_row);
    }
    s.has_row = true;
    const std::lock_guard lock(mutex_);
    record_.chunks.push_back({.session = session, .step = step, .length = ids.size()});
}

void FakeBackend::end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) {
    Sequence& s = seq(session);
    if (completed) {
        tick();
    }
    const FakePrefill p{
        .start = s.prompt_open ? s.prompt_start : s.position,
        .tokens = static_cast<std::size_t>(prompt_tokens),
        .chunks = s.prompt_open ? s.prompt_chunks : 0,
        .completed = completed,
        .session = session,
        .step = s.prompt_step};
    s.prompt_open = false;
    s.prompt_chunks = 0;
    const std::lock_guard lock(mutex_);
    record_.prefills.push_back(p);
}

void FakeBackend::window(std::span<const Part> parts) {
    if (parts.empty()) {
        throw std::invalid_argument("FakeBackend::window: no parts");
    }
    const auto v = static_cast<std::size_t>(vocab);
    std::size_t rows = 0;
    bool ticks = false;
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    for (const Part& p : parts) {
        const Sequence& s = seq(p.session);
        if (seen[static_cast<std::size_t>(p.session)]) {
            throw std::invalid_argument("FakeBackend::window: two parts of session " + std::to_string(p.session));
        }
        seen[static_cast<std::size_t>(p.session)] = true;
        check_feed(s, p.ids);
        check_not_written(s, "window");
        const std::size_t limit = p.kind == PartKind::prompt ? max_prompt : max_part;
        if (p.ids.size() > limit) {
            throw std::invalid_argument(
                "FakeBackend::window: a part of " + std::to_string(p.ids.size()) + " ids, more than " +
                std::to_string(limit));
        }
        const std::size_t want = p.kind == PartKind::score ? p.ids.size() * v : 0;
        if (p.logits.size() != want) {
            throw std::invalid_argument(
                "FakeBackend::window: " + std::to_string(p.logits.size()) + " logits for " +
                std::to_string(p.ids.size()) + " ids");
        }
        rows += p.ids.size();
        ticks = ticks || p.kind != PartKind::prompt;
    }
    if (rows > max_rows) {
        throw std::invalid_argument("FakeBackend::window: " + std::to_string(rows) + " rows, more than 32");
    }
    const std::uint64_t step = begin_step();
    std::vector<FakeWindow> records;
    {
        const perf::Scope dispatch(&breakdown_, perf::Part::dispatch);
        for (const Part& p : parts) {
            Sequence& s = seq(p.session);
            const std::int64_t start = s.position;
            extend(s, p.ids);
            if (p.kind == PartKind::score) {
                for (std::size_t i = 0; i < p.ids.size(); ++i) {
                    row(s, start + static_cast<std::int64_t>(i), p.ids[i], p.logits.subspan(i * v, v));
                }
                const auto last = p.logits.subspan((p.ids.size() - 1) * v, v);
                s.last_row.assign(last.begin(), last.end());
            } else {
                row(s, start + static_cast<std::int64_t>(p.ids.size()) - 1, p.ids.back(), s.last_row);
            }
            if (p.kind == PartKind::prompt) {
                feed_prompt(s, step);
            }
            s.has_row = true;
            reach_->fed(p.session, static_cast<std::int64_t>(p.ids.size()), false);
            s.position += static_cast<std::int64_t>(p.ids.size());
            count_rows(p.session, p.ids.size());
            records.push_back(
                {.start = start,
                 .length = p.ids.size(),
                 .all_logits = p.kind == PartKind::score,
                 .session = p.session,
                 .step = step});
        }
    }
    if (ticks) {
        tick();
    }
    const std::lock_guard lock(mutex_);
    record_.windows.insert(record_.windows.end(), records.begin(), records.end());
}

void FakeBackend::sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) {
    if (out.size() != rows.size()) {
        throw std::invalid_argument(
            "FakeBackend::sample: " + std::to_string(out.size()) + " outputs for " + std::to_string(rows.size()) +
            " rows");
    }
    std::vector<bool> seen(static_cast<std::size_t>(sessions_));
    for (const SampleRow& r : rows) {
        const Sequence& s = seq(r.session);
        if (seen[static_cast<std::size_t>(r.session)]) {
            throw std::invalid_argument("FakeBackend::sample: two rows of session " + std::to_string(r.session));
        }
        seen[static_cast<std::size_t>(r.session)] = true;
        check_not_written(s, "sample");
        if (!s.has_row) {
            throw std::logic_error("FakeBackend::sample: no row fed since the last reset or restore");
        }
    }
    const perf::Scope sampling(&breakdown_, perf::Part::sampling);
    breakdown_.readback();
    const std::uint64_t last_step = next_step_ > 0 ? next_step_ - 1 : 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const SampleRow& r = rows[i];
        Sequence& s = seq(r.session);
        const dense::Sampling d{
            .temperature = r.sampling.temperature,
            .top_p = r.sampling.top_p,
            .top_k = r.sampling.top_k,
            .seed = r.sampling.seed};
        out[i] = dense::sample_logits(s.last_row, d, static_cast<std::int64_t>(r.step), r.allowed);
        ++s.generated;
    }
    const std::lock_guard lock(mutex_);
    for (const SampleRow& r : rows) {
        record_.samples.push_back({.session = r.session, .step = last_step});
    }
}

void FakeBackend::check_not_written(const Sequence& s, const char* call) const {
    if (s.write_pending) {
        throw std::logic_error(
            std::string("FakeBackend::") + call + ": session " + std::to_string(&s - seqs_.data()) +
            " has rows written since its last restore or reset");
    }
}

KvLayout FakeBackend::kv_layout() const {
    KvLayout l{.format = 1};
    for (const KvSrc& k : kSources) {
        l.sources.push_back({.layer = k.layer, .ratio = k.ratio, .kv_row_bytes = kRow, .key_row_bytes = kRow});
    }
    l.ring_layers = kRingLayers;
    l.ring_positions = static_cast<std::int32_t>(kRingPositions);
    l.ring_row_bytes = kRow;
    l.state_bytes = kRow;
    return l;
}

std::int64_t FakeBackend::point_reach(std::int32_t session) const {
    (void)seq(session);
    return reach_->point_reach(session);
}

namespace {

void check_rows(
    const char* call, std::int64_t first, std::int64_t end, std::int64_t limit, std::size_t bytes, std::size_t want) {
    if (first < 0 || first % 2 != 0 || first >= end || end > limit) {
        throw std::invalid_argument(
            std::string("FakeBackend::") + call + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") need an even first and first < end <= " + std::to_string(limit));
    }
    if (bytes != want) {
        throw std::invalid_argument(
            std::string("FakeBackend::") + call + ": " + std::to_string(bytes) + " bytes, not " + std::to_string(want));
    }
}

}  // namespace

void FakeBackend::read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    const Sequence& s = seq(session);
    check_rows("read_rows", first, end, s.position, out.size(), first < end ? rows_bytes(kv_layout(), first, end) : 0);
    check_not_written(s, "read_rows");
    {
        const std::lock_guard lock(mutex_);
        ++record_.kv_reads;
    }
    std::size_t at = 0;
    for (const KvSrc& k : kSources) {
        for (const RowKind kind : {RowKind::kv, RowKind::key}) {
            for (std::int64_t j = first / k.ratio; j < end / k.ratio; ++j) {
                put_row(
                    out.subspan(at, kRow),
                    s.digests[static_cast<std::size_t>((j + 1) * k.ratio - 1)],
                    tag(kind, k.layer));
                at += kRow;
            }
        }
    }
}

void FakeBackend::write_rows(
    std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    Sequence& s = seq(session);
    check_rows(
        "write_rows",
        first,
        end,
        max_context_,
        in.size(),
        first < end && first >= 0 ? rows_bytes(kv_layout(), first, end) : 0);
    // Every row's form before any change.
    std::vector<std::uint64_t> ds;
    ds.reserve(in.size() / kRow);
    std::size_t at = 0;
    for (std::size_t k = 0; k < kSources.size(); ++k) {
        for (const RowKind kind : {RowKind::kv, RowKind::key}) {
            for (std::int64_t j = first / kSources[k].ratio; j < end / kSources[k].ratio; ++j) {
                const auto d = get_row(in.subspan(at, kRow), tag(kind, kSources[k].layer));
                if (!d) {
                    throw std::logic_error(
                        "FakeBackend::write_rows: layer " + std::to_string(kSources[k].layer) +
                        (kind == RowKind::kv ? " kv" : " key") + " row " + std::to_string(j) + " is not a row");
                }
                ds.push_back(*d);
                at += kRow;
            }
        }
    }
    s.written.resize(kSources.size() * 2);
    std::size_t i = 0;
    for (std::size_t k = 0; k < kSources.size(); ++k) {
        const std::int64_t r = kSources[k].ratio;
        for (std::size_t kind = 0; kind < 2; ++kind) {
            auto& rows = s.written[k * 2 + kind];
            rows.resize(static_cast<std::size_t>(max_context_ / r));
            for (std::int64_t j = first / r; j < end / r; ++j) {
                rows[static_cast<std::size_t>(j)] = ds[i++];
            }
        }
    }
    s.write_pending = true;
}

void FakeBackend::read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) {
    const Sequence& s = seq(session);
    reach_->check(session, R);
    const std::size_t want = point_bytes(kv_layout(), R);
    if (out.size() != want) {
        throw std::invalid_argument(
            "FakeBackend::read_point: " + std::to_string(out.size()) + " bytes, not " + std::to_string(want));
    }
    check_not_written(s, "read_point");
    {
        const std::lock_guard lock(mutex_);
        ++record_.kv_reads;
    }
    std::size_t at = 0;
    for (std::int32_t layer = 0; layer < kRingLayers; ++layer) {
        for (std::int64_t q = R - kRingPositions; q < R; ++q) {
            if (q < 0) {
                std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(at), kRow, std::byte{0});
            } else {
                put_row(out.subspan(at, kRow), s.digests[static_cast<std::size_t>(q)], tag(RowKind::ring, layer));
            }
            at += kRow;
        }
    }
    if (R % 2 != 0) {
        for (const KvSrc& k : kSources) {
            if (k.ratio == 2) {
                put_row(
                    out.subspan(at, kRow), s.digests[static_cast<std::size_t>(R - 1)], tag(RowKind::state, k.layer));
                at += kRow;
            }
        }
    }
}

void FakeBackend::restore(
    std::int32_t session, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) {
    Sequence& s = seq(session);
    if (R < 0 || R >= max_context_) {
        throw std::invalid_argument(
            "FakeBackend::restore: R " + std::to_string(R) + " outside [0, " + std::to_string(max_context_) + ")");
    }
    if (static_cast<std::int64_t>(tail.size()) != std::min<std::int64_t>(3, R)) {
        throw std::invalid_argument(
            "FakeBackend::restore: " + std::to_string(tail.size()) + " tail ids at R " + std::to_string(R));
    }
    if (!point.empty() && point.size() != point_bytes(kv_layout(), R)) {
        throw std::invalid_argument(
            "FakeBackend::restore: a point of " + std::to_string(point.size()) + " bytes, not " +
            std::to_string(point_bytes(kv_layout(), R)));
    }
    if (point.empty() && R != 0) {
        reach_->check(session, R);
    }
    const auto fail = [](const std::string& what) { throw std::logic_error("FakeBackend::restore: " + what); };
    // The rows [0, R): the written ones over the Session's own.
    const auto row = [&](std::size_t k, std::size_t kind, std::int64_t j) -> std::optional<std::uint64_t> {
        if (!s.written.empty() && s.written[k * 2 + kind][static_cast<std::size_t>(j)]) {
            return s.written[k * 2 + kind][static_cast<std::size_t>(j)];
        }
        const std::int64_t q = (j + 1) * kSources[k].ratio - 1;
        if (q < s.position) {
            return s.digests[static_cast<std::size_t>(q)];
        }
        return std::nullopt;
    };
    std::vector<std::uint64_t> digests(static_cast<std::size_t>(R));
    for (std::int64_t q = 0; q < R; ++q) {
        const auto d = row(kRatio1, 0, q);
        if (!d) {
            fail("position " + std::to_string(q) + "'s rows are missing");
        }
        digests[static_cast<std::size_t>(q)] = *d;
    }
    for (std::size_t k = 0; k < kSources.size(); ++k) {
        const std::int64_t r = kSources[k].ratio;
        for (std::size_t kind = 0; kind < 2; ++kind) {
            for (std::int64_t j = 0; j < R / r; ++j) {
                const auto d = row(k, kind, j);
                if (!d || *d != digests[static_cast<std::size_t>((j + 1) * r - 1)]) {
                    fail(
                        "layer " + std::to_string(kSources[k].layer) + (kind == 0 ? " kv" : " key") + " row " +
                        std::to_string(j) + (d ? " disagrees with layer 20's rows" : " is missing"));
                }
            }
        }
    }
    // The ring and state: the point's, or (in place) the Session's own.
    const auto own = [&](std::int64_t q) { return s.digests[static_cast<std::size_t>(q)]; };
    std::size_t at = 0;
    for (std::int32_t layer = 0; layer < kRingLayers; ++layer) {
        for (std::int64_t q = R - kRingPositions; q < R; ++q, at += kRow) {
            if (point.empty()) {
                if (q >= 0 && own(q) != digests[static_cast<std::size_t>(q)]) {
                    fail("the ring at position " + std::to_string(q) + " disagrees with the rows");
                }
                continue;
            }
            const auto bytes = point.subspan(at, kRow);
            if (q < 0) {
                if (std::any_of(bytes.begin(), bytes.end(), [](std::byte b) { return b != std::byte{0}; })) {
                    fail("ring layer " + std::to_string(layer) + " position " + std::to_string(q) + " is not zero");
                }
                continue;
            }
            const auto d = get_row(bytes, tag(RowKind::ring, layer));
            if (!d || *d != digests[static_cast<std::size_t>(q)]) {
                fail(
                    "ring layer " + std::to_string(layer) + " position " + std::to_string(q) +
                    (d ? " disagrees with the rows" : " is not a row"));
            }
        }
        if (point.empty()) {
            break;  // one layer's positions check the own ring
        }
    }
    if (R % 2 != 0 && !point.empty()) {
        for (const KvSrc& k : kSources) {
            if (k.ratio != 2) {
                continue;
            }
            const auto d = get_row(point.subspan(at, kRow), tag(RowKind::state, k.layer));
            if (!d || *d != digests[static_cast<std::size_t>(R - 1)]) {
                fail(
                    "layer " + std::to_string(k.layer) + "'s state " +
                    (d ? "disagrees with the rows" : "is not a state"));
            }
            at += kRow;
        }
    }
    const std::uint64_t after = next_step_;
    for (Sequence& other : seqs_) {  // a restore ends the last step for every Session (backend.hpp)
        other.has_row = false;
    }
    if (R == 0) {
        reset(session);
    } else {
        s.digests = std::move(digests);
        s.position = R;
        s.generated = 0;
        s.has_row = false;
        s.prompt_open = false;
        s.prompt_chunks = 0;
        s.write_pending = false;
        s.written.clear();
        reach_->restored(session, R, !point.empty());
    }
    const std::lock_guard lock(mutex_);
    picks_[static_cast<std::size_t>(session)] = {};
    record_.restore_log.push_back({.session = session, .R = R, .in_place = point.empty(), .after_step = after});
}

Counters FakeBackend::counters() const {
    const std::lock_guard lock(mutex_);
    return counters_;
}

Picks FakeBackend::session_picks(std::int32_t session) const {
    (void)seq(session);
    const std::lock_guard lock(mutex_);
    return picks_[static_cast<std::size_t>(session)];
}

bool FakeBackend::save_profile() {
    const std::lock_guard lock(mutex_);
    ++record_.save_calls;
    if (profile_writes_) {
        ++record_.saves;
    }
    return true;
}

FakeRecord FakeBackend::record() const {
    const std::lock_guard lock(mutex_);
    return record_;
}

void FakeBackend::release_hang() {
    {
        const std::lock_guard lock(mutex_);
        hang_released_ = true;
    }
    hang_cv_.notify_all();
}

std::unique_ptr<Backend> make_fake_backend(const Config& config, Notices& notices) {
    return std::make_unique<FakeBackend>(config, notices);
}

}  // namespace ttiom::engine
