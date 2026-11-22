// SPDX-License-Identifier: Apache-2.0

// TraceRecorder and TraceReader against docs/formats.md § Routing trace, with
// the expected bytes built field by field from its tables.

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/trace.hpp"

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

fs::path trace_path(const std::string& name) { return scratch_dir() / ("trace-" + name + ".bin"); }

Config trace_config(const fs::path& path) {
    Config c;
    c.trace = path;
    return c;
}

// unix_ns is fixed; steady_ns returns 1,000 at the open, then 1,000 more per call.
TraceClock fixed_clock() {
    auto steady = std::make_shared<std::uint64_t>(0);
    return TraceClock{[] { return std::uint64_t{1'700'000'000'123'456'789}; }, [steady] { return *steady += 1000; }};
}

void pad8(std::vector<std::uint8_t>& b, std::size_t start) {
    while ((b.size() - start) % 8 != 0) {
        b.push_back(0);
    }
}

struct StepInput {
    std::uint32_t session;
    Phase phase;
    std::uint64_t pos;
    std::uint32_t tokens;
    std::uint16_t layer;
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on_device;
    LayerTiming timing;
    std::vector<std::uint32_t> sessions{};  // per row, all three or none
    std::vector<std::uint64_t> positions{};
    std::vector<Phase> phases{};
    std::vector<Tier> tiers{};  // per pick, or none
    LayerStep view() const {
        return {session, phase, pos, tokens, layer, experts, weights, on_device, sessions, positions, phases, tiers};
    }
};

// The step record of docs/formats.md § Step record (type 1), field by field.
void expected_step(std::vector<std::uint8_t>& b, const StepInput& s) {
    const std::size_t start = b.size();
    const std::size_t n = s.experts.size();
    const bool rows = !s.sessions.empty();
    const std::size_t arrays = (40 + 6 * n + s.on_device.size() + 7) / 8 * 8;
    const std::size_t rows_end = rows ? (arrays + 13 * std::size_t{s.tokens} + 7) / 8 * 8 : arrays;
    const std::size_t size = s.tiers.empty() ? rows_end : (rows_end + n + 7) / 8 * 8;
    put<std::uint32_t>(b, static_cast<std::uint32_t>(size));
    put<std::uint16_t>(b, 1);
    put<std::uint8_t>(b, static_cast<std::uint8_t>(s.phase));
    put<std::uint8_t>(
        b, static_cast<std::uint8_t>((s.on_device.empty() ? 2 : 3) | (rows ? 4 : 0) | (s.tiers.empty() ? 0 : 8)));
    put<std::uint64_t>(b, s.pos);
    put<std::uint32_t>(b, s.session);
    put<std::uint32_t>(b, s.tokens);
    put<std::uint16_t>(b, s.layer);
    put<std::uint16_t>(b, 6);
    put<float>(b, s.timing.cpu_ms);
    put<float>(b, s.timing.device_ms);
    put<float>(b, s.timing.layer_ms);
    for (float w : s.weights) {
        put<float>(b, w);
    }
    for (Expert e : s.experts) {
        put<std::int16_t>(b, e);
    }
    for (std::uint8_t d : s.on_device) {
        put<std::uint8_t>(b, d);
    }
    pad8(b, start);
    if (rows) {  // flag bit 2: u64 pos[T], u32 session[T], u8 phase[T], then padding to 8
        for (std::uint64_t p : s.positions) {
            put<std::uint64_t>(b, p);
        }
        for (std::uint32_t x : s.sessions) {
            put<std::uint32_t>(b, x);
        }
        for (Phase p : s.phases) {
            put<std::uint8_t>(b, static_cast<std::uint8_t>(p));
        }
        pad8(b, start);
    }
    if (!s.tiers.empty()) {  // flag bit 3 (2.1): u8 tier[T][k], then padding to 8
        for (Tier t : s.tiers) {
            put<std::uint8_t>(b, static_cast<std::uint8_t>(t));
        }
        pad8(b, start);
    }
    REQUIRE(b.size() - start == size);
}

std::vector<StepInput> three_steps_two_layers() {
    std::vector<StepInput> s;
    s.reserve(6);
    for (std::uint16_t layer = 0; layer < 2; ++layer) {  // decode, T = 1
        s.push_back(
            {7,
             Phase::decode,
             100,
             1,
             layer,
             {static_cast<Expert>(3 + layer), 9, 383, 0, 17, 250},
             {0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.03125f},
             {1, 0, 0, 1, 1, 0},
             {1.5f, 2.25f, 4.0f}});
    }
    for (std::uint16_t layer = 0; layer < 2; ++layer) {  // score, T = 2
        StepInput in{7, Phase::score, 101, 2, layer, {}, {}, {}, {0.75f, 0.0f, 1.0f}};
        for (int i = 0; i < 12; ++i) {
            in.experts.push_back(static_cast<Expert>(i * 31 + layer));
            in.weights.push_back(static_cast<float>(i) / 16.0f);
            in.on_device.push_back(static_cast<std::uint8_t>(i % 2));
        }
        s.push_back(in);
    }
    for (std::uint16_t layer = 0; layer < 2; ++layer) {  // prefill, T = 3, no on_device
        StepInput in{8, Phase::prefill, 0, 3, layer, {}, {}, {}, {10.0f, 20.0f, 30.0f}};
        for (int i = 0; i < 18; ++i) {
            in.experts.push_back(static_cast<Expert>(383 - i - layer));
            in.weights.push_back(-static_cast<float>(i));
        }
        s.push_back(in);
    }
    return s;
}

struct TickInput {
    Phase phase = Phase::prefill;
    std::uint32_t tokens = 3;
    std::vector<Result> results{
        {5, Result::Status::done, 18'800'640, 0.5f, 11.0f, 3.25f}, {6, Result::Status::cancelled, 0, 1.0f, 0.0f, 0.0f}};
    std::vector<Hint> hints{{12, 300, 0.875f, 2, 4096}};
    Decisions decisions{{{9, 39, 7, 1}}, {{1, 2}}, {{0, 3, 4}}, {6, 11}};
    Tick view() const { return {phase, tokens, results, hints}; }
};

// The tick record of docs/formats.md § Tick record (type 2), field by field.
void expected_tick(std::vector<std::uint8_t>& b, const TickInput& t, std::uint64_t t_ns, std::uint32_t session) {
    const std::size_t start = b.size();
    const Decisions& d = t.decisions;
    // TickInput's: 40 + 2·32 + 24 + 12 + 4 + 4 + 2·4 = 156, padded to 160.
    const std::size_t size = (40 + 32 * t.results.size() + 24 * t.hints.size() + 12 * d.promote.size() +
                              4 * (d.evict.size() + d.prefetch.size() + d.cancel.size()) + 7) /
                             8 * 8;
    put<std::uint32_t>(b, static_cast<std::uint32_t>(size));
    put<std::uint16_t>(b, 2);
    put<std::uint8_t>(b, static_cast<std::uint8_t>(t.phase));
    put<std::uint8_t>(b, 0);
    put<std::uint64_t>(b, t_ns);
    put<std::uint32_t>(b, session);
    put<std::uint32_t>(b, t.tokens);
    for (const std::size_t n :
         {t.results.size(), d.promote.size(), d.evict.size(), d.prefetch.size(), d.cancel.size(), t.hints.size()}) {
        put<std::uint16_t>(b, static_cast<std::uint16_t>(n));
    }
    put<std::uint32_t>(b, 0);
    for (const Result& r : t.results) {
        put<std::uint64_t>(b, r.bytes);
        put<std::uint32_t>(b, r.id);
        put<float>(b, r.queue_ms);
        put<float>(b, r.read_ms);
        put<float>(b, r.upload_ms);
        put<std::uint8_t>(b, static_cast<std::uint8_t>(r.status));
        b.insert(b.end(), 7, 0);
    }
    for (const Hint& h : t.hints) {
        put<std::uint64_t>(b, h.use_pos);
        put<float>(b, h.confidence);
        put<std::uint16_t>(b, h.layer);
        put<std::int16_t>(b, h.expert);
        put<std::uint8_t>(b, h.origin);
        b.insert(b.end(), 7, 0);
    }
    for (const Promotion& p : t.decisions.promote) {
        put<std::uint32_t>(b, p.id);
        put<std::uint16_t>(b, p.layer);
        put<std::int16_t>(b, p.expert);
        put<std::int16_t>(b, p.replaces);
        put<std::uint8_t>(b, p.card);  // 2.1
        b.insert(b.end(), 1, 0);
    }
    for (const Eviction& e : t.decisions.evict) {
        put<std::uint16_t>(b, e.layer);
        put<std::int16_t>(b, e.expert);
    }
    for (const Prefetch& p : t.decisions.prefetch) {
        put<std::uint16_t>(b, p.layer);
        put<std::int16_t>(b, p.expert);
    }
    for (std::uint32_t id : t.decisions.cancel) {
        put<std::uint32_t>(b, id);
    }
    pad8(b, start);
    REQUIRE(b.size() - start == size);
}

// The Host tick record of docs/formats.md § Host tick record (type 3), field by field.
void expected_host_tick(std::vector<std::uint8_t>& b, const Tick& t, const Decisions& d) {
    const std::size_t start = b.size();
    const std::size_t refs = t.transients.size() + d.admit.size() + d.host_evict.size() + d.release.size() +
                             d.tail_set.size() + d.tail_clear.size();
    const std::size_t size = (48 + 8 * t.io.drive_rate_bps.size() + 4 * (d.prefetch.size() + refs) + 7) / 8 * 8;
    put<std::uint32_t>(b, static_cast<std::uint32_t>(size));
    put<std::uint16_t>(b, 3);
    put<std::uint16_t>(b, static_cast<std::uint16_t>(t.io.drive_rate_bps.size()));
    for (const std::uint64_t q : t.io.queued) {
        put<std::uint64_t>(b, q);
    }
    for (const std::size_t n :
         {t.transients.size(),
          d.admit.size(),
          d.host_evict.size(),
          d.release.size(),
          d.prefetch.size(),
          d.tail_set.size(),
          d.tail_clear.size(),
          std::size_t{0}}) {
        put<std::uint16_t>(b, static_cast<std::uint16_t>(n));
    }
    REQUIRE(b.size() - start == 48);
    for (const double r : t.io.drive_rate_bps) {
        put<double>(b, r);
    }
    for (const Prefetch& p : d.prefetch) {
        put<std::uint32_t>(b, p.id);
    }
    for (const std::span<const ExpertRef> list :
         {t.transients,
          std::span<const ExpertRef>(d.admit),
          std::span<const ExpertRef>(d.host_evict),
          std::span<const ExpertRef>(d.release),
          std::span<const ExpertRef>(d.tail_set),
          std::span<const ExpertRef>(d.tail_clear)}) {
        for (const ExpertRef& x : list) {
            put<std::uint16_t>(b, x.layer);
            put<std::int16_t>(b, x.expert);
        }
    }
    pad8(b, start);
    REQUIRE(b.size() - start == size);
}

// The file header of docs/formats.md § File header (128 B).
std::vector<std::uint8_t> expected_header(
    std::uint64_t unix_ns, const std::string& writer, std::uint16_t major, std::uint16_t minor = 0) {
    std::vector<std::uint8_t> b;
    put_text(b, "TTIOM-RT", 8);
    put<std::uint16_t>(b, major);
    put<std::uint16_t>(b, minor);
    put<std::uint32_t>(b, 128);
    put<std::uint64_t>(b, unix_ns);
    put<std::uint16_t>(b, 40);
    put<std::uint16_t>(b, 384);
    put<std::uint32_t>(b, 0);
    put_text(b, "DeepSeek-V4.1-Flash-1017", 32);
    put_text(b, writer, 64);
    REQUIRE(b.size() == 128);
    return b;
}

constexpr const char* kWriter = "ttiom " TTIOM_PROJECT_VERSION " placement.policy=strata";

// A 1.0 file; with major 2 and minor 1 the same records and an empty Host tick record are what the recorder writes.
std::vector<std::uint8_t> hand_built_trace(std::uint16_t major = 1, std::uint16_t minor = 0) {
    std::vector<std::uint8_t> b = expected_header(1'700'000'000'123'456'789, kWriter, major, minor);
    for (const StepInput& s : three_steps_two_layers()) {
        expected_step(b, s);
    }
    const TickInput t;
    expected_tick(b, t, 1000, 8);  // steady 1,000 at the open, 2,000 at the tick
    if (minor >= 1) {
        expected_host_tick(b, t.view(), t.decisions);
    }
    return b;
}

void record_hand_built(const fs::path& path) {
    auto rec = open_trace(trace_config(path), kDims, fixed_clock());
    REQUIRE(rec);
    for (const StepInput& s : three_steps_two_layers()) {
        rec->step(s.view(), s.timing);
    }
    const TickInput t;
    rec->tick(t.view(), t.decisions, 8);
}

// A 32-row mixed step (docs/architecture.md § 8.2.4): 16 score rows of request 4, 14 prefill rows of request 5,
// 2 decode rows of requests 6 and 7.
StepInput mixed_step(bool with_on_device) {
    StepInput s{4, Phase::score, 300, 32, 17, {}, {}, {}, {0.5f, 1.5f, 2.5f}};
    for (std::uint32_t r = 0; r < 32; ++r) {
        s.sessions.push_back(r < 16 ? 4 : (r < 30 ? 5 : 6 + (r - 30)));
        s.positions.push_back(r < 16 ? 300 + r : (r < 30 ? r - 16 : 1000 + 1000 * r));
        s.phases.push_back(r < 16 ? Phase::score : (r < 30 ? Phase::prefill : Phase::decode));
        for (std::uint32_t j = 0; j < 6; ++j) {
            s.experts.push_back(static_cast<Expert>((r * 13 + j * 7) % 384));
            s.weights.push_back(static_cast<float>(r) + static_cast<float>(j) / 8.0f);
            if (with_on_device) {
                s.on_device.push_back(static_cast<std::uint8_t>((r + j) % 2));
            }
        }
    }
    return s;
}

// The next record, which must exist.
TraceRecord next_record(TraceReader& r) {
    std::optional<TraceRecord> rec = r.next();
    if (!rec) {
        throw std::runtime_error("the trace ended early");
    }
    return std::move(*rec);
}

std::uint32_t get_u32(const std::vector<std::uint8_t>& b, std::size_t at) {
    std::uint32_t v = 0;
    std::memcpy(&v, b.data() + at, 4);
    return v;
}
void set_u32(std::vector<std::uint8_t>& b, std::size_t at, std::uint32_t v) { std::memcpy(b.data() + at, &v, 4); }

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

// Deterministic synthetic values for the round trip.
std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}
float any_float(std::uint64_t seed) { return std::bit_cast<float>(static_cast<std::uint32_t>(mix(seed) & 0x7f7fffff)); }

StepInput synthetic_step(std::uint32_t i, std::uint16_t layer) {
    StepInput s{
        i / 100,
        i % 3 == 0 ? Phase::score : Phase::decode,
        i,
        1,
        layer,
        {},
        {},
        {},
        {any_float(i * 7 + 1), any_float(i * 7 + 2), any_float(i * 7 + 3)}};
    for (std::uint64_t p = 0; p < 6; ++p) {
        const std::uint64_t h = mix(i * 1000 + layer * 10 + p);
        s.experts.push_back(static_cast<Expert>(h % 384));
        s.weights.push_back(any_float(h));
        s.on_device.push_back(static_cast<std::uint8_t>(h >> 40 & 1));
    }
    return s;
}

Result synthetic_result(std::uint32_t i) {
    return {i, static_cast<Result::Status>(i % 3), mix(i), any_float(i + 11), any_float(i + 12), any_float(i + 13)};
}

}  // namespace

TEST_SUITE("trace") {
    TEST_CASE("the recorder writes the bytes of docs/formats.md for 3 steps x 2 layers and 1 tick") {
        const fs::path path = trace_path("hand");
        record_hand_built(path);
        const auto got = read_file(path);
        const auto want = hand_built_trace(2, 1);
        REQUIRE(got.size() == want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            REQUIRE(got[i] == want[i]);
        }
    }

    TEST_CASE("the reader returns the hand-built records") {
        const fs::path path = trace_path("hand-read");
        write_file(path, hand_built_trace());
        TraceReader r(path);
        CHECK(r.header().start_unix_ns == 1'700'000'000'123'456'789);
        CHECK(r.header().layers == 40);
        CHECK(r.header().experts == 384);
        CHECK(r.header().model == "DeepSeek-V4.1-Flash-1017");
        for (const StepInput& s : three_steps_two_layers()) {
            auto rec = r.next();
            REQUIRE(rec);
            const auto* step = std::get_if<StepRecord>(&rec.value());
            REQUIRE(step);
            CHECK(step->session == s.session);
            CHECK(step->phase == s.phase);
            CHECK(step->pos == s.pos);
            CHECK(step->tokens == s.tokens);
            CHECK(step->layer == s.layer);
            CHECK(step->k == 6);
            CHECK(step->experts == s.experts);
            CHECK(step->weights == s.weights);
            CHECK(step->on_device == s.on_device);
            CHECK(step->view().on_device.size() == s.on_device.size());
        }
        auto rec = r.next();
        REQUIRE(rec);
        const auto* tick = std::get_if<TickRecord>(&rec.value());
        REQUIRE(tick);
        const TickInput t;
        CHECK(tick->t_ns == 1000);
        CHECK(tick->session == 8);
        CHECK(tick->tokens == 3);
        REQUIRE(tick->results.size() == 2);
        CHECK(tick->results[0].bytes == 18'800'640);
        CHECK(tick->results[1].status == Result::Status::cancelled);
        REQUIRE(tick->hints.size() == 1);
        CHECK(tick->hints[0].use_pos == 4096);
        CHECK(tick->decisions.promote == t.decisions.promote);
        CHECK(tick->decisions.evict == t.decisions.evict);
        CHECK(tick->decisions.prefetch == t.decisions.prefetch);
        CHECK(tick->decisions.cancel == t.decisions.cancel);
        CHECK_FALSE(r.next());
        CHECK_FALSE(r.truncated());
    }

    TEST_CASE("a 2.0 file reads Prefetch id 0 and no Host Cache fields; a 2.1 round trip reads the ids") {
        TickInput t;
        t.decisions.prefetch = {{77, 3, 4}, {78, 39, 383}};
        t.decisions.promote[0].card = 0;
        std::vector<std::uint8_t> v20 = expected_header(0, kWriter, 2);
        expected_tick(v20, t, 1000, 8);
        REQUIRE(get_u32(v20, 128) == 160);  // one Prefetch more than TickInput's 156 B, in its padding
        write_file(trace_path("prefetch-id-2.0"), v20);
        {
            TraceReader r(trace_path("prefetch-id-2.0"));
            const TraceRecord rec = next_record(r);
            const auto* tick = std::get_if<TickRecord>(&rec);
            REQUIRE(tick);
            CHECK(tick->decisions.prefetch == std::vector<Prefetch>{{0, 3, 4}, {0, 39, 383}});
            CHECK_FALSE(tick->host);
            CHECK(tick->transients.empty());
            CHECK(tick->decisions.release.empty());
            CHECK_FALSE(r.next());
            CHECK_FALSE(r.truncated());
        }
        const fs::path path = trace_path("prefetch-id");
        {
            auto rec = open_trace(trace_config(path), kDims, fixed_clock());
            REQUIRE(rec);
            rec->tick(t.view(), t.decisions, 8);
        }
        TraceReader r(path);
        CHECK(r.header().minor == 1);
        const TraceRecord rec = next_record(r);
        const auto* tick = std::get_if<TickRecord>(&rec);
        REQUIRE(tick);
        CHECK(tick->host);
        CHECK(tick->decisions.prefetch == t.decisions.prefetch);
    }

    TEST_CASE("a 2.1 round trip of steps with tiers and ticks with every Host Cache field") {
        const fs::path path = trace_path("round-trip-2.1");
        StepInput uniform = three_steps_two_layers()[2];  // score, T = 2
        for (std::size_t i = 0; i < uniform.experts.size(); ++i) {
            uniform.tiers.push_back(static_cast<Tier>(i % 4));
        }
        StepInput rows = mixed_step(true);
        for (std::size_t i = 0; i < rows.experts.size(); ++i) {
            rows.tiers.push_back(rows.on_device[i] != 0 ? Tier::device : static_cast<Tier>(1 + (i % 3)));
        }
        StepInput plain = three_steps_two_layers()[0];  // no tiers: flag bit 3 clear
        TickInput t;
        t.decisions.promote = {{9, 39, 7, 1, 0}, {10, 2, 3, -1, 1}};
        t.decisions.prefetch = {{kFirstPrefetchId + 5, 3, 4}, {kFirstPrefetchId + 6, 39, 383}};
        t.decisions.admit = {{1, 2}};
        t.decisions.host_evict = {{3, 4}, {5, 6}};
        t.decisions.release = {{7, 8}, {9, 10}, {11, 12}};
        t.decisions.tail_set = {{13, 14}};
        t.decisions.tail_clear = {{15, 16}, {17, 18}};
        const std::vector<ExpertRef> transients{{1, 2}, {7, 8}, {9, 10}, {11, 12}};
        const std::vector<double> rates{1.5e9, 3.25e9, 0.0};
        Tick tick = t.view();
        tick.transients = transients;
        tick.io = {.queued = {11, 22, 33}, .drive_rate_bps = rates};
        {
            auto rec = open_trace(trace_config(path), kDims, fixed_clock());
            REQUIRE(rec);
            rec->step(uniform.view(), uniform.timing);
            rec->step(rows.view(), rows.timing);
            rec->step(plain.view(), plain.timing);
            rec->tick(tick, t.decisions, 8);
            rec->tick(t.view(), {}, 9);  // an empty Host tick record
        }
        std::vector<std::uint8_t> want = expected_header(1'700'000'000'123'456'789, kWriter, 2, 1);
        expected_step(want, uniform);
        expected_step(want, rows);
        expected_step(want, plain);
        // § Size per decoded token, 2.1: a 32-row record with on_device and tiers is 1,992 B.
        REQUIRE(want.size() == 128 + 144 + 1992 + 88);
        CHECK(read_file(path).size() > want.size());
        CHECK(std::equal(want.begin(), want.end(), read_file(path).begin()));
        const std::size_t tick_at = want.size();
        TraceReader r(path);
        for (const StepInput* s : {&uniform, &rows, &plain}) {
            const TraceRecord rec = next_record(r);
            const auto* step = std::get_if<StepRecord>(&rec);
            REQUIRE(step);
            CHECK(step->tiers == s->tiers);
            CHECK(step->experts == s->experts);
            CHECK(step->on_device == s->on_device);
            CHECK(step->sessions == s->sessions);
            CHECK(step->view().tiers.size() == s->tiers.size());
        }
        const TraceRecord first = next_record(r);
        const auto* got = std::get_if<TickRecord>(&first);
        REQUIRE(got);
        CHECK(got->host);
        CHECK(got->decisions.promote == t.decisions.promote);
        CHECK(got->decisions.prefetch == t.decisions.prefetch);
        CHECK(got->decisions.admit == t.decisions.admit);
        CHECK(got->decisions.host_evict == t.decisions.host_evict);
        CHECK(got->decisions.release == t.decisions.release);
        CHECK(got->decisions.tail_set == t.decisions.tail_set);
        CHECK(got->decisions.tail_clear == t.decisions.tail_clear);
        CHECK(got->transients == transients);
        CHECK(got->queued == std::array<std::uint64_t, 3>{11, 22, 33});
        CHECK(got->drive_rate_bps == rates);
        const Tick v = got->view();
        CHECK(std::vector<ExpertRef>(v.transients.begin(), v.transients.end()) == transients);
        CHECK(v.io.queued == tick.io.queued);
        CHECK(std::vector<double>(v.io.drive_rate_bps.begin(), v.io.drive_rate_bps.end()) == rates);
        const TraceRecord second = next_record(r);
        const auto* empty = std::get_if<TickRecord>(&second);
        REQUIRE(empty);
        CHECK(empty->host);
        CHECK(empty->session == 9);
        CHECK(empty->transients.empty());
        CHECK_FALSE(r.next());
        CHECK_FALSE(r.truncated());

        // The bytes after the steps: the tick record, then its Host tick record.
        const auto bytes = read_file(path);
        std::vector<std::uint8_t> host;
        const std::uint32_t tick_size = get_u32(bytes, tick_at);
        expected_host_tick(host, tick, t.decisions);
        REQUIRE(bytes.size() >= tick_at + tick_size + host.size());
        CHECK(std::equal(host.begin(), host.end(), bytes.begin() + static_cast<std::ptrdiff_t>(tick_at + tick_size)));
        CHECK(bytes[tick_at + 40 + 64 + 24 + 12 + 10] == 1);  // the second Promotion's card, byte 10
    }

    TEST_CASE("a truncated or undersized Host tick record ends the trace after its tick") {
        const auto good = hand_built_trace(2, 1);
        const std::size_t host_at = good.size() - 56;  // 48 and TickInput's one prefetch id, padded
        REQUIRE(get_u32(good, host_at) == 56);
        const auto ticks_of = [](const std::vector<std::uint8_t>& bytes, const std::string& name) {
            write_file(trace_path(name), bytes);
            TraceReader r(trace_path(name));
            int steps = 0, ticks = 0;
            while (auto rec = r.next()) {
                (std::holds_alternative<StepRecord>(*rec) ? steps : ticks) += 1;
            }
            CHECK(steps == 6);
            return std::pair(ticks, r.truncated());
        };
        CHECK(ticks_of(good, "host-good") == std::pair(1, false));
        auto truncated = good;
        truncated.resize(good.size() - 8);
        CHECK(ticks_of(truncated, "host-truncated") == std::pair(1, true));
        auto undersized = good;
        undersized[host_at + 32] = 3;  // three transients and the prefetch id: 64 B in a 56-byte record
        CHECK(ticks_of(undersized, "host-undersized") == std::pair(1, true));
        auto small = good;
        set_u32(small, host_at, 40);  // below the fixed part
        small.resize(small.size() - 8);
        CHECK(ticks_of(small, "host-small") == std::pair(1, true));
        auto other_prefetch = good;
        other_prefetch[host_at + 40] = 2;  // n_prefetch other than the tick's 1
        other_prefetch.insert(other_prefetch.end(), 8, 0);
        set_u32(other_prefetch, host_at, 64);
        CHECK(ticks_of(other_prefetch, "host-prefetch") == std::pair(1, true));
    }

    // ~6.9 MiB, seven 1 MiB flushes with records across their ends; 10,000 steps wrote 34 MiB per run
    // (docs/TESTING_MANUAL.md § Test disk writes).
    TEST_CASE("2,000 steps x 40 layers and their ticks read back identically") {
        const fs::path path = trace_path("round-trip");
        {
            auto rec = open_trace(trace_config(path), kDims, fixed_clock());
            REQUIRE(rec);
            for (std::uint32_t i = 0; i < 2'000; ++i) {
                for (std::uint16_t l = 0; l < 40; ++l) {
                    const StepInput s = synthetic_step(i, l);
                    rec->step(s.view(), s.timing);
                }
                std::vector<Result> results;
                results.reserve(i % 4);
                for (std::uint32_t j = 0; j < i % 4; ++j) {
                    results.push_back(synthetic_result(i * 4 + j));
                }
                Decisions d;
                if (i % 5 == 0) {
                    d.promote.push_back({i, static_cast<std::uint16_t>(i % 40), static_cast<Expert>(i % 384), -1});
                }
                rec->tick({Phase::decode, 1, results, {}}, d, i / 100 + 1000);
            }
        }
        TraceReader r(path);
        for (std::uint32_t i = 0; i < 2'000; ++i) {
            for (std::uint16_t l = 0; l < 40; ++l) {
                const StepInput s = synthetic_step(i, l);
                const TraceRecord rec = next_record(r);
                const auto* step = std::get_if<StepRecord>(&rec);
                REQUIRE(step);
                REQUIRE(step->session == s.session);
                REQUIRE(step->phase == s.phase);
                REQUIRE(step->pos == s.pos);
                REQUIRE(step->layer == l);
                REQUIRE(step->experts == s.experts);
                REQUIRE(step->on_device == s.on_device);
                REQUIRE(bits(step->timing.cpu_ms) == bits(s.timing.cpu_ms));
                REQUIRE(bits(step->timing.device_ms) == bits(s.timing.device_ms));
                REQUIRE(bits(step->timing.layer_ms) == bits(s.timing.layer_ms));
                for (std::size_t p = 0; p < 6; ++p) {
                    REQUIRE(bits(step->weights[p]) == bits(s.weights[p]));
                }
            }
            const TraceRecord rec = next_record(r);
            const auto* tick = std::get_if<TickRecord>(&rec);
            REQUIRE(tick);
            REQUIRE(tick->session == i / 100 + 1000);
            REQUIRE(tick->t_ns == 1000ull * (i + 1));
            REQUIRE(tick->results.size() == i % 4);
            for (std::uint32_t j = 0; j < i % 4; ++j) {
                const Result want = synthetic_result(i * 4 + j);
                REQUIRE(tick->results[j].id == want.id);
                REQUIRE(tick->results[j].status == want.status);
                REQUIRE(tick->results[j].bytes == want.bytes);
                REQUIRE(bits(tick->results[j].queue_ms) == bits(want.queue_ms));
                REQUIRE(bits(tick->results[j].read_ms) == bits(want.read_ms));
                REQUIRE(bits(tick->results[j].upload_ms) == bits(want.upload_ms));
            }
            REQUIRE(tick->decisions.promote.size() == (i % 5 == 0 ? 1u : 0u));
        }
        CHECK_FALSE(r.next());
        CHECK_FALSE(r.truncated());
    }

    TEST_CASE("an unknown record type is skipped by its size") {
        auto b = hand_built_trace();
        const std::size_t first = 128 + 88;  // after the first step record
        std::vector<std::uint8_t> unknown;
        put<std::uint32_t>(unknown, 24);
        put<std::uint16_t>(unknown, 77);
        unknown.resize(24, 0xab);
        b.insert(b.begin() + static_cast<std::ptrdiff_t>(first), unknown.begin(), unknown.end());
        write_file(trace_path("unknown"), b);
        TraceReader r(trace_path("unknown"));
        int steps = 0, ticks = 0;
        while (auto rec = r.next()) {
            (std::holds_alternative<StepRecord>(*rec) ? steps : ticks) += 1;
        }
        CHECK(steps == 6);
        CHECK(ticks == 1);
        CHECK_FALSE(r.truncated());
    }

    TEST_CASE("a bad tail ends the trace there") {
        const auto good = hand_built_trace();
        const auto records_of = [](const std::vector<std::uint8_t>& bytes, const std::string& name) {
            write_file(trace_path(name), bytes);
            TraceReader r(trace_path(name));
            int n = 0;
            while (r.next()) {
                ++n;
            }
            CHECK(r.truncated());
            return n;
        };
        auto truncated = good;
        truncated.resize(good.size() - 8);  // inside the tick record
        CHECK(records_of(truncated, "truncated") == 6);

        auto zeros = good;
        zeros.insert(zeros.end(), 64, 0);  // a zero-filled tail: size 0
        CHECK(records_of(zeros, "zeros") == 7);

        auto odd = good;
        odd[128] = 90;  // the first record's size is no multiple of 8
        CHECK(records_of(odd, "odd-size") == 0);

        auto past = good;
        past[128] = 0;
        past[130] = 1;  // 65,536: past the end of the file
        CHECK(records_of(past, "past-end") == 0);

        auto short_arrays = good;
        short_arrays[128 + 20] = 2;  // tokens 2: the arrays no longer fit the 88-byte record
        CHECK(records_of(short_arrays, "short-arrays") == 0);
    }

    TEST_CASE("a file that is not a 1.x or 2.x routing trace is rejected, naming the path") {
        auto b = hand_built_trace();
        b[0] = 'X';
        write_file(trace_path("magic"), b);
        CHECK_THROWS_WITH_AS(
            TraceReader(trace_path("magic")),
            doctest::Contains(trace_path("magic").string().c_str()),
            std::runtime_error);
        b = hand_built_trace();
        b[8] = 3;
        write_file(trace_path("major"), b);
        CHECK_THROWS_WITH_AS(
            TraceReader(trace_path("major")),
            doctest::Contains(trace_path("major").string().c_str()),
            std::runtime_error);
        CHECK_THROWS_AS(TraceReader(trace_path("absent")), std::runtime_error);
    }

    TEST_CASE("an empty placement.trace records nothing") {
        const std::size_t before = std::distance(fs::directory_iterator(scratch_dir()), fs::directory_iterator());
        CHECK_FALSE(open_trace(Config{}, kDims));
        CHECK(std::distance(fs::directory_iterator(scratch_dir()), fs::directory_iterator()) == before);
    }

    TEST_CASE("an unwritable path gives a warning and no recorder") {
        const fs::path path = scratch_dir() / "no-such-dir" / "run.trace";
        const CerrCapture cerr;
        CHECK_FALSE(open_trace(trace_config(path), kDims));
        CHECK(cerr.text().find("ttiom placement: warning") != std::string::npos);
        CHECK(cerr.text().find(path.string()) != std::string::npos);
    }

    TEST_CASE("the recorder refuses a step whose arrays do not match its tokens") {
        auto rec = open_trace(trace_config(trace_path("refuse")), kDims, fixed_clock());
        REQUIRE(rec);
        StepInput s = three_steps_two_layers()[0];
        s.tokens = 2;
        CHECK_THROWS_AS(rec->step(s.view(), s.timing), std::invalid_argument);
        StepInput m = mixed_step(true);
        m.phases.pop_back();
        CHECK_THROWS_AS(rec->step(m.view(), m.timing), std::invalid_argument);
    }

    TEST_CASE("the recorder writes the bytes of 32-row records with per-row arrays and a tick's given session") {
        const fs::path path = trace_path("rows");
        const StepInput with = mixed_step(true), without = mixed_step(false);
        const TickInput t;
        {
            auto rec = open_trace(trace_config(path), kDims, fixed_clock());
            REQUIRE(rec);
            rec->step(with.view(), with.timing);
            rec->step(without.view(), without.timing);
            rec->tick(t.view(), t.decisions, 6);  // not the last step's session 4
        }
        std::vector<std::uint8_t> want = expected_header(1'700'000'000'123'456'789, kWriter, 2, 1);
        expected_step(want, with);
        expected_step(want, without);
        expected_tick(want, t, 1000, 6);
        expected_host_tick(want, t.view(), t.decisions);
        // § Size per decoded token: a 32-row record with on_device is 1,800 B; without it 1,608 B.
        REQUIRE(want.size() == 128 + 1800 + 1608 + 160 + 56);  // the Host tick record: its one prefetch id
        const auto got = read_file(path);
        REQUIRE(got.size() == want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            REQUIRE(got[i] == want[i]);
        }
    }

    TEST_CASE("the reader returns the per-row arrays of a 2.0 record") {
        const fs::path path = trace_path("rows-read");
        std::vector<std::uint8_t> b = expected_header(0, kWriter, 2);
        const StepInput with = mixed_step(true), without = mixed_step(false);
        expected_step(b, with);
        expected_step(b, without);
        write_file(path, b);
        TraceReader r(path);
        CHECK(r.header().major == 2);
        for (const StepInput* s : {&with, &without}) {
            const TraceRecord rec = next_record(r);
            const auto* step = std::get_if<StepRecord>(&rec);
            REQUIRE(step);
            CHECK(step->flags == (s->on_device.empty() ? 6 : 7));
            CHECK(step->experts == s->experts);
            CHECK(step->on_device == s->on_device);
            CHECK(step->sessions == s->sessions);
            CHECK(step->positions == s->positions);
            CHECK(step->phases == s->phases);
            const LayerStep v = step->view();
            CHECK(v.sessions.size() == 32);
            CHECK(v.phases[31] == Phase::decode);
        }
        CHECK_FALSE(r.next());
        CHECK_FALSE(r.truncated());
    }

    TEST_CASE("a record too short for its per-row arrays ends the trace") {
        // T = 5: the per-row arrays take 65 B, so 8 B less than the record's size leaves them one byte short.
        StepInput s = mixed_step(true);
        s.tokens = 5;
        s.experts.resize(30);
        s.weights.resize(30);
        s.on_device.resize(30);
        s.sessions.resize(5);
        s.positions.resize(5);
        s.phases.resize(5);
        std::vector<std::uint8_t> b = expected_header(0, kWriter, 2);
        expected_step(b, s);
        write_file(trace_path("rows-whole"), b);
        {
            TraceReader r(trace_path("rows-whole"));
            CHECK(r.next());
            CHECK_FALSE(r.next());
            CHECK_FALSE(r.truncated());
        }
        const std::uint32_t size = get_u32(b, 128);
        REQUIRE(size == (40 + 7 * 30 + 7) / 8 * 8 + 72);
        set_u32(b, 128, size - 8);
        b.resize(b.size() - 8);
        write_file(trace_path("rows-short"), b);
        TraceReader r(trace_path("rows-short"));
        CHECK_FALSE(r.next());
        CHECK(r.truncated());
    }

    TEST_CASE("a 1.0 file and a 1.1 file with a longer header read as before") {
        const auto count = [](const std::vector<std::uint8_t>& bytes, const std::string& name) {
            write_file(trace_path(name), bytes);
            TraceReader r(trace_path(name));
            int steps = 0;
            while (auto rec = r.next()) {
                if (const auto* step = std::get_if<StepRecord>(&*rec)) {
                    CHECK(step->sessions.empty());
                    CHECK(step->positions.empty());
                    CHECK(step->phases.empty());
                    ++steps;
                }
            }
            CHECK_FALSE(r.truncated());
            return steps;
        };
        const auto v10 = hand_built_trace();
        CHECK(count(v10, "v10") == 6);
        auto v11 = v10;
        v11[10] = 1;    // minor 1
        v11[12] = 136;  // header_bytes: 8 more bytes a 1.0 reader does not know
        v11.insert(v11.begin() + 128, 8, 0xcd);
        CHECK(count(v11, "v11") == 6);
    }
}
