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
    LayerStep view() const { return {session, phase, pos, tokens, layer, experts, weights, on_device}; }
};

// The step record of docs/formats.md § Step record (type 1), field by field.
void expected_step(std::vector<std::uint8_t>& b, const StepInput& s) {
    const std::size_t start = b.size();
    const std::size_t n = s.experts.size();
    const std::size_t size = (40 + 6 * n + s.on_device.size() + 7) / 8 * 8;
    put<std::uint32_t>(b, static_cast<std::uint32_t>(size));
    put<std::uint16_t>(b, 1);
    put<std::uint8_t>(b, static_cast<std::uint8_t>(s.phase));
    put<std::uint8_t>(b, s.on_device.empty() ? 2 : 3);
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
        {5, Result::Status::done, 19'906'560, 0.5f, 11.0f, 3.25f}, {6, Result::Status::cancelled, 0, 1.0f, 0.0f, 0.0f}};
    std::vector<Hint> hints{{12, 300, 0.875f, 2, 4096}};
    Decisions decisions{{{9, 39, 7, 1}}, {{1, 2}}, {{3, 4}}, {6, 11}};
    Tick view() const { return {phase, tokens, results, hints}; }
};

// The tick record of docs/formats.md § Tick record (type 2), field by field.
void expected_tick(std::vector<std::uint8_t>& b, const TickInput& t, std::uint64_t t_ns, std::uint32_t session) {
    const std::size_t start = b.size();
    put<std::uint32_t>(b, 160);  // 40 + 2·32 + 24 + 12 + 4 + 4 + 2·4 = 156, padded
    put<std::uint16_t>(b, 2);
    put<std::uint8_t>(b, static_cast<std::uint8_t>(t.phase));
    put<std::uint8_t>(b, 0);
    put<std::uint64_t>(b, t_ns);
    put<std::uint32_t>(b, session);
    put<std::uint32_t>(b, t.tokens);
    for (std::uint16_t n : {2, 1, 1, 1, 2, 1}) {  // results, promote, evict, prefetch, cancel, hints
        put<std::uint16_t>(b, n);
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
        b.insert(b.end(), 2, 0);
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
    REQUIRE(b.size() - start == 160);
}

// The file header of docs/formats.md § File header (128 B).
std::vector<std::uint8_t> expected_header(std::uint64_t unix_ns, const std::string& writer) {
    std::vector<std::uint8_t> b;
    put_text(b, "TTIOM-RT", 8);
    put<std::uint16_t>(b, 1);
    put<std::uint16_t>(b, 0);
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

std::vector<std::uint8_t> hand_built_trace() {
    std::vector<std::uint8_t> b =
        expected_header(1'700'000'000'123'456'789, "ttiom " TTIOM_PROJECT_VERSION " placement.policy=strata");
    for (const StepInput& s : three_steps_two_layers()) {
        expected_step(b, s);
    }
    expected_tick(b, TickInput{}, 1000, 8);  // steady 1,000 at the open, 2,000 at the tick
    return b;
}

void record_hand_built(const fs::path& path) {
    auto rec = open_trace(trace_config(path), fixed_clock());
    REQUIRE(rec);
    for (const StepInput& s : three_steps_two_layers()) {
        rec->step(s.view(), s.timing);
    }
    const TickInput t;
    rec->tick(t.view(), t.decisions);
}

// The next record, which must exist.
TraceRecord next_record(TraceReader& r) {
    std::optional<TraceRecord> rec = r.next();
    if (!rec) {
        throw std::runtime_error("the trace ended early");
    }
    return std::move(*rec);
}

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
        const auto want = hand_built_trace();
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
        CHECK(tick->results[0].bytes == 19'906'560);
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

    // ~6.9 MiB, seven 1 MiB flushes with records across their ends; 10,000 steps wrote 34 MiB per run
    // (docs/TESTING_MANUAL.md § Test disk writes).
    TEST_CASE("2,000 steps x 40 layers and their ticks read back identically") {
        const fs::path path = trace_path("round-trip");
        {
            auto rec = open_trace(trace_config(path), fixed_clock());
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
                rec->tick({Phase::decode, 1, results, {}}, d);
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
            REQUIRE(tick->session == i / 100);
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

    TEST_CASE("a file that is not a v1 routing trace is rejected, naming the path") {
        auto b = hand_built_trace();
        b[0] = 'X';
        write_file(trace_path("magic"), b);
        CHECK_THROWS_WITH_AS(
            TraceReader(trace_path("magic")),
            doctest::Contains(trace_path("magic").string().c_str()),
            std::runtime_error);
        b = hand_built_trace();
        b[8] = 2;
        write_file(trace_path("major"), b);
        CHECK_THROWS_AS(TraceReader(trace_path("major")), std::runtime_error);
        CHECK_THROWS_AS(TraceReader(trace_path("absent")), std::runtime_error);
    }

    TEST_CASE("an empty placement.trace records nothing") {
        const std::size_t before = std::distance(fs::directory_iterator(scratch_dir()), fs::directory_iterator());
        CHECK_FALSE(open_trace(Config{}));
        CHECK(std::distance(fs::directory_iterator(scratch_dir()), fs::directory_iterator()) == before);
    }

    TEST_CASE("an unwritable path gives a warning and no recorder") {
        const fs::path path = scratch_dir() / "no-such-dir" / "run.trace";
        const CerrCapture cerr;
        CHECK_FALSE(open_trace(trace_config(path)));
        CHECK(cerr.text().find("ttiom placement: warning") != std::string::npos);
        CHECK(cerr.text().find(path.string()) != std::string::npos);
    }

    TEST_CASE("the recorder refuses a step whose arrays do not match its tokens") {
        auto rec = open_trace(trace_config(trace_path("refuse")), fixed_clock());
        REQUIRE(rec);
        StepInput s = three_steps_two_layers()[0];
        s.tokens = 2;
        CHECK_THROWS_AS(rec->step(s.view(), s.timing), std::invalid_argument);
    }
}
