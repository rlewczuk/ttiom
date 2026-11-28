// SPDX-License-Identifier: Apache-2.0

// The Backend's KV I/O seam (006-CACHE/KV-IO/KV-SEAM): the sizes of rows and points, the defaults of a Backend
// without KV I/O, KvReach's ring reach rules, FakeBackend's KV I/O and TimedBackend's forwarding. Expected sizes and
// reach values come from the Spec's arithmetic (006-CACHE/KV-IO spec §§ Byte layout, Ring reach), not from the code.

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cstddef>
#include <cstring>
#include <memory>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/kv_reach.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/engine/watchdog.hpp"
#include "ttiom/hostcache/host_cache.hpp"

using ttiom::engine::FakeBackend;
using ttiom::engine::KvLayout;
using ttiom::engine::KvReach;
using ttiom::engine::KvRing;
using ttiom::engine::KvSource;
using ttiom::engine::Part;
using ttiom::engine::PartKind;
using ttiom::engine::SampleRow;
using Bytes = std::vector<std::byte>;

namespace {

// The device's layout (spec § Byte layout): bf16 [512] KV rows and bf16 [128] index keys, a 40 × 127 ring of
// 1,024-B rows, a 4,096-B fp32 state per ratio-2 source.
KvLayout device_layout() {
    KvLayout l;
    l.format = 1;
    for (const auto& [layer, ratio] :
         std::vector<std::pair<std::int32_t, std::int32_t>>{{2, 2}, {8, 2}, {14, 2}, {20, 1}}) {
        l.sources.push_back(KvSource{.layer = layer, .ratio = ratio, .kv_row_bytes = 1024, .key_row_bytes = 256});
    }
    l.ring_layers = 40;
    l.ring_positions = 127;
    l.ring_row_bytes = 1024;
    l.state_bytes = 4096;
    return l;
}

// A Backend with no KV I/O of its own: only the pure virtuals, position 7.
class Plain : public ttiom::engine::Backend {
public:
    ttiom::engine::ModelInfo info() const override { return {}; }
    const ttiom::engine::Codec& codec() const override { throw std::logic_error("no codec"); }
    void load_initial_experts(bool) override {}
    using Backend::reset;
    void reset(std::int32_t) override {}
    std::int64_t position(std::int32_t) const override { return 7; }
    using Backend::prefill;
    void prefill(std::int32_t, std::span<const std::int32_t>, std::size_t) override {}
    void end_prompt(std::int32_t, bool, std::int64_t) override {}
    using Backend::window;
    void window(std::span<const ttiom::engine::Part>) override {}
    using Backend::sample;
    void sample(std::span<const ttiom::engine::SampleRow>, std::span<std::int32_t>) override {}
    ttiom::engine::Counters counters() const override { return {}; }
    ttiom::engine::Picks session_picks(std::int32_t) const override { return {}; }
    bool save_profile() override { return true; }
};

// Whether f throws std::logic_error (and not std::invalid_argument) whose message has `what`.
template <typename F>
bool logic_error_naming(F&& f, const std::string& what) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        INFO("invalid_argument: " << e.what());
        return false;
    } catch (const std::logic_error& e) {
        INFO(e.what());
        return std::string(e.what()).find(what) != std::string::npos;
    }
    return false;
}

// The device's S at chunk_tokens 2,048 (LayerTable::ring_slots() = 128 + 2,048) and prefill.layer_skip's lag
// T − 128 = 2,286.
constexpr std::int64_t kS = 2176;
constexpr std::int64_t kLag = 2286;

bool readable(const KvReach& r, std::int32_t s, std::int64_t R) {
    try {
        r.check(s, R);
    } catch (const std::invalid_argument&) {
        return false;
    }
    return true;
}

// The reach of s is exactly `reach`: point_reach, the even R at the reach readable (or R = p when the reach is p)
// and the even R below it refused.
void check_reach(const KvReach& r, std::int32_t s, std::int64_t reach) {
    INFO("session " << s << ", position " << r.position(s) << ", reach " << reach);
    CHECK(r.point_reach(s) == reach);
    const std::int64_t first = reach % 2 == 0 ? reach : reach + 1;
    if (first <= r.position(s)) {
        CHECK(readable(r, s, first));
    } else {
        CHECK(readable(r, s, r.position(s)) == (reach <= r.position(s)));
    }
    const std::int64_t below = reach % 2 == 0 ? reach - 2 : reach - 1;
    if (below >= 0) {
        CHECK_FALSE(readable(r, s, below));
        CHECK(r.ring(s, below) == KvRing::none);
    }
}

struct NullNotices final : ttiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const nlohmann::json&) override {}
    void memory_ledger(const nlohmann::json&) override {}
};

NullNotices& notices() {
    static NullNotices n;
    return n;
}

// A FakeBackend on 8 plain cores after the given --set values.
std::unique_ptr<FakeBackend> make_fake(const std::vector<std::string>& sets) {
    ttiom::engine::ConfigOptions o;
    o.fake = true;
    o.topology.emplace();
    for (int c = 0; c < 8; ++c) {
        o.topology->cores.push_back({c});
    }
    o.model_dir_env = "";
    ttiom::engine::Config c(o);
    for (const std::string& set : sets) {
        c.apply_set(set);
    }
    c.finish();
    return std::make_unique<FakeBackend>(c, notices());
}

constexpr std::size_t kVocab = FakeBackend::vocab;
using Ids = std::vector<std::int32_t>;
using Row = std::vector<float>;

// n byte ids from a fixed-seed LCG: (seed, k) gives the same id in every call.
Ids ids_of(std::size_t n, std::uint64_t seed) {
    Ids ids(n);
    std::uint64_t h = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (auto& id : ids) {
        h = h * 6364136223846793005ULL + 1442695040888963407ULL;
        id = static_cast<std::int32_t>(3 + (h >> 33) % 256);
    }
    return ids;
}

// The score logits of `ids` fed to s as one part.
Row score(ttiom::engine::Backend& b, std::int32_t s, const Ids& ids) {
    Row logits(ids.size() * kVocab);
    const Part part{.session = s, .kind = PartKind::score, .ids = ids, .logits = logits};
    b.window(std::span(&part, 1));
    return logits;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

// The round trip's config (KV-SEAM plan § Test seams): the 2,049-row call [2,048, 4,097) is a legal sweep.
std::vector<std::string> kv_sets(std::int32_t sessions) {
    return {
        "sessions=" + std::to_string(sessions),
        "prefill.chunk_tokens=2048",
        "prefill.sweep_tokens=4096",
        "context_length=8192",
        "fake.kv_logits=true",
        "fake.eos_after=-1"};
}

Bytes read_rows(ttiom::engine::Backend& b, std::int32_t s, std::int64_t first, std::int64_t end) {
    Bytes out(ttiom::engine::rows_bytes(b.kv_layout(), first, end));
    b.read_rows(s, first, end, out);
    return out;
}

Bytes read_point(ttiom::engine::Backend& b, std::int32_t s, std::int64_t R) {
    Bytes out(ttiom::engine::point_bytes(b.kv_layout(), R));
    b.read_point(s, R, out);
    return out;
}

// ids [first, end) of `ids` as one prefill call of s.
void feed(ttiom::engine::Backend& b, std::int32_t s, const Ids& ids, std::size_t first, std::size_t end) {
    b.prefill(s, std::span(ids).subspan(first, end - first), 0);
}

// The rows [0, R) of s in 512-position ranges (the last one shorter), as ENGINE-SAVE stores them.
std::vector<std::pair<std::int64_t, Bytes>> blocks(ttiom::engine::Backend& b, std::int32_t s, std::int64_t R) {
    std::vector<std::pair<std::int64_t, Bytes>> out;
    for (std::int64_t first = 0; first < R; first += 512) {
        out.emplace_back(first, read_rows(b, s, first, std::min<std::int64_t>(first + 512, R)));
    }
    return out;
}

void write_blocks(
    ttiom::engine::Backend& b, std::int32_t s, std::int64_t R, const std::vector<std::pair<std::int64_t, Bytes>>& bs) {
    for (const auto& [first, bytes] : bs) {
        b.write_rows(s, first, std::min<std::int64_t>(first + 512, R), bytes);
    }
}

std::span<const std::int32_t> tail_at(const Ids& ids, std::int64_t R) {
    const auto from = static_cast<std::size_t>(std::max<std::int64_t>(0, R - 3));
    return std::span(ids).subspan(from, static_cast<std::size_t>(R) - from);
}

// A greedy sample, then 16 decode steps, each a 1-id score part followed by a greedy sample: every logit row.
Row decode(ttiom::engine::Backend& b, std::int32_t s) {
    Row all;
    std::int32_t id = 0;
    std::uint64_t step = 0;
    const auto sample = [&] {
        const SampleRow row{.session = s, .sampling = {.temperature = 0.0f}, .step = step++};
        b.sample(std::span(&row, 1), std::span(&id, 1));
    };
    sample();
    for (int i = 0; i < 16; ++i) {
        const Row r = score(b, s, Ids{id});
        all.insert(all.end(), r.begin(), r.end());
        sample();
    }
    return all;
}

// What a precondition case must leave alone: the position, the Session's own rows and the restore log.
struct Snapshot {
    std::int64_t position;
    Bytes rows;
    std::size_t restores;
    static Snapshot of(FakeBackend& b, std::int32_t s) {
        return {b.position(s), read_rows(b, s, 0, b.position(s)), b.record().restore_log.size()};
    }
    bool operator==(const Snapshot&) const = default;
};

// Whether f throws std::logic_error, not std::invalid_argument, naming `what`.
template <typename F>
bool refused_naming(F&& f, const std::string& what) {
    return logic_error_naming(std::forward<F>(f), what);
}

}  // namespace

TEST_SUITE("kv") {
    TEST_CASE("KV: rows_bytes and point_bytes of the device layout") {
        const KvLayout l = device_layout();
        // 512 positions: 3 ratio-2 sources × 256 rows × (1,024 + 256) + 512 rows × 1,280.
        CHECK(ttiom::engine::rows_bytes(l, 0, 512) == 1'638'400);
        CHECK(ttiom::engine::rows_bytes(l, 512, 1024) == 1'638'400);
        // [0, 7): 3 ratio-2 rows per ratio-2 source, 7 ratio-1 rows.
        CHECK(ttiom::engine::rows_bytes(l, 0, 7) == 3 * 3 * 1'280 + 7 * 1'280);
        CHECK(ttiom::engine::rows_bytes(l, 0, 7) == 20'480);
        CHECK(ttiom::engine::rows_bytes(l, 6, 7) == 1'280);
        CHECK(ttiom::engine::rows_bytes(l, 4, 4) == 0);
        // 40 layers × 127 positions × 1,024 B; odd R adds 3 states of 4,096 B.
        CHECK(ttiom::engine::point_bytes(l, 0) == 5'201'920);
        CHECK(ttiom::engine::point_bytes(l, 4096) == 5'201'920);
        CHECK(ttiom::engine::point_bytes(l, 4097) == 5'214'208);
        CHECK_THROWS_AS((void)ttiom::engine::rows_bytes(l, -2, 4), std::invalid_argument);
        CHECK_THROWS_AS((void)ttiom::engine::rows_bytes(l, 6, 4), std::invalid_argument);
        CHECK_THROWS_AS((void)ttiom::engine::point_bytes(l, -1), std::invalid_argument);
    }

    TEST_CASE("KV: a Backend without KV I/O") {
        Plain b;
        CHECK(b.kv_layout().format == 0);
        CHECK(b.kv_layout().sources.empty());
        CHECK(b.point_reach(0) == 7);
        std::vector<std::byte> buf(16);
        const std::vector<std::int32_t> tail;
        CHECK(logic_error_naming([&] { b.read_rows(0, 0, 2, buf); }, "read_rows: no KV I/O"));
        CHECK(logic_error_naming([&] { b.write_rows(0, 0, 2, buf); }, "write_rows: no KV I/O"));
        CHECK(logic_error_naming([&] { b.read_point(0, 0, buf); }, "read_point: no KV I/O"));
        CHECK(logic_error_naming([&] { b.restore(0, 0, tail, buf); }, "restore: no KV I/O"));
    }

    TEST_CASE("KV: KvReach rule 1, reset and restore") {
        KvReach r(1, kS, 0);
        CHECK(r.position(0) == 0);
        check_reach(r, 0, 0);
        CHECK(readable(r, 0, 0));
        r.fed(0, 2048, false);
        r.fed(0, 2048, false);
        r.restored(0, 3000, true);  // lo = 2,873: readable from 3,000 only
        CHECK(r.position(0) == 3000);
        check_reach(r, 0, 3000);
        CHECK(r.ring(0, 3000) == KvRing::own);
        r.restored(0, 100, true);  // R <= 127: everything
        check_reach(r, 0, 0);
        CHECK(readable(r, 0, 100));
        CHECK(readable(r, 0, 0));
        r.fed(0, 2048, false);
        r.fed(0, 2048, false);  // p 4,196, lo 2,020
        check_reach(r, 0, 2147);
        r.restored(0, 3000, false);  // in place: lo unchanged
        CHECK(r.position(0) == 3000);
        check_reach(r, 0, 2147);
        CHECK(readable(r, 0, 3000));
        CHECK_FALSE(readable(r, 0, 3002));
        CHECK_THROWS_AS(r.restored(0, 2000, false), std::invalid_argument);  // in place below the reach
        r.reset(0);
        CHECK(r.position(0) == 0);
        check_reach(r, 0, 0);
    }

    TEST_CASE("KV: KvReach rule 2, one KV set") {
        KvReach r(1, kS, 0);
        r.fed(0, 2048, false);
        check_reach(r, 0, 0);  // e − 2,049 < 0
        CHECK(readable(r, 0, 2048));
        r.fed(0, 2048, false);
        check_reach(r, 0, 4096 - 2049);
        CHECK(r.ring(0, 2048) == KvRing::own);
        CHECK(readable(r, 0, 4096));
        CHECK_FALSE(readable(r, 0, 4097));
        r.fed(0, 1, false);  // a decode row to 4,097
        check_reach(r, 0, 4097 - 2049);
        CHECK(readable(r, 0, 4097));
        CHECK_FALSE(readable(r, 0, 4095));  // odd, not p
        for (int i = 0; i < 4; ++i) {
            r.fed(0, 32, false);  // short steps to 4,225
        }
        check_reach(r, 0, 4225 - 2049);
        r.fed(0, 4096, false);  // a Prefill Sweep to 8,321
        check_reach(r, 0, 8321 - 2049);
    }

    TEST_CASE("KV: KvReach rule 3, a chunk at several KV sets") {
        KvReach r(4, kS, 0);
        r.fed(0, 2048, false);
        check_reach(r, 0, 0);  // the chunk ring: e − 2,048
        CHECK(r.ring(0, 0) == KvRing::chunk);
        CHECK(r.ring(0, 2046) == KvRing::chunk);
        CHECK(r.ring(0, 2048) == KvRing::own);  // own ring from e − 1
        r.fed(1, 2048, false);                  // Session 1's chunk takes the chunk ring
        check_reach(r, 0, 2047);
        check_reach(r, 1, 0);
        r.fed(0, 2048, false);  // p 2,048 → e 4,096: lo_c = max(1,920, 1,921, 1,920)
        check_reach(r, 0, 4096 - 2048);
        CHECK(r.ring(0, 2048) == KvRing::chunk);
        CHECK(r.ring(0, 4094) == KvRing::chunk);
        CHECK(r.ring(0, 4096) == KvRing::own);
        check_reach(r, 1, 2047);  // Session 1 lost it
        r.fed(2, 2048, false);
        check_reach(r, 0, 4095);
    }

    TEST_CASE("KV: KvReach rule 4, short steps at several KV sets") {
        KvReach r(4, kS, 0);
        r.fed(0, 2048, false);
        r.fed(0, 2047, false);  // e_c 4,095, own reach 4,094
        r.fed(0, 1, false);     // to 4,096: max(e_c − 1, e − 33) = 4,094; the chunk ring still joins
        CHECK(r.ring(0, 4094) == KvRing::own);
        CHECK(r.ring(0, 4092) == KvRing::chunk);
        check_reach(r, 0, 2048);  // lo_c = max(1,920, 1,921, 1,919)
        const std::vector<std::pair<std::int64_t, std::int64_t>> steps{
            {20, 4094}, {1, 4094}, {31, 4115}, {31, 4146}, {31, 4177}, {1, 4178}};
        std::int64_t e = 4096;
        for (const auto& [rows, own] : steps) {
            r.fed(0, rows, false);
            e += rows;
            INFO("step to " << e);
            CHECK(own == std::max<std::int64_t>(4095 - 1, e - 33));
            CHECK(r.ring(0, own % 2 == 0 ? own : own + 1) == KvRing::own);
            const std::int64_t below = own % 2 == 0 ? own - 2 : own - 1;
            CHECK(r.ring(0, below) != KvRing::own);
        }
        // The gap: the own ring starts past e_c, so the reach is the own ring's; the chunk ring's range stays.
        check_reach(r, 0, 4178);
        CHECK(r.ring(0, 4094) == KvRing::chunk);
        CHECK(r.ring(0, 4096) == KvRing::none);
        r.fed(2, 2048, false);  // another set's chunk: the own ring alone
        check_reach(r, 0, 4178);
        CHECK(r.ring(0, 4094) == KvRing::none);
    }

    TEST_CASE("KV: KvReach rule 5, a skipped chunk") {
        KvReach r(1, kS, kLag);
        r.fed(0, 2048, true);
        r.fed(0, 2048, true);  // F = 4,096
        check_reach(r, 0, 4096 + 2413);
        CHECK_FALSE(readable(r, 0, 4096));  // p itself is below the reach
        r.fed(0, 2048, false);
        check_reach(r, 0, 4096 + 2413);
        CHECK_FALSE(readable(r, 0, 6144));
        r.fed(0, 2048, false);  // p 8,192 >= F + 2,413
        check_reach(r, 0, 4096 + 2413);
        CHECK(readable(r, 0, 4096 + 2414));
        CHECK_FALSE(readable(r, 0, 4096 + 2412));

        KvReach four(4, kS, kLag);  // the chunk ring too
        four.fed(0, 2048, true);
        check_reach(four, 0, 2048 + 2413);
        four.fed(0, 2048, false);
        four.fed(0, 2048, false);  // p 6,144: own reach 6,143, chunk lo_c max(4,334, 3,969, 3,968)
        check_reach(four, 0, 2048 + 2413);
        CHECK(four.ring(0, 4462) == KvRing::chunk);
    }

    TEST_CASE("KV: KvReach check refusals") {
        KvReach r(2, kS, 0);
        r.fed(0, 2048, false);
        r.fed(0, 2048, false);
        r.fed(0, 3, false);  // p 4,099
        CHECK(readable(r, 0, 4099));
        CHECK_FALSE(readable(r, 0, 4100));  // above p
        CHECK_FALSE(readable(r, 0, 4097));  // odd, not p
        CHECK_FALSE(readable(r, 0, -2));
        CHECK_THROWS_AS(r.check(2, 0), std::invalid_argument);
        CHECK_THROWS_AS(r.check(-1, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)r.position(2), std::invalid_argument);
        CHECK_THROWS_AS(r.fed(2, 1, false), std::invalid_argument);
        CHECK(r.ring(0, 4097) == KvRing::none);
    }

    TEST_CASE("KV: fake.kv_logits makes rows depend on the whole prefix") {
        const Ids a = ids_of(200, 1);
        Ids b = a;
        b[5] = a[5] == 3 ? 4 : 3;  // one early id differs
        const Ids next{7, 8};
        for (const bool on : {false, true}) {
            INFO("fake.kv_logits " << on);
            const std::vector<std::string> sets{
                "sessions=2", "fake.eos_after=-1", std::string("fake.kv_logits=") + (on ? "true" : "false")};
            const auto one = make_fake(sets);
            const auto two = make_fake(sets);
            one->prefill(0, a, 0);
            one->prefill(1, a, 0);
            two->prefill(0, b, 0);
            const Row ra = score(*one, 0, next);
            CHECK(same_bits(ra, score(*one, 1, next)));  // the same prompt in another Session
            const Row rb = score(*two, 0, next);
            CHECK(same_bits(ra, rb) == !on);
            if (!on) {  // off: today's (p, x, g) logits
                Row expected(kVocab);
                FakeBackend::logits(0, -1, false, 201, 8, 0, expected);
                CHECK(same_bits(std::span(ra).subspan(kVocab), expected));
            }
        }
    }

    TEST_CASE("KV: FakeBackend's layout") {
        const auto b = make_fake(kv_sets(1));
        const KvLayout l = b->kv_layout();
        CHECK(l.format == 1);
        REQUIRE(l.sources.size() == 4);
        const std::vector<std::pair<std::int32_t, std::int32_t>> sources{{2, 2}, {8, 2}, {14, 2}, {20, 1}};
        for (std::size_t k = 0; k < 4; ++k) {
            CHECK(l.sources[k].layer == sources[k].first);
            CHECK(l.sources[k].ratio == sources[k].second);
            CHECK(l.sources[k].kv_row_bytes == 16);
            CHECK(l.sources[k].key_row_bytes == 16);
        }
        CHECK(l.ring_layers == 40);
        CHECK(l.ring_positions == 127);
        CHECK(l.ring_row_bytes == 16);
        CHECK(l.state_bytes == 16);
    }

    TEST_CASE("KV: FakeBackend round trip at a call end and mid-call") {
        const Ids prompt = ids_of(5000, 3);
        for (const std::int32_t sessions : {1, 4}) {
            for (const std::int64_t R : {4097, 4096, 3000}) {
                INFO("sessions " << sessions << ", R " << R);
                const auto rr = static_cast<std::size_t>(R);
                const auto b = make_fake(kv_sets(sessions));
                feed(*b, 0, prompt, 0, 2048);
                feed(*b, 0, prompt, 2048, 4097);
                const auto saved = blocks(*b, 0, R);
                const Bytes point = read_point(*b, 0, R);
                feed(*b, 0, prompt, 4097, 5000);
                // At several sets the 903-row call moves the chunk ring's reach to 4,097; at one set 3,000 stays.
                CHECK(b->point_reach(0) == (sessions == 1 ? 5000 - 2049 : 4097));
                const std::int32_t t = sessions == 1 ? 0 : 1;
                if (sessions == 1) {
                    b->reset(0);
                    const Ids other = ids_of(3000, 4);
                    feed(*b, 0, other, 0, 2048);
                    feed(*b, 0, other, 2048, 3000);
                } else {
                    feed(*b, 1, ids_of(100, 5), 0, 100);
                }
                const std::uint64_t steps = b->record().steps;
                write_blocks(*b, t, R, saved);
                b->restore(t, R, tail_at(prompt, R), point);
                CHECK(b->position(t) == R);
                const auto log = b->record().restore_log;
                REQUIRE(log.size() == 1);
                CHECK(log[0].session == t);
                CHECK(log[0].R == R);
                CHECK_FALSE(log[0].in_place);
                CHECK(log[0].after_step == steps);
                if (sessions != 1) {
                    CHECK(read_rows(*b, t, 0, R) == read_rows(*b, 0, 0, R));
                }
                feed(*b, t, prompt, rr, 5000);
                const Row restored = decode(*b, t);

                const auto ref = make_fake(kv_sets(sessions));
                feed(*ref, 0, prompt, 0, 2048);
                feed(*ref, 0, prompt, 2048, rr);
                feed(*ref, 0, prompt, rr, 5000);
                const Row expected = decode(*ref, 0);
                CHECK(same_bits(restored, expected));
                CHECK(read_rows(*b, t, 0, 5016) == read_rows(*ref, 0, 0, 5016));
                CHECK(read_point(*b, t, 5016) == read_point(*ref, 0, 5016));
            }
        }
    }

    TEST_CASE("KV: FakeBackend restore in place and at 0") {
        const Ids prompt = ids_of(5000, 6);
        for (const std::int32_t sessions : {1, 4}) {
            INFO("sessions " << sessions);
            const auto b = make_fake(kv_sets(sessions));
            feed(*b, 0, prompt, 0, 2048);
            feed(*b, 0, prompt, 2048, 4097);
            b->restore(0, 3000, tail_at(prompt, 3000), {});
            CHECK(b->position(0) == 3000);
            REQUIRE(b->record().restore_log.size() == 1);
            CHECK(b->record().restore_log[0].in_place);
            feed(*b, 0, prompt, 3000, 5000);
            const auto ref = make_fake(kv_sets(sessions));
            feed(*ref, 0, prompt, 0, 2048);
            feed(*ref, 0, prompt, 2048, 3000);
            feed(*ref, 0, prompt, 3000, 5000);
            CHECK(same_bits(decode(*b, 0), decode(*ref, 0)));
            CHECK(read_rows(*b, 0, 0, 5016) == read_rows(*ref, 0, 0, 5016));

            const std::uint64_t resets = b->record().resets;
            b->restore(0, 0, {}, {});
            CHECK(b->position(0) == 0);
            CHECK(b->record().resets == resets + 1);
            CHECK(b->record().restore_log.size() == 2);
            CHECK(b->point_reach(0) == 0);
        }
    }

    TEST_CASE("KV: a restore ends the last step for every Session, and clears the restored one's picks") {
        const Ids prompt = ids_of(600, 9);
        const auto b = make_fake(kv_sets(4));
        feed(*b, 0, prompt, 0, 300);
        feed(*b, 1, prompt, 0, 600);
        CHECK(b->session_picks(1).routed_picks > 0);
        b->restore(1, 300, tail_at(prompt, 300), {});
        CHECK(b->session_picks(1).routed_picks == 0);
        std::int32_t out = 0;
        const SampleRow other{.session = 0, .sampling = {.temperature = 0}, .step = 0};
        CHECK_THROWS_AS(b->sample(std::span(&other, 1), std::span(&out, 1)), std::logic_error);
        const SampleRow own{.session = 1, .sampling = {.temperature = 0}, .step = 0};
        CHECK_THROWS_AS(b->sample(std::span(&own, 1), std::span(&out, 1)), std::logic_error);
    }

    TEST_CASE("KV: FakeBackend refuses a corrupt restore") {
        const Ids prompt = ids_of(4097, 7);
        const std::int64_t R = 4096;
        const auto b = make_fake(kv_sets(4));
        feed(*b, 0, prompt, 0, 2048);
        feed(*b, 0, prompt, 2048, 4097);
        const auto saved = blocks(*b, 0, R);
        const Bytes point = read_point(*b, 0, R);
        const Bytes other_r = read_point(*b, 0, 3000);
        const auto stranger = make_fake(kv_sets(4));
        const Ids other = ids_of(4097, 8);
        feed(*stranger, 0, other, 0, 2048);
        feed(*stranger, 0, other, 2048, 4097);
        const Bytes other_prefix = read_point(*stranger, 0, R);
        const auto tail = tail_at(prompt, R);
        const std::int32_t t = 2;
        const auto unchanged = [&] {
            CHECK(b->position(t) == 0);
            CHECK(b->record().restore_log.empty());
        };
        SUBCASE("a flipped byte in a row") {
            auto bad = saved;
            bad[3].second[37] ^= std::byte{1};
            write_blocks(*b, t, R, std::vector(saved.begin(), saved.begin() + 3));
            CHECK(refused_naming(
                [&] { b->write_rows(t, bad[3].first, bad[3].first + 512, bad[3].second); },
                "FakeBackend::write_rows:"));
            unchanged();
        }
        SUBCASE("a point read at another R") {
            write_blocks(*b, t, R, saved);
            CHECK(refused_naming([&] { b->restore(t, R, tail, other_r); }, "FakeBackend::restore:"));
            unchanged();
        }
        SUBCASE("a 512-position range left unwritten") {
            auto some = saved;
            some.erase(some.begin() + 2);
            write_blocks(*b, t, R, some);
            CHECK(refused_naming([&] { b->restore(t, R, tail, point); }, "FakeBackend::restore:"));
            unchanged();
        }
        SUBCASE("a ring of another prefix") {
            write_blocks(*b, t, R, saved);
            CHECK(refused_naming([&] { b->restore(t, R, tail, other_prefix); }, "FakeBackend::restore:"));
            unchanged();
        }
        // The good writes restore afterwards.
        b->reset(t);
        write_blocks(*b, t, R, saved);
        b->restore(t, R, tail, point);
        CHECK(b->position(t) == R);
    }

    TEST_CASE("KV: FakeBackend preconditions change nothing") {
        const Ids prompt = ids_of(4097, 9);
        const auto b = make_fake(kv_sets(2));
        feed(*b, 0, prompt, 0, 2048);
        feed(*b, 0, prompt, 2048, 4097);  // own reach 4,096, the chunk ring's 2,048
        const Snapshot before = Snapshot::of(*b, 0);
        CHECK(b->point_reach(0) == 2048);
        const KvLayout l = b->kv_layout();
        const Bytes rows = read_rows(*b, 0, 0, 512);
        const Bytes point = read_point(*b, 0, 4096);
        const auto tail = tail_at(prompt, 4096);
        const auto refuse = [&](auto&& f) { CHECK_THROWS_AS(f(), std::invalid_argument); };
        Bytes buf(ttiom::engine::rows_bytes(l, 0, 4));
        refuse([&] { b->read_rows(0, 1, 5, buf); });  // odd first
        refuse([&] {
            Bytes o(ttiom::engine::rows_bytes(l, 0, 4098));
            b->read_rows(0, 0, 4098, o);
        });                                               // end > position
        refuse([&] { b->read_rows(0, 0, 6, buf); });      // a buffer of another size
        refuse([&] { b->read_rows(0, 4, 4, buf); });      // no rows
        refuse([&] { b->read_rows(2, 0, 4, buf); });      // session out of range
        refuse([&] { b->write_rows(0, 1, 513, rows); });  // odd first
        refuse([&] { b->write_rows(0, 0, 510, rows); });  // a buffer of another size
        refuse([&] {
            Bytes o(ttiom::engine::rows_bytes(l, 8190, 8194));
            b->write_rows(0, 8190, 8194, o);
        });  // > context
        refuse([&] { b->write_rows(2, 0, 512, rows); });
        Bytes pbuf(point.size());
        refuse([&] { b->read_point(0, 4095, pbuf); });  // odd R, not p
        refuse([&] { b->read_point(0, 2046, pbuf); });  // below point_reach
        refuse([&] { b->read_point(0, 4098, pbuf); });  // above p
        refuse([&] { b->read_point(0, 4097, pbuf); });  // another size (odd R has the states)
        refuse([&] { b->read_point(2, 4096, pbuf); });
        refuse([&] { b->restore(0, 8192, tail, point); });  // R >= context_length
        refuse([&] { b->restore(0, -2, tail, point); });
        refuse([&] { b->restore(0, 4096, tail.subspan(1), point); });          // tail of 2, not 3
        refuse([&] { b->restore(0, 2, tail, Bytes(point.size())); });          // tail of 3, not 2
        refuse([&] { b->restore(0, 4096, tail, Bytes(point.size() - 16)); });  // point of another size
        refuse([&] { b->restore(0, 4095, tail_at(prompt, 4095), {}); });       // in place: odd R, not p
        refuse([&] { b->restore(0, 2046, tail_at(prompt, 2046), {}); });       // in place: below the reach
        refuse([&] { b->restore(2, 4096, tail, point); });
        CHECK(Snapshot::of(*b, 0) == before);
        CHECK(b->point_reach(0) == 2048);
    }

    TEST_CASE("KV: FakeBackend after write_rows only writes, restore or reset") {
        const Ids prompt = ids_of(200, 10);
        const auto b = make_fake(kv_sets(2));
        feed(*b, 0, prompt, 0, 100);
        feed(*b, 1, prompt, 0, 100);
        const Bytes rows = read_rows(*b, 1, 0, 100);
        const Bytes point = read_point(*b, 1, 100);
        b->write_rows(0, 0, 100, rows);
        const Ids one{5};
        Row logits(kVocab);
        const Part part{.session = 0, .kind = PartKind::score, .ids = one, .logits = logits};
        const SampleRow sample{.session = 0, .sampling = {.temperature = 0.0f}, .step = 0};
        std::int32_t id = 0;
        Bytes pbuf(point.size());
        Bytes rbuf(rows.size());
        CHECK(refused_naming([&] { b->prefill(0, one, 0); }, "written"));
        feed(*b, 1, prompt, 100, 150);  // another Session's calls still run
        CHECK(refused_naming([&] { b->window(std::span(&part, 1)); }, "written"));
        (void)score(*b, 1, one);
        CHECK(refused_naming([&] { b->sample(std::span(&sample, 1), std::span(&id, 1)); }, "written"));
        CHECK(refused_naming([&] { b->read_rows(0, 0, 100, rbuf); }, "written"));
        CHECK(refused_naming([&] { b->read_point(0, 100, pbuf); }, "written"));
        CHECK(b->position(0) == 100);
        b->write_rows(0, 0, 100, rows);
        b->restore(0, 100, tail_at(prompt, 100), point);
        feed(*b, 0, prompt, 100, 101);
        b->write_rows(0, 0, 100, rows);
        b->reset(0);
        feed(*b, 0, prompt, 0, 1);
        CHECK(b->position(0) == 1);
    }

    TEST_CASE("KV: TimedBackend forwards the KV I/O") {
        const Ids prompt = ids_of(300, 11);
        const auto direct = make_fake(kv_sets(2));
        const auto inner = make_fake(kv_sets(2));
        ttiom::engine::Watchdog watchdog(std::chrono::seconds(60), [](std::string_view, std::int64_t) {});
        ttiom::engine::TimedBackend timed(*inner, watchdog);
        for (ttiom::engine::Backend* b :
             {static_cast<ttiom::engine::Backend*>(direct.get()), static_cast<ttiom::engine::Backend*>(&timed)}) {
            feed(*b, 0, prompt, 0, 300);
        }
        const KvLayout l = timed.kv_layout();
        CHECK(l.format == 1);
        CHECK(l.sources.size() == 4);
        CHECK(l.ring_positions == 127);
        CHECK(timed.point_reach(0) == direct->point_reach(0));
        CHECK(read_rows(timed, 0, 2, 300) == read_rows(*direct, 0, 2, 300));
        const Bytes point = read_point(timed, 0, 300);
        CHECK(point == read_point(*direct, 0, 300));
        timed.write_rows(1, 0, 300, read_rows(*direct, 0, 0, 300));
        timed.restore(1, 300, tail_at(prompt, 300), point);
        CHECK(inner->position(1) == 300);
        REQUIRE(inner->record().restore_log.size() == 1);
        CHECK(inner->record().restore_log[0].session == 1);
        CHECK(inner->record().restore_log[0].R == 300);
        CHECK(read_rows(*inner, 1, 0, 300) == read_rows(*direct, 0, 0, 300));
    }

    TEST_CASE("KV: TimedBackend times restore") {
        // A restore that blocks until the Watchdog fires: its call name is "restore".
        struct Blocking final : Plain {
            std::mutex mutex;
            std::condition_variable cv;
            bool released = false;
            void restore(
                std::int32_t, std::int64_t, std::span<const std::int32_t>, std::span<const std::byte>) override {
                std::unique_lock lock(mutex);
                cv.wait(lock, [this] { return released; });
            }
        } inner;
        std::string fired;
        ttiom::engine::Watchdog watchdog(std::chrono::milliseconds(200), [&](std::string_view call, std::int64_t) {
            {
                const std::lock_guard lock(inner.mutex);
                fired = call;
                inner.released = true;
            }
            inner.cv.notify_all();
        });
        ttiom::engine::TimedBackend timed(inner, watchdog);
        timed.restore(0, 0, {}, {});
        const std::lock_guard lock(inner.mutex);
        CHECK(fired == "restore");
    }
}
