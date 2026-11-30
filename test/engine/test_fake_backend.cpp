// SPDX-License-Identifier: Apache-2.0

// FakeBackend and the device placeholder against 002-ENGINE/ENGINE/SEAM's Spec § FakeBackend, through Backend
// (make_fake_backend) and FakeBackend's recordings. Expected logits come from FakeBackend::logits, itself pinned
// by a value computed by hand from its formula.

#include <doctest/doctest.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "dense/sampling.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "support/thread_masks.hpp"
#include "ttiom/hostcache/host_cache.hpp"

using ttiom::engine::Config;
using ttiom::engine::ConfigOptions;
using ttiom::engine::DeviceError;
using ttiom::engine::FakeBackend;
using ttiom::engine::Sampling;
using Ids = std::vector<std::int32_t>;
using Row = std::vector<float>;

namespace {

// A finished fake-mode Config on 8 plain cores, after the given --set values.
Config fake_config(std::initializer_list<const char*> sets = {}) {
    ConfigOptions o;
    o.fake = true;
    o.topology.emplace();
    for (int c = 0; c < 8; ++c) {
        o.topology->cores.push_back({c});
    }
    o.model_dir_env = "";
    Config c(o);
    for (const char* s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

struct RecordingNotices final : ttiom::engine::Notices {
    struct Load {
        double ms;
        std::uint32_t experts, failed;
        std::thread::id thread;
    };
    mutable std::mutex mutex;
    std::vector<std::pair<std::string, std::string>> warnings;
    std::vector<Load> loads;
    std::vector<ttiom::HostCacheLoadReport> host_loads;
    std::vector<std::string> order;  // "cache_loaded", "host_cache_loaded"
    std::vector<nlohmann::json> diags;
    std::vector<nlohmann::json> ledgers;

    void warning(std::string_view code, std::string_view message) override {
        const std::lock_guard lock(mutex);
        warnings.emplace_back(code, message);
    }
    void cache_loaded(double ms, std::uint32_t experts, std::uint32_t failed) override {
        const std::lock_guard lock(mutex);
        loads.push_back({ms, experts, failed, std::this_thread::get_id()});
        order.emplace_back("cache_loaded");
    }
    void host_cache_loaded(const ttiom::HostCacheLoadReport& r) override {
        const std::lock_guard lock(mutex);
        host_loads.push_back(r);
        order.emplace_back("host_cache_loaded");
    }
    void diag(const nlohmann::json& fields) override {
        const std::lock_guard lock(mutex);
        diags.push_back(fields);
    }
    void memory_ledger(const nlohmann::json& fields) override {
        const std::lock_guard lock(mutex);
        ledgers.push_back(fields);
    }
};

// Notices whose cache_loaded records its thread's tid and blocks until release().
struct BlockingNotices final : ttiom::engine::Notices {
    std::mutex mutex;
    std::condition_variable cv;
    pid_t tid = 0;  // guarded by mutex; set on entry to cache_loaded
    bool released = false;

    void cache_loaded(double, std::uint32_t, std::uint32_t) override {
        std::unique_lock lock(mutex);
        tid = gettid();
        cv.notify_all();
        cv.wait(lock, [this] { return released; });
    }
    void release() {
        {
            const std::lock_guard lock(mutex);
            released = true;
        }
        cv.notify_all();
    }
    void warning(std::string_view, std::string_view) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const nlohmann::json&) override {}
    void memory_ledger(const nlohmann::json&) override {}
};

constexpr std::size_t vocab = ttiom::engine::ByteCodec::vocab;
const Sampling greedy{.temperature = 0.0f};
using dense_sampling = ttiom::dense::Sampling;

struct Fake {
    RecordingNotices notices;
    std::unique_ptr<ttiom::engine::Backend> backend;
    explicit Fake(std::initializer_list<const char*> sets = {}) :
        backend(ttiom::engine::make_fake_backend(fake_config(sets), notices)) {}
    ttiom::engine::Backend& operator*() const { return *backend; }
    ttiom::engine::Backend* operator->() const { return backend.get(); }
    FakeBackend& fake() const { return dynamic_cast<FakeBackend&>(*backend); }
};

// n byte ids 3 + (k * 37 + 11) % 256.
Ids prompt(std::size_t n) {
    Ids ids;
    for (std::size_t k = 0; k < n; ++k) {
        ids.push_back(static_cast<std::int32_t>(3 + (k * 37 + 11) % 256));
    }
    return ids;
}

Row expected_row(
    std::uint64_t salt, std::int64_t eos_after, bool tie, std::int64_t p, std::int32_t x, std::uint64_t g) {
    Row row(vocab);
    FakeBackend::logits(salt, eos_after, tie, p, x, g, row);
    return row;
}

bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

// All rows of windows of up to 16 ids over `ids`, fed from the current position.
Row window_rows(ttiom::engine::Backend& b, const Ids& ids) {
    Row all(ids.size() * vocab);
    for (std::size_t at = 0; at < ids.size(); at += 16) {
        const std::size_t n = std::min<std::size_t>(16, ids.size() - at);
        b.window(std::span(ids).subspan(at, n), std::span(all).subspan(at * vocab, n * vocab));
    }
    return all;
}

// Greedy generation after a prefill of `prompt_ids`: sample, window({t}), sample, ...
Ids generate(ttiom::engine::Backend& b, const Ids& prompt_ids, std::size_t n) {
    b.prefill(prompt_ids, {});
    Ids out;
    for (std::size_t k = 0; k < n; ++k) {
        const std::int32_t t = b.sample(greedy, k);
        out.push_back(t);
        if (k + 1 < n) {
            b.window(std::span(&t, 1), {});
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("seam") {
    TEST_CASE("make_device_backend's placeholder throws DeviceError") {
        const Config config = fake_config();
        RecordingNotices notices;
        CHECK_THROWS_AS((void)ttiom::engine::make_device_backend(config, notices), DeviceError);
    }

    TEST_CASE("fake info: 266 ids, BOS 0, EOS 1, max_context from context_length; a ByteCodec") {
        const Fake f({"context_length=64"});
        const auto info = f->info();
        CHECK(info.vocab == 266);
        CHECK(info.bos == 0);
        CHECK(info.eos == 1);
        CHECK(info.max_context == 64);
        CHECK(info.kv_mib == 0.0);
        CHECK(info.cache_slots == 0);
        CHECK(dynamic_cast<const ttiom::engine::ByteCodec*>(&f->codec()) != nullptr);
    }

    TEST_CASE("fake info: the Prompt Cache's host Tier and kv_identity") {
        const auto info = Fake({})->info();
        CHECK(info.prompt_cache_host_bytes == 4'294'967'296);
        CHECK(info.prompt_cache_host_source == "host_cache");
        CHECK(info.kv_identity == "fake\nfake.salt=0");
        CHECK(Fake({"fake.salt=7"})->info().kv_identity == "fake\nfake.salt=7");
        const auto set = Fake({"prompt_cache.host.mib=64"})->info();
        CHECK(set.prompt_cache_host_bytes == 64ULL << 20);
        CHECK(set.prompt_cache_host_source == "set");
        CHECK(Fake({"prompt_cache.host.mib=0"})->info().prompt_cache_host_bytes == 0);
        CHECK(Fake({"reproducible=true"})->info().prompt_cache_host_bytes == 0);
        CHECK(
            Fake({"reproducible=true", "prompt_cache.reproducible=true"})->info().prompt_cache_host_bytes ==
            4'294'967'296);
    }

    TEST_CASE("FakeRecord::kv_reads counts read_rows and read_point calls") {
        const Fake f({});
        const std::vector<std::int32_t> ids(600, 5);
        f->prefill(0, ids, 0);
        const ttiom::engine::KvLayout layout = f->kv_layout();
        std::vector<std::byte> rows(ttiom::engine::rows_bytes(layout, 0, 512));
        f->read_rows(0, 0, 512, rows);
        std::vector<std::byte> point(ttiom::engine::point_bytes(layout, 600));
        f->read_point(0, 600, point);
        CHECK(f.fake().record().kv_reads == 2);
    }

    TEST_CASE("FakeBackend::logits follows its formula") {
        // splitmix64(splitmix64(splitmix64(splitmix64(7) ^ 5) ^ 100) ^ 42) = 0xd07b57487dec043a, computed by hand.
        Row row = expected_row(7, -1, false, 5, 100, 0);
        CHECK(row[42] == static_cast<float>(0xd07b57 * 0x1p-20 - 8));
        CHECK(row[0] == -30.0f);
        CHECK(row[1] == -30.0f);
        CHECK(row[2] == -30.0f);
        for (std::size_t id = 3; id < 259; ++id) {
            CHECK((row[id] >= -8.0f && row[id] < 8.0f));
        }
        for (std::size_t id = 259; id < vocab; ++id) {  // the chat template's special tokens
            CHECK(row[id] == -30.0f);
        }
        CHECK(expected_row(7, 3, false, 5, 100, 2)[1] == -30.0f);
        CHECK(expected_row(7, 3, false, 5, 100, 3)[1] == 30.0f);
        CHECK(expected_row(7, 0, false, 5, 100, 0)[1] == 30.0f);
        const Row tied = expected_row(7, -1, true, 5, 100, 0);
        for (std::size_t id = 0; id < vocab; ++id) {
            CHECK(tied[id] == std::round(row[id]));
        }
        Row short_row(vocab - 1);
        CHECK_THROWS_AS(FakeBackend::logits(7, -1, false, 5, 100, 0, short_row), std::invalid_argument);
    }

    TEST_CASE("fake logits are deterministic and salted") {
        const Ids ids = prompt(20);
        const Fake a({"fake.salt=1"});
        const Fake b({"fake.salt=1"});
        const Fake c({"fake.salt=2"});
        const Row ra = window_rows(*a, ids);
        CHECK(bitwise_equal(ra, window_rows(*b, ids)));
        CHECK_FALSE(bitwise_equal(ra, window_rows(*c, ids)));
    }

    TEST_CASE("prefill keeps the last row; every window row equals FakeBackend::logits for its p, x and g") {
        const Fake f({"fake.salt=5", "prefill.chunk_tokens=32", "fake.eos_after=-1"});
        const Ids ids = prompt(100);
        const Row last = expected_row(5, -1, false, 99, ids[99], 0);
        const Sampling s{.temperature = 0.8f, .top_p = 0.9f, .top_k = 50, .seed = 9};
        const dense_sampling d{s.temperature, s.top_p, s.top_k, s.seed};

        REQUIRE(f->prefill(ids, {}));
        CHECK(f->sample(s, 3) == ttiom::dense::sample_logits(last, d, 3));

        f->reset();
        const Row all = window_rows(*f, ids);
        CHECK(bitwise_equal(std::span(all).subspan(99 * vocab, vocab), last));
        for (std::size_t p = 0; p < ids.size(); ++p) {
            CAPTURE(p);
            CHECK(bitwise_equal(
                std::span(all).subspan(p * vocab, vocab),
                expected_row(5, -1, false, static_cast<std::int64_t>(p), ids[p], 0)));
        }
        CHECK(f->sample(s, 3) == ttiom::dense::sample_logits(last, d, 3));

        // After g samples, the rows carry g.
        (void)f->sample(greedy, 1);
        const Ids next = {3 + 'x', 3 + 'y'};
        Row two(2 * vocab);
        f->window(next, two);
        CHECK(bitwise_equal(std::span(two).subspan(0, vocab), expected_row(5, -1, false, 100, next[0], 2)));
        CHECK(bitwise_equal(std::span(two).subspan(vocab), expected_row(5, -1, false, 101, next[1], 2)));
        CHECK(f->sample(greedy, 2) == ttiom::dense::sample_logits(std::span(two).subspan(vocab), {0.0f}, 2));
    }

    TEST_CASE("tie_logits: integer logits, greedy sample takes the lowest maximal id") {
        const Fake f({"fake.tie_logits=true", "fake.eos_after=-1"});
        const Ids ids = prompt(60);
        int tied_tops = 0;
        Row row(vocab);
        for (std::size_t k = 0; k < ids.size(); ++k) {
            f->window(std::span(ids).subspan(k, 1), row);
            CHECK(std::all_of(row.begin(), row.end(), [](float v) { return v == std::round(v); }));
            const float top = *std::max_element(row.begin(), row.end());
            const auto lowest = std::find(row.begin(), row.end(), top) - row.begin();
            tied_tops += std::count(row.begin(), row.end(), top) > 1 ? 1 : 0;
            CHECK(f->sample(greedy, k) == lowest);
        }
        CHECK(tied_tops >= 1);
    }

    TEST_CASE("EOS rule: fake.eos_after k makes the (k+1)-th generated token EOS, again after reset") {
        {
            const Fake f({"fake.eos_after=3"});
            const Ids first = generate(*f, prompt(5), 4);
            CHECK(std::all_of(first.begin(), first.begin() + 3, [](std::int32_t t) { return t >= 3; }));
            CHECK(first[3] == 1);
            f->reset();
            CHECK(generate(*f, prompt(5), 4) == first);
        }
        {
            const Fake f({"fake.eos_after=0"});
            CHECK(generate(*f, prompt(5), 1) == Ids{1});
        }
        {
            const Fake f({"fake.eos_after=-1"});
            const Ids out = generate(*f, prompt(5), 200);
            CHECK(std::all_of(out.begin(), out.end(), [](std::int32_t t) { return t >= 3; }));
        }
    }

    TEST_CASE("fake.special_logit: ids 259-265 at its value, BOS and pad at -30, EOS by fake.eos_after alone") {
        Row row(vocab);
        FakeBackend::logits(7, 3, false, 5, 100, 2, row, 5.0f);
        for (std::size_t id = 259; id < vocab; ++id) {
            CHECK(row[id] == 5.0f);
        }
        CHECK(row[0] == -30.0f);
        CHECK(row[2] == -30.0f);
        CHECK(row[1] == -30.0f);
        FakeBackend::logits(7, 3, false, 5, 100, 3, row, 5.0f);
        CHECK(row[1] == 30.0f);
        const Row plain = expected_row(7, 3, false, 5, 100, 3);
        CHECK(bitwise_equal(std::span(row).subspan(3, 256), std::span(plain).subspan(3, 256)));

        const Fake f({"fake.special_logit=5", "fake.eos_after=-1", "fake.salt=7"});
        const Ids ids = prompt(3);
        const Row rows = window_rows(*f, ids);
        Row want(vocab);
        FakeBackend::logits(7, -1, false, 2, ids[2], 0, want, 5.0f);
        CHECK(bitwise_equal(std::span(rows).subspan(2 * vocab, vocab), want));

        const Fake top({"fake.special_logit=30", "fake.eos_after=-1"});
        CHECK(generate(*top, prompt(5), 1) == Ids{259});
    }

    TEST_CASE("fake.markup_logit: ids of '<', '/', '\"' and DSML at its value; 259-264 keep fake.special_logit") {
        const std::vector<std::size_t> markup{3 + 0x3C, 3 + 0x2F, 3 + 0x22, 265};
        const auto is_markup = [&](std::size_t id) {
            return std::find(markup.begin(), markup.end(), id) != markup.end();
        };
        Row row(vocab);
        FakeBackend::logits(7, 3, false, 5, 100, 3, row, 5.0f, 10.0f);
        for (const std::size_t id : markup) {
            CHECK(row[id] == 10.0f);
        }
        for (std::size_t id = 259; id < 265; ++id) {
            CHECK(row[id] == 5.0f);
        }
        CHECK(row[0] == -30.0f);
        CHECK(row[1] == 30.0f);
        CHECK(row[2] == -30.0f);
        const Row plain = expected_row(7, 3, false, 5, 100, 3);
        for (std::size_t id = 3; id < 259; ++id) {
            if (!is_markup(id)) {
                CAPTURE(id);
                CHECK(std::bit_cast<std::uint32_t>(row[id]) == std::bit_cast<std::uint32_t>(plain[id]));
            }
        }

        FakeBackend::logits(7, -1, true, 5, 100, 0, row, 5.0f, 9.6f);
        for (const std::size_t id : markup) {
            CHECK(row[id] == 10.0f);
        }
        FakeBackend::logits(7, -1, true, 5, 100, 0, row, 5.0f, -2.5f);
        for (const std::size_t id : markup) {
            CHECK(row[id] == -3.0f);
        }

        Row off(vocab);
        FakeBackend::logits(7, 3, false, 5, 100, 3, row, 5.0f);
        FakeBackend::logits(7, 3, false, 5, 100, 3, off, 5.0f, std::nullopt);
        CHECK(bitwise_equal(row, off));

        const Fake f({"fake.markup_logit=10", "fake.special_logit=5", "fake.salt=7", "fake.eos_after=-1"});
        const Ids ids = prompt(3);
        const Row rows = window_rows(*f, ids);
        Row want(vocab);
        FakeBackend::logits(7, -1, false, 2, ids[2], 0, want, 5.0f, 10.0f);
        CHECK(bitwise_equal(std::span(rows).subspan(2 * vocab, vocab), want));
    }

    TEST_CASE("masked sampling: sample passes SampleRow::allowed to sample_logits") {
        const Fake f({"fake.eos_after=-1", "fake.salt=3"});
        const Ids ids = prompt(4);
        REQUIRE(f->prefill(ids, {}));
        const Row last = expected_row(3, -1, false, 3, ids[3], 0);
        std::vector<std::uint64_t> allowed((vocab + 63) / 64);
        for (std::int32_t id : {3 + 'q', 3 + 'z', 260}) {
            allowed[static_cast<std::size_t>(id) / 64] |= std::uint64_t{1} << (id % 64);
        }
        const Sampling s{.temperature = 1.0f, .seed = 11};
        for (std::uint64_t step = 0; step < 20; ++step) {
            CAPTURE(step);
            const ttiom::engine::SampleRow r{.session = 0, .sampling = s, .step = step, .allowed = allowed};
            std::int32_t out = -1;
            f->sample(std::span(&r, 1), std::span(&out, 1));
            CHECK(
                out == ttiom::dense::sample_logits(
                           last, {s.temperature, s.top_p, s.top_k, s.seed}, static_cast<std::int64_t>(step), allowed));
            CHECK((out == 3 + 'q' || out == 3 + 'z' || out == 260));
        }
    }

    TEST_CASE("steps: prefill chunks, Progress and cancel") {
        const Fake f({"prefill.chunk_tokens=32"});
        int calls = 0;
        CHECK(f->prefill(prompt(100), [&] { return ++calls > 0; }));
        CHECK(calls == 4);
        auto r = f.fake().record();
        CHECK(r.steps == 4);
        CHECK(r.ticks == 1);
        REQUIRE(r.prefills.size() == 1);
        CHECK(r.prefills[0].start == 0);
        CHECK(r.prefills[0].tokens == 100);
        CHECK(r.prefills[0].chunks == 4);
        CHECK(r.prefills[0].completed);

        f->reset();
        calls = 0;
        CHECK_FALSE(f->prefill(prompt(100), [&] { return ++calls < 2; }));
        CHECK(calls == 2);
        f->window(prompt(1), {});  // fed after the 2 chunks that ran
        r = f.fake().record();
        CHECK(r.steps == 7);
        CHECK(r.ticks == 2);  // the first prefill's and the window's
        REQUIRE(r.prefills.size() == 2);
        CHECK(r.prefills[1].chunks == 2);
        CHECK_FALSE(r.prefills[1].completed);
        CHECK(r.windows.at(0).start == 64);
        CHECK(r.resets == 1);
    }

    TEST_CASE("steps: fake.throw_at_step and fake.warn_at_step") {
        {
            const Fake f({"fake.throw_at_step=5"});
            for (int k = 0; k < 5; ++k) {
                f->window(prompt(1), {});
            }
            CHECK_THROWS_WITH_AS(f->window(prompt(1), {}), "fake.throw_at_step 5", DeviceError);
            const auto r = f.fake().record();
            CHECK(r.steps == 5);
            CHECK(r.windows.size() == 5);
            CHECK(r.ticks == 5);
            f->window(prompt(1), {});  // step 6 runs
            CHECK(f.fake().record().windows.size() == 6);
        }
        {
            const Fake f({"fake.warn_at_step=2"});
            for (int k = 0; k < 4; ++k) {
                f->window(prompt(1), {});
            }
            REQUIRE(f.notices.warnings.size() == 1);
            CHECK(f.notices.warnings[0].first == "promotion_failed");
            CHECK(f->counters().promotion_failures == 1);
            CHECK(f.fake().record().windows.size() == 4);
        }
    }

    TEST_CASE("steps: fake.hang_at_step blocks until release_hang()") {
        const Fake f({"fake.hang_at_step=1"});
        f->window(prompt(1), {});
        std::atomic<bool> returned{false};
        std::thread step([&] {
            f->window(prompt(1), {});
            returned = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK_FALSE(returned.load());
        CHECK(f.fake().record().windows.size() == 1);  // record() works while the step hangs
        f.fake().release_hang();
        step.join();
        CHECK(returned.load());
        CHECK(f.fake().record().windows.size() == 2);
    }

    TEST_CASE("steps: fake.step_ms sleeps at every step") {
        const Fake f({"fake.step_ms=20"});
        const auto start = std::chrono::steady_clock::now();
        for (int k = 0; k < 3; ++k) {
            f->window(prompt(1), {});
        }
        CHECK(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(60));
    }

    TEST_CASE("recordings and counters: 63 windows of all logits") {
        const Fake f;
        const Ids ids = prompt(62 * 16 + 7);
        (void)window_rows(*f, ids);
        const auto r = f.fake().record();
        REQUIRE(r.windows.size() == 63);
        for (std::size_t k = 0; k < 63; ++k) {
            CAPTURE(k);
            CHECK(r.windows[k].start == static_cast<std::int64_t>(16 * k));
            CHECK(r.windows[k].length == (k < 62 ? 16u : 7u));
            CHECK(r.windows[k].all_logits);
        }
        CHECK(r.ticks == 63);
        CHECK(r.steps == 63);
        const auto c = f->counters();
        CHECK(c.routed_picks == 240 * ids.size());
        CHECK(c.hot_picks == 120 * ids.size());
        CHECK(c.promotions == 63);
        CHECK(c.evictions == 63);
        CHECK(c.promotion_failures == 0);

        f->reset();
        REQUIRE(f->prefill(prompt(10), {}));
        f->window(prompt(1), {});
        CHECK_FALSE(f.fake().record().windows.back().all_logits);
        const auto d = f->counters();
        CHECK(d.routed_picks - c.routed_picks == 240 * 11);
        CHECK(d.hot_picks - c.hot_picks == 120 * 11);
        CHECK(d.promotions - c.promotions == 2);
        CHECK(d.evictions - c.evictions == 2);
    }

    TEST_CASE("save_profile counts every call, and a write only for a writable profile") {
        for (const auto& [set, writes] :
             {std::pair{"placement.profile.read_only=false", true},
              {"placement.profile.read_only=true", false},
              {"placement.profile.shipped_only=true", false}}) {
            CAPTURE(set);
            const Fake f({set});
            CHECK(f->save_profile());
            CHECK(f->save_profile());
            const auto r = f.fake().record();
            CHECK(r.save_calls == 2);
            CHECK(r.saves == (writes ? 2u : 0u));
        }
    }

    TEST_CASE("load_initial_experts: cache_loaded once, on the caller's thread if it waits") {
        RecordingNotices notices;
        {
            const auto b = ttiom::engine::make_fake_backend(fake_config(), notices);
            b->load_initial_experts(true);
            REQUIRE(notices.loads.size() == 1);
            CHECK(notices.loads[0].thread == std::this_thread::get_id());
            CHECK(notices.loads[0].ms == 0.0);
            CHECK(notices.loads[0].experts == 0);
            CHECK(notices.loads[0].failed == 0);
            CHECK(dynamic_cast<FakeBackend&>(*b).record().initial_loads == std::vector<bool>{true});
        }
        {
            const auto b = ttiom::engine::make_fake_backend(fake_config(), notices);
            b->load_initial_experts(false);
            CHECK(dynamic_cast<FakeBackend&>(*b).record().initial_loads == std::vector<bool>{false});
        }
        const std::lock_guard lock(notices.mutex);
        REQUIRE(notices.loads.size() == 2);
        CHECK(notices.loads[1].thread != std::this_thread::get_id());
        CHECK(notices.ledgers.empty());  // FakeBackend has no memory ledger
        // host_cache_loaded once per load, all zero, right after its cache_loaded.
        CHECK(
            notices.order ==
            std::vector<std::string>{"cache_loaded", "host_cache_loaded", "cache_loaded", "host_cache_loaded"});
        for (const ttiom::HostCacheLoadReport& r : notices.host_loads) {
            CHECK(r.ms == 0.0);
            CHECK(r.experts == 0);
            CHECK(r.failed == 0);
            CHECK(r.bytes == 0);
        }
    }

    TEST_CASE(
        "load_initial_experts(false): its thread is named fake_loads and on threads.aux_cpus once the call returns") {
        // Engine::run calls it on the Step Thread: a thread left with the creator's mask would sit on threads.step_cpu
        // (006-CACHE/FLAKY-ENGINE-PROCESS-THREAD-MASKS). The thread blocks in cache_loaded, so it is read while alive.
        cpu_set_t own;
        REQUIRE(sched_getaffinity(0, sizeof own, &own) == 0);
        if (CPU_COUNT(&own) < 2) {
            MESSAGE("one allowed CPU: the thread's mask cannot differ from the creator's");
            return;
        }
        int last = 0;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &own)) {
                last = c;
            }
        }
        const std::string aux = "threads.aux_cpus=" + std::to_string(last);
        BlockingNotices notices;
        const auto b = ttiom::engine::make_fake_backend(fake_config({aux.c_str()}), notices);
        b->load_initial_experts(false);
        pid_t tid = 0;
        {
            std::unique_lock lock(notices.mutex);
            notices.cv.wait(lock, [&] { return notices.tid != 0; });
            tid = notices.tid;
        }
        bool found = false;
        for (const auto& m : ttiom::test::engine::thread_masks(getpid())) {
            if (m.tid == tid) {
                found = true;
                CHECK(m.name == "fake_loads");
                CHECK(m.cpus == std::vector<int>{last});
            }
        }
        CHECK(found);
        notices.release();
    }

    TEST_CASE("precondition errors throw std::invalid_argument without taking a step") {
        const Fake f({"context_length=64"});
        Row row(2 * vocab);
        CHECK_THROWS_AS(f->window({}, {}), std::invalid_argument);
        CHECK_THROWS_AS(f->window(prompt(17), {}), std::invalid_argument);
        CHECK_THROWS_AS(f->window(prompt(1), row), std::invalid_argument);
        CHECK_THROWS_AS(f->window(prompt(3), row), std::invalid_argument);
        CHECK_THROWS_AS((void)f->prefill({}, {}), std::invalid_argument);
        CHECK_THROWS_AS((void)f->prefill(prompt(65), {}), std::invalid_argument);
        REQUIRE(f->prefill(prompt(60), {}));
        CHECK_THROWS_AS(f->window(prompt(5), {}), std::invalid_argument);
        f->window(prompt(4), {});  // exactly to context_length
        CHECK_THROWS_AS(f->window(prompt(1), {}), std::invalid_argument);
        const auto r = f.fake().record();
        CHECK(r.steps == 2);  // the prefill's one chunk and the window that fit
        CHECK(r.windows.size() == 1);
    }
}
