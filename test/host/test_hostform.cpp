// SPDX-License-Identifier: Apache-2.0

// The Host-form seam (005-SSD-STREAMING/HOST-TIER/HOST-FORM): the IQ2_XS HostKernel on synthetic records against
// ColdExpertFfn on the same bytes, landed gating, the wave-read hook and the job times. Nothing is written to disk.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "alloc_hook.hpp"
#include "ffn_fixture.hpp"
#include "host/iq2xs_form.hpp"
#include "host_test.hpp"
#include "record_fixture.hpp"
#include "sweep_harness.hpp"
#include "synthetic.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"

using ttiom::host::ColdExpertFfn;
using ttiom::host::ColdPick;
using ttiom::host::HostKernel;
using ttiom::host::JobTimes;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
using ttiom::host::WaveRead;
using ttiom::host::WaveReads;
namespace hd = ttiom::host::detail;
namespace th = ttiom::test::host;

namespace {

constexpr int kExperts = th::record_experts;
constexpr int kMaxRows = 512;
constexpr double x_scale = 0.4;

ThreadPool& pool_of(int workers) {
    static ThreadPool one(th::pool_options(1));
    static ThreadPool many(th::pool_options(14));
    return workers == 1 ? one : many;
}

std::unique_ptr<HostKernel> kernel_on(ThreadPool& pool) {
    return hd::make_iq2xs_kernel(th::RecordModel::get().layout(), pool, kMaxRows);
}

std::vector<float> run_cold(int layer, const th::Batch& b) {
    ColdExpertFfn ffn(th::RecordModel::get().source(), pool_of(14), kMaxRows);
    std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden);
    ffn.run(layer, b.x, b.n_rows, b.picks, y);
    return y;
}

std::vector<float> run_kernel(
    HostKernel& k, int layer, const th::Batch& b, std::span<const ColdPick> picks, const WaveReads& waves = {}) {
    std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden, 123.0F);
    k.start(layer, b.x, b.n_rows, picks, y, -1, waves);
    k.wait();
    return y;
}

// One landed mark per expert, all set.
struct Marks {
    std::array<std::atomic<bool>, kExperts> m{};
    explicit Marks(bool set = true) {
        for (auto& v : m) {
            v.store(set);
        }
    }
};

std::vector<ColdPick> with_marks(std::vector<ColdPick> picks, Marks& marks) {
    for (auto& p : picks) {
        p.landed = &marks.m[static_cast<std::size_t>(p.expert)];
    }
    return picks;
}

// The Slots of RecordModel's layer.
th::Slots slots_of(int layer) {
    const auto& model = th::RecordModel::get();
    return th::Slots({model.rec(layer), [layer](int e) { return th::RecordModel::get().record(layer, e); }}, kExperts);
}

std::vector<int> experts_of(const th::Batch& b) {
    std::vector<int> e;
    e.reserve(b.picks.size());
    for (const auto& p : b.picks) {
        e.push_back(p.expert);
    }
    std::sort(e.begin(), e.end());
    e.erase(std::unique(e.begin(), e.end()), e.end());
    return e;
}

struct Named {
    const char* name;
    th::Batch batch;
    bool serial;  // also run on the 1-worker pool
};

// 4 rows over the 6 experts 1, 3, 6, 8, 11 and 14, every expert in 1 to 3 rows.
th::Batch six_experts_batch() {
    th::Batch b = th::decode_batch(710, x_scale, kExperts);
    b.n_rows = 4;
    th::Rng rng(711);
    b.x.resize(4 * static_cast<std::size_t>(th::hidden));
    for (auto& v : b.x) {
        v = static_cast<float>(x_scale * rng.normal());
    }
    b.picks.clear();
    const int rows[6][3] = {{0, 1, -1}, {1, 2, 3}, {0, -1, -1}, {2, 3, -1}, {0, 1, 3}, {2, -1, -1}};
    const int experts[6] = {1, 3, 6, 8, 11, 14};
    for (int i = 0; i < 6; ++i) {
        for (const int r : rows[i]) {
            if (r >= 0) {
                b.picks.push_back({r, experts[i], static_cast<float>(rng.uniform(0.05, 0.5))});
            }
        }
    }
    return b;
}

}  // namespace

TEST_SUITE("hostform") {
    TEST_CASE("ColdPick keeps its aggregate initialiser; resident_done equals done outside marked jobs") {
        const ColdPick p{1, 2, 0.5F, 3};
        CHECK(p.record == nullptr);
        CHECK(p.landed == nullptr);
        ThreadPool& pool = pool_of(14);
        pool.run(3, [](std::size_t, int) {});
        const JobTimes t = pool.last_job();
        CHECK(t.resident_done == t.done);
        const th::Batch b = th::decode_batch(700, x_scale, kExperts);
        ColdExpertFfn ffn(th::RecordModel::get().source(), pool, kMaxRows);
        std::vector<float> y(th::hidden);
        ffn.start(0, b.x, 1, b.picks, y);
        const JobTimes f = ffn.wait();
        CHECK(f.resident_done == f.done);
        ffn.start(0, b.x, 1, {}, y);
        const JobTimes none = ffn.wait();
        CHECK(none.resident_done == none.done);
    }

    // The criterion's matrix: 4 batches × 4 pairings on the 14-worker pool, and the 2 small batches × 4 pairings on
    // the 1-worker pool, each with null marks and marks set before start. The 1-worker pool adds only the serial order
    // (one worker reuses its scratch across every expert), which decode and the 32 groups' 16 experts show; the big
    // batches there were ~85 % of the case's time (~4.3 of 5 s quiet) and repeat the 14-worker pool's units and bits.
    TEST_CASE("bits kept on records: the HostKernel's y equals ColdExpertFfn's on the same bytes") {
        const std::vector<Named> batches = {
            {"decode", th::decode_batch(701, x_scale, kExperts), true},
            {"512 rows over every expert", th::spread_batch(702, x_scale, kExperts), false},
            {"260 rows of one expert", th::skewed_batch(703, x_scale, kExperts), false},
            {"32 rows in 32 groups", th::groups_batch(704, x_scale, kExperts), true},
        };
        // ColdExpertFfn's y per batch and layer (wants[4 * batch + layer]), computed once for both pools.
        std::vector<std::vector<float>> wants;
        for (const auto& named : batches) {
            for (int layer = 0; layer < 4; ++layer) {
                wants.push_back(run_cold(layer, named.batch));
            }
        }
        for (const int workers : {1, 14}) {
            auto k = kernel_on(pool_of(workers));
            for (std::size_t i = 0; i < batches.size(); ++i) {
                const auto& [name, b, serial] = batches[i];
                if (workers == 1 && !serial) {
                    continue;
                }
                for (int layer = 0; layer < 4; ++layer) {
                    CAPTURE(workers);
                    CAPTURE(name);
                    CAPTURE(layer);
                    const auto& want = wants[4 * i + static_cast<std::size_t>(layer)];
                    const auto picks = th::with_records(b.picks, layer);
                    CHECK(th::same_bits(run_kernel(*k, layer, b, picks), want));
                    Marks marks;
                    CHECK(th::same_bits(run_kernel(*k, layer, b, with_marks(picks, marks)), want));
                }
            }
        }
    }

    TEST_CASE("a row's bits in a Prefill Sweep's 8,192-row job equal its own 2,048-row chunk's") {
        // docs/architecture.md § 10.7 Accuracy, item 2: the sweep's one Cold job has n = 4 × 2,048 rows, ≈ 768 rows
        // an expert here (1 or 2 picks a row over 16 experts), against ≈ 192 in a chunk's job.
        constexpr int kChunk = 2048, kRows = 4 * kChunk;
        th::Batch big;
        big.n_rows = kRows;
        big.x.resize(static_cast<std::size_t>(kRows) * th::hidden);
        th::Rng rng(720);
        for (float& v : big.x) {
            v = static_cast<float>(x_scale * rng.normal());
        }
        for (int r = 0; r < kRows; ++r) {
            const int e = (r * 7) % kExperts;
            big.picks.push_back({r, e, static_cast<float>(rng.uniform(0.05, 0.5))});
            if (r % 2 == 1) {
                big.picks.push_back({r, (e + 5) % kExperts, static_cast<float>(rng.uniform(0.05, 0.5))});
            }
        }
        auto k = hd::make_iq2xs_kernel(th::RecordModel::get().layout(), pool_of(14), kRows);
        const int layer = 2;
        const std::vector<float> y = run_kernel(*k, layer, big, th::with_records(big.picks, layer));
        for (const int c : {0, 3}) {
            CAPTURE(c);
            th::Batch chunk;
            chunk.n_rows = kChunk;
            const auto from = static_cast<std::ptrdiff_t>(c) * kChunk * th::hidden;
            chunk.x.assign(big.x.begin() + from, big.x.begin() + from + std::ptrdiff_t{kChunk} * th::hidden);
            for (ColdPick p : big.picks) {
                if (p.row >= c * kChunk && p.row < (c + 1) * kChunk) {
                    p.row -= c * kChunk;
                    chunk.picks.push_back(p);
                }
            }
            const std::vector<float> alone = run_kernel(*k, layer, chunk, th::with_records(chunk.picks, layer));
            CHECK(
                th::same_bits(std::span<const float>(y).subspan(static_cast<std::size_t>(from), alone.size()), alone));
        }
    }

    TEST_CASE("start refuses bad picks before writing y, refuses while in flight, and zeroes y without picks") {
        auto k = kernel_on(pool_of(14));
        const th::Batch b = th::decode_batch(705, x_scale, kExperts);
        const auto good = th::with_records(b.picks, 0);
        std::vector<float> y(th::hidden, 7.0F);
        const auto untouched = [&] { return std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0F; }); };
        const auto refuses = [&](std::vector<ColdPick> picks, const WaveReads& waves = {}) {
            CHECK_THROWS_AS(k->start(0, b.x, 1, picks, y, -1, waves), std::invalid_argument);
            CHECK(untouched());
        };
        auto no_record = good;
        no_record[2].record = nullptr;
        refuses(no_record);
        // one expert, two rows: records or marks that differ
        th::Batch two = th::one_expert_batch(706, x_scale, 2, 3);
        const auto two_good = th::with_records(two.picks, 0);
        std::vector<float> y2(std::size_t{2} * th::hidden, 7.0F);
        auto other_record = two_good;
        other_record[1].record = th::RecordModel::get().record(0, 4);
        CHECK_THROWS_AS(k->start(0, two.x, 2, other_record, y2, -1, {}), std::invalid_argument);
        Marks marks;
        auto other_mark = two_good;
        other_mark[1].landed = &marks.m[0];
        CHECK_THROWS_AS(k->start(0, two.x, 2, other_mark, y2, -1, {}), std::invalid_argument);
        CHECK(std::all_of(y2.begin(), y2.end(), [](float v) { return v == 7.0F; }));
        // ColdExpertFfn's refusals too
        auto bad_expert = good;
        bad_expert[0].expert = kExperts;
        refuses(bad_expert);
        CHECK_THROWS_AS(k->start(4, b.x, 1, good, y, -1, {}), std::invalid_argument);

        k->start(0, b.x, 1, good, y, -1, {});
        CHECK_THROWS_AS(k->start(0, b.x, 1, good, y, -1, {}), std::logic_error);
        const JobTimes t = k->wait();
        CHECK(th::same_bits(y, run_cold(0, b)));
        CHECK(t.start <= t.first_task);
        CHECK(t.first_task <= t.done);

        std::fill(y.begin(), y.end(), 7.0F);
        k->start(0, b.x, 1, {}, y, -1, {});
        k->wait();
        CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 0.0F && !std::signbit(v); }));
    }
}

TEST_SUITE("hostform") {
    // 64 splits × 3 orders on a plain pool and on a jittered one: 384 jobs of 4 rows, ~ms each, each against the
    // 14-worker pool's bits. 4 workers, not 14: every wait in a job spins without yielding, and under CPU load 14
    // spinners starve the lander thread the job waits on (6.3 s a pool at load 19-27, 2.3 s on 4; ~1.1 s quiet both).
    // Over 10 s when the CPUs are oversubscribed (2.4-2.7 s quiet; 3.3 s at load 27-32 with free CPUs, 7-8 s beside
    // 3 spinning test_hostexp, 27-44 s at load 41-52): each job's handoffs (main, lander, workers) wait a scheduler
    // slice; 2 workers were 1.3-1.6x slower and spin_us 0 no faster (Issue HOSTFORM-ASCENDING-SUMS-SLOW-UNDER-LOAD).
    TEST_CASE("ascending-id sums: every Host/Offline split and arrival order gives the all-resident bits") {
        const th::Batch b = six_experts_batch();
        const std::vector<int> experts = experts_of(b);
        REQUIRE(experts.size() == 6);
        const int layer = 2;
        const auto resident = th::with_records(b.picks, layer);
        auto k14 = kernel_on(pool_of(14));
        const auto want = run_kernel(*k14, layer, b, resident);
        CHECK(th::same_bits(want, run_cold(layer, b)));
        ThreadPool plain(th::pool_options(4));
        ThreadPool jittered(th::pool_options(4, 2000, 200));
        auto kp = kernel_on(plain);
        auto kj = kernel_on(jittered);
        th::Slots slots = slots_of(layer);
        th::Rng rng(712);
        for (HostKernel* k : {kp.get(), kj.get()}) {
            int same = 0;
            int runs = 0;
            for (int split = 0; split < 64; ++split) {
                std::vector<int> offline;
                for (int i = 0; i < 6; ++i) {
                    if ((split >> i & 1) != 0) {
                        offline.push_back(experts[static_cast<std::size_t>(i)]);
                    }
                }
                for (int order = 0; order < 3; ++order) {
                    auto arrival = offline;
                    for (std::size_t i = arrival.size(); i > 1; --i) {
                        std::swap(arrival[i - 1], arrival[rng.below(i)]);
                    }
                    const auto picks = th::split_picks(resident, slots, offline);
                    std::atomic<bool> go{false};
                    std::thread t = th::arrive(slots, arrival, rng.next(), go);
                    std::vector<float> y(want.size(), 123.0F);
                    k->start(layer, b.x, b.n_rows, picks, y, -1, {});
                    go.store(true, std::memory_order_release);
                    k->wait();
                    t.join();
                    same += th::same_bits(y, want) ? 1 : 0;
                    ++runs;
                }
            }
            CHECK(same == runs);
        }
    }

    TEST_CASE("no head-of-line waiting: resident work ends before a late record lands") {
        auto k = kernel_on(pool_of(1));
        const th::Batch b = six_experts_batch();
        const int layer = 1;
        const auto resident = th::with_records(b.picks, layer);
        std::vector<float> want(static_cast<std::size_t>(b.n_rows) * th::hidden);
        k->start(layer, b.x, b.n_rows, resident, want, -1, {});
        const JobTimes plain = k->wait();
        CHECK(plain.resident_done == plain.done);
        // ≥ 50 ms, and well past the whole resident job (a sanitizer slows it ~10-20x)
        const auto late_by = std::max<std::chrono::steady_clock::duration>(
            std::chrono::milliseconds(50), 4 * (plain.done - plain.start));

        const int last = experts_of(b).back();
        th::Slots slots = slots_of(layer);
        const auto picks = th::split_picks(resident, slots, {last});
        std::chrono::steady_clock::time_point set_at;
        std::vector<float> y(want.size(), 123.0F);
        const auto t0 = std::chrono::steady_clock::now();
        std::thread late([&] {
            std::this_thread::sleep_until(t0 + late_by);
            const auto& model = th::RecordModel::get();
            std::memcpy(slots.slot(last), model.record(layer, last), model.rec(layer));
            set_at = std::chrono::steady_clock::now();
            slots.mark(last).store(true, std::memory_order_release);
        });
        k->start(layer, b.x, b.n_rows, picks, y, -1, {});
        const JobTimes t = k->wait();
        late.join();
        CHECK(t.resident_done < set_at);
        CHECK(set_at < t.done);
        CHECK(t.first_task <= t.resident_done);
        CHECK(th::same_bits(y, want));
    }

    TEST_CASE("wave reads: chains of 1 and 2 reuses and two slots at once give the all-resident bits") {
        const th::Batch b = six_experts_batch();  // experts 1, 3, 6, 8, 11, 14
        const int layer = 3;
        const auto resident = th::with_records(b.picks, layer);
        auto k = kernel_on(pool_of(14));
        const auto want = run_kernel(*k, layer, b, resident);
        th::Slots slots = slots_of(layer);
        th::FakeReader reader(slots);
        struct Case {
            const char* name;
            std::vector<std::vector<int>> chains;  // per slot: its experts in order; slot = the first one's id
        };
        const std::vector<Case> cases = {
            {"a chain of 1 reuse", {{3, 8}}},
            {"a chain of 2 reuses", {{1, 6, 14}}},
            {"two slots at once", {{1, 11}, {3, 8}}},
        };
        for (const auto& c : cases) {
            CAPTURE(c.name);
            for (const bool first_marked : {false, true}) {
                CAPTURE(first_marked);
                auto picks = resident;
                std::vector<WaveRead> reads;
                for (const auto& chain : c.chains) {
                    const int s = chain.front();
                    slots.poison(s);
                    slots.land(s, s);
                    for (std::size_t i = 0; i < chain.size(); ++i) {
                        for (auto& p : picks) {
                            if (p.expert == chain[i]) {
                                p.record = slots.slot(s);
                                p.landed = i > 0 || first_marked ? &slots.mark(s) : nullptr;
                            }
                        }
                        if (i > 0) {
                            reads.push_back({chain[i - 1], chain[i], &slots.mark(s), static_cast<std::uint64_t>(s)});
                        }
                    }
                }
                reader.reset();
                CHECK(th::same_bits(run_kernel(*k, layer, b, picks, reader.hook(reads)), want));
                CHECK(reader.calls() == static_cast<int>(reads.size()));
                for (int i = 0; i < reader.calls(); ++i) {
                    CHECK_FALSE(reader.mark_at_call(i));
                }
            }
        }
    }

    TEST_CASE("wave reads: downs_first claims downs first, so a slot frees before the residents' gate + up") {
        // One worker: expert 1 (landed, slot 1) then 14 read into its slot; 3, 6, 8 and 11 resident above 1. Gate +
        // up first runs every resident's before 1's downs (a 32-row step's order); downs first (a chunk step's)
        // submits 14's read right after 1's gate + up.
        const th::Batch b = six_experts_batch();
        const int layer = 0;
        const auto resident = th::with_records(b.picks, layer);
        auto k = kernel_on(pool_of(1));
        const auto want = run_kernel(*k, layer, b, resident);
        for (const bool downs_first : {true, false}) {
            CAPTURE(downs_first);
            th::Slots slots = slots_of(layer);
            th::FakeReader reader(slots);
            slots.poison(1);
            slots.land(1, 1);
            auto picks = resident;
            for (auto& p : picks) {
                if (p.expert == 1 || p.expert == 14) {
                    p.record = slots.slot(1);
                    p.landed = &slots.mark(1);
                }
            }
            const std::vector<WaveRead> reads{{1, 14, &slots.mark(1), 1}};
            WaveReads hook = reader.hook(reads);
            hook.downs_first = downs_first;
            std::vector<float> y(want.size(), 123.0F);
            k->start(layer, b.x, b.n_rows, picks, y, -1, hook);
            const JobTimes t = k->wait();
            REQUIRE(reader.calls() == 1);
            CHECK((reader.at_call(0) < t.resident_done) == downs_first);
            CHECK(th::same_bits(y, want));
        }
    }

    TEST_CASE("job times: starved is the time every worker found nothing to claim") {
        const th::Batch b = six_experts_batch();
        const int layer = 1;
        const auto resident = th::with_records(b.picks, layer);
        std::vector<ColdPick> one;
        std::copy_if(
            resident.begin(), resident.end(), std::back_inserter(one), [](const ColdPick& p) { return p.expert == 6; });
        auto k = kernel_on(pool_of(14));
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden);
        k->start(layer, b.x, b.n_rows, one, y, -1, {});
        CHECK(k->wait().starved.count() == 0);  // resident: never all idle long enough to count much
        // The stall is counted only once all 14 claim loops are idle, so a pinned worker descheduled or woken late
        // under load takes its late entry off (43.2 ms of 50 at load 45-87, 0 at times with a busy loop on every
        // CPU). The bound is relative to the measured wait, and a try whose count a late worker cut retries with a
        // longer wait: a stall that is never counted fails every try.
        double ms = 0;
        double waited = 0;
        for (const int late_ms : {50, 150, 450}) {
            th::Slots slots = slots_of(layer);
            const auto picks = th::split_picks(one, slots, {6});
            std::chrono::steady_clock::time_point landed_at;  // read after the join
            std::thread lander([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(late_ms));
                landed_at = std::chrono::steady_clock::now();
                slots.land(6, 6);
            });
            k->start(layer, b.x, b.n_rows, picks, y, -1, {});
            const JobTimes t = k->wait();
            lander.join();
            ms = std::chrono::duration<double, std::milli>(t.starved).count();
            const double wall = std::chrono::duration<double, std::milli>(t.done - t.start).count();
            // No resident unit: resident_done is the first claim-loop entry after the quantize.
            waited = std::chrono::duration<double, std::milli>(landed_at - t.resident_done).count();
            REQUIRE(waited > 0.5 * late_ms);  // the quantize ended well before the landing
            // ≈ the wait; a loaded or sanitized pool can be slow to claim after the landing (72.6 ms of 50 under TSan
            // at load 46), but the stall never exceeds the job.
            CHECK(ms < std::max(55.0, wall));
            if (ms > 0.5 * waited) {
                break;
            }
        }
        CHECK(ms > 0.5 * waited);  // the stall waiting for the landing is counted
    }

    TEST_CASE("start refuses each invalid WaveReads before writing y") {
        const th::Batch b = six_experts_batch();
        const int layer = 0;
        auto k = kernel_on(pool_of(14));
        th::Slots slots = slots_of(layer);
        th::FakeReader reader(slots);
        // slot 3 holds 3, then 8
        auto picks = th::with_records(b.picks, layer);
        for (auto& p : picks) {
            if (p.expert == 3 || p.expert == 8) {
                p.record = slots.slot(3);
                p.landed = p.expert == 8 ? &slots.mark(3) : nullptr;
            }
        }
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden, 7.0F);
        const auto refuses = [&](const std::vector<WaveRead>& reads, const std::vector<ColdPick>& ps) {
            CHECK_THROWS_AS(k->start(layer, b.x, b.n_rows, ps, y, -1, reader.hook(reads)), std::invalid_argument);
            CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0F; }));
        };
        std::atomic<bool>* m = &slots.mark(3);
        SUBCASE("after ≥ expert") { refuses({{8, 3, m, 3}}, picks); }
        SUBCASE("after == expert") { refuses({{8, 8, m, 3}}, picks); }
        SUBCASE("an expert twice") {
            auto ps = picks;
            for (auto& p : ps) {
                if (p.expert == 6) {
                    p.record = slots.slot(3);
                    p.landed = m;
                }
            }
            refuses({{3, 8, m, 3}, {6, 8, m, 3}}, ps);
        }
        SUBCASE("an unpicked after") { refuses({{2, 8, m, 3}}, picks); }
        SUBCASE("an unpicked expert") { refuses({{3, 9, m, 3}}, picks); }
        SUBCASE("a record that is not after's") {
            auto ps = picks;
            for (auto& p : ps) {
                if (p.expert == 8) {
                    p.record = th::RecordModel::get().record(layer, 8);
                }
            }
            refuses({{3, 8, m, 3}}, ps);
        }
        SUBCASE("a mark that is not the expert's landed") { refuses({{3, 8, &slots.mark(4), 3}}, picks); }
        CHECK(reader.calls() == 0);
    }

    TEST_CASE("start and wait allocate nothing, with and without marks and waves") {
        const th::Batch b = six_experts_batch();
        const int layer = 1;
        auto k = kernel_on(pool_of(14));
        const auto resident = th::with_records(b.picks, layer);
        th::Slots slots = slots_of(layer);
        th::FakeReader reader(slots);
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden);
        const auto want = run_kernel(*k, layer, b, resident);  // warm: the first run's lazy state

        th::start_counting_allocations();
        k->start(layer, b.x, b.n_rows, resident, y, -1, {});
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);

        const auto marked = th::split_picks(resident, slots, {6, 14});
        std::atomic<bool> go{false};
        std::thread t = th::arrive(slots, {14, 6}, 713, go);
        th::start_counting_allocations();
        k->start(layer, b.x, b.n_rows, marked, y, -1, {});
        go.store(true, std::memory_order_release);
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);
        t.join();
        CHECK(th::same_bits(y, want));

        auto waved = resident;
        slots.poison(3);
        slots.land(3, 3);
        for (auto& p : waved) {
            if (p.expert == 3 || p.expert == 8) {
                p.record = slots.slot(3);
                p.landed = p.expert == 8 ? &slots.mark(3) : nullptr;
            }
        }
        const std::vector<WaveRead> reads = {{3, 8, &slots.mark(3), 3}};
        reader.reset();
        const WaveReads hook = reader.hook(reads);
        th::start_counting_allocations();
        k->start(layer, b.x, b.n_rows, waved, y, -1, hook);
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);
        CHECK(reader.calls() == 1);
        CHECK(th::same_bits(y, want));
    }
}
