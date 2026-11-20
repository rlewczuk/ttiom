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
    static ThreadPool one(ThreadPoolOptions{th::first_cpus(1)});
    static ThreadPool many(ThreadPoolOptions{th::first_cpus(14)});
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

std::vector<int> experts_of(const th::Batch& b) {
    std::vector<int> e;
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
};

// Host Cache slots of the Offline Experts: one 4 KiB-aligned buffer per expert, poisoned with 0xFF (NaN scales) until
// its record is copied in, and their landed marks.
class Slots {
public:
    explicit Slots(int layer) : layer_(layer), marks_(false) {
        for (int e = 0; e < kExperts; ++e) {
            slot_[static_cast<std::size_t>(e)] = std::make_unique<th::AlignedBytes>(th::RecordModel::get().rec(layer));
        }
    }
    std::byte* slot(int s) { return slot_[static_cast<std::size_t>(s)]->data(); }
    std::atomic<bool>& mark(int s) { return marks_.m[static_cast<std::size_t>(s)]; }
    void poison(int s) {
        std::memset(slot(s), 0xFF, th::RecordModel::get().rec(layer_));
        mark(s).store(false);
    }
    // The expert's record into slot s, then its mark (release).
    void land(int s, int expert) {
        const auto& model = th::RecordModel::get();
        std::memcpy(slot(s), model.record(layer_, expert), model.rec(layer_));
        mark(s).store(true, std::memory_order_release);
    }

private:
    int layer_;
    std::array<std::unique_ptr<th::AlignedBytes>, kExperts> slot_;
    Marks marks_;
};

// The picks of the experts in offline read from their own slot (slot e for expert e, poisoned) with its mark; the
// rest resident.
std::vector<ColdPick> split_picks(
    const std::vector<ColdPick>& resident, Slots& slots, const std::vector<int>& offline) {
    auto picks = resident;
    for (const int e : offline) {
        slots.poison(e);
    }
    for (auto& p : picks) {
        if (std::find(offline.begin(), offline.end(), p.expert) != offline.end()) {
            p.record = slots.slot(p.expert);
            p.landed = &slots.mark(p.expert);
        }
    }
    return picks;
}

// A thread that, once go is set, lands the experts of order into their slots, 0-200 µs apart.
std::thread arrive(Slots& slots, std::vector<int> order, std::uint64_t seed, const std::atomic<bool>& go) {
    return std::thread([&slots, order = std::move(order), seed, &go] {
        th::Rng rng(seed);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (const int e : order) {
            std::this_thread::sleep_for(std::chrono::microseconds(rng.below(201)));
            slots.land(e, e);
        }
    });
}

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

// The fake Reader behind WaveReads::submit: it records *mark at each call, hands the read to its thread through a
// fixed array (no allocation, never blocks), and the thread lands read.expert into slot read.token.
class FakeReader {
public:
    static constexpr int kMax = 8;
    explicit FakeReader(Slots& slots) : slots_(slots), thread_([this] { serve(); }) {}
    ~FakeReader() {
        stop_.store(true);
        thread_.join();
    }
    FakeReader(const FakeReader&) = delete;
    FakeReader& operator=(const FakeReader&) = delete;

    WaveReads hook(std::span<const WaveRead> reads) { return {reads, &FakeReader::submit, this}; }
    int calls() const { return n_.load(); }
    bool mark_at_call(int i) const { return mark_at_call_[static_cast<std::size_t>(i)]; }
    void reset() {
        for (int i = 0; i < n_.load(); ++i) {
            queue_[static_cast<std::size_t>(i)].store(nullptr);
        }
        served_.store(0);
        n_.store(0);
    }

private:
    static void submit(void* ctx, const WaveRead& read) {
        auto& r = *static_cast<FakeReader*>(ctx);
        const int i = r.n_.fetch_add(1);
        if (i < kMax) {
            r.mark_at_call_[static_cast<std::size_t>(i)] = read.mark->load();
            r.queue_[static_cast<std::size_t>(i)].store(&read, std::memory_order_release);
        }
    }
    void serve() {
        while (!stop_.load()) {
            const int i = served_.load();
            const WaveRead* read =
                i < kMax ? queue_[static_cast<std::size_t>(i)].load(std::memory_order_acquire) : nullptr;
            if (read == nullptr) {
                std::this_thread::yield();
                continue;
            }
            served_.store(i + 1);
            slots_.land(static_cast<int>(read->token), read->expert);
        }
    }

    Slots& slots_;
    std::array<std::atomic<const WaveRead*>, kMax> queue_{};
    std::array<bool, kMax> mark_at_call_{};
    std::atomic<int> n_{0};
    std::atomic<int> served_{0};  // reset only while no job runs
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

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

    // The criterion's matrix: 4 batches × 4 pairings × pools of 1 and 14, with null marks and marks set before start.
    TEST_CASE("bits kept on records: the HostKernel's y equals ColdExpertFfn's on the same bytes") {
        const std::vector<Named> batches = {
            {"decode", th::decode_batch(701, x_scale, kExperts)},
            {"512 rows over every expert", th::spread_batch(702, x_scale, kExperts)},
            {"260 rows of one expert", th::skewed_batch(703, x_scale, kExperts)},
            {"32 rows in 32 groups", th::groups_batch(704, x_scale, kExperts)},
        };
        for (const int workers : {1, 14}) {
            auto k = kernel_on(pool_of(workers));
            for (const auto& [name, b] : batches) {
                for (int layer = 0; layer < 4; ++layer) {
                    CAPTURE(workers);
                    CAPTURE(name);
                    CAPTURE(layer);
                    const auto want = run_cold(layer, b);
                    const auto picks = th::with_records(b.picks, layer);
                    CHECK(th::same_bits(run_kernel(*k, layer, b, picks), want));
                    Marks marks;
                    CHECK(th::same_bits(run_kernel(*k, layer, b, with_marks(picks, marks)), want));
                }
            }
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
        std::vector<float> y2(2 * th::hidden, 7.0F);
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
    // 64 splits × 3 orders on a plain pool and on a jittered one: 384 jobs of 4 rows, ~ms each.
    TEST_CASE("ascending-id sums: every Host/Offline split and arrival order gives the all-resident bits") {
        const th::Batch b = six_experts_batch();
        const std::vector<int> experts = experts_of(b);
        REQUIRE(experts.size() == 6);
        const int layer = 2;
        const auto resident = th::with_records(b.picks, layer);
        auto k14 = kernel_on(pool_of(14));
        const auto want = run_kernel(*k14, layer, b, resident);
        CHECK(th::same_bits(want, run_cold(layer, b)));
        ThreadPool jittered(ThreadPoolOptions{th::first_cpus(14), 2000, 200});
        auto kj = kernel_on(jittered);
        Slots slots(layer);
        th::Rng rng(712);
        for (HostKernel* k : {k14.get(), kj.get()}) {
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
                    const auto picks = split_picks(resident, slots, offline);
                    std::atomic<bool> go{false};
                    std::thread t = arrive(slots, arrival, rng.next(), go);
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
        Slots slots(layer);
        const auto picks = split_picks(resident, slots, {last});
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
        Slots slots(layer);
        FakeReader reader(slots);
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

    TEST_CASE("start refuses each invalid WaveReads before writing y") {
        const th::Batch b = six_experts_batch();
        const int layer = 0;
        auto k = kernel_on(pool_of(14));
        Slots slots(layer);
        FakeReader reader(slots);
        // slot 3 holds 3, then 8
        auto picks = th::with_records(b.picks, layer);
        for (auto& p : picks) {
            if (p.expert == 3 || p.expert == 8) {
                p.record = slots.slot(3);
                p.landed = p.expert == 8 ? &slots.mark(3) : nullptr;
            }
        }
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden, 7.0F);
        const auto refuses = [&](std::vector<WaveRead> reads, std::vector<ColdPick> ps) {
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
        Slots slots(layer);
        FakeReader reader(slots);
        std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden);
        const auto want = run_kernel(*k, layer, b, resident);  // warm: the first run's lazy state

        th::start_counting_allocations();
        k->start(layer, b.x, b.n_rows, resident, y, -1, {});
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);

        const auto marked = split_picks(resident, slots, {6, 14});
        std::atomic<bool> go{false};
        std::thread t = arrive(slots, {14, 6}, 713, go);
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
