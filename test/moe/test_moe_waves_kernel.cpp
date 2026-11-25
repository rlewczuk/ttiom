// SPDX-License-Identifier: Apache-2.0

// MoeStep's waves on HOST-FORM's real IQ2_XS HostKernel (005-SSD-STREAMING/HOST-TIER/OFFLINE-MISS/WAVES): layer 0's
// Cold picks over test/host's synthetic records in a real HostCache behind the fake seams, its reads served in a
// seeded random order by a thread, against the same picks all resident, bit for bit. Exits 77 on a CPU without the
// IQ2_XS kernel's instruction sets (waves_kernel_main.cpp). Nothing is written to disk.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "fakes.hpp"
#include "host/iq2xs_form.hpp"
#include "host_test.hpp"
#include "record_fixture.hpp"
#include "synthetic.hpp"

namespace {

namespace th = ttiom::test::host;
namespace hd = ttiom::host::detail;
using namespace ttiom::test::moe;
using Mode = ::ttiom::dense::Mode;
using Tier = ttiom::placement::Tier;
using ttiom::reader::ReadRequest;
using ttiom::reader::ReadResult;

constexpr int kRows = 3;
constexpr int kCold = th::record_experts;  // layer 0's experts 0..15 have records

std::uint64_t pad() { return th::RecordModel::get().pad_rec(0); }

constexpr int kAliased = 20;  // layer 0's experts 16..19 read the records of 0..3 (BATCH-STREAM's 20 Offline Experts)

// Layer 0's 16 records at their RecordModel offsets, and experts 16..19 aliased to the records of e mod 16; every
// other (layer, expert) at one dummy 4 KiB range past them.
std::vector<ttiom::FileRange> model_records() {
    const auto host = static_cast<std::uint32_t>(ttiom::reader::Pack::host);
    std::vector<ttiom::FileRange> r(std::size_t{kLayers} * 384, {host, kCold * pad(), 4096});
    for (int e = 0; e < kAliased; ++e) {
        r[static_cast<std::size_t>(e)] = {host, (e % kCold) * pad(), th::RecordModel::get().rec(0)};
    }
    return r;
}

// One class of slots of the largest record stride.
ttiom::placement::HostBudget one_class(std::uint32_t slots, std::uint32_t floor) {
    std::uint64_t bytes = 0;
    for (int l = 0; l < 4; ++l) {
        bytes = std::max(bytes, th::RecordModel::get().pad_rec(l));
    }
    ttiom::placement::HostBudget b;
    b.classes.push_back({.slot_bytes = bytes, .slots = slots, .reserve_floor = floor});
    b.record_class.assign(std::size_t{kLayers} * 384, 0);
    return b;
}

// The Reader: a thread serves the open reads in a seeded random order, 0-200 µs apart, copying layer 0's record of
// the read's offset (zeros for the dummy range) into dst.
class RecordReads final : public ttiom::HostReads {
public:
    explicit RecordReads(std::uint64_t seed) : rng_(seed), thread_([this] { serve(); }) {}
    RecordReads(const RecordReads&) = delete;
    RecordReads& operator=(const RecordReads&) = delete;
    ~RecordReads() override {
        {
            const std::lock_guard lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    ttiom::reader::Ticket submit(ReadRequest q) override {
        const std::lock_guard lock(m_);
        const ttiom::reader::Ticket t = next_++;
        open_.emplace_back(t, std::move(q));
        cv_.notify_all();
        return t;
    }
    void raise(ttiom::reader::Ticket, ttiom::reader::Priority) override {}
    bool cancel(ttiom::reader::Ticket) override { return false; }  // each read completes on its own
    int lanes(ttiom::reader::Pack) const override { return 4; }

private:
    void serve() {
        std::unique_lock lock(m_);
        for (;;) {
            cv_.wait(lock, [this] { return stop_ || !open_.empty(); });
            if (open_.empty()) {
                return;
            }
            const std::size_t i = rng_.below(open_.size());
            auto [t, q] = std::move(open_[i]);
            open_.erase(open_.begin() + static_cast<std::ptrdiff_t>(i));
            const auto wait = std::chrono::microseconds(rng_.below(201));
            lock.unlock();
            std::this_thread::sleep_for(wait);
            const std::uint64_t at = q.range.offset;
            if (at < kCold * pad()) {
                std::memcpy(q.dst.data(), th::RecordModel::get().record(0, static_cast<int>(at / pad())), q.range.size);
            } else {
                std::memset(q.dst.data(), 0, q.range.size);
            }
            q.done({t, ReadResult::Status::done, q.range.size, 0.1, 0.2});
            lock.lock();
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    th::Rng rng_;
    ttiom::reader::Ticket next_ = 1;
    bool stop_ = false;
    std::vector<std::pair<ttiom::reader::Ticket, ReadRequest>> open_;
    std::thread thread_;
};

ttiom::host::ThreadPool& pool() {
    static ttiom::host::ThreadPool p(th::pool_options(4));
    return p;
}

// RecordModel's layout with kAliased experts a layer: the kernel's pick range (its picks carry their records).
const hd::RecordLayout& wide_layout() {
    static const hd::RecordLayout l = [] {
        hd::RecordLayout w = th::RecordModel::get().layout();
        w.experts = kAliased;
        return w;
    }();
    return l;
}

// A HostRig over the records, the reads and the real kernel; only layer 0 has Cold picks.
struct KernelRig {
    RecordReads reads;  // outlives the rig
    HostRig rig;
    KernelRig(std::uint32_t slots, std::uint32_t floor, std::uint64_t seed) :
        reads(seed),
        rig(HostRig::Setup{
            .budget = one_class(slots, floor),
            .records = model_records(),
            .reads = &reads,
            .cold =
                [](int max_rows) {
                    return ttiom::moe::make_cold_seam(hd::make_iq2xs_kernel(wide_layout(), pool(), max_rows));
                },
            .options = {}}) {
        rig.world.slot = [](int layer, int) { return layer == 0 ? -1 : 0; };
    }
};

// Each row picks `set` rotated by its position: every expert in every row, with another weight in each.
Picks picks_of(std::array<int, kK> first, std::array<int, kK> second) {
    return [first, second](int layer, std::int64_t pos, int j) {
        if (layer != 0) {
            return default_pick(layer, pos, j);
        }
        const auto& set = pos < 10 ? first : second;
        return set.at(static_cast<std::size_t>((pos + j) % kK));
    };
}

float x_of(int row, std::size_t col) {
    return 0.05f * static_cast<float>(static_cast<int>((static_cast<std::size_t>(row) * 131 + col * 7) % 41) - 20);
}

// Runs a decode step of kRows rows from pos and returns layer 0's Cold rows as written to the staging.
std::vector<float> step_y(HostRig& rig, const Picks& picks, std::int64_t pos) {
    Driver d = rig.driver();
    d.picks = picks;
    d.x = x_of;
    std::vector<float> y;
    d.after_cold = [&](int layer) {
        if (layer == 0) {
            const auto& s = rig.world.staging.at(kDecodeRows);
            y.assign(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(kRows * kDim));
        }
    };
    d.run(Mode::Decode, pos, kRows);
    return y;
}

// The same picks with every expert of `set` resident (the fill's, landed).
std::vector<float> resident_y(std::array<int, kK> set, const Picks& picks, std::int64_t pos) {
    KernelRig k(2 + kK, 2, 1);
    std::vector<ttiom::placement::Prefetch> fill;
    fill.reserve(set.size());
    // An index loop, not a range-for: on the range-for's (impossible) empty path clang-analyzer reports a leak inside
    // doctest's CHECK below.
    for (std::size_t i = 0; i < kK; ++i) {
        fill.push_back(
            {.id = static_cast<std::uint32_t>(1 + i),
             .layer = 0,
             .expert = static_cast<ttiom::placement::Expert>(set[i])});
    }
    k.rig.world.host_fill_loads = fill;
    k.rig.prepare();
    k.rig.cache->wait_fill();
    std::vector<float> y = step_y(k.rig, picks, pos);
    const auto& tiers = k.rig.policy->observed.at(0).tiers;
    CHECK(tiers == std::vector<Tier>(static_cast<std::size_t>(kRows) * kK, Tier::host));
    CHECK(k.rig.world.count("lease 0 " + std::to_string(set[0])) == 0);
    return y;
}

// A 32-row step of 32 Sessions' decode rows (Session r at 100 + r) and its layer 0's Cold rows from the staging.
std::vector<float> step_32_y(HostRig& rig, const Picks& picks) {
    Driver d = rig.driver();
    d.picks = picks;
    d.x = x_of;
    std::vector<float> y;
    d.after_cold = [&](int layer) {
        if (layer == 0) {
            const auto& s = rig.world.staging.at(kDecodeRows);
            y.assign(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(kDecodeRows * kDim));
        }
    };
    std::vector<Row> rows;
    for (int r = 0; r < kDecodeRows; ++r) {
        rows.push_back({r, 100 + r, Mode::Decode});
    }
    d.run_rows(rows);
    return y;
}

std::vector<std::string> with_prefix(const std::vector<std::string>& log, const std::string& prefix) {
    std::vector<std::string> out;
    std::copy_if(
        log.begin(), log.end(), std::back_inserter(out), [&](const std::string& e) { return e.rfind(prefix, 0) == 0; });
    return out;
}

}  // namespace

TEST_CASE("waves on the IQ2_XS kernel: all Offline in waves and lingering hits give the all-resident y") {
    const std::array<int, kK> first{1, 3, 6, 8, 11, 14}, second{3, 8, 2, 5, 9, 12};
    const Picks picks = picks_of(first, second);
    const std::vector<float> want = resident_y(first, picks, 0);
    REQUIRE(want.size() == std::size_t{kRows} * kDim);
    CHECK(std::any_of(want.begin(), want.end(), [](float v) { return v != 0.0f; }));

    for (const std::uint64_t seed : {11, 12, 13}) {
        CAPTURE(seed);
        // A 2-slot reserve for 6 Offline Experts: 1 and 3 leased, then 6, 8, 11 and 14 in two waves.
        KernelRig k(2, 2, seed);
        k.rig.prepare();
        CHECK(th::same_bits(step_y(k.rig, picks, 0), want));
        CHECK(k.rig.policy->observed.at(0).tiers == std::vector<Tier>(std::size_t{kRows} * kK, Tier::offline));
        for (const int e : {6, 8, 11, 14}) {
            CHECK(k.rig.world.count("wave_read 0 " + std::to_string(e)) == 1);
            CHECK(k.rig.world.count("reader_submit 0 " + std::to_string(e)) == 1);
        }
        CHECK(k.rig.world.end_waves_last.at(0).size() == 2);
    }

    // Step 1 leaves 11, 14, 6 and 8 lingering in a 4-slot class (1 and 3's slots reused by 11 and 14); step 2 touches
    // 8, leases 2, 3 and 5 into the other three, and reads 9 and 12 in a wave.
    const std::vector<float> want2 = resident_y(second, picks, 10);
    KernelRig k(4, 4, 21);
    k.rig.prepare();
    CHECK(th::same_bits(step_y(k.rig, picks, 0), want));
    k.rig.world.log.clear();
    CHECK(th::same_bits(step_y(k.rig, picks, 10), want2));
    const auto& tiers = k.rig.policy->observed.at(kLayers).tiers;
    for (std::size_t i = 0; i < tiers.size(); ++i) {
        const int e = picks(0, 10 + static_cast<std::int64_t>(i / kK), static_cast<int>(i % kK));
        CAPTURE(e);
        CHECK(tiers[i] == (e == 8 ? Tier::host : Tier::offline));
    }
    CHECK(k.rig.world.count("touch 0 8") == 1);
    CHECK(with_prefix(k.rig.world.log, "lease 0 ").size() == 4);  // 2, 3, 5; 9's gives none
    CHECK(k.rig.world.count("wave_read 0 9") == 1);
    CHECK(k.rig.world.count("wave_read 0 12") == 1);
}

TEST_CASE("waves on the IQ2_XS kernel: lingering hits that take every slot of the class are the chain heads") {
    // Step 1 of a 3-slot class: 1, 3 and 6 leased, then 8, 11 and 14 in waves, which linger. Step 2 touches all three.
    const std::array<int, kK> first{1, 3, 6, 8, 11, 14};
    struct Case {
        std::array<int, kK> second;
        std::vector<int> reads;                   // the wave reads
        std::vector<std::pair<int, int>> chains;  // end_waves: (the head's step-1 expert, its slot's last expert)
    };
    const std::array<Case, 2> cases{{
        {{8, 11, 14, 12, 13, 15}, {12, 13, 15}, {{8, 15}, {11, 13}}},  // A: heads 8 and 11 (14 is not below 12)
        {{8, 11, 14, 2, 5, 9}, {2, 5, 8, 9}, {{8, 9}}},                // B: 2 into 8's slot at once, 8 re-read
    }};
    for (const Case& c : cases) {
        CAPTURE(c.second[3]);
        const Picks picks = picks_of(first, c.second);
        const std::vector<float> want = resident_y(c.second, picks, 10);
        for (const std::uint64_t seed : {31, 32, 33}) {
            CAPTURE(seed);
            KernelRig k(3, 1, seed);
            k.rig.prepare();
            step_y(k.rig, picks, 0);
            std::vector<std::pair<int, ttiom::HostSlot>> slots;
            for (const int e : {8, 11, 14}) {
                slots.emplace_back(e, ttiom::test::hostcache::must(k.rig.cache->find(0, e)));
                CHECK(k.rig.cache->state(slots.back().second) == ttiom::HostCache::State::free);  // lingering
            }
            k.rig.world.log.clear();
            CHECK(th::same_bits(step_y(k.rig, picks, 10), want));
            const auto reads = with_prefix(k.rig.world.log, "wave_read 0 ");
            CHECK(reads.size() == c.reads.size());
            for (const int e : c.reads) {
                CHECK(k.rig.world.count("wave_read 0 " + std::to_string(e)) == 1);
            }
            const auto& last = k.rig.world.end_waves_last.at(kLayers);  // step 2's layer 0
            REQUIRE(last.size() == c.chains.size());
            for (std::size_t i = 0; i < last.size(); ++i) {
                const auto head =
                    std::find_if(slots.begin(), slots.end(), [&](const auto& p) { return p.second == last[i].first; });
                REQUIRE(head != slots.end());
                CHECK(std::pair<int, int>{head->first, last[i].second.expert} == c.chains[i]);
            }
        }
    }
}

TEST_CASE("waves on the IQ2_XS kernel: 32 Sessions' rows over 20 Offline Experts in a 4-slot reserve") {
    // Row r picks (r + 3j) mod 20, j < 6: all 20 experts over the 32 rows, each in 9 or 10 rows.
    const Picks picks = [](int layer, std::int64_t pos, int j) {
        return layer != 0 ? default_pick(layer, pos, j) : static_cast<int>((pos + (3 * j)) % kAliased);
    };
    std::vector<float> want;
    {
        KernelRig all(kAliased + 2, 2, 1);
        std::vector<ttiom::placement::Prefetch> fill;
        for (int e = 0; e < kAliased; ++e) {
            fill.push_back(
                {.id = static_cast<std::uint32_t>(1 + e),
                 .layer = 0,
                 .expert = static_cast<ttiom::placement::Expert>(e)});
        }
        all.rig.world.host_fill_loads = fill;
        all.rig.prepare();
        all.rig.cache->wait_fill();
        want = step_32_y(all.rig, picks);
        CHECK(all.rig.policy->observed.at(0).tiers == std::vector<Tier>(std::size_t{kDecodeRows} * kK, Tier::host));
    }
    REQUIRE(want.size() == std::size_t{kDecodeRows} * kDim);
    CHECK(std::any_of(want.begin(), want.end(), [](float v) { return v != 0.0f; }));
    for (const std::uint64_t seed : {41, 42, 43}) {
        CAPTURE(seed);
        KernelRig k(4, 4, seed);  // 4 free reserve slots: 4 leased, 16 in waves
        k.rig.prepare();
        CHECK(th::same_bits(step_32_y(k.rig, picks), want));
        CHECK(k.rig.policy->observed.at(0).tiers == std::vector<Tier>(std::size_t{kDecodeRows} * kK, Tier::offline));
        // Read once each: 0..3 by their leases' demand reads, 4..19 in waves (reader_submit names a read by its
        // record's offset, which 16..19 share with 0..3: counted in all).
        for (int e = 0; e < kAliased; ++e) {
            CAPTURE(e);
            const std::string E = "0 " + std::to_string(e);
            CHECK(k.rig.world.count("demand " + E) == (e < 4 ? 1 : 0));
            CHECK(k.rig.world.count("wave_read " + E) == (e < 4 ? 0 : 1));
        }
        CHECK(with_prefix(k.rig.world.log, "reader_submit 0 ").size() == kAliased - 4);
        CHECK(with_prefix(k.rig.world.log, "lease 0 ").size() == 5);  // 0..3, then 4's gives none
    }
}
