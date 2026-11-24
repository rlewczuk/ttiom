// SPDX-License-Identifier: Apache-2.0

// MOE's streaming prefill (005-SSD-STREAMING/PREFILL-STREAM) on the real kernels of both Host Forms: a 64-row chunk
// step over layer 0's 16 synthetic experts with none, half and all of them Offline, the stream reads served in a
// seeded random order with random delays, gives the all-resident Cold sum bit for bit, each Offline Expert read once
// and sent in ascending id; on a serial fake drive of 25 ms per read, the stream counts; and a Prefill Sweep's one
// Cold job (005-SSD-STREAMING/SWEEP-MOE) gives each chunk's Cold sum of its own chunk step. Nothing is written to
// disk. Shares test_moe_waves_kernel's main (CPU checks).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "fakes.hpp"
#include "host/iq2xs_form.hpp"
#include "host/mxfp4_form.hpp"
#include "host_test.hpp"
#include "mxfp4_fixture.hpp"
#include "record_fixture.hpp"
#include "synthetic.hpp"

namespace {

namespace th = ttiom::test::host;
namespace hd = ttiom::host::detail;
using namespace ttiom::test::moe;
using Mode = ::ttiom::dense::Mode;
using ttiom::reader::ReadRequest;
using ttiom::reader::ReadResult;

constexpr int kExperts = 16;  // layer 0's synthetic records
constexpr int kS = 3;         // prefill.stream_slots

// A Host Form's layer-0 records: stride (4 KiB-rounded), size, bytes, and its kernel.
struct Form {
    const char* name;
    std::uint64_t stride, size;
    std::function<const std::byte*(int expert)> record;
    std::function<std::unique_ptr<ttiom::host::HostKernel>(ttiom::host::ThreadPool&, int max_rows)> kernel;
};

Form iq2xs() {
    const auto& m = th::RecordModel::get();
    return {
        "iq2_xs",
        m.pad_rec(0),
        m.rec(0),
        [](int e) { return th::RecordModel::get().record(0, e); },
        [](ttiom::host::ThreadPool& p, int rows) {
            return hd::make_iq2xs_kernel(th::RecordModel::get().layout(), p, rows);
        }};
}

Form mxfp4() {
    (void)th::Mxfp4Records::get();
    return {
        "mxfp4",
        th::mxfp4_record_bytes,
        th::mxfp4_record_bytes,
        [](int e) { return th::Mxfp4Records::get().record(0, e); },
        [](ttiom::host::ThreadPool& p, int rows) {
            return hd::make_mxfp4_kernel({th::mxfp4_layers, th::mxfp4_experts, kK, 10.0F}, p, rows);
        }};
}

// The Reader: a thread serves the open reads, copying layer 0's record of the read's offset (zeros past them) into
// dst. Random: in a seeded random order, 0-200 µs apart. Serial: in submit order, each read taking `serial`.
class StreamReads final : public ttiom::HostReads {
public:
    StreamReads(Form form, std::uint64_t seed, std::chrono::microseconds serial = {}) :
        form_(std::move(form)), serial_(serial), rng_(seed), thread_([this] { serve(); }) {}
    StreamReads(const StreamReads&) = delete;
    StreamReads& operator=(const StreamReads&) = delete;
    ~StreamReads() override {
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
    bool cancel(ttiom::reader::Ticket) override { return false; }
    int lanes(ttiom::reader::Pack) const override { return 4; }

private:
    void serve() {
        std::unique_lock lock(m_);
        for (;;) {
            cv_.wait(lock, [this] { return stop_ || !open_.empty(); });
            if (open_.empty()) {
                return;
            }
            const std::size_t i = serial_.count() > 0 ? 0 : rng_.below(open_.size());
            auto [t, q] = std::move(open_[i]);
            open_.erase(open_.begin() + static_cast<std::ptrdiff_t>(i));
            const auto wait = serial_.count() > 0 ? serial_ : std::chrono::microseconds(rng_.below(201));
            lock.unlock();
            std::this_thread::sleep_for(wait);
            const std::uint64_t at = q.range.offset;
            if (at < kExperts * form_.stride) {
                std::memcpy(q.dst.data(), form_.record(static_cast<int>(at / form_.stride)), form_.size);
            } else {
                std::memset(q.dst.data(), 0, q.range.size);
            }
            q.done({t, ReadResult::Status::done, q.range.size, 0.1, 0.2});
            lock.lock();
        }
    }

    Form form_;
    std::chrono::microseconds serial_;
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

// A HostRig over the form's records (layer 0's 16, every other one dummy 4 KiB past them), one class of 16 + S
// slots, the reads and the real kernel; only layer 0 has Cold picks. The fill makes `resident` resident.
struct StreamRig {
    StreamReads reads;  // outlives the rig
    HostRig rig;
    StreamRig(
        const Form& f,
        const std::vector<int>& resident,
        std::uint64_t seed,
        ttiom::perf::Breakdown* bd = nullptr,
        std::chrono::microseconds serial = {},
        int sweep_tokens = 0) :
        reads(f, seed, serial), rig(setup(f, bd)) {
        rig.world.slot = [](int layer, int) { return layer == 0 ? -1 : 0; };
        std::vector<ttiom::placement::Prefetch> fill;
        fill.reserve(resident.size());
        for (const int e : resident) {
            fill.push_back(
                {.id = static_cast<std::uint32_t>(1 + fill.size()),
                 .layer = 0,
                 .expert = static_cast<ttiom::placement::Expert>(e)});
        }
        rig.world.host_fill_loads = fill;
        rig.prepare(sweep_tokens);
        rig.cache->wait_fill();
    }
    HostRig::Setup setup(const Form& f, ttiom::perf::Breakdown* bd) {
        const auto host = static_cast<std::uint32_t>(ttiom::reader::Pack::host);
        std::vector<ttiom::FileRange> records(std::size_t{kLayers} * 384, {host, kExperts * f.stride, 4096});
        for (int e = 0; e < kExperts; ++e) {
            records[static_cast<std::size_t>(e)] = {host, e * f.stride, f.size};
        }
        ttiom::placement::HostBudget b;
        b.classes.push_back({.slot_bytes = f.stride, .slots = kExperts + kS, .reserve_floor = kS});
        b.record_class.assign(std::size_t{kLayers} * 384, 0);
        return {
            .budget = b,
            .records = std::move(records),
            .reads = &reads,
            .cold = [k = f.kernel](int max_rows) { return ttiom::moe::make_cold_seam(k(pool(), max_rows)); },
            .options = {.breakdown = bd, .stream_slots = kS}};
    }
};

// Row r picks 6 of the 16 experts, each in many rows.
int pick_of(int layer, std::int64_t pos, int j) {
    return layer == 0 ? static_cast<int>((pos + (std::int64_t{3} * j)) % kExperts) : default_pick(layer, pos, j);
}

float x_of(int row, std::size_t col) {
    return 0.05f * static_cast<float>(static_cast<int>((static_cast<std::size_t>(row) * 131 + col * 7) % 41) - 20);
}

// A chunk step of `rows` rows; layer 0's Cold rows as written to the staging.
std::vector<float> chunk_y(HostRig& rig, int rows) {
    Driver d = rig.driver();
    d.picks = pick_of;
    d.x = x_of;
    std::vector<float> y;
    d.after_cold = [&](int layer) {
        if (layer == 0) {
            const auto& s = rig.world.staging.at(kChunk);
            y.assign(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rows) * kDim));
        }
    };
    d.run(Mode::Prefill, 0, rows);
    return y;
}

std::vector<int> range(int from, int to, int step) {
    std::vector<int> v;
    for (int e = from; e < to; e += step) {
        v.push_back(e);
    }
    return v;
}

std::vector<std::string> layer0(const World& w, const std::string& prefix) {
    std::vector<std::string> out;
    for (const std::string& e : w.log) {
        if (e.rfind(prefix + " 0 ", 0) == 0) {
            out.push_back(e.substr(prefix.size() + 3));
        }
    }
    return out;
}

}  // namespace

TEST_CASE("stream on the kernels: none, half and all Offline give the all-resident bits, each read once, ascending") {
    for (const Form& f : {iq2xs(), mxfp4()}) {
        CAPTURE(f.name);
        std::vector<float> want;
        {
            StreamRig all(f, range(0, kExperts, 1), 1);
            want = chunk_y(all.rig, kChunk);
            CHECK(layer0(all.rig.world, "wave_read").empty());
        }
        REQUIRE(want.size() == std::size_t{kChunk} * kDim);
        CHECK(std::any_of(want.begin(), want.end(), [](float v) { return v != 0.0f; }));
        struct Fraction {
            const char* name;
            std::vector<int> resident;
        };
        for (const Fraction& c :
             {Fraction{"none", range(0, kExperts, 1)}, Fraction{"half", range(0, kExperts, 2)}, Fraction{"all", {}}}) {
            CAPTURE(c.name);
            StreamRig s(f, c.resident, 40 + c.resident.size());
            CHECK(th::same_bits(chunk_y(s.rig, kChunk), want));
            std::vector<std::string> offline;
            for (int e = 0; e < kExperts; ++e) {
                if (std::find(c.resident.begin(), c.resident.end(), e) == c.resident.end()) {
                    offline.push_back(std::to_string(e));
                }
            }
            CHECK(layer0(s.rig.world, "wave_read") == offline);      // once each
            CHECK(layer0(s.rig.world, "reader_submit") == offline);  // sent in ascending id
            CHECK(layer0(s.rig.world, "lease").empty());
            CHECK(s.rig.world.count("stream 0") == std::min<std::size_t>(kS, offline.size()));
        }
    }
}

TEST_CASE("stream on the kernels: counts on a serial drive of 25 ms per read (longer under a sanitizer)") {
    using namespace std::chrono_literals;
    // The drive's delay is 25 ms, or 20 x the step's all-resident compute per expert when that is longer (a
    // sanitizer's build), so the compute stays a small part of the span and the stall.
    std::chrono::microseconds delay = 25ms;
    {
        StreamRig all(iq2xs(), range(0, kExperts, 1), 7);
        const auto t0 = std::chrono::steady_clock::now();
        (void)chunk_y(all.rig, kDecodeRows + 1);
        const auto per_expert = (std::chrono::steady_clock::now() - t0) / kExperts;
        delay = std::max(delay, std::chrono::duration_cast<std::chrono::microseconds>(20 * per_expert));
    }
    ttiom::perf::Breakdown bd({.timed = false});
    StreamRig s(iq2xs(), {}, 7, &bd, delay);
    (void)chunk_y(s.rig, kDecodeRows + 1);
    const ttiom::perf::Totals& t = bd.totals();
    const double injected = std::chrono::duration<double, std::milli>(delay).count() * kExperts;
    CAPTURE(injected);
    CHECK(t.stream_reads == kExperts);
    CHECK(t.stream_bytes == t.stream_offline_bytes);
    CHECK(t.stream_offline_bytes == kExperts * iq2xs().stride);  // whole pages, as read
    CHECK(t.stream_joins == 0);
    CHECK(t.demand_reads == kExperts);  // stream reads are demand reads too
    // The span is the serial delays plus the scheduling latency at 16 hand-offs, and the stall is cut while a worker
    // is descheduled out of its claim loop under load, hence one-sided and wide bounds (a doubled count still fails).
    CHECK(t.stream_span_ms >= 0.99 * injected);
    CHECK(t.stream_span_ms <= 1.5 * injected);
    CHECK(t.stream_stall_ms >= 0.5 * injected);
    CHECK(t.stream_stall_ms <= 1.5 * injected);
}

TEST_CASE("stream on the kernels: a sweep's one Cold job gives each chunk's Cold sum of its own chunk step") {
    // W = 3 over 148 rows, the last chunk 20 rows (its chunk step at R = 32, the sweep's at R = 64). Layer 0's experts
    // 0-7 are Hot, 8-15 Cold, half of them Offline; chunk 0 picks only Cold ones, chunk 1 only Hot ones (its x never
    // enters the job), chunk 2 both.
    // Each chunk's x is its own (x_of of the prompt row), through the Driver's one x buffer, overwritten by the next
    // chunk's as DENSE's readback does: a chunk's x converted at another row, or not at all, changes its Cold sum.
    constexpr int kRows = (2 * kChunk) + 20;
    const auto slot = [](int layer, int e) { return layer != 0 ? 0 : (e < 8 ? e % 4 : -1); };
    const auto picks = [](int layer, std::int64_t pos, int j) {
        if (layer != 0 || pos >= 2 * kChunk) {
            return pick_of(layer, pos, j);
        }
        return static_cast<int>((pos + j) % 8) + (pos < kChunk ? 8 : 0);
    };
    const std::vector<int> resident = range(8, kExperts, 2);
    std::vector<std::vector<float>> want;
    {
        StreamRig ref(iq2xs(), resident, 11);
        ref.rig.world.slot = slot;
        for (int first = 0; first < kRows; first += kChunk) {
            const int rows = std::min(kChunk, kRows - first);
            const int R = rows <= kDecodeRows ? kDecodeRows : kChunk;
            Driver d = ref.rig.driver();
            d.picks = picks;
            d.x = [first](int row, std::size_t col) { return x_of(first + row, col); };
            d.after_cold = [&](int layer) {
                if (layer == 0) {
                    const auto& st = ref.rig.world.staging.at(R);
                    want.emplace_back(
                        st.begin(), st.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rows) * kDim));
                }
            };
            d.run(Mode::Prefill, first, rows);
        }
    }
    REQUIRE(want.size() == 3);
    const auto nonzero = [](const std::vector<float>& v) {
        return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; });
    };
    CHECK(nonzero(want[0]));
    CHECK(!nonzero(want[1]));  // Hot only
    CHECK(nonzero(want[2]));
    StreamRig s(iq2xs(), resident, 12, nullptr, {}, 3 * kChunk);
    s.rig.world.slot = slot;
    Driver d = s.rig.driver();
    d.picks = picks;
    d.x = x_of;
    std::vector<std::vector<float>> got;
    d.after_cold_sum = [&](int layer, int c) {
        if (layer == 0) {
            const int rows = std::min(kChunk, kRows - (c * kChunk));
            const auto& st = s.rig.world.staging.at(kChunk);
            got.emplace_back(
                st.begin(), st.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rows) * kDim));
        }
    };
    d.sweep(0, kRows);
    REQUIRE(got.size() == 3);
    for (std::size_t c = 0; c < 3; ++c) {
        CAPTURE(c);
        CHECK(th::same_bits(got[c], want[c]));
    }
    CHECK(s.rig.world.cold_runs.empty());  // the real kernel, not FakeCold
    CHECK(layer0(s.rig.world, "wave_read") == std::vector<std::string>{"9", "11", "13", "15"});
}
