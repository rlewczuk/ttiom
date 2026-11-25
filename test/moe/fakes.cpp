// SPDX-License-Identifier: Apache-2.0

#include "fakes.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>
#include <tt-metalium/bfloat16.hpp>

#include "../placement/placement_test.hpp"

namespace ttiom::test::moe {
namespace {

void sleep_ms(int ms) {
    if (ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
}

// " set c" after a log entry of a sweep chunk's set or Hot sum c > 0; nothing for 0, so chunk steps log as before.
std::string set_suffix(int set) { return set == 0 ? std::string() : " set " + std::to_string(set); }

// DEVEXP's contract: at R = max_rows, enqueue() reads table set `set`'s prefill tables, which hold the picks of the
// layer of its last write_picks() at that R (none at first); a set outside allocate_scan's is std::out_of_range, and
// at R = 32 only set 0 exists.
class FakeHot final : public ttiom::moe::HotSeam {
public:
    FakeHot(World& w, int max_rows) : w_(w), max_rows_(max_rows) {}
    std::uint64_t scan_bytes(int slots) const override { return kScanPerSlot * static_cast<std::uint64_t>(slots); }
    std::uint64_t table_bytes(int slots) const override { return kTablePerSlot * static_cast<std::uint64_t>(slots); }
    void allocate_scan(std::span<const std::uint16_t> slots, int sets) override {
        w_.add("allocate_scan");
        w_.scan_slots.assign(slots.begin(), slots.end());
        w_.scan_sets = sets;
        prefill_layer_.assign(static_cast<std::size_t>(sets), -1);
    }
    int write_picks(int layer, int R, std::span<const HotPick> hot, int set) override {
        check_set(R, set);
        if (layer == w_.throw_write_picks_at) {
            throw std::runtime_error("FakeHot: write_picks throws at layer " + std::to_string(layer));
        }
        w_.add("write_picks " + std::to_string(layer) + set_suffix(set));
        w_.write_picks.push_back({.layer = layer, .R = R, .picks = {hot.begin(), hot.end()}, .set = set});
        if (R == max_rows_) {
            prefill_layer_[static_cast<std::size_t>(set)] = layer;
        }
        return kPickWrites;
    }
    void enqueue(int layer, const SlotTensors&, const ttnn::Tensor& x_fp8, ttnn::Tensor& out, int set) override {
        const int R = static_cast<int>(x_fp8.logical_shape()[-2]);
        check_set(R, set);
        if (R == max_rows_ && prefill_layer_[static_cast<std::size_t>(set)] != layer) {
            throw std::logic_error("FakeHot: the prefill tables hold another layer's picks: write_picks() first");
        }
        w_.add("enqueue " + std::to_string(layer) + set_suffix(set));
        const auto sum = w_.hot_sum_of.find(&out);
        const auto [sum_R, sum_chunk] = sum == w_.hot_sum_of.end() ? std::pair{-1, -1} : sum->second;
        w_.enqueues.push_back({.layer = layer, .set = set, .sum_R = sum_R, .sum_chunk = sum_chunk});
    }

private:
    void check_set(int R, int set) const {
        if (set < 0 || static_cast<std::size_t>(set) >= (R == max_rows_ ? prefill_layer_.size() : 1)) {
            throw std::out_of_range("FakeHot: table set " + std::to_string(set) + " outside the allocated ones");
        }
    }

    World& w_;
    int max_rows_;
    std::vector<int> prefill_layer_;  // per set
};

// HOSTEXP's contract: y = 0 for rows without picks, else cold_value of the row's picks in every column. start
// computes y and logs "cold_start L"; wait sleeps cold_run_ms and logs "cold_wait L" (nothing without a job). With
// waves, wait first runs them on the Step Thread as World::on_arrival says, or, with World::cold_async_waves, start
// runs them on a thread of its own and wait joins it.
class FakeCold final : public ttiom::moe::ColdSeam {
public:
    explicit FakeCold(World& w) : w_(w) {}
    void start(
        int layer,
        std::span<const float>,
        int n_rows,
        std::span<const host::ColdPick> cold,
        std::span<float> y,
        int spin_us,
        const host::WaveReads& waves) override {
        if (layer_ >= 0) {
            throw std::logic_error("FakeCold: start while a run is in flight");
        }
        if (layer == w_.throw_cold_start_at) {
            throw std::invalid_argument("FakeCold: start refuses the plan");  // as HostKernel::start's plan checks
        }
        w_.add("cold_start " + std::to_string(layer));
        times_.start = times_.first_task = w_.now();
        w_.cold_runs.push_back(
            {.layer = layer,
             .n_rows = n_rows,
             .picks = {cold.begin(), cold.end()},
             .spin_us = spin_us,
             .waves = {},
             .downs_first = waves.downs_first});
        for (const host::WaveRead& r : waves.reads) {
            w_.cold_runs.back().waves.emplace_back(r.after, r.expert);
        }
        picks_.assign(cold.begin(), cold.end());
        waves_ = waves;
        std::vector<std::vector<std::pair<int, float>>> rows(static_cast<std::size_t>(n_rows));
        for (const host::ColdPick& p : cold) {
            rows.at(static_cast<std::size_t>(p.row)).emplace_back(p.expert, p.weight);
        }
        for (int r = 0; r < n_rows; ++r) {
            std::fill_n(y.begin() + static_cast<std::ptrdiff_t>(r * kDim), kDim, cold_value(rows[r]));
        }
        layer_ = layer;
        if (w_.cold_async_waves && !waves_.reads.empty()) {
            job_failure_ = nullptr;
            job_ = std::thread([this, layer] {
                try {
                    walk(layer, true);
                } catch (...) {
                    job_failure_ = std::current_exception();
                }
            });
        }
    }
    FakeCold(const FakeCold&) = delete;
    FakeCold& operator=(const FakeCold&) = delete;
    ~FakeCold() override {
        if (job_.joinable()) {
            job_.join();
        }
    }
    host::JobTimes wait() override {
        if (layer_ >= 0) {
            if (w_.on_cold_wait) {
                w_.on_cold_wait(layer_);
            }
            if (job_.joinable()) {
                job_.join();
                if (job_failure_) {
                    layer_ = -1;
                    std::rethrow_exception(std::exchange(job_failure_, nullptr));
                }
            } else if (!waves_.reads.empty()) {
                run_waves();
            }
            sleep_ms(w_.cold_run_ms);
            times_.done = w_.now();
            times_.resident_done = w_.resident_done ? w_.resident_done(times_) : times_.done;
            w_.add("cold_wait " + std::to_string(layer_));
            layer_ = -1;
        }
        return times_;
    }

private:
    // Each picked expert in ascending id: its arrival, its "down_done", then the wave that reuses its slot.
    void run_waves() {
        const int layer = layer_;
        layer_ = -1;  // a throw leaves no run in flight
        walk(layer, false);
        layer_ = layer;
    }
    // On the Step Thread (on_arrival for a mark not set) or, async, on job_ (waits up to 5 s for it).
    void walk(int layer, bool async) {
        std::vector<int> experts;
        experts.reserve(picks_.size());
        for (const host::ColdPick& p : picks_) {
            experts.push_back(p.expert);
        }
        std::sort(experts.begin(), experts.end());
        experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
        std::vector<const host::WaveRead*> held;  // World::cold_waves_held's
        const auto release = [&] {
            std::sort(held.begin(), held.end(), [](const auto* a, const auto* b) { return a->expert > b->expert; });
            for (const host::WaveRead* r : held) {
                waves_.submit(waves_.ctx, *r);
            }
            held.clear();
        };
        for (const int e : experts) {
            const auto p = std::find_if(picks_.begin(), picks_.end(), [e](const auto& q) { return q.expert == e; });
            if (p->landed != nullptr && !p->landed->load(std::memory_order_acquire)) {
                release();
                if (async) {
                    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    while (!p->landed->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < give_up) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                } else if (w_.on_arrival) {
                    w_.on_arrival(layer, e);
                }
                if (!p->landed->load(std::memory_order_acquire)) {
                    throw std::logic_error(
                        "FakeCold: layer " + std::to_string(layer) + " expert " + std::to_string(e) +
                        ": its landed mark is never set");
                }
            }
            w_.add("down_done " + std::to_string(layer) + " " + std::to_string(e));
            for (const host::WaveRead& r : waves_.reads) {
                if (r.after == e) {
                    r.mark->store(false);
                    if (w_.cold_waves_held) {
                        held.push_back(&r);
                    } else {
                        waves_.submit(waves_.ctx, r);
                    }
                }
            }
        }
        release();
    }

    World& w_;
    host::JobTimes times_;
    int layer_ = -1;  // the run in flight
    std::vector<host::ColdPick> picks_;
    host::WaveReads waves_;
    std::thread job_;  // World::cold_async_waves' walk, from start to wait
    std::exception_ptr job_failure_;
};

class FakeCache final : public ttiom::moe::CacheSeam {
public:
    explicit FakeCache(World& w) : w_(w) {}
    int slot(int layer, int expert) const override { return w_.slot(layer, expert); }
    const SlotTensors& slots(int) const override { return none_; }
    std::vector<placement::Result> commit() override {
        w_.add("commit");
        if (!w_.commit_results) {
            return {};
        }
        const std::uint32_t id = w_.next_result_id++;
        const bool failed =
            std::find(w_.failed_results.begin(), w_.failed_results.end(), id) != w_.failed_results.end();
        auto status = failed ? placement::Result::Status::failed : placement::Result::Status::done;
        if (const auto it = w_.result_status.find(id); it != w_.result_status.end()) {
            status = it->second;
        }
        return {placement::Result{.id = id, .status = status, .bytes = 1, .queue_ms = 0, .read_ms = 0, .upload_ms = 0}};
    }
    void apply(const placement::Decisions& d, std::span<const cache::HostCopy> copies) override {
        w_.add("apply");
        if (w_.throw_apply) {
            throw std::invalid_argument("FakeCache: apply refused");
        }
        w_.applied.push_back(d);
        w_.applied_copies.emplace_back(copies.begin(), copies.end());
    }
    void pause_writes() override { w_.add("pause"); }
    void resume_writes() override { w_.add("resume"); }
    void start_initial_load(std::function<void(const InitialLoadReport&)>) override { w_.add("start_initial_load"); }
    void wait_initial_load() override { w_.add("wait_initial_load"); }
    void freeze() override { w_.add("freeze"); }
    ExpertCache* real() override { return nullptr; }

private:
    World& w_;
    SlotTensors none_;
};

constexpr std::size_t kFakeRecords = std::size_t{40} * 384;

std::byte* fake_records() {
    static std::vector<std::byte> bytes(kFakeRecords);
    return bytes.data();
}

std::size_t fake_index(const HostSlot& s) {
    const auto i = static_cast<std::size_t>(s.data - fake_records());
    REQUIRE(i < kFakeRecords);
    return i;
}

}  // namespace

std::unique_ptr<std::atomic<bool>[]> World::all_landed() {
    auto marks = std::make_unique<std::atomic<bool>[]>(kFakeRecords);
    for (std::size_t i = 0; i < kFakeRecords; ++i) {
        marks[i].store(true);
    }
    return marks;
}

namespace {

// HOST-CACHE's contract for MOE's calls: logs make_host, set_heat, "start_fill <n>", host_commit, "demand L E",
// "set_hot L E 0|1", "touch L E", "lease L E", "stream <cls>" (giving none), "end_stream <n>", "end_waves <n>",
// host_check, host_apply; find/state/failed, lease and demand_result from the World; transients and commit's Results as
// the World scripts them; apply's Decisions into host_applied; a demand of a slot not loading is std::logic_error.
class FakeHost final : public ttiom::moe::HostSeam {
public:
    explicit FakeHost(World& w) : w_(w) {}
    FakeHost(const FakeHost&) = delete;
    FakeHost& operator=(const FakeHost&) = delete;
    ~FakeHost() override {
        if (done_ && w_.fill_done_at_destroy) {
            done_(*w_.fill_done_at_destroy);
        }
    }
    std::optional<HostSlot> find(int layer, int expert) const override {
        return w_.host_state(layer, expert) ? std::optional<HostSlot>(fake_slot(layer, expert)) : std::nullopt;
    }
    std::uint8_t flags(const HostSlot& s) const override {
        return pinned_.contains(fake_index(s)) ? HostCache::pinned : 0;
    }
    HostCache::State state(const HostSlot& s) const override {
        const std::size_t i = fake_index(s);
        return w_.host_state(static_cast<int>(i / 384), static_cast<int>(i % 384)).value_or(HostCache::State::free);
    }
    bool failed(const HostSlot& s) const override {
        const std::size_t i = fake_index(s);
        return w_.host_failed(static_cast<int>(i / 384), static_cast<int>(i % 384));
    }
    const std::atomic<bool>& landed(const HostSlot& s) const override { return w_.landed_marks[fake_index(s)]; }
    void demand(const HostSlot& s) override {
        if (state(s) != HostCache::State::loading) {
            throw std::logic_error("FakeHost: demand of a slot that is not loading");
        }
        const std::size_t i = fake_index(s);
        w_.add("demand " + std::to_string(i / 384) + " " + std::to_string(i % 384));
    }
    void set_hot(int layer, int expert, bool hot) override {
        w_.add("set_hot " + std::to_string(layer) + " " + std::to_string(expert) + " " + (hot ? "1" : "0"));
    }
    std::vector<placement::Result> commit() override {
        w_.add("host_commit");
        if (w_.host_commit_results.empty()) {
            return {};
        }
        std::vector<placement::Result> r = std::move(w_.host_commit_results.front());
        w_.host_commit_results.pop_front();
        return r;
    }
    void set_heat(std::span<const float> heat) override {
        w_.add("set_heat");
        w_.heat.assign(heat.begin(), heat.end());
    }
    void start_fill(
        std::span<const placement::Prefetch> loads, std::function<void(const HostCacheLoadReport&)> done) override {
        w_.add("start_fill " + std::to_string(loads.size()));
        w_.host_fill.assign(loads.begin(), loads.end());
        done_ = std::move(done);
        if (w_.fill_done_at_start) {
            done_(*w_.fill_done_at_start);
        }
    }
    void wait_fill() override { w_.add("wait_fill"); }
    std::uint64_t offset(int layer, int expert) const override { return w_.host_offset(layer, expert); }
    std::uint64_t size(int, int) const override { return w_.host_size; }
    void pin(const HostSlot& s) override {
        const std::size_t i = fake_index(s);
        if (!pinned_.insert(i).second) {
            throw std::logic_error("FakeHost: pin of a pinned slot");
        }
        w_.add("pin " + std::to_string(i / 384) + " " + std::to_string(i % 384));
    }
    void unpin(const HostSlot& s) override {
        const std::size_t i = fake_index(s);
        if (pinned_.erase(i) == 0) {
            throw std::logic_error("FakeHost: unpin of a slot not pinned");
        }
        w_.add("unpin " + std::to_string(i / 384) + " " + std::to_string(i % 384));
    }
    void touch(const HostSlot& s) override {
        const std::size_t i = fake_index(s);
        w_.add("touch " + std::to_string(i / 384) + " " + std::to_string(i % 384));
    }
    std::optional<HostSlot> lease(int layer, int expert) override {
        w_.add("lease " + std::to_string(layer) + " " + std::to_string(expert));
        return w_.host_lease(layer, expert);
    }
    std::optional<HostSlot> stream_slot(std::uint8_t cls) override {  // none: MOE's stream path needs a LoggingHost
        w_.add("stream " + std::to_string(cls));
        return std::nullopt;
    }
    void stream_head(const HostSlot& s) override {
        const std::size_t i = fake_index(s);
        w_.add("stream_head " + std::to_string(i / 384) + " " + std::to_string(i % 384));
    }
    void end_stream(std::span<const HostSlot> slots) override { w_.add("end_stream " + std::to_string(slots.size())); }
    HostCache::Digest resident_digest() const override { return {}; }
    reader::ReadRequest wave_read(const HostSlot&, int, int) const override {
        throw std::logic_error("FakeHost: wave_read");
    }
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last) override {
        w_.add("end_waves " + std::to_string(last.size()));
    }
    std::span<const placement::ExpertRef> transients() const override { return w_.host_transients; }
    void check(const placement::Decisions&) const override { w_.add("host_check"); }
    void apply(const placement::Decisions& d) override {
        w_.add("host_apply");
        w_.host_applied.push_back(d);
    }
    std::optional<reader::ReadResult> demand_result(const HostSlot& s) override { return w_.host_demand_result(s); }

private:
    World& w_;
    std::function<void(const HostCacheLoadReport&)> done_;
    std::set<std::size_t> pinned_;
};

class FakeDeviceWork final : public ttiom::moe::DeviceWork {
public:
    FakeDeviceWork(World& w, int decode_rows, int chunk_tokens, int chunk_sets) : w_(w) {
        for (const int R : {decode_rows, chunk_tokens}) {
            w_.staging[R].assign(static_cast<std::size_t>(R) * kDim, 0.0f);
            hot_[R].resize(R == chunk_tokens ? static_cast<std::size_t>(chunk_sets) : 1);
        }
        w_.hot_sum_of.clear();
        for (auto& [R, sums] : hot_) {
            for (std::size_t c = 0; c < sums.size(); ++c) {
                w_.hot_sum_of[&sums[c]] = {R, static_cast<int>(c)};
            }
        }
    }
    ttnn::Tensor& hot_sum(int R, int chunk) override { return hot(R, chunk); }
    void zero_hot(int R, int chunk) override {
        hot(R, chunk);
        w_.add("zero_hot " + std::to_string(R) + set_suffix(chunk));
    }
    void write_cold(int R, int first_row, int rows, std::span<const float> src) override {
        w_.add("write_cold " + std::to_string(R));
        w_.cold_writes.push_back({.R = R, .first_row = first_row, .rows = rows, .zero = src.empty()});
        std::vector<float>& m = w_.staging.at(R);
        const std::size_t n = static_cast<std::size_t>(rows) * kDim;
        if (src.empty()) {
            std::fill_n(m.begin() + static_cast<std::ptrdiff_t>(first_row * kDim), n, 0.0f);
        } else {
            CHECK_MESSAGE(src.size() == n, "write_cold: a source of the region's size");
            std::copy_n(src.begin(), n, m.begin() + static_cast<std::ptrdiff_t>(first_row * kDim));
        }
    }
    void combine(int R, int chunk, ttnn::Tensor&) override {
        hot(R, chunk);
        w_.add("combine " + std::to_string(R) + set_suffix(chunk));
    }
    void wait_device() override {
        w_.add("wait_device");
        sleep_ms(w_.wait_device_ms);
    }

private:
    ttnn::Tensor& hot(int R, int chunk) {
        std::vector<ttnn::Tensor>& sums = hot_.at(R);
        if (chunk < 0 || static_cast<std::size_t>(chunk) >= sums.size()) {
            throw std::out_of_range("FakeDeviceWork: no Hot sum of chunk " + std::to_string(chunk));
        }
        return sums[static_cast<std::size_t>(chunk)];
    }

    World& w_;
    std::map<int, std::vector<ttnn::Tensor>> hot_;  // per R, per chunk
};

// Logs "reader_submit".
class FakeReader final : public ttiom::moe::ReaderSeam {
public:
    explicit FakeReader(World& w) : w_(w) {}
    reader::Ticket submit(reader::ReadRequest) override {
        w_.add("reader_submit");
        return 0;
    }

private:
    World& w_;
};

// Logs "reader_submit L E" (any thread) and submits into the rig's HostReads.
class RigReader final : public ttiom::moe::ReaderSeam {
public:
    RigReader(World& w, HostRig& rig) : w_(w), rig_(rig) {}
    reader::Ticket submit(reader::ReadRequest q) override {
        w_.add("reader_submit " + rig_.named(q.range.offset));
        return rig_.inner.submit(std::move(q));
    }

private:
    World& w_;
    HostRig& rig_;
};

// The real HostCache behind the seam, logging MOE's miss-path calls.
class LoggingHost final : public ttiom::moe::HostSeam {
public:
    LoggingHost(World& w, HostRig& rig, const placement::HostBudget& b) :
        w_(w), rig_(rig), cache_(b, rig.records, rig.demand, config()) {
        rig_.cache = &cache_;
    }
    LoggingHost(const LoggingHost&) = delete;
    LoggingHost& operator=(const LoggingHost&) = delete;
    ~LoggingHost() override { rig_.cache = nullptr; }
    std::optional<HostSlot> find(int layer, int expert) const override { return cache_.find(layer, expert); }
    HostCache::State state(const HostSlot& s) const override { return cache_.state(s); }
    std::uint8_t flags(const HostSlot& s) const override { return cache_.flags(s); }
    bool failed(const HostSlot& s) const override { return cache_.failed(s); }
    const std::atomic<bool>& landed(const HostSlot& s) const override {
        static const std::atomic<bool> set{true};
        return w_.force_landed.load(std::memory_order_acquire) ? set : cache_.landed(s);
    }
    void demand(const HostSlot& s) override {
        w_.add("demand " + name(s));
        cache_.demand(s);
    }
    void set_hot(int layer, int expert, bool hot) override { cache_.set_hot(layer, expert, hot); }
    std::vector<placement::Result> commit() override {
        w_.add("host_commit");
        return cache_.commit();
    }
    void set_heat(std::span<const float> heat) override {
        w_.heat.assign(heat.begin(), heat.end());
        cache_.set_heat(heat);
    }
    void start_fill(
        std::span<const placement::Prefetch> loads, std::function<void(const HostCacheLoadReport&)> done) override {
        w_.host_fill.assign(loads.begin(), loads.end());
        const std::vector<placement::Prefetch> mine = w_.host_fill_loads.value_or(std::vector<placement::Prefetch>{});
        cache_.start_fill(w_.host_fill_loads ? std::span<const placement::Prefetch>(mine) : loads, std::move(done));
    }
    void wait_fill() override {
        w_.add("wait_fill");
        cache_.wait_fill();
    }
    std::uint64_t offset(int layer, int expert) const override {
        return rig_.records.at((static_cast<std::size_t>(layer) * 384) + static_cast<std::size_t>(expert)).offset;
    }
    std::uint64_t size(int layer, int expert) const override {
        return rig_.records.at((static_cast<std::size_t>(layer) * 384) + static_cast<std::size_t>(expert)).size;
    }
    void pin(const HostSlot& s) override {
        w_.add("pin " + name(s));
        cache_.pin(s);
    }
    void unpin(const HostSlot& s) override {
        w_.add("unpin " + name(s));
        cache_.unpin(s);
    }
    void touch(const HostSlot& s) override {
        w_.add("touch " + name(s));
        cache_.touch(s);
    }
    std::optional<HostSlot> lease(int layer, int expert) override {
        w_.add("lease " + std::to_string(layer) + " " + std::to_string(expert));
        return cache_.lease(layer, expert);
    }
    std::optional<HostSlot> stream_slot(std::uint8_t cls) override {
        w_.add("stream " + std::to_string(cls));
        const std::optional<HostSlot> s = cache_.stream_slot(cls);
        if (s) {
            hand_out(*s);
        }
        return s;
    }
    void stream_head(const HostSlot& s) override {
        w_.add("stream_head " + name(s));
        cache_.stream_head(s);
        hand_out(s);
    }
    HostCache::Digest resident_digest() const override { return cache_.resident_digest(); }
    void end_stream(std::span<const HostSlot> slots) override {
        w_.add("end_stream " + std::to_string(slots.size()));
        w_.end_stream_slots.emplace_back(slots.begin(), slots.end());
        cache_.end_stream(slots);
        if (w_.max_stream_slots > 0) {
            for (const HostSlot& s : slots) {
                --streams_.at(s.cls);
            }
        }
    }
    reader::ReadRequest wave_read(const HostSlot& s, int layer, int expert) const override {
        w_.add("wave_read " + std::to_string(layer) + " " + std::to_string(expert));
        if (w_.refuse_wave_read && w_.refuse_wave_read(layer, expert)) {
            throw std::runtime_error("LoggingHost: wave_read refused");
        }
        return cache_.wave_read(s, layer, expert);
    }
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last) override {
        w_.add("end_waves " + std::to_string(last.size()));
        w_.end_waves_last.emplace_back(last.begin(), last.end());
        cache_.end_waves(last);
    }
    std::span<const placement::ExpertRef> transients() const override { return cache_.transients(); }
    void check(const placement::Decisions& d) const override {
        w_.add("host_check");
        cache_.check(d);
    }
    void apply(const placement::Decisions& d) override {
        w_.add("host_apply");
        w_.host_applied.push_back(d);
        cache_.apply(d);
    }
    std::optional<reader::ReadResult> demand_result(const HostSlot& s) override { return rig_.demand.take(s.data); }

private:
    static HostCacheConfig config() {
        HostCacheConfig c;
        c.layers = kLayers;
        c.experts = 384;
        c.lock = false;
        return c;
    }
    // "L E" of the expert the slot holds: its record's offset is (L · 384 + E) · 12288 (hostcache::records).
    std::string name(const HostSlot& s) const {
        for (const auto& [e, slot] : by_slot()) {
            if (slot == s) {
                return std::to_string(e / 384) + " " + std::to_string(e % 384);
            }
        }
        return "? ?";
    }
    std::vector<std::pair<int, HostSlot>> by_slot() const {
        std::vector<std::pair<int, HostSlot>> out;
        for (int e = 0; e < kLayers * 384; ++e) {
            if (const auto h = cache_.find(e / 384, e % 384)) {
                out.emplace_back(e, *h);
            }
        }
        return out;
    }
    // A stream slot handed out: its class's outstanding ones never exceed World::max_stream_slots.
    void hand_out(const HostSlot& s) {
        if (streams_.size() <= s.cls) {
            streams_.resize(s.cls + std::size_t{1}, 0);
        }
        if (w_.max_stream_slots > 0 && ++streams_[s.cls] > w_.max_stream_slots) {
            throw std::logic_error(
                "LoggingHost: more than " + std::to_string(w_.max_stream_slots) + " stream slots of class " +
                std::to_string(s.cls) + " out");
        }
    }

    World& w_;
    HostRig& rig_;
    HostCache cache_;
    std::vector<int> streams_;  // per class: stream slots handed out and not ended
};

class FakeBackend final : public ttiom::moe::Backend {
public:
    explicit FakeBackend(World& w, HostRig* rig = nullptr) : w_(w), rig_(rig) {}
    std::unique_ptr<ttiom::moe::HotSeam> make_hot(int max_rows) override {
        w_.add("make_hot");
        return std::make_unique<FakeHot>(w_, max_rows);
    }
    std::unique_ptr<ttiom::moe::ColdSeam> make_cold(int max_rows) override {
        w_.add("make_cold");
        w_.cold_max_rows = max_rows;
        if (rig_ != nullptr && rig_->cold) {
            return rig_->cold(max_rows);
        }
        return std::make_unique<FakeCold>(w_);
    }
    std::unique_ptr<ttiom::moe::DeviceWork> make_device_work(
        int decode_rows, int chunk_tokens, int chunk_sets) override {
        w_.add("make_device_work");
        w_.hot_sums = chunk_sets;
        return std::make_unique<FakeDeviceWork>(w_, decode_rows, chunk_tokens, chunk_sets);
    }
    placement::TraceDims dims() const override { return {.layers = kLayers, .experts = 384, .picks = kK}; }
    std::vector<placement::Drive> drives() const override { return w_.drives; }
    placement::IoSnapshot io() override { return {.queued = w_.io_queued, .drive_rate_bps = w_.io_rates}; }
    placement::CardBudget budgets() override {
        w_.add("budgets");
        return {.cache_bytes = w_.cache_bytes, .slot_bytes = std::vector<std::uint64_t>(kLayers, kSlotBytes)};
    }
    std::unique_ptr<ttiom::moe::CacheSeam> make_cache(const placement::CardPlacement& p) override {
        w_.add("make_cache");
        w_.cache_placement = p;
        return std::make_unique<FakeCache>(w_);
    }
    std::unique_ptr<ttiom::moe::ReaderSeam> make_reader() override {
        w_.add("make_reader");
        if (rig_ != nullptr) {
            return std::make_unique<RigReader>(w_, *rig_);
        }
        return std::make_unique<FakeReader>(w_);
    }
    std::unique_ptr<ttiom::moe::HostSeam> make_host(const placement::HostBudget& b) override {
        w_.add("make_host");
        w_.host_budget = b;
        if (rig_ != nullptr) {
            return std::make_unique<LoggingHost>(w_, *rig_, b);
        }
        return std::make_unique<FakeHost>(w_);
    }

private:
    World& w_;
    HostRig* rig_;
};

// [1,1,R,5120] bf16 on the host, for the device phases' shape.
const ttnn::Tensor& host_tensor(int R) {
    static std::map<int, ttnn::Tensor> tensors;
    auto it = tensors.find(R);
    if (it == tensors.end()) {
        const auto r = static_cast<std::uint32_t>(R);
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, r, static_cast<std::uint32_t>(kDim)}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        it = tensors.emplace(R, ttnn::Tensor::from_vector(std::vector<bfloat16>(r * kDim), spec)).first;
    }
    return it->second;
}

}  // namespace

std::size_t World::count(const std::string& event) const {
    const std::lock_guard lock(log_m);
    return std::count(log.begin(), log.end(), event);
}

std::unique_ptr<ttiom::moe::Backend> make_backend(World& w) { return std::make_unique<FakeBackend>(w); }

std::unique_ptr<ttiom::moe::Backend> make_backend(World& w, HostRig& rig) {
    return std::make_unique<FakeBackend>(w, &rig);
}

placement::HostBudget hand_budget(
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& classes,
    const std::function<std::uint8_t(std::uint32_t)>& class_of) {
    placement::HostBudget b;
    for (std::size_t c = 0; c < classes.size(); ++c) {
        b.classes.push_back(
            {.slot_bytes = 4096 * (c + 1), .slots = classes[c].first, .reserve_floor = classes[c].second});
    }
    const std::uint32_t records = std::uint32_t{kLayers} * 384;
    b.record_class.resize(records);
    for (std::uint32_t i = 0; i < records; ++i) {
        b.record_class[i] = class_of(i);
    }
    return b;
}

namespace {

HostRig::Setup default_setup(
    std::pair<std::uint32_t, std::uint32_t> even, std::pair<std::uint32_t, std::uint32_t> odd, MoeOptions options) {
    HostRig::Setup s{
        .budget = hand_budget({even, odd}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
        .records = {},
        .options = std::move(options)};
    s.records = hostcache::records(s.budget);
    return s;
}

}  // namespace

HostRig::HostRig(
    std::pair<std::uint32_t, std::uint32_t> even, std::pair<std::uint32_t, std::uint32_t> odd, MoeOptions options) :
    HostRig(default_setup(even, odd, std::move(options))) {}

HostRig::HostRig(Setup s) :
    inner(s.reads != nullptr ? *s.reads : reads),
    budget(std::move(s.budget)),
    records(std::move(s.records)),
    cold(std::move(s.cold)) {
    reads.set_lanes(64);
    world.max_stream_slots = s.options.stream_slots;
    world.commit_results = false;
    world.host_fill_loads = std::vector<placement::Prefetch>{};
    if (&inner == &reads) {
        world.on_arrival = [this](int, int) { complete_demands(); };
    }
    auto p = std::make_unique<RecordingPolicy>(world, std::vector<placement::CardPlacement>{uniform(4)});
    policy = p.get();
    step = ttiom::moe::testing::make(
        make_backend(world, *this), std::move(p), profile, nullptr, std::move(s.options), budget);
}

HostRig::~HostRig() {
    reads.release();
    std::atomic<bool> gone{false};
    std::thread settler([this, &gone] {
        while (!gone.load()) {
            reads.settle();
            std::this_thread::yield();
        }
    });
    step.reset();
    gone = true;
    settler.join();
}

void HostRig::prepare(int sweep_tokens) { ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk, sweep_tokens); }

Driver HostRig::driver() { return Driver{.step = *step, .world = &world}; }

std::size_t HostRig::complete_demands(reader::ReadResult::Status status, double queue_ms, double read_ms) {
    std::size_t n = 0;
    for (const auto& q : reads.submitted()) {
        if (q.cls != reader::ByteClass::fill && reads.try_complete(q.ticket, status, 0, queue_ms, read_ms)) {
            ++n;
        }
    }
    return n;
}

void HostRig::land_fill(std::size_t n, const std::function<bool(const FileRange&)>& keep) {
    for (std::size_t seen = 0;;) {
        reads.wait_submitted(seen + 1);
        const auto all = reads.submitted();
        std::size_t fills = 0;
        for (const auto& q : all) {
            if (q.cls == reader::ByteClass::fill) {
                ++fills;
                if (!keep || !keep(q.range)) {
                    reads.try_complete(q.ticket);
                }
            }
        }
        if (fills >= n) {
            break;
        }
        seen = all.size();
    }
    if (!keep) {
        // A completed fill read is committed only once the fill thread's submit has returned (kSub): wait for the
        // fill to end, so the last load is resident at the next begin too.
        cache->wait_fill();
    }
}

std::string HostRig::named(std::uint64_t offset) const {
    for (std::size_t i = 0; i < records.size(); ++i) {
        if (records[i].offset == offset) {
            return std::to_string(i / 384) + " " + std::to_string(i % 384);
        }
    }
    return "? ?";
}

std::size_t HostRig::submits(reader::ByteClass cls) const {
    std::size_t n = 0;
    for (const auto& q : reads.submitted()) {
        n += q.cls == cls ? 1 : 0;
    }
    return n;
}

HostSlot fake_slot(int layer, int expert) {
    return {
        .cls = 0,
        .index = static_cast<std::uint32_t>((layer * 384) + expert),
        .data = fake_records() + (static_cast<std::ptrdiff_t>(layer) * 384) + expert};
}

placement::Placement RecordingPolicy::initial(const placement::Budgets& b, const placement::UsageProfile&) {
    world_.add("initial " + std::to_string(b.cards.at(0).cache_bytes));
    const placement::CardPlacement& p = placements_.at(std::min(next_, placements_.size() - 1));
    ++next_;
    return {.cards = {p}, .host_loads = world_.policy_host_loads};
}

void RecordingPolicy::observe(const placement::LayerStep& s) {
    if (s.layer == world_.throw_observe_at) {
        throw std::logic_error("RecordingPolicy: observe throws at layer " + std::to_string(s.layer));
    }
    world_.add("observe " + std::to_string(s.layer));
    observed.push_back(
        {.session = s.session,
         .phase = s.phase,
         .pos = s.pos,
         .tokens = s.tokens,
         .layer = s.layer,
         .experts = {s.experts.begin(), s.experts.end()},
         .weights = {s.weights.begin(), s.weights.end()},
         .on_device = {s.on_device.begin(), s.on_device.end()},
         .sessions = {s.sessions.begin(), s.sessions.end()},
         .positions = {s.positions.begin(), s.positions.end()},
         .phases = {s.phases.begin(), s.phases.end()},
         .tiers = {s.tiers.begin(), s.tiers.end()}});
}

placement::Decisions RecordingPolicy::tick(const placement::Tick& t) {
    world_.add("tick");
    ObservedTick o{
        .phase = t.phase,
        .tokens = t.tokens,
        .result_ids = {},
        .transients = {t.transients.begin(), t.transients.end()},
        .queued = t.io.queued,
        .drive_rate_bps = {t.io.drive_rate_bps.begin(), t.io.drive_rate_bps.end()}};
    for (const placement::Result& r : t.results) {
        o.result_ids.push_back(r.id);
    }
    ticks.push_back(std::move(o));
    placement::Decisions d;
    if (world_.decide) {
        d = world_.decide(ticks.size());
    } else {
        d.promote.push_back({.id = static_cast<std::uint32_t>(ticks.size()), .layer = 0, .expert = 1, .replaces = -1});
    }
    if (d.admit.empty() && d.release.empty()) {
        d.release.assign(t.transients.begin(), t.transients.end());
    }
    return d;
}

placement::CardPlacement placement_of(std::vector<std::uint16_t> slots) {
    placement::CardPlacement p;
    p.spare.assign(slots.size(), 0);
    p.slots = std::move(slots);
    return p;
}

placement::CardPlacement uniform(std::uint16_t slots, std::size_t layers) {
    return placement_of(std::vector<std::uint16_t>(layers, slots));
}

const std::filesystem::path& scratch_dir() {
    struct Dir {
        std::filesystem::path path =
            std::filesystem::temp_directory_path() / ("ttiom-moe-" + std::to_string(::getpid()));
        Dir() { std::filesystem::create_directories(path); }
        Dir(const Dir&) = delete;
        Dir& operator=(const Dir&) = delete;
        ~Dir() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    };
    static const Dir dir;
    return dir.path;
}

placement::UsageProfile load_profile() {
    const std::filesystem::path shipped = scratch_dir() / "usage-profile.shipped";
    if (!std::filesystem::exists(shipped)) {
        test::placement::write_file(shipped, test::placement::ProfileFile{}.bytes());
    }
    return placement::UsageProfile::load(
        {.shipped = shipped,
         .learned = scratch_dir() / "usage-profile.learned",
         .read_only = true,
         .shipped_only = false});
}

int default_pick(int layer, std::int64_t pos, int j) {
    return static_cast<int>(((pos * 7) + (std::int64_t{j} * 61) + (std::int64_t{layer} * 13)) % 384);
}

float pick_weight(int j) { return 0.125f * static_cast<float>(j + 1); }

float cold_value(const std::vector<std::pair<int, float>>& picks) {
    float v = 0;
    for (const auto& [e, w] : picks) {
        v += w * static_cast<float>(e + 1);
    }
    return v;
}

namespace {

void drive(Driver& d, const dense::Step& s, std::span<const std::int64_t> pos) {
    const int rows = static_cast<int>(s.tokens.size());
    const int R = rows <= kDecodeRows ? kDecodeRows : kChunk;
    const std::size_t n = static_cast<std::size_t>(rows) * kK;
    std::vector<std::int32_t> p(n);
    std::vector<float> w(n);
    std::vector<bfloat16> x(static_cast<std::size_t>(rows) * kDim, bfloat16(1.0f));
    if (d.x) {
        for (int r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < kDim; ++c) {
                x[(static_cast<std::size_t>(r) * kDim) + c] = bfloat16(d.x(r, c));
            }
        }
    }
    ttnn::Tensor out = host_tensor(R);
    if (d.world != nullptr) {
        d.world->add("begin>");
    }
    d.step.begin(s);
    if (d.world != nullptr) {
        d.world->add("<begin");
    }
    const auto m = static_cast<std::size_t>(d.alternates_n);
    std::vector<std::int32_t> alts(static_cast<std::size_t>(rows) * m);
    std::vector<float> alt_w(alts.size());
    for (int layer = 0; layer < d.layers; ++layer) {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < kK; ++j) {
                p[(r * kK) + j] = d.picks(layer, pos[r], j);
                w[(r * kK) + j] = d.weights ? d.weights(layer, pos[r], j) : pick_weight(j);
            }
            for (std::size_t a = 0; a < m; ++a) {
                const auto [e, aw] = d.alternate(layer, pos[r], static_cast<int>(a));
                alts[(static_cast<std::size_t>(r) * m) + a] = e;
                alt_w[(static_cast<std::size_t>(r) * m) + a] = aw;
            }
        }
        const dense::MoeInput in{
            .step = s,
            .layer = layer,
            .rows = rows,
            .k = kK,
            .picks = p,
            .weights = w,
            .x_host = [&x] { return std::span<const bfloat16>(x); },
            .alternates = alts,
            .alternate_weights = alt_w};
        const dense::MoeDeviceInput dev{.layer = layer, .x_fp8 = host_tensor(R)};
        d.step.route(in);
        if (d.after_route) {
            d.after_route(layer);
        }
        d.step.hot(dev);
        d.step.cold(in);
        if (d.after_cold) {
            d.after_cold(layer);
        }
        d.step.combine(dev, out);
    }
    d.step.end(s);
}

}  // namespace

void Driver::run(dense::Mode mode, std::int64_t start_pos, int rows) {
    const std::vector<std::int32_t> tokens(static_cast<std::size_t>(rows), 1);
    const dense::Step s{.mode = mode, .tokens = tokens, .start_pos = start_pos, .logits = dense::Logits::None};
    std::vector<std::int64_t> pos(static_cast<std::size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        pos[r] = start_pos + r;
    }
    drive(*this, s, pos);
}

void Driver::run_rows(const std::vector<Row>& rows) {
    const std::vector<std::int32_t> tokens(rows.size(), 1);
    std::vector<std::int32_t> sessions;
    std::vector<std::int64_t> positions;
    std::vector<dense::Mode> modes;
    for (const Row& r : rows) {
        sessions.push_back(r.session);
        positions.push_back(r.pos);
        modes.push_back(r.mode);
    }
    const dense::Step s{
        .mode = modes.at(0),
        .tokens = tokens,
        .start_pos = positions.at(0),
        .logits = dense::Logits::None,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    drive(*this, s, positions);
}

void Driver::sweep(std::int64_t start_pos, int rows) {
    const std::vector<std::int32_t> tokens(static_cast<std::size_t>(rows), 1);
    const dense::Step s{
        .mode = dense::Mode::Prefill, .tokens = tokens, .start_pos = start_pos, .logits = dense::Logits::None};
    const int W = (rows + kChunk - 1) / kChunk;
    const auto first_row = [](int c) { return c * kChunk; };
    const auto rows_of = [&](int c) { return std::min(kChunk, rows - first_row(c)); };
    std::vector<std::int32_t> p(static_cast<std::size_t>(kChunk) * kK);
    std::vector<float> w(p.size());
    std::vector<bfloat16> x(static_cast<std::size_t>(kChunk) * kDim, bfloat16(1.0f));
    ttnn::Tensor out = host_tensor(kChunk);
    const auto input = [&](int layer, int c, bool picked) {
        const auto n = picked ? static_cast<std::size_t>(rows_of(c)) * kK : 0;
        return dense::MoeInput{
            .step = s,
            .layer = layer,
            .rows = rows_of(c),
            .k = kK,
            .picks = std::span<const std::int32_t>(p).first(n),
            .weights = std::span<const float>(w).first(n),
            .x_host = picked ? std::function<std::span<const bfloat16>()>(
                                   [&x, n] { return std::span<const bfloat16>(x).first(n / kK * kDim); })
                             : std::function<std::span<const bfloat16>()>{},
            .chunk = c,
            .chunks = W,
            .first_row = first_row(c)};
    };
    const auto device = [&](int layer, int c) {
        return dense::MoeDeviceInput{.layer = layer, .x_fp8 = host_tensor(kChunk), .chunk = c};
    };
    if (world != nullptr) {
        world->add("begin>");
    }
    step.begin(s);
    if (world != nullptr) {
        world->add("<begin");
    }
    for (int layer = 0; layer < kLayers; ++layer) {
        for (int c = 0; c < W; ++c) {
            if (layer > 0) {
                step.cold_sum(input(layer - 1, c, false));
                if (after_cold_sum) {
                    after_cold_sum(layer - 1, c);
                }
                step.combine(device(layer - 1, c), out);
            }
            for (int r = 0; r < rows_of(c); ++r) {
                const std::int64_t pos = start_pos + first_row(c) + r;
                for (int j = 0; j < kK; ++j) {
                    p[(static_cast<std::size_t>(r) * kK) + j] = picks(layer, pos, j);
                    w[(static_cast<std::size_t>(r) * kK) + j] = weights ? weights(layer, pos, j) : pick_weight(j);
                }
                for (std::size_t col = 0; this->x && col < kDim; ++col) {
                    x[(static_cast<std::size_t>(r) * kDim) + col] = bfloat16(this->x(first_row(c) + r, col));
                }
            }
            step.route(input(layer, c, true));
            if (after_route) {
                after_route(layer);
            }
        }
        for (int c = 0; c < W; ++c) {
            step.hot(device(layer, c));
        }
        step.cold(input(layer, W - 1, true));
        if (after_cold) {
            after_cold(layer);
        }
    }
    step.cold_sum(input(kLayers - 1, W - 1, false));
    if (after_cold_sum) {
        after_cold_sum(kLayers - 1, W - 1);
    }
    step.combine(device(kLayers - 1, W - 1), out);
    step.end(s);
}

void Driver::open_segments(int R) {
    ttnn::Tensor out = host_tensor(R);
    for (int layer = 0; layer < kLayers; ++layer) {
        if (layer > 0) {
            step.combine({.layer = layer - 1, .x_fp8 = host_tensor(R)}, out);
        }
        step.hot({.layer = layer, .x_fp8 = host_tensor(R)});
    }
    step.combine({.layer = kLayers - 1, .x_fp8 = host_tensor(R)}, out);
}

}  // namespace ttiom::test::moe
