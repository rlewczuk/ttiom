// SPDX-License-Identifier: Apache-2.0

// What the test_cache sources share: the synthetic Coded Packs that cache_fixtures and
// cache_fixtures_wide wrote, their matrices' pages read straight from the file by record.json's
// coded offsets, a recording SlotWriter, the real ExpertReader over a Reader with a part hook
// that logs, holds and injects faults, a fake ExpertReader that serves from memory, and the
// cache configuration of the host tests.

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/cache/slot_writer.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::test::cache {

using Clock = std::chrono::steady_clock;

// The longest a fixture holds a part (or a submit) before it throws: longer than the helpers' 15 s waits, so it
// expires only after a helper has failed. The thrown read error ends the Promotion, so a lost release fails the
// case instead of leaving ~Pipeline joining a thread that nobody wakes.
constexpr std::chrono::seconds kHoldLimit{30};
using placement::CardPlacement;
using placement::Decisions;
using placement::Eviction;
using placement::Promotion;
using placement::Result;
using Status = Result::Status;

inline std::filesystem::path fixture(const std::filesystem::path& relative) {
    return std::filesystem::path(TTIOM_CACHE_FIXTURES) / relative;
}

// The wide fixture: 3 layers × 4 experts, every matrix 256 pages (278,528 B = 4 × 69,632 B).
inline std::filesystem::path wide_fixture(const std::filesystem::path& relative) {
    return std::filesystem::path(TTIOM_CACHE_FIXTURES_WIDE) / relative;
}

inline nlohmann::json read_record(const std::filesystem::path& path, const char* test) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error(path.string() + ": cannot open; run the " + test + " test");
    }
    return nlohmann::json::parse(f);
}

inline const nlohmann::json& record() {
    static const nlohmann::json parsed = read_record(fixture("record.json"), "cache_fixtures");
    return parsed;
}

inline constexpr int kLayers = 4, kExperts = 32;

inline const char* const kCodedPackFile = "model/coded-pack.gguf";

// The synthetic Coded Pack (fixtures/coded.py), opened against the Device Pack beside it,
// which is only its base.
inline const CodedPack& coded_pack() {
    static const DevicePack base = DevicePack::open(fixture("model/device-pack.gguf"));
    static const CodedPack opened = CodedPack::open(fixture(kCodedPackFile), base);
    return opened;
}

inline constexpr int kWideLayers = 3, kWideExperts = 4;

inline const CodedPack& wide_coded_pack() {
    static const DevicePack base = DevicePack::open(wide_fixture("model/device-pack.gguf"));
    static const CodedPack opened = CodedPack::open(wide_fixture(kCodedPackFile), base);
    return opened;
}

inline const nlohmann::json& wide_record() {
    static const nlohmann::json parsed = read_record(wide_fixture("record.json"), "cache_fixtures_wide");
    return parsed;
}

// The record's entry of a matrix (0 gate w1, 1 up w3, 2 down w2) in record["coded"].
inline const nlohmann::json& coded_record(int layer, int expert, int matrix, const nlohmann::json& in = record()) {
    static const char* const names[3] = {"w1", "w3", "w2"};
    const std::string name =
        "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + names[matrix] + ".weight";
    for (const auto& t : in["coded"]["tensors"]) {
        if (t["name"] == name) {
            return t;
        }
    }
    throw std::runtime_error(name + ": not in record.json");
}

// The Coded Pack's pages of the matrix, read from the file by the record's offset and size.
inline std::vector<std::byte> coded_bytes(int layer, int expert, int matrix, bool wide = false) {
    const auto& t = coded_record(layer, expert, matrix, wide ? wide_record() : record());
    std::vector<std::byte> bytes(t["size"].get<std::size_t>());
    std::ifstream f(wide ? wide_fixture(kCodedPackFile) : fixture(kCodedPackFile), std::ios::binary);
    f.seekg(t["offset"].get<std::streamoff>());
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

inline std::uint64_t expert_payload(int layer, int expert) {
    std::uint64_t total = 0;
    for (int m = 0; m < 3; ++m) {
        total += coded_record(layer, expert, m)["size"].get<std::uint64_t>();
    }
    return total;
}

// slots per layer, a spare where 2 <= slots, and the loads in order with ids from 1.
inline CardPlacement make_placement(
    std::vector<std::uint16_t> slots, const std::vector<std::pair<int, int>>& loads = {}) {
    CardPlacement p;
    p.slots = std::move(slots);
    for (std::uint16_t s : p.slots) {
        p.spare.push_back(s >= 2 ? 1 : 0);
    }
    std::uint32_t id = 1;
    for (auto [layer, expert] : loads) {
        p.loads.push_back({id++, static_cast<std::uint16_t>(layer), static_cast<placement::Expert>(expert), -1});
    }
    return p;
}

inline Promotion promotion(std::uint32_t id, int layer, int expert, int replaces = -1) {
    return {
        id,
        static_cast<std::uint16_t>(layer),
        static_cast<placement::Expert>(expert),
        static_cast<placement::Expert>(replaces)};
}

inline Decisions promote(std::vector<Promotion> p) { return Decisions{std::move(p), {}, {}, {}}; }

// The host tests' configuration: 69,632-byte parts, 16 KiB write calls, no CPU pinning.
// 69,632 B = lcm(1,088-byte page, 4,096-byte alignment) is the smallest part (Pipeline::
// part_unit) and a whole fixture matrix: one part per matrix, 3 per expert, and a write
// call carries at most 15 pages (16,320 B).
inline ExpertCacheConfig host_config() {
    ExpertCacheConfig config;
    config.part_bytes = 69'632;
    config.write_bytes = 16 << 10;
    config.cpus = {};
    return config;
}

inline constexpr std::uint64_t kUnit = 69'632;

struct Call {
    enum Kind : std::uint8_t { wait_free, write, ready, freed, made_hot, dropped, finish } kind;
    int layer = -1, matrix = -1, slot = -1;
    std::uint64_t offset = 0;
    std::size_t size = 0;
    std::uint32_t id = 0;
    Clock::time_point start{}, end{};
};

// A SlotWriter that records every call and keeps the bytes written per (layer, matrix, slot).
class FakeWriter final : public ttiom::cache::SlotWriter {
public:
    std::chrono::microseconds write_sleep{0};
    // Throws to fail a write; called with (layer, slot).
    std::function<void(int, int)> before_write;
    // Throws to fail a ready (E_ready); called with the id.
    std::function<void(std::uint32_t)> before_ready;

    void wait_free(std::uint16_t layer, std::uint16_t slot) override {
        log({Call::wait_free, layer, -1, slot, 0, 0, 0, Clock::now(), Clock::now()});
    }
    void write(
        std::uint16_t layer,
        int matrix,
        std::uint16_t slot,
        std::uint64_t offset,
        std::span<const std::byte> bytes) override {
        const auto start = Clock::now();
        if (before_write) {
            before_write(layer, slot);
        }
        if (write_sleep.count() > 0) {
            std::this_thread::sleep_for(write_sleep);
        }
        {
            std::lock_guard lock(mu_);
            auto& stored = slots_[{layer, matrix, slot}];
            if (stored.size() < offset + bytes.size()) {
                stored.resize(offset + bytes.size());
            }
            std::copy(bytes.begin(), bytes.end(), stored.begin() + static_cast<std::ptrdiff_t>(offset));
        }
        log({Call::write, layer, matrix, slot, offset, bytes.size(), 0, start, Clock::now()});
    }
    void ready(std::uint32_t id) override {
        if (before_ready) {
            before_ready(id);
        }
        log({Call::ready, -1, -1, -1, 0, 0, id, Clock::now(), Clock::now()});
    }
    void freed(std::uint16_t layer, std::uint16_t slot) override {
        log({Call::freed, layer, -1, slot, 0, 0, 0, Clock::now(), Clock::now()});
    }
    void made_hot(std::uint32_t id) override {
        log({Call::made_hot, -1, -1, -1, 0, 0, id, Clock::now(), Clock::now()});
    }
    void dropped(std::uint32_t id) override { log({Call::dropped, -1, -1, -1, 0, 0, id, Clock::now(), Clock::now()}); }
    void finish() override { log({Call::finish, -1, -1, -1, 0, 0, 0, Clock::now(), Clock::now()}); }

    std::vector<Call> calls() const {
        std::lock_guard lock(mu_);
        return calls_;
    }
    std::vector<Call> calls(Call::Kind kind) const {
        std::vector<Call> out;
        for (const Call& c : calls()) {
            if (c.kind == kind) {
                out.push_back(c);
            }
        }
        return out;
    }
    // Waits until ready(id) was called.
    bool wait_ready(std::uint32_t id, std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, limit, [&] { return ready_.count(id) != 0; });
    }
    std::vector<std::byte> slot_bytes(int layer, int matrix, int slot) const {
        std::lock_guard lock(mu_);
        auto it = slots_.find({layer, matrix, slot});
        return it == slots_.end() ? std::vector<std::byte>{} : it->second;
    }

private:
    void log(const Call& c) {
        {
            std::lock_guard lock(mu_);
            calls_.push_back(c);
            if (c.kind == Call::ready) {
                ready_.insert(c.id);
            }
        }
        cv_.notify_all();
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Call> calls_;
    std::set<std::uint32_t> ready_;
    std::map<std::tuple<int, int, int>, std::vector<std::byte>> slots_;
};

enum class Fault : std::uint8_t { none, error, short_read, flip };

// A Reader's part_io hook: logs every part's (offset, size), holds the parts at given offsets
// until released, and injects an error (throws) or a flipped byte (after the read) into the parts
// inside a range. Its reads go to the file like the Reader's own.
class PartHook {
public:
    struct Seen {
        std::uint64_t offset, size;
    };

    void fault(Fault f, const FileRange& range) {
        std::lock_guard lock(mu_);
        fault_ = f;
        target_ = range;
    }
    void fault(Fault f, int layer, int expert) { fault(f, coded_pack().expert(layer, expert).bytes); }
    void clear_fault() { fault(Fault::none, FileRange{0, 0, 0}); }
    // The part at offset waits until release(offset).
    void hold(std::uint64_t offset) {
        std::lock_guard lock(mu_);
        held_.insert(offset);
    }
    void release(std::uint64_t offset) {
        {
            std::lock_guard lock(mu_);
            held_.erase(offset);
        }
        cv_.notify_all();
    }
    void release_all() {
        {
            std::lock_guard lock(mu_);
            held_.clear();
        }
        cv_.notify_all();
    }
    bool wait_parts(std::size_t n, std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, limit, [&] { return seen_.size() >= n; });
    }
    std::vector<Seen> parts() const {
        std::lock_guard lock(mu_);
        return seen_;
    }

    std::function<void(const reader::PartRead&)> fn() {
        return [this](const reader::PartRead& p) {
            Fault fault = Fault::none;
            {
                std::unique_lock lock(mu_);
                seen_.push_back({p.offset, p.dst.size()});
                cv_.notify_all();
                if (!cv_.wait_for(lock, kHoldLimit, [&] { return held_.count(p.offset) == 0; })) {
                    throw std::runtime_error("PartHook: held for over 30 s");
                }
                if (p.offset >= target_.offset && p.offset < target_.offset + target_.size) {
                    fault = fault_;
                }
            }
            if (fault == Fault::error) {
                throw std::runtime_error("injected read error");
            }
            p.file.read(p.offset, p.dst);
            if (fault == Fault::flip) {
                p.dst[0] ^= std::byte{0x01};
            }
        };
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    Fault fault_ = Fault::none;
    FileRange target_{0, 0, 0};
    std::set<std::uint64_t> held_;
    std::vector<Seen> seen_;
};

// Forwards to another ExpertReader and counts the cancel calls, which have returned once counted.
class CancelCount final : public ttiom::cache::ExpertReader {
public:
    explicit CancelCount(std::unique_ptr<ttiom::cache::ExpertReader> inner) : inner_(std::move(inner)) {}
    ttiom::cache::Ticket submit(std::uint64_t offset, std::span<std::byte> dst) override {
        return inner_->submit(offset, dst);
    }
    ttiom::cache::PartRead wait(ttiom::cache::Ticket t) override { return inner_->wait(t); }
    void cancel(ttiom::cache::Ticket t) override {
        inner_->cancel(t);
        {
            std::lock_guard lock(mu_);
            ++cancels_;
        }
        cv_.notify_all();
    }
    bool wait_cancels(std::size_t n, std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, limit, [&] { return cancels_ >= n; });
    }

private:
    std::unique_ptr<ttiom::cache::ExpertReader> inner_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::size_t cancels_ = 0;
};

// CACHE's default ExpertReader over a Reader of one Coded Pack file, through a PartHook, its cancels counted;
// depth > 0 sets the file's drive to that many reads at once. Releases the hook before the Reader goes.
struct RealReader {
    PartHook hook;
    std::optional<reader::Reader> reader;
    std::unique_ptr<CancelCount> expert;

    explicit RealReader(int depth = 0, const std::filesystem::path& file = fixture(kCodedPackFile)) {
        reader::ReaderFiles files;
        files.coded = {file};
        files.part_io = hook.fn();
        reader::ReaderConfig config;
        if (depth > 0) {
            const reader::Reader probe(files, {});
            config.depth = {{probe.disk(0), depth}};
        }
        reader.emplace(files, config);
        expert = std::make_unique<CancelCount>(ttiom::cache::make_reader_expert_reader(*reader));
    }
    RealReader(const RealReader&) = delete;
    RealReader& operator=(const RealReader&) = delete;
    ~RealReader() {
        hook.release_all();
        expert.reset();
        reader.reset();
    }
    operator ttiom::cache::ExpertReader&() { return *expert; }
    // reader is emplaced in the constructor and reset only in the destructor.
    std::uint64_t promotion_bytes() const {
        return reader.value().stats().bytes[1];  // NOLINT(bugprone-unchecked-optional-access): see above
    }
    std::uint64_t other_bytes() const {
        const auto b = reader.value().stats().bytes;  // NOLINT(bugprone-unchecked-optional-access): as above
        return b[0] + b[2] + b[3];
    }
};

// An ExpertReader that serves parts from a copy of the whole file, read once (buffered) at construction, so a
// part costs a memcpy whatever the disk is doing. The copy happens in wait(): a held reader keeps every wait()
// blocked until released (a cancelled part returns 0 bytes at once); delay is slept per part. It logs every
// submit, wait return and cancel, and injects faults into the parts inside a range.
class FakeReader final : public ttiom::cache::ExpertReader {
public:
    struct Event {
        enum Kind : std::uint8_t { submit, wait, cancel } kind;
        ttiom::cache::Ticket ticket;
        std::uint64_t offset, size;
        Clock::time_point at;
    };

    explicit FakeReader(const std::filesystem::path& path = fixture(kCodedPackFile)) {
        const io::DirectReader file(path, false);
        bytes_.resize(file.size());
        file.read(0, bytes_);
    }

    std::chrono::microseconds delay{0};
    void fault(Fault f, const FileRange& range) {
        std::lock_guard lock(mu_);
        fault_ = f;
        target_ = range;
    }
    void fault(Fault f, int layer, int expert) { fault(f, coded_pack().expert(layer, expert).bytes); }
    void clear_fault() { fault(Fault::none, FileRange{0, 0, 0}); }
    void hold() {
        std::lock_guard lock(mu_);
        held_ = true;
    }
    void release() {
        {
            std::lock_guard lock(mu_);
            held_ = false;
        }
        cv_.notify_all();
    }
    // While submits are held, submit() waits (before it counts) until release_submits(): this stops CACHE's thread
    // in its first submit, so a case can finish its apply() calls before the thread takes the next job.
    void hold_submits() {
        std::lock_guard lock(mu_);
        submits_held_ = true;
    }
    void release_submits() {
        {
            std::lock_guard lock(mu_);
            submits_held_ = false;
        }
        cv_.notify_all();
    }
    // Waits until a submit() is waiting in the submit hold.
    bool wait_held_submit(std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, limit, [&] { return held_submits_ > 0; });
    }
    bool wait_submits(std::size_t n, std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, limit, [&] { return submits_ >= n; });
    }
    std::vector<Event> events() const {
        std::lock_guard lock(mu_);
        return events_;
    }
    // cppcheck-suppress passedByValue // Event::Kind is an enum
    std::vector<Event> events(Event::Kind kind) const {
        std::vector<Event> out;
        for (const Event& e : events()) {
            if (e.kind == kind) {
                out.push_back(e);
            }
        }
        return out;
    }

    ttiom::cache::Ticket submit(std::uint64_t offset, std::span<std::byte> dst) override {
        if (offset % 4096 != 0 || dst.size() % 4096 != 0 || reinterpret_cast<std::uintptr_t>(dst.data()) % 4096 != 0 ||
            offset + dst.size() > bytes_.size()) {
            throw std::invalid_argument("FakeReader: a bad part");
        }
        std::unique_lock lock(mu_);
        if (submits_held_) {
            ++held_submits_;
            cv_.notify_all();
            const bool released = cv_.wait_for(lock, kHoldLimit, [&] { return !submits_held_; });
            --held_submits_;
            if (!released) {
                throw std::runtime_error("FakeReader: submit held for over 30 s");
            }
        }
        const ttiom::cache::Ticket t = next_++;
        parts_.emplace(t, Part{offset, dst, false});
        ++submits_;
        events_.push_back({Event::submit, t, offset, dst.size(), Clock::now()});
        cv_.notify_all();
        return t;
    }

    ttiom::cache::PartRead wait(ttiom::cache::Ticket t) override {
        Part part{};
        Fault fault = Fault::none;
        {
            std::unique_lock lock(mu_);
            if (!cv_.wait_for(lock, kHoldLimit, [&] { return !held_ || parts_.at(t).cancelled; })) {
                throw std::runtime_error("FakeReader: held for over 30 s");
            }
            part = parts_.at(t);
            parts_.erase(t);
            if (part.cancelled) {
                events_.push_back({Event::wait, t, part.offset, 0, Clock::now()});
                return {0, 0};
            }
            if (part.offset >= target_.offset && part.offset < target_.offset + target_.size) {
                fault = fault_;
            }
        }
        const auto start = Clock::now();
        if (delay.count() > 0) {
            std::this_thread::sleep_for(delay);
        }
        if (fault == Fault::error) {
            throw std::runtime_error("injected read error");
        }
        std::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(part.offset), part.dst.size(), part.dst.begin());
        std::uint64_t n = part.dst.size();
        if (fault == Fault::short_read) {
            n /= 2;
        }
        if (fault == Fault::flip) {
            part.dst[0] ^= std::byte{0x01};
        }
        const auto end = Clock::now();
        std::lock_guard lock(mu_);
        events_.push_back({Event::wait, t, part.offset, n, end});
        return {n, std::chrono::duration<double, std::milli>(end - start).count()};
    }

    // Drops the part: wait() then returns 0 bytes, also while held.
    void cancel(ttiom::cache::Ticket t) override {
        {
            std::lock_guard lock(mu_);
            auto it = parts_.find(t);
            if (it != parts_.end()) {
                it->second.cancelled = true;
                events_.push_back({Event::cancel, t, it->second.offset, it->second.dst.size(), Clock::now()});
            }
        }
        cv_.notify_all();
    }

private:
    struct Part {
        std::uint64_t offset;
        std::span<std::byte> dst;
        bool cancelled;
    };

    std::vector<std::byte> bytes_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    Fault fault_ = Fault::none;
    FileRange target_{0, 0, 0};
    bool held_ = false;
    bool submits_held_ = false;
    std::size_t held_submits_ = 0;
    ttiom::cache::Ticket next_ = 1;
    std::size_t submits_ = 0;
    std::map<ttiom::cache::Ticket, Part> parts_;
    std::vector<Event> events_;
};

// Commits until n Results came back or the limit passed; returns them all.
inline std::vector<Result> commit_until(
    ExpertCache& cache, std::size_t n, std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
    std::vector<Result> all;
    const auto deadline = Clock::now() + limit;
    while (all.size() < n && Clock::now() < deadline) {
        for (const Result& r : cache.commit()) {
            all.push_back(r);
        }
        if (all.size() < n) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return all;
}

inline const Result* find(const std::vector<Result>& results, std::uint32_t id) {
    for (const Result& r : results) {
        if (r.id == id) {
            return &r;
        }
    }
    return nullptr;
}

}  // namespace ttiom::test::cache
