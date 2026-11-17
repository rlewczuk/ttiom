// SPDX-License-Identifier: Apache-2.0

// What the test_cache sources share: the synthetic Device Pack that cache_fixtures wrote,
// its expert bytes read straight from the file by record.json's offsets, a recording
// SlotWriter, a fault-injecting ExpertReader, an in-memory one, and the cache configuration of
// the host tests.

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
#include <mutex>
#include <nlohmann/json.hpp>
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

namespace ttiom::test::cache {

using Clock = std::chrono::steady_clock;
using placement::Decisions;
using placement::Eviction;
using placement::Placement;
using placement::Promotion;
using placement::Result;
using Status = Result::Status;

inline std::filesystem::path fixture(const std::filesystem::path& relative) {
    return std::filesystem::path(TTIOM_CACHE_FIXTURES) / relative;
}

inline const nlohmann::json& record() {
    static const nlohmann::json parsed = [] {
        std::ifstream f(fixture("record.json"));
        if (!f) {
            throw std::runtime_error(fixture("record.json").string() + ": cannot open; run the cache_fixtures test");
        }
        return nlohmann::json::parse(f);
    }();
    return parsed;
}

inline const DevicePack& pack() {
    static const DevicePack opened = DevicePack::open(fixture("model/device-pack.gguf"));
    return opened;
}

inline constexpr int kLayers = 4, kExperts = 32;

inline const char* const kDevicePackFile = "model/device-pack.gguf";
inline const char* const kCodedPackFile = "model/coded-pack.gguf";

// The synthetic Coded Pack beside the Device Pack (fixtures/coded.py), opened against it.
inline const CodedPack& coded_pack() {
    static const CodedPack opened = CodedPack::open(fixture(kCodedPackFile), pack());
    return opened;
}

// The record's entry of a matrix (0 gate w1, 1 up w3, 2 down w2) in record[part]: pack or coded.
inline const nlohmann::json& tensor_record(int layer, int expert, int matrix, const char* part = "pack") {
    static const char* const names[3] = {"w1", "w3", "w2"};
    const std::string name =
        "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + names[matrix] + ".weight";
    for (const auto& t : record()[part]["tensors"]) {
        if (t["name"] == name) {
            return t;
        }
    }
    throw std::runtime_error(name + ": not in record.json");
}

// The matrix's payload, read from the file by the record's offset and size.
inline std::vector<std::byte> pack_bytes(
    int layer, int expert, int matrix, const char* part = "pack", const char* file = kDevicePackFile) {
    const auto& t = tensor_record(layer, expert, matrix, part);
    std::vector<std::byte> bytes(t["size"].get<std::size_t>());
    std::ifstream f(fixture(file), std::ios::binary);
    f.seekg(t["offset"].get<std::streamoff>());
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

// The Coded Pack's pages of the matrix, read by record.json's offset and size.
inline std::vector<std::byte> coded_bytes(int layer, int expert, int matrix) {
    return pack_bytes(layer, expert, matrix, "coded", kCodedPackFile);
}

inline const nlohmann::json& coded_record(int layer, int expert, int matrix) {
    return tensor_record(layer, expert, matrix, "coded");
}

inline std::uint64_t expert_payload(int layer, int expert) {
    std::uint64_t total = 0;
    for (int m = 0; m < 3; ++m) {
        total += tensor_record(layer, expert, m)["size"].get<std::uint64_t>();
    }
    return total;
}

// formats.md tile bytes of the record's format code: bf16, fp32, bfp8_b, bfp4_b.
inline std::size_t record_tile_bytes(int layer, int matrix) {
    static const std::size_t bytes[4] = {2048, 4096, 1088, 576};
    return bytes[tensor_record(layer, 0, matrix)["format"].get<int>()];
}

// slots per layer, a spare where 2 <= slots, and the loads in order with ids from 1.
inline Placement make_placement(std::vector<std::uint16_t> slots, const std::vector<std::pair<int, int>>& loads = {}) {
    Placement p;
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

// The host tests' configuration: 69,632-byte chunks (two per bfp8_b matrix, one or two per
// bfp4_b one), 16 KiB write calls, no CPU pinning.
inline ExpertCacheConfig host_config() {
    ExpertCacheConfig config;
    config.staging_bytes = 69'632;
    config.write_bytes = 16 << 10;
    config.io_cpus = {};
    return config;
}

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
    void ready(std::uint32_t id) override { log({Call::ready, -1, -1, -1, 0, 0, id, Clock::now(), Clock::now()}); }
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

// Reads the pack's file like the cache's own reader, with injected faults for one expert's
// range, a delay per chunk, and a hold that keeps every read waiting until released.
class FaultyReader final : public ttiom::cache::ExpertReader {
public:
    enum class Fault : std::uint8_t { none, error, short_read, flip };

    // Reads model/<file>: the Device Pack, or the Coded Pack.
    explicit FaultyReader(const char* file = kDevicePackFile) : reader_(fixture(file), false) {}

    // Faults for the Device Pack expert's range.
    void fault(Fault f, int layer, int expert) { fault(f, pack().expert(layer, expert).bytes); }
    void fault(Fault f, const FileRange& range) {
        std::lock_guard lock(mu_);
        fault_ = f;
        target_ = range;
    }
    void clear_fault() {
        std::lock_guard lock(mu_);
        fault_ = Fault::none;
    }
    std::chrono::milliseconds delay{0};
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
    // Waits until n reads have started.
    bool wait_reads(std::size_t n, std::chrono::milliseconds limit = std::chrono::milliseconds(15'000)) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, limit, [&] { return reads_.size() >= n; });
    }
    std::vector<std::pair<Clock::time_point, Clock::time_point>> reads() const {
        std::lock_guard lock(mu_);
        return reads_;
    }

    std::span<const std::byte> read(std::uint64_t offset, std::size_t size, io::AlignedBuffer& buf) override {
        const auto start = Clock::now();
        Fault fault = Fault::none;
        {
            std::unique_lock lock(mu_);
            reads_.push_back({start, start});
            cv_.notify_all();
            cv_.wait(lock, [&] { return !held_; });
            if (offset >= target_.offset && offset < target_.offset + target_.size) {
                fault = fault_;
            }
        }
        if (delay.count() > 0) {
            std::this_thread::sleep_for(delay);
        }
        if (fault == Fault::error) {
            throw std::runtime_error("injected read error");
        }
        auto bytes = reader_.read_into(offset, size, buf);
        if (fault == Fault::short_read) {
            bytes = bytes.first(size / 2);
        }
        if (fault == Fault::flip) {
            buf.data()[bytes.data() - buf.data()] ^= std::byte{0x01};
        }
        return bytes;
    }

private:
    io::DirectReader reader_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    Fault fault_ = Fault::none;
    FileRange target_{0, 0, 0};
    bool held_ = false;
    std::vector<std::pair<Clock::time_point, Clock::time_point>> reads_;
};

// Serves reads from a copy of the whole file, read once (buffered) at construction, so that a
// read costs a memcpy whatever the disk is doing.
class MemoryReader final : public ttiom::cache::ExpertReader {
public:
    explicit MemoryReader(const std::filesystem::path& path) {
        const io::DirectReader file(path, false);
        bytes_.resize(file.size());
        file.read(0, bytes_);
    }

    std::span<const std::byte> read(std::uint64_t offset, std::size_t size, io::AlignedBuffer& buf) override {
        if (offset > bytes_.size()) {
            throw std::out_of_range("MemoryReader: read past the end");
        }
        const std::size_t n = std::min<std::size_t>(size, bytes_.size() - offset);
        std::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(offset), n, buf.data());
        return {buf.data(), n};
    }

private:
    std::vector<std::byte> bytes_;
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
