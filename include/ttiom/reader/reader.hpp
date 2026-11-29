// SPDX-License-Identifier: Apache-2.0

// The one O_DIRECT reader of expert bytes and Prompt Cache object files (docs/architecture.md § 10.4): a pread pool per
// whole disk, four priority FIFOs per drive, parts, join, cancel, the Engram-drive cap, counters and measured rates.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/loader/io.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom {
class ModelDir;
}

namespace ttiom::reader {

enum class Priority : std::uint8_t { demand, cache, promotion, prefetch };  // served in this order
// Counted apart; fill reads at prefetch, cache (Prompt Cache object files) at cache.
enum class ByteClass : std::uint8_t { demand, promotion, prefetch, fill, cache };
inline constexpr std::size_t kPriorities = 4, kByteClasses = 5;
// NOLINTNEXTLINE(performance-enum-size): the FileRange::file value, cast to Pack unchecked (reader.cpp)
enum class Pack : std::uint32_t { coded, host };  // FileRange::file
using Ticket = std::uint64_t;

struct ReadResult {
    Ticket ticket;
    enum class Status : std::uint8_t { done, failed, cancelled } status;
    std::uint64_t bytes;       // of the parts that completed
    double queue_ms, read_ms;  // submit to the first part's start; that start to the last part's end; 0 if none started
    bool during_upload = false;  // some card's upload count was > 0 at its submit (SHARED-LINK)
};

struct ReadRequest {
    FileRange range;           // offset and size 4 KiB-aligned
    std::span<std::byte> dst;  // 4 KiB-aligned, range.size bytes
    Priority priority;
    ByteClass cls;
    std::function<void(const ReadResult&)> done;  // on a pool thread, once, when no part is in flight; must not block
};

// One read of a Prompt Cache object file in cache_dirs[dir] (SSD-READS): priority and class cache, parts of part_bytes
// on that dir's drive (no choice of copy), the last part possibly short. `file` is opened by the caller and stays open
// until done ran.
struct CacheRead {
    const io::DirectReader& file;
    std::uint32_t dir;
    std::uint64_t offset;      // 4 KiB-aligned
    std::span<std::byte> dst;  // 4 KiB-aligned, non-empty, any size
    std::function<void(const ReadResult&)> done;
};

struct ReaderConfig {                                   // the reader.* keys (§ 10.9)
    std::vector<int> cpus{};                            // reader.cpus; empty: unpinned
    std::vector<std::pair<std::string, int>> depth{};   // reader.depth: per whole disk name; empty: "auto"
    std::uint64_t part_bytes = 4 << 20;                 // reader.part_kib × 1024, floored to whole 4 KiB pages
    int engram_drive_depth = 0;                         // reader.engram_drive_depth; 0: "auto"
    std::vector<std::filesystem::path> replica_dirs{};  // reader.replica_dirs (REPLICAS)
    bool round_robin = false;                           // reader.replica_choice (REPLICAS)
    std::vector<int> cards{};  // card index c's device.id, at most 32; empty: every Drive::card_links 0 (SHARED-LINK)
    // prompt_cache.ssd.dirs, existing: each is read on its whole disk's drive; a disk with no pack copy gets a drive of
    // its own after the pack drives, hidden from drives() and snapshot() (the Policy plans expert reads only).
    std::vector<std::filesystem::path> cache_dirs{};
    // reader_cpus_ignored, reader_uncalibrated (a drive without a calibration entry): at most one each per Reader.
    std::function<void(std::string_view code, std::string_view message)> warn{};
};

// "auto" -> {}; "<disk>=<n>,…" with n >= 1. Throws std::invalid_argument naming what is malformed.
std::vector<std::pair<std::string, int>> parse_depth(std::string_view);

// One part's pread, as the part-I/O hook sees it.
struct PartRead {
    Ticket ticket;
    Pack pack;  // unset (coded) for a cache part
    bool cache;
    int drive;
    const io::DirectReader& file;  // the pack's copy on this drive, or the cache read's file
    std::uint64_t offset;
    std::span<std::byte> dst;
};

struct ReaderFiles {
    // The copies of each pack (host empty without a Host Pack), all of one size; a drive reads its first copy of a
    // pack.
    std::vector<std::filesystem::path> coded{}, host{};
    std::filesystem::path engram{};  // engram.gguf; empty: no Engram cap
    std::filesystem::path sysfs = "/sys";
    // Test seams: the part's I/O on its pool thread (empty: file.read(offset, dst)), and a monotonic clock in seconds
    // (empty: steady_clock) for the latencies and the measured rate.
    std::function<void(const PartRead&)> part_io{};
    std::function<double()> now{};
    // Test seam: a file's whole-disk name, its sysfs directory then <sysfs>/block/<name>; empty: the disk of st_dev.
    std::function<std::string(const std::filesystem::path&)> disk_of{};
};

struct ReaderStats {
    std::array<std::uint64_t, kByteClasses> bytes{};                   // completed parts' bytes per ByteClass
    std::vector<std::array<std::uint64_t, kByteClasses>> drive_bytes;  // the same per drive, cache-only ones included
    std::vector<double> drive_rate_bps;           // each drive's rate: the calibrated seed, then measured
    std::uint64_t demand_reads = 0;               // demand reads ended `done`
    double demand_ms_sum = 0, demand_ms_max = 0;  // their latencies, submit to done
};

class Reader {
public:
    // Reads Replicas::open(dir, cfg.replica_dirs).files(): throws its check failures.
    Reader(const ModelDir&, const ReaderConfig&);
    // Opens each drive's first copy of each pack, groups them in one pool per whole disk, reads the calibration file
    // beside each copy (docs/engine.md § Reader calibration) and starts the pools. Throws std::runtime_error (a
    // reader.depth disk that matches no drive, a malformed calibration file, naming it) or LoadError.
    Reader(const ReaderFiles&, const ReaderConfig&);
    ~Reader();  // cancels the unstarted parts and returns after every done ran
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    // Any thread. submit throws std::invalid_argument for a bad request (spec § Requests).
    Ticket submit(ReadRequest);
    Ticket submit(
        CacheRead);  // throws std::invalid_argument: unknown dir, unaligned offset or dst, empty, past the end
    void raise(Ticket, Priority);  // a join: the unstarted parts move to a higher priority; else nothing
    bool cancel(Ticket);           // drops the unstarted parts; true if a part had started (done still runs)
    // Any thread, non-blocking: card's upload count +1 (on) or −1. Throws std::out_of_range for card >= cards.size().
    void uploading(int card, bool on);

    // The drives holding a pack only. snapshot().queued leaves the cache bytes out; drive_rate_bps spans a buffer the
    // next snapshot() call refreshes: call it from one thread.
    placement::IoSnapshot snapshot() const;
    std::span<const placement::Drive> drives() const;
    std::span<const placement::Drive> all_drives() const;  // drives(), then the cache-only drives
    int cache_drive(std::size_t dir) const;                // cache_dirs[dir]'s drive; throws std::out_of_range
    int lanes(Pack) const;                                 // Σ depth over the drives holding a copy of the pack
    const std::string& disk(int drive) const;              // the whole-disk name
    const std::string& model(int drive) const;             // sysfs device/model, trimmed; "" without
    double calibrated_rate_bps(int drive) const;           // the calibration entry's rate; 0 without one
    bool holds(int drive, Pack) const;
    int engram_drive() const;  // -1: none
    // The calibrated queue-depth-1 p50 latency of one read of `bytes`: linear between the two nearest calibrated sizes,
    // extrapolated past the ends; 0 for an uncalibrated drive.
    double record_latency_ms(int drive, std::uint64_t bytes) const;
    ReaderStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom::reader
