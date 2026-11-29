// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/prompt_cache/store.hpp"

// The Prompt Cache's SSD Tier (006-CACHE/SSD-STORE): one file per Cache Block, Restore Point and Cache Entry in the
// configured directories (docs/formats.md § Prompt Cache files), written by one background thread, scanned back into
// the Store's index at startup, and loaded on demand through an ObjectReader. Cache errors never throw: a failed
// write leaves the object in the host Tier only, a failed load is a miss.
namespace ttiom::prompt_cache {

class ObjectReader {  // SSD-READS implements it on Epic 005's reader::Reader
public:
    virtual ~ObjectReader() = default;
    // offset, dst.data() and dst.size() 4 KiB-aligned; done(ok) once, on any thread, must not block.
    virtual std::uint64_t read(
        const std::filesystem::path& file,
        std::uint64_t offset,
        std::span<std::byte> dst,
        std::function<void(bool ok)> done) = 0;
    virtual void cancel(std::uint64_t ticket) = 0;  // unstarted: done(false) soon; started: done as usual
};

// O_DIRECT pread on the calling thread (buffered where the file system refuses it), then done.
class PreadReader final : public ObjectReader {
public:
    std::uint64_t read(
        const std::filesystem::path& file,
        std::uint64_t offset,
        std::span<std::byte> dst,
        std::function<void(bool ok)> done) override;
    void cancel(std::uint64_t) override {}

private:
    std::atomic<std::uint64_t> next_{1};  // read() may be called from any thread
};

struct SsdDir {
    std::filesystem::path path;
    std::uint64_t max_bytes = 0;
};

struct FsSpace {
    std::uint64_t avail = 0, total = 0;
};

struct SsdConfig {
    std::vector<SsdDir> dirs;                    // prompt_cache.ssd.dirs [{path, max_gib}]
    bool persist = true, fsync = false;          // prompt_cache.ssd.persist, .fsync
    double write_bytes_per_s = 256.0 * 1048576;  // prompt_cache.ssd.write_mib_s
    double flush_idle_s = 30, tick_s = 1, limit_refresh_s = 10;
    std::vector<int> writer_cpus{};  // the writer's affinity, best effort; empty: the creating thread's
    std::function<FsSpace(const std::filesystem::path&)> space{};   // test seam; empty: statvfs
    std::function<int(const std::filesystem::path&)> fail_write{};  // test seam: errno to fail a file's write with
    std::function<void(std::string_view code, std::string_view message)> warn{};
    // Unix seconds, the Store's clock (empty: system_clock): Entry idleness against Entry::last_used, and the 60 s
    // warning limit. The throttle, tick_s, limit_refresh_s and FlushResult::ms use steady time.
    std::function<double()> now{};
};

enum class FetchFailure : std::uint8_t { failed, corrupt, missing };  // SSD-READS's `prompt_cache_read_failed` causes

struct FetchResult {
    std::vector<std::size_t> loaded, skipped;  // indexes into Hold::objects()
    std::vector<std::pair<std::size_t, FetchFailure>> failed;
    std::filesystem::path first_failed_file;
};

struct FlushResult {
    std::int64_t objects = 0;
    std::uint64_t bytes = 0;
    double ms = 0;
};

struct SsdDirStats {
    std::filesystem::path path;
    std::uint64_t limit = 0, used = 0, foreign = 0;
    std::int64_t objects = 0;
};

struct SsdStats {
    std::vector<SsdDirStats> dirs;
    std::int64_t pending = 0, writes = 0, write_errors = 0, skipped_full = 0, fsyncs = 0, corrupt = 0, missing = 0;
    std::uint64_t written_bytes = 0, queued_bytes = 0;
};

// Must be destroyed before its Store. Lock order: the Store's lock before the Tier's; the hooks only queue.
class SsdTier {
public:
    SsdTier(Store&, SsdConfig, ObjectReader&);  // prepares the dirs, wipes or scans, starts the writer, set_hooks
    ~SsdTier();                                 // stops the writer; pending write-behind is not written
    SsdTier(const SsdTier&) = delete;
    SsdTier& operator=(const SsdTier&) = delete;

    // Loads the hold's objects that have no host payload; done once, after the last read, on any thread. The
    // caller keeps the Hold alive until done or cancel returns.
    std::uint64_t fetch(Hold&, std::function<void(const FetchResult&)> done);
    // Its unstarted reads end `skipped`. On return its done has been called (unless the call came from inside
    // another done of the same read), and its Hold is not touched after.
    void cancel(std::uint64_t fetch);
    FlushResult flush();     // clean exit: every due and pending write, unthrottled, waits
    void wait_idle();        // tests: waits until no due write is queued or running
    SsdStats stats() const;  // Σ dirs' limit is the ssd capacity `ready` reports

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom::prompt_cache
