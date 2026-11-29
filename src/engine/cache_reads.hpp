// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's SSD reads in the engine (006-CACHE/SSD-READS): the dirs' preparation shared by both backends, and
// the SSD Tier's read interfaces, over reader::Reader (the device backend) or a delayed pread thread (FakeBackend).

#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/prompt_cache/ssd.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::engine {

// Creates each missing dir (mode 0700, parents too) and resolves it (canonical). A dir that cannot be created or
// resolved, or that resolves to one already kept, gets one warning prompt_cache_dir_unusable and is left out.
// max_bytes = ⌊max_gib × 2^30⌋. The result's index i is the reader's cache dir i.
std::vector<PromptCacheDir> prepare_cache_dirs(
    const std::vector<SsdDirKey>& dirs, const std::function<void(std::string_view, std::string_view)>& warn);

// The SSD Tier's reads through the expert reader, at priority cache: a file maps to the cache dir that is its longest
// path prefix (dirs as in ReaderConfig::cache_dirs). Never throws: a file outside the dirs, one that does not open or a
// read the reader refuses (past the file's end) calls done(false) inline and returns ticket 0, which cancel ignores.
class ReaderObjectReader final : public prompt_cache::ObjectReader {
public:
    ReaderObjectReader(reader::Reader&, std::vector<std::filesystem::path> dirs);
    std::uint64_t read(
        const std::filesystem::path& file,
        std::uint64_t offset,
        std::span<std::byte> dst,
        std::function<void(bool ok)> done) override;
    void cancel(std::uint64_t ticket) override;

private:
    reader::Reader& reader_;
    std::vector<std::filesystem::path> dirs_;
};

// FakeBackend's read interface: one thread, FIFO, each read after a wait of `delay_ms` (fake.cache_read_ms), then a
// pread (prompt_cache::PreadReader). A cancel of a queued or waiting read calls its done(false) before it returns.
// The destructor cancels what is queued and joins. The thread is named pc_fake_reads and pinned to `cpus` (empty:
// the creating thread's mask), best effort.
class DelayedPreadReader final : public prompt_cache::ObjectReader {
public:
    struct Logged {
        std::filesystem::path file;
        std::uint64_t offset;
    };
    DelayedPreadReader(int delay_ms, const std::vector<int>& cpus);
    ~DelayedPreadReader() override;
    DelayedPreadReader(const DelayedPreadReader&) = delete;
    DelayedPreadReader& operator=(const DelayedPreadReader&) = delete;
    std::uint64_t read(
        const std::filesystem::path& file,
        std::uint64_t offset,
        std::span<std::byte> dst,
        std::function<void(bool ok)> done) override;
    void cancel(std::uint64_t ticket) override;
    std::vector<Logged> log() const;  // every read that started its pread, in order

private:
    struct Job {
        std::uint64_t ticket;
        std::filesystem::path file;
        std::uint64_t offset;
        std::span<std::byte> dst;
        std::function<void(bool)> done;
    };
    void run();

    const int delay_ms_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;  // front: the one waiting, until it is taken
    std::vector<Logged> log_;
    std::uint64_t next_ = 1;
    bool stop_ = false;
    prompt_cache::PreadReader pread_;
    std::thread thread_;  // last: starts after the rest
};

}  // namespace ttiom::engine
