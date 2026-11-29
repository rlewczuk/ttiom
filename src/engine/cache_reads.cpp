// SPDX-License-Identifier: Apache-2.0

#include "engine/cache_reads.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>

#include "dense/cpu_mask.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::engine {

std::vector<PromptCacheDir> prepare_cache_dirs(
    const std::vector<SsdDirKey>& dirs, const std::function<void(std::string_view, std::string_view)>& warn) {
    std::vector<PromptCacheDir> out;
    for (const SsdDirKey& d : dirs) {
        std::error_code ec;
        const bool made = std::filesystem::create_directories(d.path, ec);
        if (!ec && made && ::chmod(d.path.c_str(), 0700) != 0) {
            ec = std::error_code(errno, std::generic_category());
        }
        std::filesystem::path path;
        if (!ec) {
            path = std::filesystem::canonical(d.path, ec);
        }
        if (!ec && !std::filesystem::is_directory(path, ec) && !ec) {
            ec = std::make_error_code(std::errc::not_a_directory);
        }
        const bool twice =
            !ec && std::any_of(out.begin(), out.end(), [&](const PromptCacheDir& o) { return o.path == path; });
        if (ec || twice) {
            if (warn) {
                warn(
                    "prompt_cache_dir_unusable",
                    "prompt_cache.ssd.dirs " + d.path.string() + ": " +
                        (twice ? "the same directory as an earlier entry" : ec.message()) +
                        "; left out of the SSD Tier");
            }
            continue;
        }
        out.push_back(
            {.path = std::move(path), .max_bytes = static_cast<std::uint64_t>(std::floor(d.max_gib * 1073741824.0))});
    }
    return out;
}

ReaderObjectReader::ReaderObjectReader(reader::Reader& r, std::vector<std::filesystem::path> dirs) :
    reader_(r), dirs_(std::move(dirs)) {}

std::uint64_t ReaderObjectReader::read(
    const std::filesystem::path& file, std::uint64_t offset, std::span<std::byte> dst, std::function<void(bool)> done) {
    std::size_t best = dirs_.size(), best_len = 0;
    for (std::size_t i = 0; i < dirs_.size(); ++i) {
        const auto [d, f] = std::mismatch(dirs_[i].begin(), dirs_[i].end(), file.begin(), file.end());
        const auto len = static_cast<std::size_t>(std::distance(dirs_[i].begin(), dirs_[i].end()));
        if (d == dirs_[i].end() && f != file.end() && (best == dirs_.size() || len > best_len)) {
            best = i;
            best_len = len;
        }
    }
    try {
        if (best == dirs_.size()) {
            throw std::invalid_argument("not in a cache dir");
        }
        auto f = std::make_shared<const io::DirectReader>(file);
        const io::DirectReader& ref = *f;
        return reader_.submit(reader::CacheRead{
            .file = ref,
            .dir = static_cast<std::uint32_t>(best),
            .offset = offset,
            .dst = dst,
            .done = [f = std::move(f), done](const reader::ReadResult& r) {
                done(r.status == reader::ReadResult::Status::done);
            }});
    } catch (...) {
        done(false);
        return 0;
    }
}

void ReaderObjectReader::cancel(std::uint64_t ticket) {
    if (ticket != 0) {
        reader_.cancel(ticket);
    }
}

DelayedPreadReader::DelayedPreadReader(int delay_ms, const std::vector<int>& cpus) :
    delay_ms_(delay_ms), thread_([this] { run(); }) {
    // Set from here, not inside the thread, so they hold once the reader exists; best effort, silent.
    (void)pthread_setname_np(thread_.native_handle(), "pc_fake_reads");
    if (!cpus.empty() && std::all_of(cpus.begin(), cpus.end(), [](int c) { return c >= 0 && c < CPU_SETSIZE; })) {
        const cpu_set_t set = dense::detail::cpu_set_from(cpus, true);
        (void)pthread_setaffinity_np(thread_.native_handle(), sizeof set, &set);
    }
}

DelayedPreadReader::~DelayedPreadReader() {
    std::deque<Job> left;
    {
        const std::lock_guard lock(mu_);
        stop_ = true;
        left.swap(queue_);
    }
    cv_.notify_all();
    thread_.join();
    for (Job& j : left) {
        j.done(false);
    }
}

std::uint64_t DelayedPreadReader::read(
    const std::filesystem::path& file, std::uint64_t offset, std::span<std::byte> dst, std::function<void(bool)> done) {
    std::unique_lock lock(mu_);
    if (stop_) {
        lock.unlock();
        done(false);
        return 0;
    }
    const std::uint64_t t = next_++;
    queue_.push_back({t, file, offset, dst, std::move(done)});
    cv_.notify_all();
    return t;
}

void DelayedPreadReader::cancel(std::uint64_t ticket) {
    std::function<void(bool)> done;
    {
        const std::lock_guard lock(mu_);
        const auto it = std::find_if(queue_.begin(), queue_.end(), [&](const Job& j) { return j.ticket == ticket; });
        if (it == queue_.end()) {
            return;  // started (its done runs as usual) or ended
        }
        done = std::move(it->done);
        queue_.erase(it);
    }
    cv_.notify_all();  // the waiting read may have been the one cancelled
    done(false);
}

std::vector<DelayedPreadReader::Logged> DelayedPreadReader::log() const {
    const std::lock_guard lock(mu_);
    return log_;
}

void DelayedPreadReader::run() {
    std::unique_lock lock(mu_);
    while (true) {
        cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_) {
            return;
        }
        const std::uint64_t t = queue_.front().ticket;
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms_);
        // Waits out the delay unless the front is cancelled (another front then starts its own delay) or stop.
        cv_.wait_until(lock, until, [&] { return stop_ || queue_.empty() || queue_.front().ticket != t; });
        if (stop_ || queue_.empty() || queue_.front().ticket != t || std::chrono::steady_clock::now() < until) {
            continue;
        }
        Job j = std::move(queue_.front());
        queue_.pop_front();
        log_.push_back({j.file, j.offset});
        lock.unlock();
        pread_.read(j.file, j.offset, j.dst, std::move(j.done));
        lock.lock();
    }
}

}  // namespace ttiom::engine
