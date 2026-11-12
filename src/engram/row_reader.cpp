// SPDX-License-Identifier: Apache-2.0

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "ttiom/engram/lookup.hpp"

namespace ttiom::engram {

namespace {

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

// One read job: the sorted (id << 32 | slot) pairs of a layer, split into tasks cut at id boundaries.
struct Job {
    int layer = 0;
    std::vector<std::uint64_t> pairs;
    RowReader::Sink sink;
    std::size_t distinct = 0;
    std::atomic<int> pending{0};  // tasks not yet done

    std::mutex m;
    std::condition_variable cv;
    bool issued = false, done = true;
    std::string error;           // the first task error
    std::int64_t issued_ns = 0;  // when the tasks were queued; only the issuing thread touches it
    std::int64_t finished_ns = 0;
};

struct Task {
    Job* job;
    std::size_t begin, end;  // in job->pairs
};

// Persistent threads blocking on a queue of tasks; a ring of 2 × size, since each of the 2 job slots has at most
// size tasks queued.
struct Pool {
    std::vector<std::thread> threads;
    std::vector<cpu_set_t> masks;
    std::mutex m;
    std::condition_variable cv;
    std::vector<Task> ring;
    std::size_t head = 0, count = 0;
    bool stop = false;
    int started = 0;
    int pin_error = 0;

    std::size_t size() const { return masks.size(); }

    void push(const Task& t) {
        ring[(head + count) % ring.size()] = t;
        ++count;
    }
};

struct RowReader::State {
    const EngramFile& file;
    int fd = -1;
    Pool pools[2];  // Path::Decode, Path::Batch
    std::array<Job, kSlots> jobs;

    State(const EngramFile& f) : file(f) {}

    void run(const Task& task) noexcept;
    void worker(Pool& pool, std::size_t index, const cpu_set_t* pin) noexcept;
    void stop_all() noexcept;
};

void RowReader::State::run(const Task& task) noexcept {
    Job& job = *task.job;
    std::array<std::byte, engram_row_bytes> row{};
    try {
        // Start every row's read before the first pread, so a task's uncached rows come from the SSD at once rather
        // than one after another: a cold Decode step's 6 serial reads per reader cost 6 SSD latencies, and while
        // Promotions read the same SSD each latency is several ms. A hint only: its errors are the preads'.
        for (std::size_t i = task.begin; i < task.end; ++i) {
            if (i == task.begin || (job.pairs[i] >> 32) != (job.pairs[i - 1] >> 32)) {
                const auto id = static_cast<std::uint32_t>(job.pairs[i] >> 32);
                ::posix_fadvise(
                    fd, static_cast<off_t>(file.row_offset(job.layer, id)), engram_row_bytes, POSIX_FADV_WILLNEED);
            }
        }
        for (std::size_t i = task.begin; i < task.end;) {
            const auto id = static_cast<std::uint32_t>(job.pairs[i] >> 32);
            const auto offset = static_cast<off_t>(file.row_offset(job.layer, id));
            std::size_t got = 0;
            while (got < row.size()) {
                const ssize_t n = ::pread(fd, row.data() + got, row.size() - got, offset + static_cast<off_t>(got));
                const int err = errno;  // before the error text's allocations can change it
                if (n < 0 && err == EINTR) {
                    continue;
                }
                if (n <= 0) {
                    const std::string where = file.path().string() + ": layer " + std::to_string(job.layer) + " row " +
                                              std::to_string(id) + ": ";
                    throw std::runtime_error(
                        n < 0 ? where + std::generic_category().message(err)
                              : where + "short read (" + std::to_string(got) + " of " + std::to_string(row.size()) +
                                    " B)");
                }
                got += static_cast<std::size_t>(n);
            }
            // Every slot of this id: the first one decoded, the others copied.
            const std::size_t first_slot = job.pairs[i] & 0xFFFFFFFFu;
            if (auto* raw = std::get_if<std::span<std::byte>>(&job.sink)) {
                for (; i < task.end && (job.pairs[i] >> 32) == id; ++i) {
                    const std::size_t slot = job.pairs[i] & 0xFFFFFFFFu;
                    std::copy(row.begin(), row.end(), raw->subspan(slot * engram_row_bytes).begin());
                }
            } else {
                auto& rows = std::get<std::span<bfloat16>>(job.sink);
                const auto first = rows.subspan(first_slot * kRowValues).first<kRowValues>();
                dequantize_row(row, first);
                for (++i; i < task.end && (job.pairs[i] >> 32) == id; ++i) {
                    const std::size_t slot = job.pairs[i] & 0xFFFFFFFFu;
                    std::copy(first.begin(), first.end(), rows.subspan(slot * kRowValues).begin());
                }
            }
        }
    } catch (const std::exception& e) {
        const std::lock_guard lock(job.m);
        if (job.error.empty()) {
            job.error = e.what();
        }
    }
    if (job.pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        const std::lock_guard lock(job.m);
        job.finished_ns = now_ns();
        job.done = true;
        job.cv.notify_all();
    }
}

void RowReader::State::worker(Pool& pool, std::size_t index, const cpu_set_t* pin) noexcept {
    int rc = 0;
    if (pin != nullptr) {
        rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), pin);
    }
    {
        const std::lock_guard lock(pool.m);
        CPU_ZERO(&pool.masks[index]);
        sched_getaffinity(0, sizeof(cpu_set_t), &pool.masks[index]);
        if (rc != 0 && pool.pin_error == 0) {
            pool.pin_error = rc;
        }
        ++pool.started;
    }
    pool.cv.notify_all();
    for (;;) {
        Task task{};
        {
            std::unique_lock lock(pool.m);
            pool.cv.wait(lock, [&] { return pool.stop || pool.count > 0; });
            if (pool.count == 0) {
                return;  // stop, and nothing left to run
            }
            task = pool.ring[pool.head];
            pool.head = (pool.head + 1) % pool.ring.size();
            --pool.count;
        }
        run(task);
    }
}

void RowReader::State::stop_all() noexcept {
    for (Pool& pool : pools) {
        {
            const std::lock_guard lock(pool.m);
            pool.stop = true;
        }
        pool.cv.notify_all();
        for (auto& t : pool.threads) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
    if (fd >= 0) {
        ::close(fd);
    }
}

RowReader::RowReader(const EngramFile& file, const Config& config) : state_(std::make_unique<State>(file)) {
    if (config.decode_readers < 1 || config.batch_readers < 1) {
        throw std::invalid_argument("RowReader: decode_readers and batch_readers must be at least 1");
    }
    const cpu_set_t pin = dense::detail::cpu_set_from(config.cpus, true);
    const cpu_set_t* pin_ptr = config.cpus.empty() ? nullptr : &pin;

    State& s = *state_;
    for (Job& job : s.jobs) {
        job.pairs.reserve(std::size_t{kChunkRows} * kColumns);  // no allocation in a step of up to kChunkRows rows
    }
    s.fd = ::open(file.path().c_str(), O_RDONLY | O_CLOEXEC);
    if (s.fd < 0) {
        throw std::system_error(errno, std::generic_category(), "RowReader: open " + file.path().string());
    }
    ::posix_fadvise(s.fd, 0, 0, POSIX_FADV_RANDOM);

    const int sizes[2] = {config.decode_readers, config.batch_readers};
    try {
        for (int p = 0; p < 2; ++p) {
            Pool& pool = s.pools[p];
            pool.masks.resize(static_cast<std::size_t>(sizes[p]));
            pool.ring.resize(2 * pool.masks.size());
            for (std::size_t i = 0; i < pool.masks.size(); ++i) {
                pool.threads.emplace_back([&s, &pool, i, pin_ptr] { s.worker(pool, i, pin_ptr); });
            }
            std::unique_lock lock(pool.m);
            pool.cv.wait(lock, [&] { return pool.started == static_cast<int>(pool.threads.size()); });
            if (pool.pin_error != 0) {
                throw std::system_error(pool.pin_error, std::generic_category(), "RowReader: pinning a reader");
            }
        }
    } catch (...) {
        s.stop_all();
        throw;
    }
}

RowReader::~RowReader() {
    // Queued tasks run to the end before the threads exit, so no task outlives its job.
    state_->stop_all();
}

std::size_t RowReader::issue(int slot, int layer, std::span<const std::uint32_t> ids, Path path, Sink sink) {
    if (slot < 0 || slot >= kSlots) {
        throw std::out_of_range("RowReader::issue: slot " + std::to_string(slot));
    }
    const std::size_t per_id =
        std::holds_alternative<std::span<std::byte>>(sink) ? engram_row_bytes : std::size_t{kRowValues};
    const std::size_t sink_size = std::visit([](auto s) { return s.size(); }, sink);
    if (sink_size != ids.size() * per_id) {
        throw std::invalid_argument("RowReader::issue: the sink does not hold one row per id");
    }
    Job& job = state_->jobs[slot];
    {
        const std::lock_guard lock(job.m);
        if (job.issued) {
            throw std::logic_error("RowReader::issue: slot " + std::to_string(slot) + " is still in flight");
        }
    }
    const std::uint64_t rows = state_->file.rows(layer);  // throws std::out_of_range for a layer it lacks

    job.pairs.resize(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        job.pairs[i] = std::uint64_t{ids[i]} << 32 | i;
    }
    std::sort(job.pairs.begin(), job.pairs.end());
    if (!job.pairs.empty() && (job.pairs.back() >> 32) >= rows) {
        throw std::out_of_range(
            "RowReader::issue: row " + std::to_string(job.pairs.back() >> 32) + " of layer " + std::to_string(layer) +
            ", which has " + std::to_string(rows));
    }
    std::size_t distinct = 0;
    for (std::size_t i = 0; i < job.pairs.size(); ++i) {
        distinct += i == 0 || (job.pairs[i] >> 32) != (job.pairs[i - 1] >> 32);
    }

    Pool& pool = state_->pools[path == Path::Decode ? 0 : 1];
    const std::size_t parts = std::min(pool.size(), distinct);
    {
        const std::lock_guard lock(job.m);
        job.layer = layer;
        job.sink = sink;
        job.distinct = distinct;
        job.error.clear();
        job.issued = true;
        job.done = parts == 0;
        job.issued_ns = job.finished_ns = now_ns();
        job.pending.store(static_cast<int>(parts), std::memory_order_relaxed);
    }
    if (parts == 0) {
        return distinct;
    }
    {
        const std::lock_guard lock(pool.m);
        // Part k ends after the first (k + 1) · distinct / parts distinct ids.
        std::size_t begin = 0, seen = 0;
        for (std::size_t k = 0; k < parts; ++k) {
            const std::size_t target = (k + 1) * distinct / parts;
            std::size_t end = begin;
            while (end < job.pairs.size() && (seen < target || (job.pairs[end] >> 32) == (job.pairs[end - 1] >> 32))) {
                seen += end == 0 || (job.pairs[end] >> 32) != (job.pairs[end - 1] >> 32);
                ++end;
            }
            pool.push(Task{&job, begin, end});
            begin = end;
        }
        job.issued_ns = now_ns();  // the tasks start only once the pool's lock is released
    }
    pool.cv.notify_all();
    return distinct;
}

std::size_t RowReader::wait(int slot) {
    if (slot < 0 || slot >= kSlots) {
        throw std::out_of_range("RowReader::wait: slot " + std::to_string(slot));
    }
    Job& job = state_->jobs[slot];
    std::unique_lock lock(job.m);
    if (!job.issued) {
        throw std::logic_error("RowReader::wait: slot " + std::to_string(slot) + " was not issued");
    }
    job.cv.wait(lock, [&] { return job.done; });
    job.issued = false;
    if (!job.error.empty()) {
        throw std::runtime_error(job.error);
    }
    return job.distinct;
}

std::int64_t RowReader::finished_ns(int slot) const {
    Job& job = state_->jobs.at(static_cast<std::size_t>(slot));
    const std::lock_guard lock(job.m);
    return job.finished_ns;
}

std::int64_t RowReader::issued_ns(int slot) const { return state_->jobs.at(static_cast<std::size_t>(slot)).issued_ns; }

std::size_t RowReader::read(int layer, std::span<const std::uint32_t> ids, Path path, std::span<std::byte> out) {
    issue(0, layer, ids, path, out);
    return wait(0);
}

std::vector<cpu_set_t> RowReader::masks() const {
    std::vector<cpu_set_t> all;
    for (const Pool& pool : state_->pools) {
        all.insert(all.end(), pool.masks.begin(), pool.masks.end());
    }
    return all;
}

}  // namespace ttiom::engram
