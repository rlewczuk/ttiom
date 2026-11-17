// SPDX-License-Identifier: Apache-2.0

// Modelled on Strata's swap worker and ready list (ds4_model.cu L6774-6862) and ds4's
// O_DIRECT staging ring (ds4_cuda.cu L2265-2310, L2389-2430).

#include "cache/pipeline.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <exception>
#include <numeric>
#include <utility>

namespace ttiom::cache::detail {

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::size_t round_up(std::size_t n, std::size_t to) { return (n + to - 1) / to * to; }

}  // namespace

bool WriteGate::enter() {
    for (;;) {
        busy_.fetch_add(1);
        if (open_.load()) {
            if (stopped_.load()) {
                busy_.fetch_sub(1);
                return false;
            }
            return true;
        }
        busy_.fetch_sub(1);
        if (stopped_.load()) {
            return false;
        }
        open_.wait(false);
    }
}

void WriteGate::close() {
    open_.store(false);
    while (busy_.load() != 0) {
        std::this_thread::yield();
    }
}

void WriteGate::open() {
    open_.store(true);
    open_.notify_all();
}

void WriteGate::stop() {
    stopped_.store(true);
    // Wakes the writers waiting at a closed gate; enter() then refuses them.
    open_.store(true);
    open_.notify_all();
}

Pipeline::Pipeline(
    const ExpertTable& table, const ExpertCacheConfig& config, SlotWriter& writer, ExpertReader& reader) :
    table_(table),
    writer_(writer),
    reader_(reader),
    staging_bytes_(config.staging_bytes),
    write_bytes_(config.write_bytes),
    verify_(config.verify_checksums),
    cpus_(config.io_cpus) {
    const std::uint32_t lanes = std::max<std::uint32_t>(1, config.io_threads);
    const std::uint32_t buffers = std::max<std::uint32_t>(1, config.staging_buffers);
    for (std::uint32_t l = 0; l < lanes; ++l) {
        auto lane = std::make_unique<Lane>();
        for (std::uint32_t b = 0; b < buffers; ++b) {
            lane->buffers.emplace_back(round_up(staging_bytes_, io::AlignedBuffer::alignment));
            lane->free.push_back(static_cast<int>(b));
        }
        lanes_.push_back(std::move(lane));
    }
    for (auto& lane : lanes_) {
        lane->writer = std::thread([this, l = lane.get()] { write_loop(*l); });
        lane->reader = std::thread([this, l = lane.get()] { read_loop(*l); });
    }
}

Pipeline::~Pipeline() {
    {
        std::lock_guard lock(mu_);
        stop_ = true;
        for (auto& [id, job] : in_flight_) {
            job->cancel.store(true);
        }
        queue_.clear();
    }
    cv_.notify_all();
    loads_cv_.notify_all();
    gate_.stop();
    for (auto& lane : lanes_) {
        {
            std::lock_guard lock(lane->mu);
        }
        lane->cv.notify_all();
    }
    for (auto& lane : lanes_) {
        lane->reader.join();
        lane->writer.join();
    }
    // No I/O thread is left to report: the loads still counted were cancelled here.
    std::unique_lock lock(mu_);
    if (loads_started_ && !loads_reported_) {
        loads_report_.failed += static_cast<std::uint32_t>(loads_left_);
        loads_left_ = 0;
        report_loads(lock);
    }
}

std::size_t Pipeline::chunk_bytes(const MatrixSource& matrix, std::uint32_t page_bytes) const {
    if (verify_) {
        return matrix.bytes.size;  // checked whole; the constructor made sure it fits
    }
    const std::size_t unit = std::lcm<std::size_t>(page_bytes, io::AlignedBuffer::alignment);
    return std::max(unit, staging_bytes_ / unit * unit);
}

void Pipeline::pin() {
    if (cpus_.empty()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    std::string listed;
    for (int cpu : cpus_) {
        listed += (listed.empty() ? "" : ",") + std::to_string(cpu);
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
        }
    }
    // Linux keeps only the allowed CPUs of a mask, and refuses one with none of them.
    cpu_set_t got;
    CPU_ZERO(&got);
    const int set_error = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    const int get_error = pthread_getaffinity_np(pthread_self(), sizeof got, &got);
    if (set_error != 0 || get_error != 0 || !CPU_EQUAL(&set, &got)) {
        std::lock_guard lock(mu_);
        pin_errors_.push_back(
            "an I/O thread could not be pinned to cache.io_cpus " + listed +
            (set_error != 0 ? ": none of them is allowed; it runs unpinned" : ": some of them are not allowed"));
    }
}

std::vector<std::string> Pipeline::take_pin_errors() {
    std::lock_guard lock(mu_);
    return std::exchange(pin_errors_, {});
}

void Pipeline::push(std::shared_ptr<Job> job) {
    {
        std::lock_guard lock(mu_);
        queue_.push_back(std::move(job));
    }
    cv_.notify_one();
}

Pipeline::Cancel Pipeline::cancel(std::uint32_t id) {
    std::unique_lock lock(mu_);
    if (auto it = in_flight_.find(id); it != in_flight_.end()) {
        it->second->cancel.store(true);
        return Cancel::in_flight;
    }
    auto it = std::find_if(queue_.begin(), queue_.end(), [id](const auto& job) { return job->id == id; });
    if (it == queue_.end()) {
        return Cancel::unknown;
    }
    const bool load = (*it)->load;
    queue_.erase(it);
    if (load) {
        loads_progress(false, lock);
    }
    return Cancel::queued;
}

std::vector<Finished> Pipeline::take_finished() {
    std::lock_guard lock(mu_);
    return std::exchange(finished_, {});
}

void Pipeline::start_loads(
    std::size_t n, std::uint32_t already_failed, std::function<void(const InitialLoadReport&)> done) {
    std::unique_lock lock(mu_);
    loads_started_ = true;
    loads_left_ = n;
    loads_report_.failed = already_failed;
    loads_start_ = Clock::now();
    loads_done_ = std::move(done);
    if (n == 0) {
        report_loads(lock);
    }
}

void Pipeline::wait_loads() {
    std::unique_lock lock(mu_);
    loads_cv_.wait(lock, [this] { return stop_ || loads_reported_; });
}

// Called with lock held on mu_; releases it.
void Pipeline::loads_progress(bool done, std::unique_lock<std::mutex>& lock) {
    ++(done ? loads_report_.experts : loads_report_.failed);
    if (--loads_left_ == 0) {
        report_loads(lock);
    }
}

// Called with lock held on mu_; releases it. wait_loads() returns only after done has returned.
void Pipeline::report_loads(std::unique_lock<std::mutex>& lock) {
    loads_report_.ms = ms_between(loads_start_, Clock::now());
    const InitialLoadReport report = loads_report_;
    auto callback = std::move(loads_done_);
    lock.unlock();
    if (callback) {
        callback(report);
    }
    lock.lock();
    loads_reported_ = true;
    lock.unlock();
    loads_cv_.notify_all();
}

int Pipeline::acquire(Lane& lane) {
    std::unique_lock lock(lane.mu);
    lane.cv.wait(lock, [&] { return stop_ || !lane.free.empty(); });
    if (lane.free.empty()) {
        return -1;
    }
    const int buffer = lane.free.front();
    lane.free.pop_front();
    return buffer;
}

void Pipeline::release(Lane& lane, int buffer) {
    {
        std::lock_guard lock(lane.mu);
        lane.free.push_back(buffer);
    }
    lane.cv.notify_all();
}

void Pipeline::hand(Lane& lane, Item item) {
    {
        std::lock_guard lock(lane.mu);
        lane.items.push_back(std::move(item));
    }
    lane.cv.notify_all();
}

void Pipeline::read_loop(Lane& lane) {
    pin();
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_) {
                return;
            }
            job = std::move(queue_.front());
            queue_.pop_front();
            in_flight_.emplace(job->id, job);
        }
        job->first_read = Clock::now();
        auto status = placement::Result::Status::done;
        std::string cause;
        for (int m = 0; m < 3 && status == placement::Result::Status::done; ++m) {
            const MatrixSource& matrix = job->pack->matrices[m];
            const std::size_t chunk = chunk_bytes(matrix, table_.kinds[job->layer][m].page_bytes);
            for (std::uint64_t offset = 0; offset < matrix.bytes.size; offset += chunk) {
                // A chunk boundary: a cancelled Promotion stops here.
                if (job->cancel.load()) {
                    status = placement::Result::Status::cancelled;
                    break;
                }
                const int buffer = acquire(lane);
                if (buffer < 0) {
                    status = placement::Result::Status::cancelled;
                    break;
                }
                const std::size_t size = std::min<std::uint64_t>(chunk, matrix.bytes.size - offset);
                const auto start = Clock::now();
                std::span<const std::byte> bytes;
                try {
                    bytes = reader_.read(matrix.bytes.offset + offset, size, lane.buffers[buffer]);
                } catch (const std::exception& e) {
                    cause = std::string("read error in ") + matrix.name + ": " + e.what();
                }
                job->read_ms += ms_between(start, Clock::now());
                if (cause.empty() && bytes.size() != size) {
                    cause = "short read in " + matrix.name + ": " + std::to_string(bytes.size()) + " of " +
                            std::to_string(size) + " bytes at offset " + std::to_string(offset);
                }
                if (cause.empty() && verify_ &&
                    (bytes.size() != matrix.bytes.size || checksum(bytes) != matrix.checksum)) {
                    cause = "checksum mismatch in " + matrix.name;
                }
                if (!cause.empty()) {
                    release(lane, buffer);
                    status = placement::Result::Status::failed;
                    break;
                }
                hand(lane, Item{job, buffer, m, offset, bytes});
            }
        }
        hand(lane, Item{job, -1, 0, 0, {}, status, std::move(cause)});
    }
}

template <typename F>
bool Pipeline::gated(F&& f) {
    if (!gate_.enter()) {
        return false;
    }
    try {
        f();
    } catch (...) {
        gate_.leave();
        throw;
    }
    gate_.leave();
    return true;
}

void Pipeline::write_chunk(const Item& item) {
    Job& job = *item.job;
    if (job.failed || job.cancel.load()) {
        return;
    }
    try {
        if (!job.fenced) {
            if (!gated([&] { writer_.wait_free(job.layer, job.slot); })) {
                job.cancel.store(true);
                return;
            }
            job.fenced = true;
        }
        const std::size_t page = table_.kinds[job.layer][item.matrix].page_bytes;
        const std::size_t call = std::max(page, write_bytes_ / page * page);
        for (std::size_t pos = 0; pos < item.bytes.size(); pos += call) {
            const auto bytes = item.bytes.subspan(pos, std::min(call, item.bytes.size() - pos));
            const bool ran = gated([&] {
                if (!job.uploading) {
                    job.uploading = true;
                    job.upload_start = Clock::now();
                }
                writer_.write(job.layer, item.matrix, job.slot, item.offset + pos, bytes);
                job.upload_end = Clock::now();
            });
            if (!ran) {
                job.cancel.store(true);
                return;
            }
            job.written += bytes.size();
        }
    } catch (const std::exception& e) {
        job.failed = true;
        job.cause = std::string("write error in ") + job.pack->matrices[item.matrix].name + ": " + e.what();
    }
}

void Pipeline::write_loop(Lane& lane) {
    pin();
    for (;;) {
        Item item;
        {
            std::unique_lock lock(lane.mu);
            lane.cv.wait(lock, [&] { return stop_ || !lane.items.empty(); });
            if (stop_) {
                return;
            }
            item = std::move(lane.items.front());
            lane.items.pop_front();
        }
        if (item.buffer >= 0) {
            write_chunk(item);
            release(lane, item.buffer);
            continue;
        }
        Job& job = *item.job;
        auto status = item.status;
        std::string cause = std::move(item.cause);
        if (status == placement::Result::Status::done && job.failed) {
            status = placement::Result::Status::failed;
            cause = job.cause;
        }
        if (status == placement::Result::Status::done && job.cancel.load()) {
            status = placement::Result::Status::cancelled;
        }
        if (status == placement::Result::Status::done) {
            try {
                if (!gated([&] { writer_.ready(job.id); })) {
                    status = placement::Result::Status::cancelled;
                }
            } catch (const std::exception& e) {
                status = placement::Result::Status::failed;
                cause = std::string("E_ready: ") + e.what();
            }
        }
        finish(job, status, std::move(cause));
    }
}

void Pipeline::finish(Job& job, placement::Result::Status status, std::string cause) {
    const auto now = Clock::now();
    Finished finished{
        job.id,
        status,
        job.written,
        static_cast<float>(ms_between(job.applied, job.first_read)),
        static_cast<float>(job.read_ms),
        job.uploading ? static_cast<float>(ms_between(job.upload_start, job.upload_end)) : 0.0f,
        static_cast<float>(ms_between(job.applied, now)),
        std::move(cause)};
    std::unique_lock lock(mu_);
    in_flight_.erase(job.id);
    finished_.push_back(std::move(finished));
    if (job.load) {
        loads_progress(status == placement::Result::Status::done, lock);
    }
}

}  // namespace ttiom::cache::detail
