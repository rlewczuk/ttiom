// SPDX-License-Identifier: Apache-2.0

// Modelled on Strata's swap worker and ready list (ds4_model.cu L6774-6862) and ds4's
// O_DIRECT staging ring (ds4_cuda.cu L2265-2310, L2389-2430), one thread over an asynchronous
// reader (docs/architecture.md § 5.3 step 3).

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

std::uint64_t Pipeline::part_unit(std::uint64_t part_bytes) {
    const std::uint64_t unit = std::lcm<std::uint64_t>(CodedPack::page_bytes, io::AlignedBuffer::alignment);
    return std::max(unit, part_bytes / unit * unit);
}

Pipeline::Pipeline(const ExpertCacheConfig& config, SlotWriter& writer, ExpertReader& reader) :
    writer_(writer),
    reader_(reader),
    unit_(part_unit(config.part_bytes)),
    write_bytes_(config.write_bytes),
    verify_(config.verify_checksums),
    cpus_(config.cpus),
    upload_(config.upload) {
    for (int b = 0; b < staging_buffers; ++b) {
        buffers_.emplace_back(unit_);
        free_.push_back(b);
    }
    thread_ = std::thread([this] { run(); });
}

std::uint64_t Pipeline::allocated_staging_bytes() const {
    std::uint64_t total = 0;
    for (const io::AlignedBuffer& b : buffers_) {
        total += b.size();
    }
    return total;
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
    thread_.join();
    // No thread is left to report: the loads still counted were cancelled here.
    std::unique_lock lock(mu_);
    if (loads_started_ && !loads_reported_) {
        loads_report_.failed += static_cast<std::uint32_t>(loads_left_);
        loads_left_ = 0;
        report_loads(lock);
    }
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
            "CACHE's thread could not be pinned to reader.cpus " + listed +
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

void Pipeline::run() {
    pin();
    std::shared_ptr<Job> current;  // the job at the submission cursor
    for (;;) {
        if (stop_.load()) {
            // A pread in progress ends on its own; every buffer is waited for before it goes.
            for (const Part& p : parts_) {
                if (p.buffer >= 0) {
                    reader_.cancel(p.ticket);
                }
            }
            for (const Part& p : parts_) {
                if (p.buffer < 0) {
                    continue;
                }
                try {
                    reader_.wait(p.ticket);
                } catch (const std::exception&) {
                    // Stopping: its job reports nothing, so a failed read needs no cause.
                    continue;
                }
            }
            // No finish runs for the jobs in flight: their uploads end here.
            std::size_t uploading = 0;
            {
                std::lock_guard lock(mu_);
                for (const auto& [id, job] : in_flight_) {
                    uploading += job->uploading ? 1 : 0;
                }
            }
            for (std::size_t i = 0; i < uploading && upload_; ++i) {
                upload_(false);
            }
            return;
        }
        top_up(current);
        if (parts_.empty()) {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            continue;
        }
        Part part = std::move(parts_.front());
        parts_.pop_front();
        arrive(part);
        if (part.buffer >= 0) {
            free_.push_back(part.buffer);
        }
        end_if_settled(*part.job);
    }
}

void Pipeline::top_up(std::shared_ptr<Job>& current) {
    while (!free_.empty()) {
        if (current && (current->stopped || current->matrix == 3)) {
            current.reset();
        }
        if (!current) {
            std::lock_guard lock(mu_);
            if (stop_ || queue_.empty()) {
                return;
            }
            current = std::move(queue_.front());
            queue_.pop_front();
            in_flight_.emplace(current->id, current);
        }
        // A part boundary: a cancelled Promotion stops here.
        if (current->cancel.load()) {
            stop(*current, placement::Result::Status::cancelled, {});
            end_if_settled(*current);
            continue;
        }
        if (!current->copy.empty()) {
            queue_copy(current);
            continue;
        }
        submit_part(current);
    }
}

// All of a copy's parts at once, on submit_part's grid: no buffer, no read, so they cost nothing to queue.
void Pipeline::queue_copy(const std::shared_ptr<Job>& job) {
    job->first_submit = Clock::now();
    for (int m = 0; m < 3; ++m) {
        const std::uint64_t matrix_size = job->pack->matrices[m].bytes.size;
        for (std::uint64_t offset = 0; offset < matrix_size; offset += unit_) {
            const std::uint64_t size = std::min(unit_, matrix_size - offset);
            parts_.push_back(Part{job, -1, m, offset, size, size, 0});
            ++job->outstanding;
        }
    }
    job->matrix = 3;
    job->offset = 0;
}

void Pipeline::submit_part(const std::shared_ptr<Job>& job) {
    const MatrixSource& matrix = job->pack->matrices[job->matrix];
    const std::uint64_t size = std::min(unit_, matrix.bytes.size - job->offset);
    const std::uint64_t read_size = round_up(size, io::AlignedBuffer::alignment);
    const int buffer = free_.back();
    if (job->first_submit == Clock::time_point{}) {
        job->first_submit = Clock::now();
    }
    Ticket ticket = 0;
    try {
        ticket = reader_.submit(matrix.bytes.offset + job->offset, buffers_[buffer].span().first(read_size));
    } catch (const std::exception& e) {
        stop(*job, placement::Result::Status::failed, std::string("read error in ") + matrix.name + ": " + e.what());
        end_if_settled(*job);
        return;
    }
    free_.pop_back();
    parts_.push_back(Part{job, buffer, job->matrix, job->offset, size, read_size, ticket});
    ++job->outstanding;
    job->offset += size;
    if (job->offset == matrix.bytes.size) {
        ++job->matrix;
        job->offset = 0;
    }
}

// The front part: waits for its read, checks it, then writes it. A part boundary, before the wait (so a cancel
// drops the job's unstarted parts at once) and after it.
void Pipeline::arrive(Part& part) {
    Job& job = *part.job;
    const MatrixSource& matrix = job.pack->matrices[part.matrix];
    const bool copy = part.buffer < 0;
    if (!job.stopped && job.cancel.load()) {
        stop(job, placement::Result::Status::cancelled, {});
        // run() popped this part from parts_ before arrive(), so stop() did not cancel it.
        if (!copy) {
            reader_.cancel(part.ticket);
        }
    }
    PartRead read{copy ? part.read_size : 0, 0};
    std::string error;
    if (!copy) {
        try {
            read = reader_.wait(part.ticket);
        } catch (const std::exception& e) {
            error = std::string("read error in ") + matrix.name + ": " + e.what();
        }
    }
    --job.outstanding;
    job.read_ms += read.read_ms;
    if (job.stopped) {
        return;
    }
    if (job.cancel.load()) {
        stop(job, placement::Result::Status::cancelled, {});
        return;
    }
    if (error.empty() && read.bytes < part.read_size) {
        error = "short read in " + matrix.name + ": " + std::to_string(read.bytes) + " of " +
                std::to_string(part.read_size) + " bytes at offset " + std::to_string(part.offset);
    }
    const std::span<const std::byte> bytes =
        copy ? job.copy.subspan(matrix.bytes.offset - job.pack->region.offset + part.offset, part.size)
             : std::span<const std::byte>(buffers_[part.buffer].span().first(part.size));
    if (error.empty() && verify_) {
        if (part.offset == 0) {
            job.hash.emplace();
        }
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): emplaced at the matrix's part 0, which comes first
        auto& hash = *job.hash;
        hash.update(bytes);
        if (part.offset + part.size == matrix.bytes.size && hash.digest() != matrix.checksum) {
            error = "checksum mismatch in " + matrix.name;
        }
    }
    if (!error.empty()) {
        stop(job, placement::Result::Status::failed, std::move(error));
        return;
    }
    write_part(part, bytes);
}

// No more parts of the job are submitted or written; those submitted are cancelled, and still waited for.
void Pipeline::stop(Job& job, placement::Result::Status status, std::string cause) {
    job.stopped = true;
    job.status = status;
    job.cause = std::move(cause);
    for (const Part& p : parts_) {
        if (p.job.get() == &job && p.buffer >= 0) {
            reader_.cancel(p.ticket);
        }
    }
}

// A job with no part outstanding and nothing more to submit finishes: ready after its last write.
void Pipeline::end_if_settled(Job& job) {
    if (job.outstanding != 0 || (!job.stopped && job.matrix < 3)) {
        return;
    }
    auto status = job.status;
    std::string cause = std::move(job.cause);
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

void Pipeline::write_part(const Part& part, std::span<const std::byte> bytes) {
    Job& job = *part.job;
    const bool copy = !job.copy.empty();
    try {
        if (!job.fenced) {
            if (!gated([&] { writer_.wait_free(job.layer, job.slot); })) {
                stop(job, placement::Result::Status::cancelled, {});
                return;
            }
            job.fenced = true;
        }
        const std::size_t page = CodedPack::page_bytes;
        const std::size_t call = std::max(page, write_bytes_ / page * page);
        for (std::size_t pos = 0; pos < bytes.size(); pos += call) {
            const auto chunk = bytes.subspan(pos, std::min(call, bytes.size() - pos));
            // A copy's call boundary: with no reads to wait for, its parts take no time to arrive.
            if (copy && job.cancel.load()) {
                stop(job, placement::Result::Status::cancelled, {});
                return;
            }
            const bool ran = gated([&] {
                if (!job.uploading) {
                    job.uploading = true;
                    job.upload_start = Clock::now();
                    if (upload_) {
                        upload_(true);
                    }
                }
                writer_.write(job.layer, part.matrix, job.slot, part.offset + pos, chunk);
                job.upload_end = Clock::now();
            });
            if (!ran) {
                stop(job, placement::Result::Status::cancelled, {});
                return;
            }
            job.written += chunk.size();
        }
    } catch (const std::exception& e) {
        stop(
            job,
            placement::Result::Status::failed,
            std::string("write error in ") + job.pack->matrices[part.matrix].name + ": " + e.what());
    }
}

void Pipeline::finish(Job& job, placement::Result::Status status, std::string cause) {
    if (job.uploading && upload_) {
        upload_(false);
    }
    const auto now = Clock::now();
    if (job.first_submit == Clock::time_point{}) {
        job.first_submit = now;  // stopped before its first part
    }
    Finished finished{
        job.id,
        status,
        job.written,
        static_cast<float>(ms_between(job.applied, job.first_submit)),
        static_cast<float>(job.read_ms),
        job.uploading ? static_cast<float>(ms_between(job.upload_start, job.upload_end)) : 0.0f,
        static_cast<float>(ms_between(job.applied, now)),
        std::move(cause),
        !job.copy.empty()};
    std::unique_lock lock(mu_);
    in_flight_.erase(job.id);
    finished_.push_back(std::move(finished));
    if (job.load) {
        loads_progress(status == placement::Result::Status::done, lock);
    }
}

}  // namespace ttiom::cache::detail
