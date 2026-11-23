// SPDX-License-Identifier: Apache-2.0

// The Promotion pipeline: the queue, CACHE's thread (it submits Promotion parts to the
// ExpertReader into a ring of 4 staging buffers and writes each part as it arrives), the write
// gate, the cancel flags and the finished list. One mutex guards the shared state; it is never
// held across a read or a writer call.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/cache/slot_writer.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/io.hpp"
#include "cache/expert_table.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom::cache::detail {

using Clock = std::chrono::steady_clock;

struct Job {
    std::uint32_t id;
    std::uint16_t layer;
    std::uint16_t slot;
    bool load;
    Clock::time_point applied;
    const ExpertSource* pack;
    // A HostCopy's bytes (pack->region): its parts are cut like read ones but skip the reader; empty: read.
    std::span<const std::byte> copy;
    std::atomic<bool> cancel{false};
    // CACHE's thread only.
    Clock::time_point first_submit{}, upload_start{}, upload_end{};
    double read_ms = 0;
    std::uint64_t written = 0;
    int matrix = 0;            // the next part to submit: its matrix and offset inside it
    std::uint64_t offset = 0;  // past the last matrix (matrix 3): every part submitted
    int outstanding = 0;       // parts submitted and not yet waited for
    bool fenced = false, uploading = false;
    bool stopped = false;  // cancelled or failed: no more parts submitted or written
    placement::Result::Status status = placement::Result::Status::done;
    std::string cause;
    // Of the current matrix's parts arrived so far; emplaced at a matrix's first part, with
    // cache.verify_checksums only.
    std::optional<ChecksumStream> hash;
};

struct Finished {
    std::uint32_t id;
    placement::Result::Status status;
    std::uint64_t bytes;  // written to the slot
    float queue_ms, read_ms, upload_ms, total_ms;
    std::string cause;  // why it failed
    bool from_host;     // uploaded from a HostCopy
};

// Dekker-style with seq_cst atomics: a writer marks itself busy, then checks open; close()
// clears open, then waits for busy to drop. So no call starts after close() returned.
class WriteGate {
public:
    bool enter();  // false once stopped
    void leave() { busy_.fetch_sub(1); }
    void close();
    void open();
    bool is_open() const { return open_.load(); }
    void stop();

private:
    std::atomic<bool> open_{true};
    std::atomic<bool> stopped_{false};
    std::atomic<int> busy_{0};
};

class Pipeline {
public:
    static constexpr int staging_buffers = 4;
    // The Promotion part: whole Coded Form pages and 4 KiB blocks, part_bytes floored to them.
    static std::uint64_t part_unit(std::uint64_t part_bytes);

    // Starts CACHE's thread.
    Pipeline(const ExpertCacheConfig&, SlotWriter&, ExpertReader&);
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    // Cancels everything and joins the thread; then runs start_loads' done if it has not run, the
    // loads still counted taken as failed.
    ~Pipeline();
    // The bytes of the staging buffers this pipeline allocated: ExpertCache::staging_bytes(config).
    std::uint64_t allocated_staging_bytes() const;

    void push(std::shared_ptr<Job>);
    enum class Cancel : std::uint8_t { queued, in_flight, unknown };
    // queued: removed from the queue (the caller reports it); in_flight: it stops at its next part boundary (a
    // copy's: at its next write call).
    Cancel cancel(std::uint32_t id);
    std::vector<Finished> take_finished();
    // Why CACHE's thread runs on other CPUs than reader.cpus, at most once.
    std::vector<std::string> take_pin_errors();

    // n loads follow (already_failed more were cancelled before); done runs when the last of
    // them has finished, at once when n is 0, or in the destructor if it has not run by then.
    void start_loads(std::size_t n, std::uint32_t already_failed, std::function<void(const InitialLoadReport&)> done);
    // Returns once done has returned.
    void wait_loads();

    WriteGate& gate() { return gate_; }

private:
    struct Part {
        std::shared_ptr<Job> job;
        int buffer;  // -1: a copy's part, no buffer and no ticket
        int matrix;
        std::uint64_t offset;     // inside the matrix
        std::uint64_t size;       // the matrix's bytes in it
        std::uint64_t read_size;  // size rounded up to 4 KiB
        Ticket ticket;
    };

    void run();
    // Submits parts while a buffer is free and a job has parts left, taking jobs from the queue.
    void top_up(std::shared_ptr<Job>& current);
    void submit_part(const std::shared_ptr<Job>&);
    void queue_copy(const std::shared_ptr<Job>&);
    void arrive(Part&);
    void stop(Job&, placement::Result::Status, std::string cause);
    void end_if_settled(Job&);
    void write_part(const Part&, std::span<const std::byte>);
    void finish(Job&, placement::Result::Status, std::string cause);
    void loads_progress(bool done, std::unique_lock<std::mutex>&);
    void report_loads(std::unique_lock<std::mutex>&);
    template <typename F>
    bool gated(F&& f);
    void pin();

    SlotWriter& writer_;
    ExpertReader& reader_;
    std::uint64_t unit_;
    std::size_t write_bytes_;
    bool verify_;
    std::vector<int> cpus_;
    std::function<void(bool)> upload_;

    // CACHE's thread only.
    std::vector<io::AlignedBuffer> buffers_;
    std::vector<int> free_;
    std::deque<Part> parts_;  // submitted, in submission order

    WriteGate gate_;
    std::mutex mu_;
    std::condition_variable cv_;        // the queue, stop
    std::condition_variable loads_cv_;  // loads_reported_
    std::atomic<bool> stop_{false};
    std::deque<std::shared_ptr<Job>> queue_;
    std::unordered_map<std::uint32_t, std::shared_ptr<Job>> in_flight_;
    std::vector<Finished> finished_;
    std::vector<std::string> pin_errors_;
    bool loads_started_ = false;
    std::size_t loads_left_ = 0;
    bool loads_reported_ = false;  // done has returned
    InitialLoadReport loads_report_{0, 0, 0};
    Clock::time_point loads_start_{};
    std::function<void(const InitialLoadReport&)> loads_done_;
    std::thread thread_;  // last: it starts after every member above
};

}  // namespace ttiom::cache::detail
