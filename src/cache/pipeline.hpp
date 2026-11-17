// SPDX-License-Identifier: Apache-2.0

// The Promotion pipeline: the queue, the I/O lanes (one reader and one writer thread each,
// with a staging ring between them), the write gate, the cancel flags and the finished
// list. One mutex guards the shared state; it is never held across a read or a writer call.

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
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/cache/slot_writer.hpp"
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
    std::atomic<bool> cancel{false};
    // The lane's threads only.
    Clock::time_point first_read{}, upload_start{}, upload_end{};
    double read_ms = 0;
    std::uint64_t written = 0;
    bool fenced = false, uploading = false, failed = false;
    std::string cause;
};

struct Finished {
    std::uint32_t id;
    placement::Result::Status status;
    std::uint64_t bytes;  // written to the slot
    float queue_ms, read_ms, upload_ms, total_ms;
    std::string cause;  // why it failed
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
    // Starts the lanes. Chunks and write calls are whole pages of the table's (layer, matrix).
    Pipeline(const ExpertTable&, const ExpertCacheConfig&, SlotWriter&, ExpertReader&);
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    // Cancels everything and joins the lanes; then runs start_loads' done if it has not run, the
    // loads still counted taken as failed.
    ~Pipeline();

    void push(std::shared_ptr<Job>);
    enum class Cancel : std::uint8_t { queued, in_flight, unknown };
    // queued: removed from the queue (the caller reports it); in_flight: it stops at its next chunk boundary.
    Cancel cancel(std::uint32_t id);
    std::vector<Finished> take_finished();
    // Why an I/O thread runs on other CPUs than cache.io_cpus, once per thread.
    std::vector<std::string> take_pin_errors();

    // n loads follow (already_failed more were cancelled before); done runs when the last of
    // them has finished, at once when n is 0, or in the destructor if it has not run by then.
    void start_loads(std::size_t n, std::uint32_t already_failed, std::function<void(const InitialLoadReport&)> done);
    // Returns once done has returned.
    void wait_loads();

    WriteGate& gate() { return gate_; }

private:
    struct Item {
        std::shared_ptr<Job> job;
        int buffer = -1;  // -1: the job's end
        int matrix = 0;
        std::uint64_t offset = 0;
        std::span<const std::byte> bytes;
        placement::Result::Status status = placement::Result::Status::done;  // at the end
        std::string cause{};
    };
    struct Lane {
        std::vector<io::AlignedBuffer> buffers;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> free;
        std::deque<Item> items;
        std::thread reader, writer;
    };

    void read_loop(Lane&);
    void write_loop(Lane&);
    int acquire(Lane&);
    void release(Lane&, int buffer);
    void hand(Lane&, Item);
    void write_chunk(const Item&);
    void finish(Job&, placement::Result::Status, std::string cause);
    void loads_progress(bool done, std::unique_lock<std::mutex>&);
    void report_loads(std::unique_lock<std::mutex>&);
    template <typename F>
    bool gated(F&& f);
    std::size_t chunk_bytes(const MatrixSource&, std::uint32_t page_bytes) const;
    void pin();

    const ExpertTable& table_;
    SlotWriter& writer_;
    ExpertReader& reader_;
    std::size_t staging_bytes_, write_bytes_;
    bool verify_;
    std::vector<int> cpus_;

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
    std::vector<std::unique_ptr<Lane>> lanes_;
};

}  // namespace ttiom::cache::detail
