// SPDX-License-Identifier: Apache-2.0

// The sweep's emulated reader (docs/PERF.md § Placement sweep; what src/reader/ stands for, docs/architecture.md
// § 10.4): one server per drive, a read or part taking latency + bytes / rate, priorities demand > Promotion >
// prefetch (the fill's too). Demand reads go whole; Promotion and prefetch reads go in parts, each placed on the drive
// with the lowest expected completion and started only while no demand read is queued on it. A demand read waits
// for the part in service on its drive. Discrete-event, on the caller's clock in ms; pure, single-threaded.

#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "sweep.hpp"

namespace ttiom::placement::sweep {

class ReaderEmu {
public:
    static constexpr std::uint32_t kNoTag = 0xffff'ffff;

    explicit ReaderEmu(std::span<const DriveModel> drives);

    // A read at t (no earlier than the reader's time, else at it). cls demand: whole, at demand priority; promotion:
    // in parts of part_bytes at Promotion priority; prefetch, fill: likewise at prefetch priority. A tag (unique among
    // reads in flight) names it for ticket_of, cancel_tag and the fill.
    std::uint32_t submit(
        double t, std::uint64_t bytes, ByteClass cls, std::uint64_t part_bytes = 0, std::uint32_t tag = kNoTag);
    // The read's unstarted parts move to demand priority, on their drives.
    void raise(std::uint32_t ticket, double t);
    // Drops the read's unstarted parts below demand priority; it ends (cancelled) when its last part in service or
    // at demand priority ends, at t when none is left.
    void cancel(std::uint32_t ticket, double t);
    // When a read with every unstarted part at demand priority (a demand read, or raised) ends.
    double demand_end(std::uint32_t ticket) const;
    std::optional<std::uint32_t> ticket_of(std::uint32_t tag) const;  // a tagged read in flight

    // The startup fill from t: reads (tag, bytes) in order, at most window in flight, the next submitted when one ends.
    void start_fill(
        double t,
        std::span<const std::pair<std::uint32_t, std::uint64_t>> reads,
        std::size_t window,
        std::uint64_t part_bytes);
    // A demand read of tag: a fill read not yet submitted is submitted whole as a demand read; one in flight is
    // raised. Its ticket; none when tag names neither.
    std::optional<std::uint32_t> claim(std::uint32_t tag, double t);
    // cancel() of the tagged read in flight; a fill read not yet submitted is dropped, ending at t with 0 bytes.
    void cancel_tag(std::uint32_t tag, double t);

    // Runs to t, then the reads that ended at or before t and were not returned before, in end order.
    std::vector<ReadEnd> advance(double t);
    void run(double t) { run_to(t); }  // to t, the ended reads kept for advance
    double now() const { return now_; }
    std::array<std::uint64_t, 3> queued() const { return queued_bytes_; }  // unstarted: demand, Promotion, prefetch
    std::array<std::uint64_t, 4> bytes() const { return class_bytes_; }    // completed parts' bytes, by ByteClass

private:
    enum class PartState : std::uint8_t { queued, running, done, dropped };
    struct Part {
        std::uint32_t read;
        std::uint64_t bytes;
        std::uint8_t prio, drive;
        PartState state = PartState::queued;
        double service = 0, end = 0;  // end: running or done; at demand priority, queued, its exact end
    };
    struct Read {
        std::uint32_t tag;
        ByteClass cls;
        double submit, start = -1;
        std::uint32_t first_part, n_parts, left, running = 0;
        std::uint64_t bytes = 0;
        std::uint32_t drives = 0;
        bool cancelled = false, ended = false, from_fill = false;
        double end = 0;
    };
    struct Drive {
        DriveModel m;
        std::int32_t running = -1;
        std::array<std::deque<std::uint32_t>, 3> q;
        std::array<double, 3> queued_ms{};
    };

    double service(const Drive& d, std::uint64_t bytes) const;
    double busy_until(const Drive& d) const;
    void place(std::uint32_t part);
    void start_next(std::uint32_t d, double t);
    void run_to(double t);
    void end_read(std::uint32_t r, double t);
    void feed(double t);
    std::uint32_t submit_now(std::uint64_t bytes, ByteClass cls, std::uint64_t part_bytes, std::uint32_t tag);

    std::vector<Drive> drives_;
    std::vector<Part> parts_;
    std::vector<Read> reads_;
    std::vector<ReadEnd> ended_;
    std::unordered_map<std::uint32_t, std::uint32_t> by_tag_;
    std::array<std::uint64_t, 3> queued_bytes_{};
    std::array<std::uint64_t, 4> class_bytes_{};
    double now_ = 0;
    struct FillItem {
        std::uint32_t tag;
        std::uint64_t bytes;
        bool gone = false;
    };
    std::vector<FillItem> fill_;
    std::unordered_map<std::uint32_t, std::size_t> fill_at_;
    std::size_t fill_next_ = 0, fill_window_ = 0, fill_inflight_ = 0;
    std::uint64_t fill_part_bytes_ = 0;
};

}  // namespace ttiom::placement::sweep
