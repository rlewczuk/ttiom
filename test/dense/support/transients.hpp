// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_trace_id.hpp>
#include <ttnn/device.hpp>

namespace ttiom::test::dense {

// The transients check of docs/architecture.md § 4.3 item 5: a buffer allocated after a capture and still alive
// must not lie in the address range of that capture's transients, which every replay writes.

struct AllocationRecord {
    std::size_t uid;  // Buffer::unique_id()
    std::uint64_t address, size_per_bank;
    tt::tt_metal::BufferType type;
    std::optional<std::uint32_t> trace;  // the capture open on CQ0 at allocation
    bool after_open, alive;
    std::size_t seq;  // allocation order
};

// Every Buffer allocation, recorded by a background graph processor (is_capture_processor() is false, so
// GraphTracker::is_enabled() and graph_peak's captures are unaffected). tt-metal's processor stack is per thread:
// only allocations on the installing thread are seen, which is the thread that opens and runs the LayerStack.
class AllocationLog : public tt::tt_metal::IGraphProcessor {
public:
    // Pushes the log on GraphTracker once and never pops it (pop_processor pops the back, which may be another
    // capture's); before LayerStack::open. The first call binds the log to its device; a later call returns the same
    // log, and throws std::logic_error (check_bound_device) when given another device. The log reads the bound
    // device's CQ0 at every allocation, so it must see no allocation after that device closes: install it only in
    // a binary whose device stays open until its last allocation (device_fixture.hpp's device()).
    static std::shared_ptr<AllocationLog> install(ttnn::MeshDevice&);

    explicit AllocationLog(ttnn::MeshDevice& device) : device_(device) {}

    void mark_open_done();                          // later records are after_open
    std::vector<AllocationRecord> records() const;  // a copy

    bool is_capture_processor() const override { return false; }
    void track_allocate(const tt::tt_metal::Buffer*) override;
    void track_deallocate(tt::tt_metal::Buffer*) override;

private:
    ttnn::MeshDevice& device_;
    mutable std::mutex mutex_;
    std::vector<AllocationRecord> records_;
    bool open_done_ = false;
};

// install's check: std::logic_error naming both addresses unless `given` is `bound`.
void check_bound_device(const void* bound, const void* given);

struct Offender {
    AllocationRecord buffer;
    std::uint32_t trace;  // the capture whose transients it overlaps
};

// Per capture and buffer type (DRAM, L1), its transient range is [min address, max address + size per bank) over
// the records allocated while it was open, and its end the last of them. An offender is a record alive, allocated
// outside any capture after that end, that overlaps the range. One entry per (buffer, capture) pair.
std::vector<Offender> buffers_in_transients(std::span<const AllocationRecord>);

// CHECKs that buffers_in_transients(log.records()) is empty, printing each offender to std::clog with its segment
// (ids: the captures in segment_order()), address, size per bank, type and uid, and, under
// TT_METAL_TRACE_ALLOC_TRACKING=1, its allocation context from tt-metal's trace allocation tracker.
void expect_no_buffer_in_transients(
    ttnn::MeshDevice&, const AllocationLog&, std::span<const tt::tt_metal::distributed::MeshTraceId> ids);

}  // namespace ttiom::test::dense
