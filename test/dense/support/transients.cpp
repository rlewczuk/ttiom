// SPDX-License-Identifier: Apache-2.0

#include "transients.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <format>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/trace_allocation_tracker.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/trace.hpp"

namespace ttiom::test::dense {

namespace {

using tt::tt_metal::BufferType;

const char* type_name(BufferType t) { return t == BufferType::DRAM ? "DRAM" : "L1"; }

}  // namespace

std::shared_ptr<AllocationLog> AllocationLog::install(ttnn::MeshDevice& device) {
    static const std::shared_ptr<AllocationLog> log = [&device] {
        auto l = std::make_shared<AllocationLog>(device);
        tt::tt_metal::GraphTracker::instance().push_processor(l);
        return l;
    }();
    check_bound_device(&log->device_, &device);
    return log;
}

void check_bound_device(const void* bound, const void* given) {
    if (given != bound) {
        throw std::logic_error(std::format(
            "AllocationLog::install: given device {}, but the log is bound to device {}; it records one device only",
            given,
            bound));
    }
}

void AllocationLog::mark_open_done() {
    const std::scoped_lock lock(mutex_);
    open_done_ = true;
}

std::vector<AllocationRecord> AllocationLog::records() const {
    const std::scoped_lock lock(mutex_);
    return records_;
}

void AllocationLog::track_allocate(const tt::tt_metal::Buffer* buffer) {
    std::optional<std::uint32_t> trace;
    if (const auto id = device_.mesh_command_queue(0).trace_id()) {
        trace = **id;
    }
    const std::scoped_lock lock(mutex_);
    records_.push_back(
        {.uid = buffer->unique_id(),
         .address = buffer->address(),
         .size_per_bank = buffer->aligned_size_per_bank(),
         .type = buffer->buffer_type(),
         .trace = trace,
         .after_open = open_done_,
         .alive = true,
         .seq = records_.size()});
}

void AllocationLog::track_deallocate(tt::tt_metal::Buffer* buffer) {
    const std::scoped_lock lock(mutex_);
    const auto it = std::find_if(records_.rbegin(), records_.rend(), [&](const AllocationRecord& r) {
        return r.alive && r.uid == buffer->unique_id();
    });
    if (it != records_.rend()) {
        it->alive = false;
    }
}

std::vector<Offender> buffers_in_transients(std::span<const AllocationRecord> records) {
    struct Range {
        std::uint64_t lo, hi;
        std::size_t end;  // seq of its last record
    };
    std::map<std::pair<std::uint32_t, BufferType>, Range> ranges;
    for (const AllocationRecord& r : records) {
        if (!r.trace || (r.type != BufferType::DRAM && r.type != BufferType::L1)) {
            continue;
        }
        const auto [it, added] = ranges.try_emplace(
            {*r.trace, r.type}, Range{.lo = r.address, .hi = r.address + r.size_per_bank, .end = r.seq});
        if (!added) {
            Range& g = it->second;
            g.lo = std::min(g.lo, r.address);
            g.hi = std::max(g.hi, r.address + r.size_per_bank);
            g.end = std::max(g.end, r.seq);
        }
    }
    std::vector<Offender> offenders;
    for (const auto& [key, g] : ranges) {
        for (const AllocationRecord& r : records) {
            if (r.alive && !r.trace && r.type == key.second && r.seq > g.end && r.address < g.hi &&
                g.lo < r.address + r.size_per_bank) {
                offenders.push_back({.buffer = r, .trace = key.first});
            }
        }
    }
    return offenders;
}

void expect_no_buffer_in_transients(
    ttnn::MeshDevice& device, const AllocationLog& log, std::span<const tt::tt_metal::distributed::MeshTraceId> ids) {
    namespace tracker = tt::tt_metal::distributed::trace_allocation_tracker;
    const auto offenders = buffers_in_transients(log.records());
    const auto order = ttiom::dense::segment_order();
    std::map<std::uint32_t, std::unordered_map<std::size_t, std::string>> contexts;  // by trace, under tracking
    for (const Offender& o : offenders) {
        const auto at = std::find_if(ids.begin(), ids.end(), [&](const auto& id) { return *id == o.trace; });
        const std::string segment =
            at == ids.end() ? std::format("trace {}", o.trace) : ttiom::dense::name(order.at(at - ids.begin()));
        std::string context;
        if (tt::tt_metal::trace_allocation_tracking_enabled() && at != ids.end()) {
            auto [c, added] = contexts.try_emplace(o.trace);
            if (added) {
                c->second = tracker::get_unsafe_tracked_ids(&device, *at);
            }
            if (const auto found = c->second.find(o.buffer.uid); found != c->second.end()) {
                context = std::format(", context '{}'", found->second);
            }
        }
        std::clog << std::format(
            "transients: {} buffer uid {} at {:#x}, {} B per bank, lies in the transients of {}{}\n",
            type_name(o.buffer.type),
            o.buffer.uid,
            o.buffer.address,
            o.buffer.size_per_bank,
            segment,
            context);
    }
    CHECK_MESSAGE(offenders.empty(), offenders.size(), " buffers allocated after a capture lie in its transients");
}

}  // namespace ttiom::test::dense
