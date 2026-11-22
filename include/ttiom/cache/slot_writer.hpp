// SPDX-License-Identifier: Apache-2.0

// The Expert Cache's two seams (002-ENGINE/CACHE): SlotWriter between the Promotion
// pipeline and the device, ExpertReader between the pipeline and the Coded Pack file
// (by default READER's Reader, 005-SSD-STREAMING/HOST-TIER/PROMOTION-READS). ExpertCache's
// host constructor takes both, so its rules are tested without a device.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ttiom::reader {
class Reader;
}

namespace ttiom::cache {

// The device side of the Promotion protocol (docs/architecture.md § 5.3). wait_free, write
// and ready run on CACHE's thread, only while the write gate is open, one Promotion at a
// time; freed and made_hot run on the step thread inside commit(). An exception
// from wait_free, write or ready fails that Promotion.
class SlotWriter {
public:
    virtual ~SlotWriter() = default;
    // Before a Promotion's first write: CQ1 waits for the E_free of the slot's last
    // freed() (nothing if the slot was never freed).
    virtual void wait_free(std::uint16_t layer, std::uint16_t slot) = 0;
    // bytes go to the matrix's (0 gate, 1 up, 2 down) slot at offset, both in whole pages.
    virtual void write(
        std::uint16_t layer,
        int matrix,
        std::uint16_t slot,
        std::uint64_t offset,
        std::span<const std::byte> bytes) = 0;
    // After the Promotion's last write call returned: records its E_ready on CQ1.
    virtual void ready(std::uint32_t id) = 0;
    // The slot left the residency map: records its E_free on CQ0.
    virtual void freed(std::uint16_t layer, std::uint16_t slot) = 0;
    // The Promotion's expert entered the residency map: CQ0 waits for its E_ready.
    virtual void made_hot(std::uint32_t id) = 0;
    // A ready Promotion that never became Hot (freeze, destruction): forget its E_ready.
    virtual void dropped(std::uint32_t /*id*/) {}
    // The destructor's last call, after CACHE's thread stopped: every CQ1 write has landed.
    virtual void finish() {}
};

using Ticket = std::uint64_t;

struct PartRead {
    std::uint64_t bytes;  // fewer than dst's size: a short read; 0 after a cancel that dropped it
    double read_ms;       // the pread's time
};

// Asynchronous reads of the Coded Pack's file 0, one per Promotion part. Called on CACHE's
// thread only.
class ExpertReader {
public:
    virtual ~ExpertReader() = default;
    // Starts reading [offset, offset + dst.size()) into dst; offset, dst and its size 4 KiB-aligned.
    virtual Ticket submit(std::uint64_t offset, std::span<std::byte> dst) = 0;
    // Once per ticket: blocks until it settled. A read error throws.
    virtual PartRead wait(Ticket) = 0;
    // Drops the read if it has not started; wait() is still called for it.
    virtual void cancel(Ticket) = 0;
};

// A Promotion's source in RAM (005-SSD-STREAMING/HOST-TIER/PROMOTE-FROM-RAM): the pipeline writes these bytes
// instead of reading the Coded Pack. They stay valid and unchanged until that Promotion's Result is returned.
struct HostCopy {
    std::uint32_t id;                  // the Promotion's id in the same Decisions
    std::span<const std::byte> bytes;  // the expert's Coded Pack region as stored: gate, up, down, in its order
};

// The default: reads through the Reader at Promotion priority and byte class. The Reader outlives it.
std::unique_ptr<ExpertReader> make_reader_expert_reader(reader::Reader&);

}  // namespace ttiom::cache
