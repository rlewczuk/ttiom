// SPDX-License-Identifier: Apache-2.0

// The Expert Cache's two seams (002-ENGINE/CACHE): SlotWriter between the Promotion
// pipeline and the device, ExpertReader between the pipeline and the Device Pack file.
// ExpertCache's host constructor takes both, so its rules are tested without a device.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "ttiom/loader/io.hpp"

namespace ttiom::cache {

// The device side of the Promotion protocol (docs/architecture.md § 5.3). wait_free, write
// and ready run on an I/O thread, only while the write gate is open, one Promotion at a
// time per lane; freed and made_hot run on the step thread inside commit(). An exception
// from wait_free, write or ready fails that Promotion.
class SlotWriter {
public:
    virtual ~SlotWriter() = default;
    // Before a Promotion's first write: CQ1 waits for the E_free of the slot's last
    // freed() (nothing if the slot was never freed).
    virtual void wait_free(std::uint16_t layer, std::uint16_t slot) = 0;
    // bytes go to the matrix's (0 gate, 1 up, 2 down) slot at offset, both in whole tiles.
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
    // The destructor's last call, after the I/O threads stopped: every CQ1 write has landed.
    virtual void finish() {}
};

// Reads a byte range of the Device Pack's file 0. Called from the I/O threads, concurrently.
class ExpertReader {
public:
    virtual ~ExpertReader() = default;
    // Reads [offset, offset + size) into buf (offset 4096-aligned, buf at least size bytes
    // rounded up to 4096) and returns the bytes read, inside buf; fewer than size is a short read.
    virtual std::span<const std::byte> read(std::uint64_t offset, std::size_t size, io::AlignedBuffer& buf) = 0;
};

}  // namespace ttiom::cache
