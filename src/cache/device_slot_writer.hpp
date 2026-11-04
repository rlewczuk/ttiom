// SPDX-License-Identifier: Apache-2.0

// The SlotWriter of the device constructor: CQ1 writes into the slot tensors and the
// device-only E_free and E_ready events of docs/architecture.md § 5.3.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/mesh_event.hpp>
#include <ttnn/device.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/cache/slot_writer.hpp"

namespace ttiom::cache::detail {

class DeviceSlotWriter final : public SlotWriter {
public:
    // matrix_bytes[l][m]: one slot's bytes of layer l's matrix m. tensors outlives the writer.
    DeviceSlotWriter(
        ttnn::MeshDevice&, std::vector<SlotTensors>& tensors, std::vector<std::array<std::uint64_t, 3>> matrix_bytes);

    void wait_free(std::uint16_t layer, std::uint16_t slot) override;
    void write(
        std::uint16_t layer,
        int matrix,
        std::uint16_t slot,
        std::uint64_t offset,
        std::span<const std::byte> bytes) override;
    void ready(std::uint32_t id) override;
    void freed(std::uint16_t layer, std::uint16_t slot) override;
    void made_hot(std::uint32_t id) override;
    void dropped(std::uint32_t id) override;
    void finish() override;

private:
    ttnn::MeshDevice& device_;
    std::vector<SlotTensors>& tensors_;
    std::vector<std::array<std::uint64_t, 3>> matrix_bytes_;
    std::mutex mu_;  // the step thread records E_free and takes E_ready; the I/O threads the reverse
    std::map<std::pair<std::uint16_t, std::uint16_t>, tt::tt_metal::distributed::MeshEvent> free_;
    std::unordered_map<std::uint32_t, tt::tt_metal::distributed::MeshEvent> ready_;
};

}  // namespace ttiom::cache::detail
