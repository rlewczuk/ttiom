// SPDX-License-Identifier: Apache-2.0

#include "cache/device_slot_writer.hpp"

#include <optional>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

namespace ttiom::cache::detail {

namespace {
constexpr int compute_queue = 0, promotion_queue = 1;
}  // namespace

DeviceSlotWriter::DeviceSlotWriter(
    ttnn::MeshDevice& device,
    std::vector<SlotTensors>& tensors,
    std::vector<std::array<std::uint64_t, 3>> matrix_bytes) :
    device_(device), tensors_(tensors), matrix_bytes_(std::move(matrix_bytes)) {}

void DeviceSlotWriter::wait_free(std::uint16_t layer, std::uint16_t slot) {
    std::optional<tt::tt_metal::distributed::MeshEvent> event;
    {
        std::lock_guard lock(mu_);
        if (auto it = free_.find({layer, slot}); it != free_.end()) {
            event = it->second;
        }
    }
    if (event) {
        device_.mesh_command_queue(promotion_queue).enqueue_wait_for_event(*event);
    }
}

void DeviceSlotWriter::write(
    std::uint16_t layer, int matrix, std::uint16_t slot, std::uint64_t offset, std::span<const std::byte> bytes) {
    SlotTensors& t = tensors_[layer];
    ttnn::Tensor& tensor = matrix == 0 ? t.gate : matrix == 1 ? t.up : t.down;
    const std::uint64_t start = std::uint64_t{slot} * matrix_bytes_[layer][matrix] + offset;
    ttnn::copy_to_device(
        device_.mesh_command_queue(promotion_queue),
        bytes.data(),
        tensor,
        tt::tt_metal::BufferRegion(start, bytes.size()));
}

void DeviceSlotWriter::ready(std::uint32_t id) {
    auto event = device_.mesh_command_queue(promotion_queue).enqueue_record_event();
    std::lock_guard lock(mu_);
    ready_.insert_or_assign(id, std::move(event));
}

void DeviceSlotWriter::freed(std::uint16_t layer, std::uint16_t slot) {
    auto event = device_.mesh_command_queue(compute_queue).enqueue_record_event();
    std::lock_guard lock(mu_);
    free_.insert_or_assign({layer, slot}, std::move(event));
}

void DeviceSlotWriter::made_hot(std::uint32_t id) {
    std::optional<tt::tt_metal::distributed::MeshEvent> event;
    {
        std::lock_guard lock(mu_);
        auto it = ready_.find(id);
        if (it == ready_.end()) {
            return;
        }
        event = std::move(it->second);
        ready_.erase(it);
    }
    device_.mesh_command_queue(compute_queue).enqueue_wait_for_event(*event);
}

void DeviceSlotWriter::dropped(std::uint32_t id) {
    std::lock_guard lock(mu_);
    ready_.erase(id);
}

void DeviceSlotWriter::finish() { tt::tt_metal::distributed::Finish(device_.mesh_command_queue(promotion_queue)); }

}  // namespace ttiom::cache::detail
