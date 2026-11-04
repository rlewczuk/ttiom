// SPDX-License-Identifier: Apache-2.0

#include "cache/residency.hpp"

#include <stdexcept>
#include <string>

namespace ttiom::cache::detail {

Residency::Residency(std::span<const std::uint16_t> slots, int experts) : experts_(experts) {
    layers_.reserve(slots.size());
    for (std::uint16_t count : slots) {
        layers_.push_back(
            {std::vector<int>(experts, -1),
             std::vector<std::uint8_t>(experts, 0),
             std::vector<std::uint8_t>(count, 1)});
    }
}

std::optional<std::uint16_t> Residency::take_free(int layer) {
    std::vector<std::uint8_t>& free = layers_[layer].free;
    for (std::size_t s = 0; s < free.size(); ++s) {
        if (free[s] != 0) {
            free[s] = 0;
            return static_cast<std::uint16_t>(s);
        }
    }
    return std::nullopt;
}

void Residency::take(int layer, std::uint16_t slot) {
    std::vector<std::uint8_t>& free = layers_[layer].free;
    if (slot >= free.size() || free[slot] == 0) {
        throw std::logic_error("layer " + std::to_string(layer) + " slot " + std::to_string(slot) + " is not free");
    }
    free[slot] = 0;
}

void Residency::release(int layer, std::uint16_t slot) { layers_[layer].free[slot] = 1; }

void Residency::make_hot(int layer, int expert, std::uint16_t slot) { layers_[layer].map[expert] = slot; }

std::optional<std::uint16_t> Residency::evict(int layer, int expert) {
    int& slot = layers_[layer].map[expert];
    if (slot < 0) {
        return std::nullopt;
    }
    const auto freed = static_cast<std::uint16_t>(slot);
    slot = -1;
    release(layer, freed);
    return freed;
}

}  // namespace ttiom::cache::detail
