// SPDX-License-Identifier: Apache-2.0

// The Expert Cache's single-threaded state on the step thread: the residency map, the free
// slots and the experts being promoted, per layer.

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ttiom::cache::detail {

class Residency {
public:
    Residency(std::span<const std::uint16_t> slots, int experts);

    int layers() const { return static_cast<int>(layers_.size()); }
    int experts() const { return experts_; }
    std::uint16_t slot_count(int layer) const { return static_cast<std::uint16_t>(layers_[layer].free.size()); }

    int slot(int layer, int expert) const { return layers_[layer].map[expert]; }
    std::span<const int> map(int layer) const { return layers_[layer].map; }
    bool hot(int layer, int expert) const { return slot(layer, expert) >= 0; }
    bool promoting(int layer, int expert) const { return layers_[layer].promoting[expert] != 0; }
    void set_promoting(int layer, int expert, bool on) { layers_[layer].promoting[expert] = on ? 1 : 0; }

    // The lowest free slot, taken; nullopt when none is free.
    std::optional<std::uint16_t> take_free(int layer);
    // Takes a given slot; throws std::logic_error when it is not free.
    void take(int layer, std::uint16_t slot);
    void release(int layer, std::uint16_t slot);

    // The map changes only here, called from commit().
    void make_hot(int layer, int expert, std::uint16_t slot);
    // The slot the expert held, now free; nullopt when it was not Hot.
    std::optional<std::uint16_t> evict(int layer, int expert);

private:
    struct Layer {
        std::vector<int> map;                 // expert -> slot or -1
        std::vector<std::uint8_t> promoting;  // expert -> 1 while a Promotion of it has no Result
        std::vector<std::uint8_t> free;       // slot -> 1 while free
    };
    int experts_;
    std::vector<Layer> layers_;
};

}  // namespace ttiom::cache::detail
