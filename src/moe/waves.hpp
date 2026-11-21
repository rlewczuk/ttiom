// SPDX-License-Identifier: Apache-2.0

// The waves of one layer's class (docs/architecture.md § 10.6 step 5.3, § 10.3 Reuse order): which slot the heads'
// first-wave experts free takes each later Offline Expert. Pure.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/hostcache/host_cache.hpp"

namespace ttiom::moe {

struct SlotExpert {
    HostSlot slot;
    int expert;
};

struct Wave {  // expert is read into slot once after, the slot's previous expert, is done with it
    HostSlot slot;
    int after, expert;
    bool operator==(const Wave&) const = default;
};

// first: one class's chain heads (its leased slots, or this layer's touched host picks) with their first-wave
// experts; rest: the class's other experts to read, ascending, each above every first expert; heat: the layer's heat
// copy, by expert. Wave k + 1's j-th expert of rest takes the j-th slot of wave k ordered coldest first by the heat of
// the expert it holds, ties to the lower id, so a partial last wave goes on the coldest. Appends one Wave per expert of
// rest to out, wave by wave; holders is scratch. Allocates nothing once out and holders have room.
void plan_waves(
    std::span<const SlotExpert> first,
    std::span<const int> rest,
    std::span<const float> heat,
    std::vector<SlotExpert>& holders,
    std::vector<Wave>& out);

}  // namespace ttiom::moe
