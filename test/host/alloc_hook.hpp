// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace ttiom::test::host {

// Every global operator new and delete, nothrow forms included, is replaced in
// alloc_hook.cpp (all of them, so that under ASan no libasan new meets our free);
// new counts calls from any thread while counting is on.
void start_counting_allocations();
std::size_t stop_counting_allocations();  // the calls since start
std::size_t allocated_bytes();            // the bytes those calls asked for

}  // namespace ttiom::test::host
