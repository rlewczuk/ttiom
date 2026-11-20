// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace ttiom::test::host {

// Global operator new is replaced in alloc_hook.cpp; it counts calls from any
// thread while counting is on.
void start_counting_allocations();
std::size_t stop_counting_allocations();  // the calls since start
std::size_t allocated_bytes();            // the bytes those calls asked for

}  // namespace ttiom::test::host
