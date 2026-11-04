// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace ttiom::test::host {

// Global operator new is replaced in alloc_hook.cpp; it counts calls from any
// thread while counting is on.
void start_counting_allocations();
std::size_t stop_counting_allocations();  // the calls since start

}  // namespace ttiom::test::host
