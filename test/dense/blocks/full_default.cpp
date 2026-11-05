// SPDX-License-Identifier: Apache-2.0

// Linked into every binary of ttiom_dense_full_test: a _full binary's default is dense-fast's 9 layers (BLOCKS-ENTRY
// spec § Interfaces), and its own configure_blocks still wins.

#include "fixture.hpp"

namespace ttiom::test::dense {

namespace {

[[maybe_unused]] const bool full_default = [] {
    default_blocks(BlocksConfig{.layers = kFullLayers});
    return true;
}();

}  // namespace

}  // namespace ttiom::test::dense
