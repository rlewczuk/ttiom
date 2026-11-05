// SPDX-License-Identifier: Apache-2.0
//
// The shared state of dense_blocks and the dense_<part>_full binaries (BLOCKS-ENTRY spec § Interfaces): one
// LayerStack per binary, opened on the first blocks() with the Padding hooks over the golden hooks and the s2 and c1
// sets. Every case starts with a BlocksCase, which hands the stack back in its default state; no case closes or
// reopens the stack.

#pragma once

#include <span>
#include <vector>

#include "golden.hpp"
#include "padding_hooks.hpp"
#include "ref_hooks.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

inline const std::vector<int> kBlocksLayers{0, 1, 2, 3, 20, 21, 24};        // dense_blocks' (round 1 Q2)
inline const std::vector<int> kFullLayers{0, 1, 2, 3, 14, 20, 21, 24, 39};  // dense-fast's: a _full binary's default

struct BlocksConfig {
    std::vector<int> layers = kBlocksLayers;  // weights uploaded; head.weight and norm.weight always
    ttiom::dense::Config config{4096, 2048};
};

// A _full binary's choice, from its main or a static initializer; before the first blocks(), else std::logic_error.
// Without it, a binary opens its default: kBlocksLayers in dense_blocks, kFullLayers in every binary of
// ttiom_dense_full_test.
void configure_blocks(BlocksConfig);

// Sets the binary's default (full_default.cpp's static initializer, which ttiom_dense_full_test links into every
// _full binary). A configure_blocks call wins, whatever the static-init order. Before the first blocks(), else
// std::logic_error.
void default_blocks(BlocksConfig);

struct Blocks {
    ttiom::dense::LayerStack& stack;
    CallLog& log;
    RefMoeHook& ref_moe;
    RefEngramHook& ref_engram;
    PaddingMoeHook& moe;  // the hooks open got
    PaddingEngramHook& engram;
    const Golden& s2;
    const Golden& c1;
    std::span<const int> layers;
};

// Opened on the first call, once per binary, printing its time; the log is empty after it. The binary exits 77
// before any case while $TTIOM_MODEL_DIR holds no manifest.json.
Blocks& blocks();

// Whether blocks() has opened the stack yet (BLOCKS: open's check that it runs first).
bool blocks_opened();

// RAII: construct at the top of every case. The destructor restores the stack's default state: set_eager(nullptr),
// set_replay(true), set_point_sink(nullptr), ref_moe.only_layers(std::nullopt), moe.clear(), engram.clear(), the log
// cleared, reset(). Cases call ref_moe.use and ref_engram.use for their set; the guard leaves the set as it is.
class BlocksCase {
public:
    BlocksCase();
    ~BlocksCase();
    BlocksCase(const BlocksCase&) = delete;
    BlocksCase& operator=(const BlocksCase&) = delete;
    Blocks& operator*() { return blocks_; }
    Blocks* operator->() { return &blocks_; }

private:
    Blocks& blocks_;
};

}  // namespace ttiom::test::dense
