// SPDX-License-Identifier: Apache-2.0

#include "replay_check.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/buffers.hpp"
#include "dense/eager_mode.hpp"
#include "dense/kv_state.hpp"
#include "dense/testing.hpp"

namespace ttiom::test::dense {

namespace {

namespace testing = ttiom::dense::testing;

constexpr int kDecodeRows = 32;

struct Entry {
    std::string name;
    std::vector<std::byte> bytes;
    std::size_t element_bytes;  // 0: unknown (extra)
};
using Entries = std::vector<Entry>;

void add(Entries& out, std::string name, const ttnn::Tensor& t) {
    out.push_back({.name = std::move(name), .bytes = raw_bytes(t), .element_bytes = t.element_size()});
}

// What the check reads after step `i` of `steps`.
Entries read_after(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    std::size_t i,
    const std::function<Snapshot()>& extra) {
    Entries out;
    const ttiom::dense::Step& step = steps[i];
    if (step.tokens.size() <= kDecodeRows) {
        ttiom::dense::Buffers& b = testing::buffers(stack, kDecodeRows);
        for (const auto& [name, t] : {
                 std::pair<const char*, const ttnn::Tensor*>{"embed_rows", &b.embed_rows},
                 {"streams", &b.streams},
                 {"streams_mid", &b.streams_mid},
                 {"attn_in", &b.attn_in},
                 {"attn_out", &b.attn_out},
                 {"x", &b.x},
                 {"x_fp8", &b.x_fp8},
                 {"staging", &b.staging},
                 {"moe_out", &b.moe_out},
                 {"ffn_out", &b.ffn_out},
             }) {
            add(out, name, *t);
        }
        if (extra) {
            for (auto& [name, bytes] : extra()) {
                out.push_back({.name = "extra " + name, .bytes = std::move(bytes), .element_bytes = 0});
            }
        }
    }
    if (step.logits != ttiom::dense::Logits::None) {
        const auto logits = stack.logits();
        std::vector<std::byte> bytes(logits.size_bytes());
        std::memcpy(bytes.data(), logits.data(), bytes.size());
        out.push_back({.name = "logits", .bytes = std::move(bytes), .element_bytes = sizeof(float)});
    }
    if (i + 1 == steps.size()) {
        ttiom::dense::KvState& kv = testing::kv_state(stack);
        for (std::size_t g = 0; g < kv.kv_group.size(); ++g) {
            add(out, "kv_group " + std::to_string(g), kv.kv_group[g]);
        }
        for (const auto& [source, t] : kv.index_keys) {
            add(out, "index_keys " + std::to_string(source), t);
        }
        for (const auto& [source, t] : kv.index_key_tiles) {
            add(out, "index_key_tiles " + std::to_string(source), t);
        }
        for (const auto& [source, t] : kv.compressor_state) {
            add(out, "compressor_state " + std::to_string(source), t);
        }
    }
    return out;
}

std::vector<Entries> run_all(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    const std::function<Snapshot()>& extra,
    bool replay,
    const std::function<void(bool, std::size_t)>& after_step,
    const std::function<void(bool, std::size_t)>& before_step) {
    testing::set_replay(stack, replay);
    std::vector<Entries> out;
    out.reserve(steps.size());
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (before_step) {
            before_step(replay, i);
        }
        stack.run(steps[i]);
        if (after_step) {
            after_step(replay, i);
        }
        out.push_back(read_after(stack, steps, i, extra));
    }
    return out;
}

}  // namespace

std::vector<std::byte> raw_bytes(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

std::vector<ReplayMismatch> replay_mismatches(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    const std::function<Snapshot()>& extra,
    ttiom::dense::EagerMode* untraced,
    const std::function<void(bool, std::size_t)>& after_step,
    const std::function<void(bool, std::size_t)>& before_step) {
    REQUIRE(!steps.empty());
    REQUIRE(steps.front().start_pos == 0);
    std::vector<Entries> eager;
    std::vector<Entries> replayed;
    try {
        if (untraced != nullptr) {
            testing::set_eager(stack, untraced);
        }
        eager = run_all(stack, steps, extra, false, after_step, before_step);
        testing::set_eager(stack, nullptr);
        replayed = run_all(stack, steps, extra, true, after_step, before_step);
    } catch (...) {
        testing::set_eager(stack, nullptr);
        testing::set_replay(stack, true);
        throw;
    }
    REQUIRE(eager.size() == replayed.size());
    std::vector<ReplayMismatch> out;
    for (std::size_t i = 0; i < eager.size(); ++i) {
        REQUIRE(eager[i].size() == replayed[i].size());
        for (std::size_t j = 0; j < eager[i].size(); ++j) {
            const Entry& e = eager[i][j];
            const Entry& r = replayed[i][j];
            INFO(std::format("step {}, {}", i, e.name));
            REQUIRE(e.name == r.name);
            REQUIRE(e.bytes.size() == r.bytes.size());
            const auto diff = std::mismatch(e.bytes.begin(), e.bytes.end(), r.bytes.begin());
            if (diff.first == e.bytes.end()) {
                continue;
            }
            const auto byte = static_cast<std::size_t>(diff.first - e.bytes.begin());
            out.push_back(
                {.step = i,
                 .name = e.name,
                 .where = e.element_bytes == 0 ? std::format("byte {}", byte)
                                               : std::format("element {} (byte {})", byte / e.element_bytes, byte)});
        }
    }
    return out;
}

void expect_replay_equals_eager(
    ttiom::dense::LayerStack& stack,
    std::span<const ttiom::dense::Step> steps,
    const std::function<Snapshot()>& extra) {
    for (const ReplayMismatch& m : replay_mismatches(stack, steps, extra)) {
        INFO(std::format("step {}, {}", m.step, m.name));
        FAIL_CHECK("replayed differs from eager at " << m.where);
    }
}

}  // namespace ttiom::test::dense
