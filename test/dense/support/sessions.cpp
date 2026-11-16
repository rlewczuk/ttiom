// SPDX-License-Identifier: Apache-2.0

#include "sessions.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/hc.hpp"
#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/testing.hpp"

namespace ttiom::test::dense {

namespace {

using ttiom::dense::Logits;
using ttiom::dense::Mode;
namespace testing = ttiom::dense::testing;

const char* name(Mode m) {
    switch (m) {
        case Mode::Decode: return "Decode";
        case Mode::Score: return "Score";
        case Mode::Prefill: return "Prefill";
    }
    return "?";
}

std::string describe(const LogitRows& r) {
    return std::format(
        "step {}, S{} {} [{}, {})", r.step, r.part.session, name(r.part.mode), r.first, r.first + r.rows);
}

// The parts of a step entry whose rows logits() returns, in row order, with their (first position, rows).
struct Returned {
    const Part* part;
    std::int64_t first, rows;
};
std::vector<Returned> returned(const Plan::Entry& e) {
    std::vector<Returned> out;
    if (e.logits == Logits::Last) {
        const Part& p = e.parts.back();
        out.push_back({&p, p.first + p.rows - 1, 1});
    } else if (e.logits == Logits::All) {
        for (const Part& p : e.parts) {
            if (p.marked) {
                out.push_back({&p, p.first, p.rows});
            }
        }
    }
    return out;
}

std::vector<const Plan::Entry*> step_entries(const Plan& plan) {
    std::vector<const Plan::Entry*> out;
    const std::span<const Plan::Entry> entries = plan.entries();
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].reset) {
            out.push_back(entries.data() + i);
        }
    }
    return out;
}

// Rows [first, first + n) of a ROW_MAJOR tensor, raw.
std::vector<std::byte> rows_of(const ttnn::Tensor& t, std::int64_t first, std::int64_t n) {
    const std::size_t row = std::size_t{t.logical_shape()[-1]} * t.element_size();
    std::vector<std::byte> out(static_cast<std::size_t>(n) * row);
    if (n > 0) {
        ttnn::copy_to_host(
            t.device()->mesh_command_queue(0),
            t,
            out.data(),
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(first) * row, out.size()));
    }
    return out;
}

}  // namespace

Plan& Plan::step(std::vector<Part> parts, Logits logits) {
    if (parts.empty()) {
        throw std::invalid_argument("Plan::step: no parts");
    }
    Entry e{.parts = std::move(parts), .logits = logits};
    bool unmarked = false;
    for (const Part& p : e.parts) {
        unmarked = unmarked || !p.marked;
        for (int i = 0; i < p.rows; ++i) {
            e.tokens.push_back(tokens_(p.stream < 0 ? p.session : p.stream, p.first + i));
            e.sessions.push_back(p.session);
            e.positions.push_back(p.first + i);
            e.modes.push_back(p.mode);
        }
    }
    if (logits == Logits::All && unmarked) {
        for (const Part& p : e.parts) {
            e.logit_rows.insert(e.logit_rows.end(), static_cast<std::size_t>(p.rows), p.marked ? 1 : 0);
        }
    }
    entries_.push_back(std::move(e));
    return *this;
}

Plan& Plan::reset(int session) {
    entries_.push_back({.reset = session});
    return *this;
}

std::vector<ttiom::dense::Step> Plan::steps() const {
    std::vector<ttiom::dense::Step> out;
    for (const Entry* e : step_entries(*this)) {
        out.push_back(ttiom::dense::Step{
            .mode = e->modes.front(),
            .tokens = e->tokens,
            .start_pos = e->positions.front(),
            .logits = e->logits,
            .sessions = e->sessions,
            .positions = e->positions,
            .modes = e->modes,
            .logit_rows = e->logit_rows});
    }
    return out;
}

std::vector<int> Plan::resets_before(std::size_t step) const {
    std::vector<int> out;
    std::size_t at = 0;
    for (const Entry& e : entries_) {
        if (e.reset) {
            if (at == step) {
                out.push_back(*e.reset);
            }
        } else if (++at > step) {
            break;
        }
    }
    return out;
}

std::int64_t Plan::logit_rows_of(int session) const {
    std::int64_t n = 0;
    for (const Entry* e : step_entries(*this)) {
        for (const Returned& r : returned(*e)) {
            n += r.part->session == session ? r.rows : 0;
        }
    }
    return n;
}

Plan Plan::alone(int session, int slot) const {
    Plan out(tokens_);
    for (const Entry& e : entries_) {
        if (e.reset) {
            if (*e.reset == session) {
                out.reset(slot);
            }
            continue;
        }
        std::vector<Part> parts;
        for (Part p : e.parts) {
            if (p.session == session) {
                p.stream = p.stream < 0 ? session : p.stream;
                p.session = slot;
                parts.push_back(p);
            }
        }
        if (parts.empty()) {
            continue;
        }
        const bool marked = std::any_of(parts.begin(), parts.end(), [](const Part& p) { return p.marked; });
        Logits logits = e.logits;
        if (logits == Logits::All && !marked) {
            logits = Logits::None;
        }
        out.step(std::move(parts), logits);
    }
    return out;
}

std::int64_t Record::rows_of(int session) const {
    std::int64_t n = 0;
    if (const auto it = sessions.find(session); it != sessions.end()) {
        for (const LogitRows& r : it->second) {
            n += r.rows;
        }
    }
    return n;
}

void record_step(ttiom::dense::LayerStack& stack, const Plan& plan, std::size_t step, Record& record) {
    const Plan::Entry& e = *step_entries(plan).at(step);
    const std::vector<Returned> parts = returned(e);
    if (parts.empty()) {
        return;
    }
    std::int64_t rows = 0;
    for (const Returned& r : parts) {
        rows += r.rows;
    }
    REQUIRE(rows > 0);
    const std::span<const float> logits = stack.logits();
    REQUIRE(logits.size() % static_cast<std::size_t>(rows) == 0);
    const std::size_t vocab = logits.size() / static_cast<std::size_t>(rows);
    std::size_t at = 0;
    for (const Returned& r : parts) {
        LogitRows out{.step = step, .part = *r.part, .first = r.first, .rows = r.rows};
        out.bits.resize(static_cast<std::size_t>(r.rows) * vocab);
        std::memcpy(out.bits.data(), logits.data() + at, out.bits.size() * sizeof(float));
        at += out.bits.size();
        record.sessions[r.part->session].push_back(std::move(out));
    }
}

Record run(ttiom::dense::LayerStack& stack, const Plan& plan, const std::function<void(std::size_t)>& after) {
    Record record;
    const std::vector<ttiom::dense::Step> steps = plan.steps();
    std::size_t i = 0;
    for (const Plan::Entry& e : plan.entries()) {
        if (e.reset) {
            stack.reset(*e.reset);
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        stack.run(steps.at(i));
        if (e.logits != Logits::None) {
            stack.logits();
        }
        record.step_ms.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        record_step(stack, plan, i, record);
        if (after) {
            after(i);
        }
        ++i;
    }
    return record;
}

Snapshot session_state(ttiom::dense::LayerStack& stack, int slot, std::int64_t position) {
    using namespace ttiom::dense;  // NOLINT(google-build-using-namespace)
    tt::tt_metal::distributed::Finish(stack.device().mesh_command_queue(0));
    KvState& kv = testing::kv_state(stack);
    const LayerTable& table = testing::layer_table(stack);
    const std::int64_t ring = table.session_ring_slots();
    const std::int64_t window = std::min<std::int64_t>(position, kWindow);
    Snapshot out;
    for (int layer = 0; layer < table.num_layers(); ++layer) {
        const LayerInfo& info = table[layer];
        const ttnn::Tensor& group_kv = kv.kv_group.at(static_cast<std::size_t>(info.kv_group));
        {
            const std::vector<std::byte> all =
                rows_of(group_kv, info.ring_base + table.session_ring_offset(slot), ring);
            const std::size_t row = all.size() / static_cast<std::size_t>(ring);
            std::vector<std::byte> rows;
            for (std::int64_t q = position - window; q < position; ++q) {
                const auto* at = &all[static_cast<std::size_t>(q % ring) * row];
                rows.insert(rows.end(), at, at + row);
            }
            out.emplace_back(std::format("ring L{}", layer), std::move(rows));
        }
        if (!info.owns_kv) {
            continue;
        }
        const KvGroup& group = table.groups()[static_cast<std::size_t>(info.kv_group)];
        const std::int64_t n = (position + info.compress_ratio - 1) / info.compress_ratio;
        out.emplace_back(
            std::format("compressed L{}", layer), rows_of(group_kv, group.compressed_base + (slot * group.stride), n));
        const ttnn::Tensor& keys = kv.index_keys.at(layer);
        out.emplace_back(std::format("index_keys L{}", layer), rows_of(keys, slot * group.stride, n));
        // The region's tiles as a page view at the region's first page (8 pages per 64 rows), as a chunk reads them.
        const ttnn::Tensor view = hc::page_view(
            kv.index_key_tiles.at(layer),
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(group.stride + 32), 128}),
            static_cast<std::uint64_t>(slot * group.stride / 8));
        std::vector<std::byte> tile_rows =
            raw_bytes(ttnn::to_layout(ttnn::typecast(view, ttnn::DataType::BFLOAT16), ttnn::Layout::ROW_MAJOR));
        tile_rows.resize(static_cast<std::size_t>(n / 32 * 32) * 128 * 2);
        out.emplace_back(std::format("tile_copy L{}", layer), std::move(tile_rows));
        if (info.compress_ratio == 2) {
            out.emplace_back(
                std::format("compressor L{}", layer),
                rows_of(kv.compressor_state.at(layer), std::int64_t{2} * slot, 2));
        }
    }
    return out;
}

std::size_t bytes_of(const Snapshot& s) {
    std::size_t n = 0;
    for (const auto& [name, bytes] : s) {
        n += bytes.size();
    }
    return n;
}

void expect_equal(const Record& a, int session_a, const Record& b, int session_b) {
    static const std::vector<LogitRows> none;
    const auto rows = [](const Record& r, int s) -> const std::vector<LogitRows>& {
        const auto it = r.sessions.find(s);
        return it == r.sessions.end() ? none : it->second;
    };
    const std::vector<LogitRows>& x = rows(a, session_a);
    const std::vector<LogitRows>& y = rows(b, session_b);
    REQUIRE(x.size() == y.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        INFO(describe(x[i]) << " against " << describe(y[i]));
        REQUIRE(x[i].first == y[i].first);
        REQUIRE(x[i].rows == y[i].rows);
        REQUIRE(x[i].bits.size() == y[i].bits.size());
        const auto diff = std::mismatch(x[i].bits.begin(), x[i].bits.end(), y[i].bits.begin());
        if (diff.first != x[i].bits.end()) {
            const auto at = static_cast<std::size_t>(diff.first - x[i].bits.begin());
            const std::size_t vocab = x[i].bits.size() / static_cast<std::size_t>(x[i].rows);
            FAIL_CHECK("logits differ first at row " << at / vocab << ", element " << at % vocab);
        }
    }
}

void expect_equal(const Snapshot& a, const Snapshot& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        INFO(a[i].first);
        REQUIRE(a[i].first == b[i].first);
        REQUIRE(a[i].second.size() == b[i].second.size());
        const auto diff = std::mismatch(a[i].second.begin(), a[i].second.end(), b[i].second.begin());
        if (diff.first != a[i].second.end()) {
            FAIL_CHECK("state differs first at byte " << (diff.first - a[i].second.begin()));
        }
    }
}

}  // namespace ttiom::test::dense
