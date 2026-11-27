// SPDX-License-Identifier: Apache-2.0

// v1's Backend calls as wrappers on session 0 of the multi-session seam (002-ENGINE/BATCH/SCHEDULER).

#include "ttiom/engine/backend.hpp"

#include "engine/scheduler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace ttiom::engine {

std::size_t rows_bytes(const KvLayout& layout, std::int64_t first, std::int64_t end) {
    if (first < 0 || first > end) {
        throw std::invalid_argument(
            "rows_bytes: rows [" + std::to_string(first) + ", " + std::to_string(end) + ") are not a range");
    }
    std::size_t bytes = 0;
    for (const KvSource& k : layout.sources) {
        const auto rows = static_cast<std::size_t>(end / k.ratio - first / k.ratio);
        bytes += rows * (std::size_t{k.kv_row_bytes} + k.key_row_bytes);
    }
    return bytes;
}

std::size_t point_bytes(const KvLayout& layout, std::int64_t R) {
    if (R < 0) {
        throw std::invalid_argument("point_bytes: R " + std::to_string(R) + " below 0");
    }
    std::size_t bytes = static_cast<std::size_t>(layout.ring_layers) * static_cast<std::size_t>(layout.ring_positions) *
                        layout.ring_row_bytes;
    if (R % 2 != 0) {
        for (const KvSource& k : layout.sources) {
            bytes += k.ratio == 2 ? layout.state_bytes : 0;
        }
    }
    return bytes;
}

void Backend::read_rows(std::int32_t, std::int64_t, std::int64_t, std::span<std::byte>) {
    throw std::logic_error("read_rows: no KV I/O");
}

void Backend::write_rows(std::int32_t, std::int64_t, std::int64_t, std::span<const std::byte>) {
    throw std::logic_error("write_rows: no KV I/O");
}

void Backend::read_point(std::int32_t, std::int64_t, std::span<std::byte>) {
    throw std::logic_error("read_point: no KV I/O");
}

void Backend::restore(std::int32_t, std::int64_t, std::span<const std::int32_t>, std::span<const std::byte>) {
    throw std::logic_error("restore: no KV I/O");
}

bool Backend::prefill(std::span<const std::int32_t> ids, const Progress& progress) {
    if (ids.empty()) {
        throw std::invalid_argument("prefill: no ids");
    }
    const ModelInfo i = info();
    const auto n = static_cast<std::int64_t>(ids.size());
    if (position(0) + n > i.max_context) {
        throw std::invalid_argument(
            "prefill: position " + std::to_string(position(0)) + " + " + std::to_string(n) +
            " ids exceeds context_length " + std::to_string(i.max_context));
    }
    const auto chunk = static_cast<std::size_t>(i.chunk_tokens);
    for (std::size_t at = 0; at < ids.size(); at += chunk) {
        const std::size_t rows = std::min(chunk, ids.size() - at);
        const std::int64_t from = detail::full_from(
            n - static_cast<std::int64_t>(at), static_cast<std::int64_t>(rows), i.chunk_tokens, i.layer_skip_tail);
        prefill(0, ids.subspan(at, rows), static_cast<std::size_t>(from));
        if (progress && !progress()) {
            end_prompt(0, false, n);
            return false;
        }
    }
    end_prompt(0, true, n);
    return true;
}

void Backend::window(std::span<const std::int32_t> ids, std::span<float> logits) {
    if (ids.size() > 16) {
        throw std::invalid_argument("window: " + std::to_string(ids.size()) + " ids, more than 16");
    }
    const Part part{
        .session = 0, .kind = logits.empty() ? PartKind::decode : PartKind::score, .ids = ids, .logits = logits};
    window(std::span(&part, 1));
}

std::int32_t Backend::sample(const Sampling& s, std::uint64_t step) {
    const SampleRow row{.session = 0, .sampling = s, .step = step};
    std::int32_t id = 0;
    sample(std::span(&row, 1), std::span(&id, 1));
    return id;
}

}  // namespace ttiom::engine
