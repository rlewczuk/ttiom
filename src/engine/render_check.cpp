// SPDX-License-Identifier: Apache-2.0

#include "engine/render_check.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "engine/cache_break.hpp"

namespace ttiom::engine::detail {

using nlohmann::json;

RenderFacts compare_render(
    std::span<const std::int32_t> head,
    std::int64_t H,
    std::span<const std::int32_t> render,
    std::span<const std::int64_t> starts) {
    const auto old_side = head.subspan(static_cast<std::size_t>(H));
    const auto diff = std::mismatch(old_side.begin(), old_side.end(), render.begin(), render.end());
    const auto k = static_cast<std::int64_t>(diff.first - old_side.begin());
    RenderFacts f{.match = old_side.size() == render.size() && diff.first == old_side.end(), .D = H + k};
    if (starts.empty()) {
        return f;
    }
    const auto parts = static_cast<std::int64_t>(starts.size()) - 1;
    f.part = parts;
    for (std::int64_t i = 0; i < parts; ++i) {
        if (starts[static_cast<std::size_t>(i)] <= k && k < starts[static_cast<std::size_t>(i) + 1]) {
            f.part = i;
            f.part_start = starts[static_cast<std::size_t>(i)];
            break;
        }
    }
    return f;
}

json render_answer(
    std::string_view entry,
    std::span<const std::int32_t> head,
    std::int64_t H,
    std::span<const std::int32_t> render,
    const RenderFacts& f,
    std::string_view point_status,
    std::optional<std::int64_t> point,
    const std::optional<protocol::Dumps>& dumps,
    const Codec& codec) {
    const auto old_tokens = static_cast<std::int64_t>(head.size()) - H;
    const auto new_tokens = static_cast<std::int64_t>(render.size());
    json r{
        {"entry", entry},
        {"result", f.match ? "match" : "mismatch"},
        {"start", H},
        {"offset", nullptr},
        {"before", nullptr},
        {"old", {{"tokens", old_tokens}, {"after", nullptr}}},
        {"new", {{"tokens", new_tokens}, {"after", nullptr}, {"part", nullptr}, {"char_offset", nullptr}}},
        {"point", nullptr},
        {"point_status", nullptr}};
    if (f.match) {
        return r;
    }
    const std::int64_t D = f.D, k = D - H;
    const auto total = static_cast<std::int64_t>(head.size());
    r["offset"] = k;
    r["before"] = decode(codec, head, std::max<std::int64_t>(0, D - kExcerptBefore), D);
    r["old"]["after"] = decode(codec, head, D, std::min(D + kExcerptAfter, total));
    r["new"]["after"] = decode(codec, render, k, std::min(k + kExcerptAfter, new_tokens));
    if (f.part) {
        r["new"]["part"] = *f.part;
        r["new"]["char_offset"] = k < new_tokens ? code_points(decode(codec, render, f.part_start, k)) : 0;
    }
    r["point_status"] = point_status;
    if (point) {
        r["point"] = *point;
    }
    if (dumps) {
        r["dumps"] = {{"old", dumps->old_dump}, {"new", dumps->new_dump}, {"diff", dumps->diff}};
    }
    return r;
}

json stale_answer(std::string_view entry) { return {{"entry", entry}, {"result", "stale"}}; }

}  // namespace ttiom::engine::detail
