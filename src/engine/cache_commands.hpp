// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <variant>
#include <vector>

#include "ttiom/prompt_cache/ssd.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

// The answers of the Prompt Cache commands cache.stats, get, put and delete (docs/ENGINE-JSONL.md § Prompt Cache,
// Commands) from the store's index: no KV bytes read, no engine state but the store and the resident Sessions.
namespace ttiom::engine::detail {

// cache.stats's result while the Prompt Cache is off.
nlohmann::json off_stats_result();
// cache.stats's result: the store's Stats and its Entries, listed in byte order of their names; the device Tier's
// `device_sessions` KV sets beyond the running sessions; the SSD Tier's capacity and dirs from `ssd` while it is open.
nlohmann::json stats_result(
    const prompt_cache::Stats&,
    std::vector<prompt_cache::EntryInfo>,
    std::int32_t device_sessions,
    const std::optional<prompt_cache::SsdStats>& ssd = std::nullopt);
// cache.get's (and put's) result for one Entry, its Blocks of `block_tokens` merged into runs by fastest Tier.
nlohmann::json entry_result(
    const prompt_cache::EntryInfo&, std::optional<std::int32_t> resident, std::int32_t block_tokens);

class PromptCache;  // engine/prompt_cache.hpp

// One of the four commands against the Prompt Cache's store, `resident` from its Sessions (cache.check_render is not
// answered here): the result, or the final's error (unknown_entry).
std::variant<nlohmann::json, protocol::FinalError> answer_cache(const protocol::Request&, const PromptCache&);

}  // namespace ttiom::engine::detail
