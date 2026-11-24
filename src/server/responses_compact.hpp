// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string_view>

#include "server/generation.hpp"
#include "server/log.hpp"
#include "server/router.hpp"
#include "server/wire_json.hpp"

// POST /v1/responses/compact (003-SERVER/COMPACT spec): the conversation plus a summarization prompt as one
// non-streaming Request; the 200 body's output is one compaction item holding the summary prefix and the summary.
namespace ttiom::server::responses {

inline constexpr std::string_view summarization_prompt =
    "You are compacting this conversation so that it can continue in a fresh context. Write a handoff summary for the "
    "assistant that will continue the work. Include: the user's goals and requests, with any exact wording that "
    "matters; the decisions made and the current state of the work; the important facts, file names, commands, values "
    "and constraints; what remains to be done, as clear next steps. Be concise and structured. Write only the summary.";
inline constexpr std::string_view summary_prefix =
    "Summary of the earlier conversation, written when its context was compacted:";

// Called by add_routes, sharing its response ids.
void add_compact_route(
    Router& router, generation::Generation& generation, Log& log, const std::shared_ptr<wire::Ids>& ids);

}  // namespace ttiom::server::responses
