// SPDX-License-Identifier: Apache-2.0

#pragma once

// The keys Open Responses' compliance suite requires, typed from its zod schemas
// (ttiom.ref/openresponses/src/generated/kubb/zod/*.ts; the custom tool call and custom tool from OpenAI's reference,
// research/dl-api-refs/), not read back from the renderer.

#include <set>
#include <string>

namespace ttiom::test::server {

using Keys = std::set<std::string>;

// responseResourceSchema.ts: 31 keys, every one required (nullable ones as null).
inline const Keys response_keys = {
    "id",
    "object",
    "created_at",
    "completed_at",
    "status",
    "incomplete_details",
    "model",
    "previous_response_id",
    "instructions",
    "output",
    "error",
    "tools",
    "tool_choice",
    "truncation",
    "parallel_tool_calls",
    "text",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "top_logprobs",
    "temperature",
    "reasoning",
    "usage",
    "max_output_tokens",
    "max_tool_calls",
    "store",
    "background",
    "service_tier",
    "metadata",
    "safety_identifier",
    "prompt_cache_key"};
inline const Keys reasoning_item_keys = {"type", "id", "summary"};                  // reasoningBodySchema
inline const Keys message_item_keys = {"type", "id", "status", "role", "content"};  // messageSchema
inline const Keys output_text_keys = {"type", "text", "annotations"};               // outputTextContentSchema
inline const Keys reasoning_text_keys = {"type", "text"};                           // reasoningTextContentSchema
inline const Keys function_call_keys = {"type", "id", "call_id", "name", "arguments", "status"};  // functionCallSchema
inline const Keys custom_tool_call_keys = {"type", "id", "call_id", "name", "input"};  // OpenAI's custom tool call
inline const Keys function_tool_keys = {"type", "name", "description", "parameters", "strict"};  // functionToolSchema
inline const Keys custom_tool_keys = {"type", "name", "description", "format"};                  // OpenAI's custom tool
inline const Keys usage_keys = {
    "input_tokens", "output_tokens", "total_tokens", "input_tokens_details", "output_tokens_details"};  // usageSchema

}  // namespace ttiom::test::server
