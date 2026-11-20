// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>

#include "server/response.hpp"

namespace ttiom::server {

// The OpenAI error object: {"error":{"message","type","param","code"}}, param and code null when absent ("").
nlohmann::ordered_json error_object(
    std::string_view type, std::string_view code, std::optional<std::string_view> param, std::string_view message);

// Sends error_object as application/json and sets access().error_code.
void error_response(
    Response& response,
    int status,
    std::string_view type,
    std::string_view code,
    std::optional<std::string_view> param,
    std::string_view message,
    const Headers& extra = {});

}  // namespace ttiom::server
