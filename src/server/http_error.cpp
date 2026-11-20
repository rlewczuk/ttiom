// SPDX-License-Identifier: Apache-2.0

#include "server/http_error.hpp"

#include <string>

namespace ttiom::server {

using nlohmann::ordered_json;

ordered_json error_object(
    std::string_view type, std::string_view code, std::optional<std::string_view> param, std::string_view message) {
    ordered_json e;
    e["message"] = message;
    e["type"] = type;
    e["param"] = param ? ordered_json(*param) : ordered_json(nullptr);
    e["code"] = code.empty() ? ordered_json(nullptr) : ordered_json(code);
    return {{"error", std::move(e)}};
}

void error_response(
    Response& response,
    int status,
    std::string_view type,
    std::string_view code,
    std::optional<std::string_view> param,
    std::string_view message,
    const Headers& extra) {
    response.access().error_code = code;
    const std::string body =
        error_object(type, code, param, message).dump(-1, ' ', false, ordered_json::error_handler_t::replace);
    response.send(status, "application/json", body, extra);
}

}  // namespace ttiom::server
