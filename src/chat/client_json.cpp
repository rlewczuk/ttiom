// SPDX-License-Identifier: Apache-2.0

#include "ttiom/chat/client_json.hpp"

namespace ttiom::chat {

namespace {

struct TooDeep {};  // not a json::exception, so it leaves parse even with allow_exceptions = false

}  // namespace

ParsedJson parse_json(std::string_view text) {
    using json = nlohmann::ordered_json;
    try {
        return {
            json::parse(
                text,
                [](int depth, json::parse_event_t event, json&) {
                    if (depth >= max_json_depth &&
                        (event == json::parse_event_t::object_start || event == json::parse_event_t::array_start)) {
                        throw TooDeep{};
                    }
                    return true;
                },
                false),
            false};
    } catch (const TooDeep&) {
        return {json(json::value_t::discarded), true};
    }
}

}  // namespace ttiom::chat
