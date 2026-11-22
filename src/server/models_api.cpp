// SPDX-License-Identifier: Apache-2.0

#include "server/models_api.hpp"

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "server/generation.hpp"
#include "server/http_error.hpp"

namespace ttiom::server::models_api {

using nlohmann::ordered_json;

void add_routes(Router& router, const Config& config, std::int64_t created) {
    std::vector<std::string> ids{config.get_string("model.id")};
    for (std::string& a : config.get_strings("model.aliases")) {
        ids.push_back(std::move(a));
    }
    const auto model = [created](const std::string& id) {
        return ordered_json{{"id", id}, {"object", "model"}, {"created", created}, {"owned_by", "ttiom"}};
    };
    router.add("GET", "/v1/models", [ids, model](const Request&, Response& r) {
        ordered_json data = ordered_json::array();
        for (const std::string& id : ids) {
            data.push_back(model(id));
        }
        r.send(200, "application/json", ordered_json{{"object", "list"}, {"data", std::move(data)}}.dump());
    });
    router.add("GET", "/v1/models/{id*}", [ids, model](const Request& q, Response& r) {
        const std::string& id = q.params.at("id");
        for (const std::string& known : ids) {
            if (known == id) {
                r.send(200, "application/json", model(id).dump());
                return;
            }
        }
        const generation::ApiError e = generation::model_not_found(id);
        error_response(r, e.status, e.type, e.code, e.param, e.message);
    });
}

}  // namespace ttiom::server::models_api
