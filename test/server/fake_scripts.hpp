// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fake-engine script pieces shared by the server's tests: the --set of an inline script, and DeepSeek's DSML tool
// calls as the tokenizer splits them.

#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::test::server {

using nlohmann::json;

inline std::string script(const json& s) { return "fake.script=" + s.dump(); }

// The tokenizer's split of DeepSeek's DSML: plain `<`/`</`, the flagged ｜DSML｜, the plain tail.
inline const json DSML = {{"special", "｜DSML｜"}};
inline const json EOS = {{"special", "<｜end▁of▁sentence｜>"}};
inline json cat(std::initializer_list<json> parts) {
    json out = json::array();
    for (const json& x : parts) {
        for (const json& t : x) {
            out.push_back(t);
        }
    }
    return out;
}
inline json open_calls() { return json::array({"\n\n<", DSML, " calls>\n"}); }
inline json close_calls() { return json::array({"</", DSML, " calls>"}); }
// One invoke with string="true" parameters in the given order (a name may repeat).
inline json call(const std::string& name, const std::vector<std::pair<std::string, std::string>>& params) {
    json out = json::array({"<", DSML, " invoke name=\"" + name + "\">\n"});
    for (const auto& [param, value] : params) {
        for (const json& t :
             {json("<"),
              DSML,
              json(" parameter name=\"" + param + "\" string=\"true\">"),
              json(value),
              json("</"),
              DSML,
              json(" parameter>\n")}) {
            out.push_back(t);
        }
    }
    for (const json& t : {json("</"), DSML, json(" invoke>\n")}) {
        out.push_back(t);
    }
    return out;
}
inline json call(const std::string& name, const std::string& param, const std::string& value) {
    return call(name, {{param, value}});
}

}  // namespace ttiom::test::server
