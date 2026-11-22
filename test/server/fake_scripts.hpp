// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fake-engine script pieces shared by the server's tests: the --set of an inline script, and DeepSeek's DSML tool
// calls as the tokenizer splits them.

#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>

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
inline json call(const std::string& name, const std::string& param, const std::string& value) {
    return json::array(
        {"<",
         DSML,
         " invoke name=\"" + name + "\">\n",
         "<",
         DSML,
         " parameter name=\"" + param + "\" string=\"true\">",
         value,
         "</",
         DSML,
         " parameter>\n",
         "</",
         DSML,
         " invoke>\n"});
}

}  // namespace ttiom::test::server
