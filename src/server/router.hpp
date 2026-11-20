// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "server/request.hpp"
#include "server/response.hpp"

namespace ttiom::server {

using Handler = std::function<void(const Request&, Response&)>;

// Routes in the order added. Patterns: literal segments, {name} (one non-empty segment) and a last {name*} (the
// rest of the path, '/' included). Methods compare exactly, literals raw, captures percent-decoded (a bad
// escape is no match). No path normalization; the query is not routed.
class Router {
public:
    void add(std::string method, std::string pattern, Handler handler);

    // The handler for method and path, with params filled; nullptr when none.
    const Handler* match(
        std::string_view method, std::string_view path, std::map<std::string, std::string>& params) const;

private:
    struct Segment {
        std::string text;  // a literal, or the capture's name
        bool capture = false, rest = false;
    };
    struct Route {
        std::string method;
        std::vector<Segment> segments;
        Handler handler;
    };
    std::vector<Route> routes_;
};

}  // namespace ttiom::server
