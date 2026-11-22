// SPDX-License-Identifier: Apache-2.0

#pragma once

// A small SSE reader for the end-to-end tests: a de-chunked text/event-stream body into its comments and data
// payloads, in order, flagging what the target clients would choke on (empty data, a partial event, and event: lines
// unless the API sends them, as Responses does).

#include <string>
#include <string_view>
#include <vector>

namespace ttiom::test::server {

struct SseItem {
    bool comment = false;
    std::string text;   // the comment after ": ", or the data payload (lines joined with '\n')
    std::string event;  // the event: name, "" without one
};
struct Sse {
    std::vector<SseItem> items;
    std::string problem;  // "" when well-formed
    std::vector<std::string> data() const {
        std::vector<std::string> r;
        for (const auto& i : items) {
            if (!i.comment) {
                r.push_back(i.text);
            }
        }
        return r;
    }
    std::vector<std::string> comments() const {
        std::vector<std::string> r;
        for (const auto& i : items) {
            if (i.comment) {
                r.push_back(i.text);
            }
        }
        return r;
    }
};

inline Sse parse_sse(std::string_view body, bool events = false) {
    Sse out;
    std::string data, event;
    bool has_data = false;
    const auto problem = [&](std::string p) {
        if (out.problem.empty()) {
            out.problem = std::move(p);
        }
    };
    while (!body.empty()) {
        const std::size_t nl = body.find('\n');
        if (nl == std::string_view::npos) {
            problem("a line without its newline at the end: " + std::string(body));
            break;
        }
        const std::string_view line = body.substr(0, nl);
        body.remove_prefix(nl + 1);
        if (line.empty()) {
            if (has_data) {
                if (data.empty()) {
                    problem("an empty data: event");
                }
                out.items.push_back({false, data, event});
            }
            data.clear();
            event.clear();
            has_data = false;
        } else if (line.starts_with(": ")) {
            out.items.push_back({true, std::string(line.substr(2)), ""});
        } else if (events && line.starts_with("event: ")) {
            event = line.substr(7);
        } else if (line.starts_with("data: ")) {
            if (has_data) {
                data += '\n';
            }
            data += line.substr(6);
            has_data = true;
        } else {
            problem("an unexpected line: " + std::string(line));
        }
    }
    if (has_data) {
        problem("an event without its blank line");
    }
    return out;
}

}  // namespace ttiom::test::server
