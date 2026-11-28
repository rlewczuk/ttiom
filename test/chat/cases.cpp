// SPDX-License-Identifier: Apache-2.0

#include "cases.hpp"

#include <doctest/doctest.h>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace ttiom::test::chat {
namespace {

using namespace ttiom::chat;

Role role_of(const std::string& r) {
    if (r == "system") {
        return Role::system;
    }
    if (r == "developer") {
        return Role::developer;
    }
    if (r == "user") {
        return Role::user;
    }
    if (r == "assistant") {
        return Role::assistant;
    }
    if (r == "tool") {
        return Role::tool;
    }
    if (r == "latest_reminder") {
        return Role::latest_reminder;
    }
    throw std::invalid_argument("unknown role " + r);
}

Task task_of(const std::string& t) {
    if (t == "action") {
        return Task::action;
    }
    if (t == "query") {
        return Task::query;
    }
    if (t == "authority") {
        return Task::authority;
    }
    if (t == "domain") {
        return Task::domain;
    }
    if (t == "title") {
        return Task::title;
    }
    if (t == "read_url") {
        return Task::read_url;
    }
    throw std::invalid_argument("unknown task " + t);
}

std::vector<Block> content_of(const ordered_json& c) {
    if (c.is_null()) {
        return {Block{}};
    }
    if (c.is_string()) {
        return {Block{Block::Kind::text, c.get<std::string>()}};
    }
    std::vector<Block> blocks;
    for (const auto& b : c) {
        const std::string type = b.value("type", "");
        if (type == "image" || type == "image_url") {
            blocks.push_back(Block{Block::Kind::image, {}});
        } else if (type == "text") {
            blocks.push_back(Block{Block::Kind::text, b.value("text", "")});
        } else {
            throw std::invalid_argument("unsupported block type " + type);
        }
    }
    return blocks;
}

std::string string_or_empty(const ordered_json& o, const char* key) {
    return o.contains(key) && o[key].is_string() ? o[key].get<std::string>() : "";
}

}  // namespace

Case load_case(const ordered_json& j) {
    Case c;
    const ordered_json& messages = j.is_array() ? j : j.at("messages");
    for (const auto& m : messages) {
        Message msg{role_of(m.at("role").get<std::string>())};
        msg.content = content_of(m.contains("content") ? m["content"] : ordered_json());
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            msg.reasoning = m["reasoning_content"].get<std::string>();
        }
        if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
            for (const auto& tc : m["tool_calls"]) {
                const ordered_json& f = tc.at("function");
                ToolCall call;
                call.id = string_or_empty(tc, "id");
                if (call.id.empty()) {
                    call.id = string_or_empty(f, "id");
                }
                call.name = f.at("name").get<std::string>();
                call.ns = string_or_empty(tc, "namespace");
                if (call.ns.empty()) {
                    call.ns = string_or_empty(f, "namespace");
                }
                const ordered_json& a = f.at("arguments");
                call.arguments = a.is_string() ? a.get<std::string>() : a.dump();
                msg.tool_calls.push_back(std::move(call));
            }
        }
        msg.tool_call_id = string_or_empty(m, "tool_call_id");
        if (m.contains("tools")) {
            msg.tools = m["tools"];
        }
        if (m.contains("response_format")) {
            msg.response_format = m["response_format"];
        }
        if (m.contains("task") && m["task"].is_string()) {
            msg.task = task_of(m["task"].get<std::string>());
        }
        c.messages.push_back(std::move(msg));
    }
    if (j.is_object()) {
        if (j.contains("tools")) {
            c.messages.at(0).tools = j["tools"];
        }
        if (j.value("thinking_mode", "chat") == "thinking") {
            c.mode = Mode::thinking;
        }
        if (j.contains("reasoning_effort") && !j["reasoning_effort"].is_null()) {
            const ordered_json& e = j["reasoning_effort"];
            if (e.is_number_integer()) {
                c.effort = e.get<int>();
            } else {
                const std::string name = e.get<std::string>();
                c.effort = name == "low" ? 50 : name == "high" ? 75 : name == "max" ? 100 : 0;
            }
        }
        c.drop_thinking = j.value("drop_thinking", true);
    }
    return c;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in, "cannot read " << path);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

protocol::Parts split(const std::string& text) {
    static const std::string_view specials[] = {
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜System｜>",
        "<｜latest_reminder｜>",
        "<think>",
        "</think>",
        "｜DSML｜",
        "<｜deepseek_image｜>",
        "<｜action｜>",
        "<｜query｜>",
        "<｜authority｜>",
        "<｜domain｜>",
        "<｜title｜>",
        "<｜read_url｜>",
    };
    protocol::Parts out;
    std::string run;
    std::size_t i = 0;
    while (i < text.size()) {
        std::string_view hit;
        for (const std::string_view s : specials) {
            if (std::string_view(text).substr(i).starts_with(s) && s.size() > hit.size()) {
                hit = s;
            }
        }
        if (hit.empty()) {
            run += text[i++];
            continue;
        }
        if (!run.empty()) {
            out.parts.emplace_back(std::move(run));
        }
        run.clear();
        out.parts.emplace_back(protocol::Special{std::string(hit)});
        i += hit.size();
    }
    if (!run.empty()) {
        out.parts.emplace_back(std::move(run));
    }
    return out;
}

protocol::Parts coalesced(protocol::Parts parts) {
    protocol::Parts out;
    for (protocol::Part& p : parts.parts) {
        if (auto* s = std::get_if<std::string>(&p)) {
            if (s->empty()) {
                continue;
            }
            if (!out.parts.empty()) {
                if (auto* last = std::get_if<std::string>(&out.parts.back())) {
                    *last += *s;
                    continue;
                }
            }
        }
        out.parts.push_back(std::move(p));
    }
    return out;
}

void check_case(const protocol::Parts& parts, const std::string& expected) {
    CHECK(protocol::joined(parts) == expected);
    CHECK(parts == split(expected));
}

}  // namespace ttiom::test::chat
