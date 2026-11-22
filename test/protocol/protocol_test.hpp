// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// Helpers shared by the protocol tests: reading the contract, docs/ENGINE-JSONL.md, at test time.
namespace ttiom::protocol::test {

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(f.good(), path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

inline std::string doc() { return read_file(TTIOM_SOURCE_DIR "/docs/ENGINE-JSONL.md"); }

inline std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        out.push_back(line);
    }
    return out;
}

// Every line of the doc's ``` blocks but ```gbnf ones (grammar examples, not protocol lines).
inline std::vector<std::string> fenced_lines() {
    std::vector<std::string> out;
    bool inside = false, grammar = false;
    for (const std::string& line : lines_of(doc())) {
        if (line.rfind("```", 0) == 0) {
            grammar = !inside && line == "```gbnf";
            inside = !inside;
        } else if (inside && !grammar && !line.empty()) {
            out.push_back(line);
        }
    }
    return out;
}

}  // namespace ttiom::protocol::test
