// SPDX-License-Identifier: Apache-2.0

// The cases of test/chat/parser_oracle.py (test/data/chat/parser_cases.jsonl, expected from DeepSeek's
// parse_message_from_completion_text) through OutputParser, each completion cut into token streams as the engine
// could send it (003-SERVER/OUTPUT-PARSER spec § Tests).

#include <doctest/doctest.h>

#include <algorithm>
#include <map>
#include <cstdint>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "cases.hpp"
#include "chat/python_json.hpp"
#include "parser_stream.hpp"

namespace {

using namespace ttiom::test::chat;
using namespace ttiom::chat;
using Tok = ttiom::protocol::TokenEvent;

struct Segment {
    std::string text;
    bool flagged;
};

// The completion split on the special-token strings it can hold.
std::vector<Segment> segments(const std::string& text) {
    const std::vector<std::string> specials{EOS, THINK_END, DSML};
    std::vector<Segment> out;
    std::size_t i = 0, run = 0;
    while (i < text.size()) {
        bool hit = false;
        for (const auto& s : specials) {
            if (text.compare(i, s.size(), s) == 0) {
                if (i > run) {
                    out.push_back({text.substr(run, i - run), false});
                }
                out.push_back({s, true});
                i += s.size();
                run = i;
                hit = true;
                break;
            }
        }
        if (!hit) {
            ++i;
        }
    }
    if (run < text.size()) {
        out.push_back({text.substr(run), false});
    }
    return out;
}

std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        const std::size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

enum class Fuse : std::uint8_t {
    none,       // plain runs cut every n characters
    lt,         // and a `<` or `</` fused to the character before it (the `.</` tokens)
    into_flag,  // and also the last unit before a flagged token fused into its text (the engine's held-text release)
};

struct Stream {
    std::vector<Tok> tokens;
    std::vector<std::size_t> ends;  // each token's end offset in the completion
};

Stream cut(const std::vector<Segment>& segs, std::size_t n, Fuse fuse) {
    Stream st;
    std::size_t pos = 0;
    std::string carry;  // fused into the next flagged token
    for (std::size_t k = 0; k < segs.size(); ++k) {
        const auto& seg = segs[k];
        if (seg.flagged) {
            pos += seg.text.size();
            st.tokens.push_back(flag(carry + seg.text));
            st.ends.push_back(pos);
            carry.clear();
            continue;
        }
        std::vector<std::string> units;
        for (auto& c : utf8_chars(seg.text)) {
            const bool lt = c == "<" || (c == "/" && !units.empty() && units.back().back() == '<');
            if (fuse != Fuse::none && lt && !units.empty()) {
                units.back() += c;
            } else {
                units.push_back(c);
            }
        }
        if (fuse == Fuse::into_flag && k + 1 < segs.size() && !units.empty()) {
            carry = units.back();
            units.pop_back();
        }
        for (std::size_t i = 0; i < units.size(); i += n) {
            std::string t;
            for (std::size_t j = i; j < std::min(units.size(), i + n); ++j) {
                t += units[j];
            }
            pos += t.size();
            st.tokens.push_back(tok(t));
            st.ends.push_back(pos);
        }
        pos += carry.size();  // the carried unit ends with the flagged token
    }
    return st;
}

// A string="true" value in the completion: [begin, end) and its call and key.
struct Span {
    std::size_t begin, end;
    int call;
    std::string key;
};

std::vector<Span> spans(const std::string& text) {
    const std::string opener = "<" + DSML + " parameter name=\"";
    const std::string marker = "\" string=\"true\">";
    const std::string close = "</" + DSML + " parameter";
    const std::string invoke = "<" + DSML + " invoke name=\"";
    std::vector<Span> out;
    for (std::size_t p = text.find(opener); p != std::string::npos; p = text.find(opener, p + 1)) {
        const std::size_t k = p + opener.size();
        const std::size_t m = text.find("\" string=\"", k);
        if (text.compare(m, marker.size(), marker) != 0) {
            continue;
        }
        Span s{m + marker.size(), 0, -1, text.substr(k, m - k)};
        s.end = text.find(close, s.begin);
        for (std::size_t q = text.find(invoke); q != std::string::npos && q < p; q = text.find(invoke, q + 1)) {
            ++s.call;
        }
        out.push_back(s);
    }
    return out;
}

std::string quoted(const std::string& s) { return detail::to_json(ordered_json(s)); }
std::string escaped(const std::string& s) {
    const std::string q = quoted(s);
    return q.substr(1, q.size() - 2);
}

struct Collected {
    std::string content, reasoning;
    struct Call {
        std::string name, ns, args, done;
        bool complete = false, started = false, ended = false;
    };
    std::map<int, Call> calls;
};

void collect(Collected& c, const std::vector<OutputEvent>& events, std::size_t from) {
    for (std::size_t i = from; i < events.size(); ++i) {
        const auto& e = events[i];
        if (const auto* d = std::get_if<ContentDelta>(&e)) {
            CHECK_FALSE(d->text.empty());
            CHECK(d->text.find(EOS) == std::string::npos);
            c.content += d->text;
        } else if (const auto* r = std::get_if<ReasoningDelta>(&e)) {
            CHECK_FALSE(r->text.empty());
            c.reasoning += r->text;
        } else if (const auto* s = std::get_if<CallStart>(&e)) {
            CHECK(s->index == static_cast<int>(c.calls.size()));
            auto& call = c.calls[s->index];
            call.started = true;
            call.name = s->name;
            call.ns = s->ns;
        } else if (const auto* a = std::get_if<ArgsDelta>(&e)) {
            CHECK_FALSE(a->text.empty());
            auto& call = c.calls[a->index];
            CHECK((call.started && !call.ended));
            call.args += a->text;
        } else if (const auto* d2 = std::get_if<CallDone>(&e)) {
            auto& call = c.calls[d2->index];
            CHECK((call.started && !call.ended));
            call.ended = true;
            call.done = d2->arguments;
            call.complete = d2->complete;
        } else {
            FAIL_CHECK("unexpected warning " << std::get<Warning>(e).code);
        }
    }
}

void check_stream(
    const std::string& mode, const std::string& completion, const ordered_json& expected, const Stream& st) {
    ParserOptions o = mode == "thinking" ? thinking_mode() : chat_mode();
    OutputParser parser(o);
    std::vector<OutputEvent> events;
    Collected got;
    const auto value_spans = spans(completion);
    const auto& calls = expected.at("tool_calls");
    for (std::size_t t = 0; t < st.tokens.size(); ++t) {
        const std::size_t from = events.size();
        parser.push(st.tokens[t], events);
        collect(got, events, from);
        // After each token ending inside a string="true" value: its deltas so far are its escaped text, less at most
        // the held tail (`<` or `</`).
        const std::size_t p = st.ends[t];
        for (const auto& s : value_spans) {
            if (p < s.begin || p > s.end) {
                continue;
            }
            CAPTURE(s.key);
            CAPTURE(p - s.begin);
            const std::string full = calls.at(s.call).at("arguments").get<std::string>();
            const std::string head = quoted(s.key) + ": \"";
            const std::size_t at = full.find(head);
            REQUIRE(at != std::string::npos);
            const std::size_t before = at == 1 ? 0 : at - 2;  // without the "{" or ", "
            const std::string sep = full.substr(before, at - before);
            const std::string sent = got.calls.count(s.call) ? got.calls[s.call].args : "";
            REQUIRE(sent.size() >= before);
            CHECK(sent.substr(0, before) == full.substr(0, before));
            const std::string mine = sent.substr(before);
            const std::string value = completion.substr(s.begin, s.end - s.begin);
            const std::size_t len = p - s.begin;
            // Less at most the held tail: a trailing `<` or `</`.
            const std::string so_far = value.substr(0, len);
            const std::size_t held = so_far.ends_with("</") ? 2 : so_far.ends_with('<') ? 1 : 0;
            const auto sent_up_to = [&](std::size_t n) {
                std::string want = escaped(so_far.substr(0, n));
                if (want.empty() && mine.empty()) {
                    return true;
                }
                want.insert(0, head).insert(0, sep);
                return mine == want;
            };
            const bool ok = sent_up_to(len) || (held > 0 && sent_up_to(len - held));
            CHECK_MESSAGE(ok, "sent: " << mine);
        }
    }
    const std::size_t from = events.size();
    parser.finish(false, events);
    collect(got, events, from);
    CHECK(got.content == expected.at("content").get<std::string>());
    CHECK(got.reasoning == expected.at("reasoning").get<std::string>());
    REQUIRE(got.calls.size() == calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        CAPTURE(i);
        const auto& c = got.calls[static_cast<int>(i)];
        CHECK(c.name == calls[i].at("name").get<std::string>());
        CHECK(c.ns == calls[i].at("namespace").get<std::string>());
        CHECK(c.args == calls[i].at("arguments").get<std::string>());
        CHECK(c.done == c.args);
        CHECK(c.complete);
    }
    CHECK(parser.summary().complete_calls == static_cast<int>(calls.size()));
    CHECK_FALSE(parser.summary().malformed);
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("parser_oracle") {
    TEST_CASE("encoding.py's parse_message_from_completion_text cases, every cut") {
        std::istringstream in(read_file(TTIOM_SOURCE_DIR "/test/data/chat/parser_cases.jsonl"));
        int n = 0;
        for (std::string line; std::getline(in, line); ++n) {
            const auto j = ordered_json::parse(line);
            const std::string name = j.at("name").get<std::string>();
            CAPTURE(name);
            const std::string completion = j.at("completion").get<std::string>();
            const auto segs = segments(completion);
            for (const Fuse fuse : {Fuse::none, Fuse::lt, Fuse::into_flag}) {
                for (std::size_t cut_every = 1; cut_every <= 3; ++cut_every) {
                    CAPTURE(static_cast<int>(fuse));
                    CAPTURE(cut_every);
                    const Stream st = cut(segs, cut_every, fuse);
                    std::string joined;
                    for (const auto& t : st.tokens) {
                        joined += t.text;
                    }
                    REQUIRE(joined == completion);
                    check_stream(j.at("mode").get<std::string>(), completion, j.at("expected"), st);
                }
            }
        }
        CHECK(n >= 15);
    }
}
