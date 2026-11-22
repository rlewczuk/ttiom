// SPDX-License-Identifier: Apache-2.0

#include "driver.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>
#include <variant>

#include "ttiom/protocol/event.hpp"

namespace ttiom::test::conformance {

namespace p = ttiom::protocol;

double timeout_factor() {
    const char* f = std::getenv("TTIOM_TEST_TIMEOUT_FACTOR");  // NOLINT(concurrency-mt-unsafe): read only
    return f == nullptr ? 1.0 : std::max(1.0, std::atof(f));   // NOLINT(cert-err34-c): a bad value is the factor 1
}

Clock::duration bound(double seconds) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds * timeout_factor()));
}

double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

namespace {

std::vector<std::string> argv_of(const Engine& engine, const std::vector<std::string>& sets) {
    std::vector<std::string> argv = engine.argv;
    for (const std::string& s : sets) {
        argv.insert(argv.end(), {"--set", s});
    }
    return argv;
}

json parse_json(const std::string& text) {
    json j = json::parse(text, nullptr, false);
    return j.is_discarded() ? json() : j;
}

}  // namespace

Run::Run(const Engine& engine, const std::vector<std::string>& sets) :
    engine_(engine.name), p_(argv_of(engine, sets)) {}

bool Run::send(const p::Request& r) { return send_raw(p::serialize(r)); }

bool Run::send_raw(std::string_view bytes) {
    if (!p_.write(bytes)) {
        problem("stdin write failed");
        return false;
    }
    return true;
}

bool Run::wait(Stream stream, const Pred& pred, double secs, std::string_view what) {
    const auto l = p_.wait_line(
        stream,
        [&](const std::string& text) {
            const json j = parse_json(text);
            return j.is_object() && pred(j);
        },
        Clock::now() + bound(secs));
    if (!l) {
        problem(
            "no " + std::string(what) + " on " + (stream == Stream::out ? "stdout" : "stderr") + " within " +
            std::to_string(secs) + " s");
        return false;
    }
    return true;
}

Clock::time_point Run::mark(const std::string& name) { return at_[name] = Clock::now(); }

void Run::problem(const std::string& what) { problems_.push_back(engine_ + ": " + what); }

Outcome Run::finish(double secs) {
    Outcome o;
    o.f = p_.finish(Clock::now() + bound(secs));
    const auto check = [&](const std::vector<Subprocess::Line>& in, std::vector<Line>& lines, p::Stream stream) {
        for (const auto& l : in) {
            const auto parsed = p::parse_event(l.text, p::Mode::strict, stream);
            if (const auto* bad = std::get_if<p::BadLine>(&parsed)) {
                problem(
                    std::string(stream == p::Stream::out ? "stdout" : "stderr") + ": not a strict protocol line (" +
                    bad->message + "): " + l.text);
            }
            lines.push_back({.text = l.text, .j = parse_json(l.text), .at = l.at});
        }
    };
    check(o.f.out, o.out, p::Stream::out);
    check(o.f.err, o.err, p::Stream::err);
    if (o.f.killed) {
        problem("killed at the deadline of " + std::to_string(secs) + " s");
    }
    o.problems = std::move(problems_);
    o.at = std::move(at_);
    o.notes = std::move(notes_);
    return o;
}

// ---- patterns ----

Pred has(json fields) {
    return [fields = std::move(fields)](const json& j) {
        for (const auto& [k, v] : fields.items()) {
            if (!j.contains(k) || j.at(k) != v) {
                return false;
            }
        }
        return true;
    };
}

std::vector<const Line*> select(const std::vector<Line>& lines, const Pred& pred) {
    std::vector<const Line*> r;
    for (const Line& l : lines) {
        if (l.j.is_object() && pred(l.j)) {
            r.push_back(&l);
        }
    }
    return r;
}

std::ptrdiff_t first(const std::vector<Line>& lines, const Pred& pred) {
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].j.is_object() && pred(lines[i].j)) {
            return static_cast<std::ptrdiff_t>(i);
        }
    }
    return -1;
}

std::ptrdiff_t last(const std::vector<Line>& lines, const Pred& pred) {
    for (std::size_t i = lines.size(); i-- > 0;) {
        if (lines[i].j.is_object() && pred(lines[i].j)) {
            return static_cast<std::ptrdiff_t>(i);
        }
    }
    return -1;
}

std::size_t count(const std::vector<Line>& lines, const Pred& pred) { return select(lines, pred).size(); }

const Line* final_of(const std::vector<Line>& out, const std::string& id) {
    const auto finals = select(out, has({{"type", "final"}, {"id", id}}));
    return finals.size() == 1 ? finals[0] : nullptr;
}

std::vector<const Line*> tokens_of(const std::vector<Line>& out, const std::string& id) {
    return select(out, has({{"type", "token"}, {"id", id}}));
}

std::string text_of(const std::vector<Line>& out, const std::string& id) {
    std::string s;
    for (const Line* l : tokens_of(out, id)) {
        s += l->j.value("text", "");
    }
    return s;
}

}  // namespace ttiom::test::conformance
