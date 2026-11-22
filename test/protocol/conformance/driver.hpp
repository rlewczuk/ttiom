// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "subprocess.hpp"
#include "ttiom/protocol/request.hpp"

// The conformance driver (003-SERVER/CONFORMANCE): one engine process, any argv prefix, driven through its pipes.
// Every line it writes is checked with the strict parse_event at finish(); a line that fails is a problem of the
// Outcome naming the engine, the stream and the line. Scenarios run on worker threads and only record: the doctest
// assertions run on the Outcome afterwards.
namespace ttiom::test::conformance {

using nlohmann::json;
using Clock = Subprocess::Clock;
using Stream = Subprocess::Stream;

struct Engine {
    std::string name;
    std::vector<std::string> argv;  // the prefix; a Run appends its --set keys
};

double timeout_factor();                // TTIOM_TEST_TIMEOUT_FACTOR, at least 1
Clock::duration bound(double seconds);  // seconds times the factor
double seconds(Clock::duration d);

struct Line {
    std::string text;
    json j;  // the parsed object, null when the line is not JSON
    Clock::time_point at;
};
using Pred = std::function<bool(const json&)>;

struct Outcome {
    Subprocess::Finished f;
    std::vector<Line> out, err;
    std::vector<std::string> problems;            // strict-parse failures and the scenario's own failures
    std::map<std::string, Clock::time_point> at;  // the scenario's instants (mark())
    json notes = json::object();                  // values the scenario derived (e.g. a stop string)
};

class Run {
public:
    Run(const Engine& engine, const std::vector<std::string>& sets);  // sets: "key=value", each after --set

    bool send(const ttiom::protocol::Request& r);  // serialize()'s line
    bool send_raw(std::string_view bytes);
    void close_stdin() { p_.close_stdin(); }
    void signal(int sig) { p_.signal(sig); }
    void hold_stdout() { p_.hold_stdout(); }  // stdout stays unread until finish()

    // Whether a line of `stream`, read so far or within bound(seconds), holds pred; false (and a problem naming
    // `what`) when none comes.
    bool wait(Stream stream, const Pred& pred, double seconds, std::string_view what);
    Clock::time_point mark(const std::string& name);  // now, kept as Outcome::at[name]
    void problem(const std::string& what);
    void note(const std::string& key, json value) { notes_[key] = std::move(value); }

    // Both pipes to EOF and the wait status, SIGKILL after bound(seconds); every line strictly checked.
    Outcome finish(double seconds);

private:
    std::string engine_;
    Subprocess p_;
    std::vector<std::string> problems_;
    std::map<std::string, Clock::time_point> at_;
    json notes_ = json::object();
};

// ---- patterns over parsed lines ----

// Every key of `fields` present in the line with an equal value.
Pred has(json fields);
std::vector<const Line*> select(const std::vector<Line>& lines, const Pred& pred);
std::ptrdiff_t first(const std::vector<Line>& lines, const Pred& pred);  // index, -1 when none
std::ptrdiff_t last(const std::vector<Line>& lines, const Pred& pred);
std::size_t count(const std::vector<Line>& lines, const Pred& pred);
// The one final of `id`, nullptr unless exactly one.
const Line* final_of(const std::vector<Line>& out, const std::string& id);
std::vector<const Line*> tokens_of(const std::vector<Line>& out, const std::string& id);
std::string text_of(const std::vector<Line>& out, const std::string& id);  // its token texts, concatenated

}  // namespace ttiom::test::conformance
