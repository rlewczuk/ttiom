// SPDX-License-Identifier: Apache-2.0

// ForeignOutput (002-ENGINE/ENGINE/DEVICE spec § Foreign output) on scratch pipes, never the test's own fds 1 and 2.

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "engine/foreign_output.hpp"
#include "support/strict.hpp"
#include "ttiom/protocol/event.hpp"

using nlohmann::json;
using ttiom::engine::ForeignOutput;
using ttiom::engine::write_diag_line;

namespace {

// A pipe whose write end plays the redirected stream; the read end is what the stream originally reached.
struct Pipe {
    int r = -1, w = -1;
    Pipe() {
        int fds[2];
        REQUIRE(pipe2(fds, O_CLOEXEC) == 0);
        r = fds[0];
        w = fds[1];
    }
    ~Pipe() {
        if (r >= 0) {
            ::close(r);
        }
        if (w >= 0) {
            ::close(w);
        }
    }
    Pipe(const Pipe&) = delete;
    Pipe& operator=(const Pipe&) = delete;
};

struct Collected {
    std::mutex mutex;
    std::vector<json> events;
    ForeignOutput::Sink sink() {
        return [this](const json& j) {
            const std::lock_guard lock(mutex);
            events.push_back(j);
        };
    }
};

void write_all(int fd, std::string_view s) {
    REQUIRE(::write(fd, s.data(), s.size()) == static_cast<ssize_t>(s.size()));
}

std::string read_some(int fd) {
    char buf[256];
    const ssize_t n = ::read(fd, buf, sizeof buf);
    return n > 0 ? std::string(buf, static_cast<std::size_t>(n)) : std::string();
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("ForeignOutput: lines on a redirected fd become diag fields, the last one without a newline") {
        Pipe out;
        Collected got;
        {
            ForeignOutput f({{out.w, "stdout"}}, got.sink());
            write_all(out.w, "one\ntwo");
            f.drain();
            CHECK(got.events.size() == 2);
            f.drain();  // idempotent
        }
        REQUIRE(got.events.size() == 2);
        CHECK(got.events[0] == json{{"source", "stdout"}, {"text", "one"}});
        CHECK(got.events[1] == json{{"source", "stdout"}, {"text", "two"}});
    }

    TEST_CASE("ForeignOutput: protocol_fd reaches the original target, and drain restores the fd") {
        Pipe out, err;
        Collected got;
        ForeignOutput f({{out.w, "stdout"}, {err.w, "stderr"}}, got.sink());
        write_all(f.protocol_fd(0), "{\"type\":\"x\"}\n");
        CHECK(read_some(out.r) == "{\"type\":\"x\"}\n");
        write_all(err.w, "foreign\n");
        f.drain();
        REQUIRE(got.events.size() == 1);
        CHECK(got.events[0] == json{{"source", "stderr"}, {"text", "foreign"}});
        write_all(err.w, "after\n");  // restored: straight to the original target
        CHECK(read_some(err.r) == "after\n");
    }

    TEST_CASE("write_diag_line: the Engine-less foreign line is one protocol diag line, as the Engine writes it") {
        Pipe err;
        write_diag_line(err.w, {{"source", "stdout"}, {"text", "Closing user mode device drivers \xff"}}, 1.5);
        const std::string line = read_some(err.r);
        REQUIRE(!line.empty());
        CHECK(line.back() == '\n');
        CHECK(line.find('\n') == line.size() - 1);
        ttiom::test::engine::check_strict(line.substr(0, line.size() - 1), ttiom::protocol::Stream::err);
        const json j = json::parse(line);
        CHECK(
            j == json{
                     {"type", "diag"},
                     {"t", 1.5},
                     {"source", "stdout"},
                     {"text", "Closing user mode device drivers \xef\xbf\xbd"}});  // invalid UTF-8 replaced
        CHECK(line == ttiom::protocol::serialize(ttiom::protocol::DiagEvent{.t = 1.5, .body = j}));
    }
}
