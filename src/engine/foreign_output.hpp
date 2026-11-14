// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

// Other code's text on the engine's streams (002-ENGINE/ENGINE/DEVICE spec § Foreign output): tt-metal's logger on
// stdout, DENSE's std::clog, POLICY's std::cerr. Each stream's fd is pointed at a pipe; a reader thread hands every
// line to the sink as {"source": <the stream's name>, "text": <the line, without its newline>}, which the engine
// writes as a diag event. The protocol itself goes to protocol_fd(i), a duplicate of the original fd.
namespace ttiom::engine {

class ForeignOutput {
public:
    struct Stream {
        int fd;
        std::string source;
    };
    using Sink = std::function<void(const nlohmann::json&)>;  // called on the reader thread

    // Throws std::system_error when a dup or pipe fails, with every fd as it was.
    ForeignOutput(std::vector<Stream>, Sink);
    ~ForeignOutput();  // drain()
    ForeignOutput(const ForeignOutput&) = delete;
    ForeignOutput& operator=(const ForeignOutput&) = delete;

    // The original target of stream i; open until the process exits (writers may outlive this object).
    int protocol_fd(std::size_t i) const { return streams_.at(i).saved; }

    // Flushes stdio and the iostreams, points each fd back at its original target, then hands over what is left in
    // the pipes, an unterminated last piece as a line, and joins the reader. Waits at most ~1 s for a pipe whose
    // write end another process still holds. Idempotent.
    void drain();

private:
    struct Pipe {
        int fd;
        std::string source;
        int saved = -1;
        int read = -1;
        std::string partial{};
    };
    void run();
    void take(Pipe&, const char* data, std::size_t n);
    void finish(Pipe&);

    std::vector<Pipe> streams_;
    Sink sink_;
    int wake_[2] = {-1, -1};
    std::mutex mutex_;
    std::condition_variable done_cv_;
    bool done_ = false;
    bool drained_ = false;
    std::thread reader_;
};

// A foreign line written without an Engine (tt-metal's text from static destructors, after the Engine is gone):
// fields plus "type": "diag" and "t", as one protocol line on fd. Best effort: EINTR is retried, any other
// failure drops the rest.
void write_diag_line(int fd, nlohmann::json fields, double t);

}  // namespace ttiom::engine
