// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ttiom/engine/codec.hpp"

// The dump files of a cache_break (006-CACHE/BREAK-LOG/BREAK-DUMPS; docs/ENGINE-JSONL.md § stderr, `dumps`): both
// prompts as marked full texts plus a bounded unified diff, written by one writer thread.
namespace ttiom::engine {

struct DumpMark {
    std::int64_t position = 0;  // a token position; the marker line ⟦<label> @<position>⟧ goes before that token
    std::string label;
};
struct DumpSide {
    std::vector<std::int32_t> ids;
    std::vector<DumpMark> marks;  // any order; ties keep their given order
};
struct DumpNames {
    std::string old_dump, new_dump, diff;  // paths: <dir>/<name>
};

// dump() from any thread. The destructor drains the queue and joins the writer; the Codec must outlive it.
class CacheDump {
public:
    static constexpr std::size_t max_pending = 16;
    static constexpr std::int64_t max_diff_lines = 10'000;  // differing lines (deleted + inserted) diffed exactly

    struct Options {
        std::string dir;  // "": off, no thread
        std::function<void(std::string_view code, std::string_view message)> warn;
        std::vector<int> cpus;  // the writer's, best effort
        std::function<std::chrono::system_clock::time_point()> now = std::chrono::system_clock::now;
    };
    CacheDump(Options, const Codec&);
    ~CacheDump();
    CacheDump(const CacheDump&) = delete;
    CacheDump& operator=(const CacheDump&) = delete;

    // Names the three files and queues the write (a full queue drops it with cache_dump_dropped, still naming the
    // files); nullopt without a dir.
    std::optional<DumpNames> dump(DumpSide old_side, DumpSide new_side, std::string_view entry, std::string_view tag);

private:
    struct Job {
        DumpSide old_side, new_side;
        DumpNames paths;
        std::string old_name, new_name;  // base names, for the diff's headers
    };
    void write_loop();
    void write(Job&);
    void warn(std::string_view code, std::string_view message) const;

    const Options options_;
    const Codec& codec_;
    std::mutex mutex_;  // guards the members down to the thread
    std::condition_variable cv_;
    std::deque<Job> queue_;
    std::unordered_map<std::string, int> used_;  // base names given out, with their count
    bool stopping_ = false;
    std::thread writer_;
};

}  // namespace ttiom::engine
