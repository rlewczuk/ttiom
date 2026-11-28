// SPDX-License-Identifier: Apache-2.0

// The SSD Tier tests' support: a per-case temp directory under TMPDIR, a Store with RetentionPolicy, the Tier's
// config with the fake clock, a deferring ObjectReader, and file helpers.

#pragma once

#include <stdlib.h>  // mkdtemp
#include <sys/stat.h>

#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "support.hpp"
#include "ttiom/prompt_cache/retention.hpp"
#include "ttiom/prompt_cache/ssd.hpp"

namespace ttiom::prompt_cache::test {

namespace fs = std::filesystem;

// A per-case directory under TMPDIR, removed at the end of the case.
struct TempDir {
    fs::path path;
    TempDir() {
        std::string tmpl = (fs::temp_directory_path() / "ttiom-pcache-XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        path = tmpl;
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct Warnings {
    std::mutex mu;
    std::vector<std::pair<std::string, std::string>> list;
    std::function<void(std::string_view, std::string_view)> fn() {
        return [this](std::string_view code, std::string_view message) {
            const std::lock_guard lock(mu);
            list.emplace_back(std::string(code), std::string(message));
        };
    }
    int count(std::string_view code) {
        const std::lock_guard lock(mu);
        int n = 0;
        for (const auto& w : list) {
            n += w.first == code;
        }
        return n;
    }
    std::size_t size() {
        const std::lock_guard lock(mu);
        return list.size();
    }
};

inline std::unique_ptr<Store> ssd_store(Clock& clock, std::uint64_t host_bytes = 1u << 24) {
    return std::make_unique<Store>(
        test_ns(), config(clock, host_bytes), std::make_unique<RetentionPolicy>(RetentionConfig{.min_tokens = 0}));
}

inline SsdConfig ssd_config(std::vector<fs::path> dirs, Clock& clock, Warnings& w, std::uint64_t max_bytes = 8u << 20) {
    SsdConfig c;
    for (auto& d : dirs) {
        c.dirs.push_back({.path = std::move(d), .max_bytes = max_bytes});
    }
    c.write_bytes_per_s = 1e12;
    c.tick_s = 0.01;
    c.space = [](const fs::path&) { return FsSpace{.avail = 1ull << 40, .total = 2ull << 40}; };
    c.warn = w.fn();
    c.now = clock.fn();
    return c;
}

// Fills every new object's payload with bytes derived from its position and seed.
inline void fill(Turn& t, std::uint8_t seed = 0) {
    for (NewObject& o : t.objects) {
        auto s = o.payload.span();
        for (std::size_t i = 0; i < s.size(); ++i) {
            s[i] = static_cast<std::byte>((i * 31 + static_cast<std::size_t>(o.position) * 7 + seed) & 0xff);
        }
    }
}

inline fs::path ns_dir(const fs::path& dir) { return dir / test_ns().hex(); }

inline fs::path object_file(const fs::path& dir, ObjectKind kind, Key key, std::int32_t position, std::uint64_t bytes) {
    return ns_dir(dir) / (kind == ObjectKind::block ? "blocks" : "points") /
           (key.hex() + "-" + std::to_string(position) + "-" + std::to_string(bytes) +
            (kind == ObjectKind::block ? ".blk" : ".pt"));
}

// The regular files under dir, recursively.
inline std::set<fs::path> files_under(const fs::path& dir) {
    std::set<fs::path> out;
    std::error_code ec;
    for (const auto& f : fs::recursive_directory_iterator(dir, ec)) {
        if (f.is_regular_file()) {
            out.insert(f.path());
        }
    }
    return out;
}

inline unsigned mode_of(const fs::path& p) {
    struct stat st{};
    REQUIRE(::stat(p.c_str(), &st) == 0);
    return st.st_mode & 07777;
}

// Counts reads and holds them until release(); cancel ends a held read with done(false), at once or, with
// defer_cancel, at the next release() (the ObjectReader contract allows either).
struct DeferReader : ObjectReader {
    struct Pending {
        std::uint64_t ticket;
        fs::path file;
        std::uint64_t offset;
        std::span<std::byte> dst;
        std::function<void(bool)> done;
    };
    std::mutex mu;
    std::deque<Pending> held;
    std::uint64_t next = 1;
    int reads = 0;
    fs::path fail_file;  // release() ends this file's reads with done(false)
    bool defer_cancel = false;
    std::set<std::uint64_t> cancelled;  // with defer_cancel: ended with done(false) at release()
    PreadReader inner;

    std::uint64_t read(
        const fs::path& file, std::uint64_t offset, std::span<std::byte> dst, std::function<void(bool)> done) override {
        const std::lock_guard lock(mu);
        ++reads;
        held.push_back({next, file, offset, dst, std::move(done)});
        return next++;
    }
    void cancel(std::uint64_t ticket) override {
        std::function<void(bool)> done;
        {
            const std::lock_guard lock(mu);
            if (defer_cancel) {
                cancelled.insert(ticket);
                return;
            }
            for (auto it = held.begin(); it != held.end(); ++it) {
                if (it->ticket == ticket) {
                    done = std::move(it->done);
                    held.erase(it);
                    break;
                }
            }
        }
        if (done) {
            done(false);
        }
    }
    void release() {
        for (;;) {
            Pending p;
            bool was_cancelled;
            {
                const std::lock_guard lock(mu);
                if (held.empty()) {
                    return;
                }
                p = std::move(held.front());
                held.pop_front();
                was_cancelled = cancelled.erase(p.ticket) > 0;
            }
            if (was_cancelled || (!fail_file.empty() && p.file == fail_file)) {
                p.done(false);
            } else {
                inner.read(p.file, p.offset, p.dst, std::move(p.done));
            }
        }
    }
};

// fetch's result, waited for (the reader must complete the reads).
struct Fetched {
    std::mutex mu;
    bool done = false;
    int calls = 0;
    FetchResult result;
    std::function<void(const FetchResult&)> fn() {
        return [this](const FetchResult& r) {
            const std::lock_guard lock(mu);
            result = r;
            done = true;
            ++calls;
        };
    }
};

}  // namespace ttiom::prompt_cache::test
