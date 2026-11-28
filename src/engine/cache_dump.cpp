// SPDX-License-Identifier: Apache-2.0

#include "engine/cache_dump.hpp"

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstddef>
#include <ctime>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <utility>

#include "dense/cpu_mask.hpp"

namespace ttiom::engine {

namespace {

std::string utc_time(std::chrono::system_clock::time_point now) {
    const auto ms = std::chrono::floor<std::chrono::milliseconds>(now);
    const std::time_t secs = std::chrono::system_clock::to_time_t(std::chrono::floor<std::chrono::seconds>(ms));
    const auto frac = (ms - std::chrono::floor<std::chrono::seconds>(ms)).count();
    std::tm tm{};
    gmtime_r(&secs, &tm);
    char buf[32];
    const std::size_t n = std::strftime(buf, sizeof buf, "%Y%m%dT%H%M%S", &tm);
    char out[48];
    std::snprintf(out, sizeof out, "%.*s.%03dZ", static_cast<int>(n), buf, static_cast<int>(frac));
    return out;
}

// [A-Za-z0-9._-] per byte, else _; at most 64; "anon" for none.
std::string sanitized(std::string_view entry) {
    std::string out(entry.substr(0, 64));
    for (char& c : out) {
        const bool keep = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
                          c == '_' || c == '-';
        if (!keep) {
            c = '_';
        }
    }
    return out.empty() ? "anon" : out;
}

// The decoded ids with a marker line before each mark's token; ends with \n unless empty.
std::string marked_text(const DumpSide& side, const Codec& codec) {
    std::vector<const DumpMark*> marks;
    marks.reserve(side.marks.size());
    for (const DumpMark& m : side.marks) {
        marks.push_back(&m);
    }
    std::stable_sort(
        marks.begin(), marks.end(), [](const DumpMark* a, const DumpMark* b) { return a->position < b->position; });
    const std::unique_ptr<PieceDecoder> decoder = codec.decoder();
    std::string text;
    const auto end_line = [&text] {
        if (!text.empty() && text.back() != '\n') {
            text += '\n';
        }
    };
    auto m = marks.begin();
    const auto ids = static_cast<std::int64_t>(side.ids.size());
    for (std::int64_t i = 0; i <= ids; ++i) {
        const auto due = [&] { return m != marks.end() && ((*m)->position <= i || i == ids); };
        if (due()) {
            text += decoder->flush();
            for (; due(); ++m) {
                end_line();
                text += "⟦" + (*m)->label + " @" + std::to_string((*m)->position) + "⟧\n";
            }
        }
        if (i < ids) {
            text += decoder->push(side.ids[static_cast<std::size_t>(i)]);
        }
    }
    text += decoder->flush();
    end_line();
    return text;
}

// --- The diff: lines as interned ids, Myers' greedy pass capped at max_diff_lines, then the linear-space Myers
// (middle snake; diff-match-patch's bisect) on what it reached.

struct Lines {
    std::vector<std::string_view> text;
    std::vector<int> id;
};

std::vector<std::string_view> split_lines(std::string_view s) {
    std::vector<std::string_view> out;
    std::size_t at = 0;
    while (at < s.size()) {
        const std::size_t nl = s.find('\n', at);
        const std::size_t end = nl == std::string_view::npos ? s.size() : nl;
        out.push_back(s.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

// Marks del[i] (a's lines) and ins[j] (b's) on a minimal edit script of a[a0, a1) against b[b0, b1).
class Differ {
public:
    Differ(std::span<const int> a, std::span<const int> b, std::vector<char>& del, std::vector<char>& ins) :
        a_(a), b_(b), del_(del), ins_(ins) {}

    void diff(std::int64_t a0, std::int64_t a1, std::int64_t b0, std::int64_t b1) {
        while (a0 < a1 && b0 < b1 && a_[a0] == b_[b0]) {
            ++a0, ++b0;
        }
        while (a0 < a1 && b0 < b1 && a_[a1 - 1] == b_[b1 - 1]) {
            --a1, --b1;
        }
        if (a0 == a1 || b0 == b1) {
            std::fill(del_.begin() + a0, del_.begin() + a1, 1);
            std::fill(ins_.begin() + b0, ins_.begin() + b1, 1);
            return;
        }
        const auto [x, y] = bisect(a0, a1, b0, b1);
        diff(a0, a0 + x, b0, b0 + y);
        diff(a0 + x, a1, b0 + y, b1);
    }

    // The furthest point (x, y), max x + y, that a[0, n) against b[0, m) reaches with at most `cap` differing lines
    // (n, m when the whole fits).
    std::pair<std::int64_t, std::int64_t> reach(std::int64_t n, std::int64_t m, std::int64_t cap) const {
        cap = std::min(cap, n + m);
        const std::int64_t off = cap + 1;
        std::vector<std::int64_t> v(static_cast<std::size_t>(2 * cap + 3), -1);  // x on diagonal k = x − y, or −1
        std::pair<std::int64_t, std::int64_t> best{0, 0};
        for (std::int64_t d = 0; d <= cap; ++d) {
            best = {0, 0};
            for (std::int64_t k = -d; k <= d; k += 2) {
                std::int64_t x = -1;
                if (d == 0) {
                    x = 0;
                } else {
                    if (k + 1 <= d - 1 && v[off + k + 1] >= 0 && v[off + k + 1] - k <= m) {
                        x = v[off + k + 1];  // an insert: down from diagonal k + 1
                    }
                    if (k - 1 >= -(d - 1) && v[off + k - 1] >= 0 && v[off + k - 1] + 1 <= n) {
                        x = std::max(x, v[off + k - 1] + 1);  // a delete: right from diagonal k − 1
                    }
                }
                if (x < 0 || x - k < 0 || x - k > m) {
                    v[off + k] = -1;
                    continue;
                }
                std::int64_t y = x - k;
                while (x < n && y < m && a_[x] == b_[y]) {
                    ++x, ++y;
                }
                v[off + k] = x;
                if (x == n && y == m) {
                    return {n, m};
                }
                if (x + y > best.first + best.second) {
                    best = {x, y};
                }
            }
        }
        return best;
    }

private:
    // A point on a minimal path through a[a0, a1) × b[b0, b1), relative to (a0, b0), splitting it in two smaller
    // problems; both ranges non-empty, their ends differing.
    std::pair<std::int64_t, std::int64_t> bisect(std::int64_t a0, std::int64_t a1, std::int64_t b0, std::int64_t b1) {
        const std::int64_t n = a1 - a0, m = b1 - b0;
        // len: diagonals −max_d .. max_d + 1, so the start's v[off + 1] fits also when max_d is 1 (n = m = 1).
        const std::int64_t max_d = (n + m + 1) / 2, off = max_d, len = 2 * max_d + 2;
        std::vector<std::int64_t> v1(static_cast<std::size_t>(len), -1), v2(static_cast<std::size_t>(len), -1);
        v1[off + 1] = 0;
        v2[off + 1] = 0;
        const std::int64_t delta = n - m;
        const bool front = delta % 2 != 0;
        std::int64_t k1start = 0, k1end = 0, k2start = 0, k2end = 0;
        for (std::int64_t d = 0; d < max_d; ++d) {
            for (std::int64_t k1 = -d + k1start; k1 <= d - k1end; k1 += 2) {
                const std::int64_t k1o = off + k1;
                std::int64_t x1 = (k1 == -d || (k1 != d && v1[k1o - 1] < v1[k1o + 1])) ? v1[k1o + 1] : v1[k1o - 1] + 1;
                std::int64_t y1 = x1 - k1;
                while (x1 < n && y1 < m && a_[a0 + x1] == b_[b0 + y1]) {
                    ++x1, ++y1;
                }
                v1[k1o] = x1;
                if (x1 > n) {
                    k1end += 2;
                } else if (y1 > m) {
                    k1start += 2;
                } else if (front) {
                    const std::int64_t k2o = off + delta - k1;
                    if (k2o >= 0 && k2o < len && v2[k2o] != -1 && x1 >= n - v2[k2o]) {
                        return {x1, y1};
                    }
                }
            }
            for (std::int64_t k2 = -d + k2start; k2 <= d - k2end; k2 += 2) {
                const std::int64_t k2o = off + k2;
                std::int64_t x2 = (k2 == -d || (k2 != d && v2[k2o - 1] < v2[k2o + 1])) ? v2[k2o + 1] : v2[k2o - 1] + 1;
                std::int64_t y2 = x2 - k2;
                while (x2 < n && y2 < m && a_[a1 - x2 - 1] == b_[b1 - y2 - 1]) {
                    ++x2, ++y2;
                }
                v2[k2o] = x2;
                if (x2 > n) {
                    k2end += 2;
                } else if (y2 > m) {
                    k2start += 2;
                } else if (!front) {
                    const std::int64_t k1o = off + delta - k2;
                    if (k1o >= 0 && k1o < len && v1[k1o] != -1) {
                        const std::int64_t x1 = v1[k1o], y1 = off + x1 - k1o;
                        if (x1 >= n - x2) {
                            return {x1, y1};
                        }
                    }
                }
            }
        }
        return {n, 0};  // unreachable for non-empty ranges; a delete-all/insert-all split
    }

    std::span<const int> a_, b_;
    std::vector<char>& del_;
    std::vector<char>& ins_;
};

struct Change {
    std::int64_t a0, a1, b0, b1;  // a[a0, a1) replaced by b[b0, b1)
};

void hunk_range(std::string& out, std::int64_t start, std::int64_t count) {
    out += std::to_string(count == 0 ? start : start + 1);
    if (count != 1) {
        out += "," + std::to_string(count);
    }
}

std::string unified_diff(
    std::string_view old_text,
    std::string_view new_text,
    std::string_view old_name,
    std::string_view new_name,
    std::int64_t cap) {
    const std::vector<std::string_view> a = split_lines(old_text), b = split_lines(new_text);
    std::unordered_map<std::string_view, int> ids;
    std::vector<int> ai, bi;
    ai.reserve(a.size());
    bi.reserve(b.size());
    for (const std::string_view l : a) {
        ai.push_back(ids.try_emplace(l, static_cast<int>(ids.size())).first->second);
    }
    for (const std::string_view l : b) {
        bi.push_back(ids.try_emplace(l, static_cast<int>(ids.size())).first->second);
    }
    const auto n = static_cast<std::int64_t>(a.size()), m = static_cast<std::int64_t>(b.size());
    std::vector<char> del(a.size(), 0), ins(b.size(), 0);

    // Common head and tail first, then the capped pass on the middle.
    std::int64_t lo = 0, hi_a = n, hi_b = m;
    while (lo < n && lo < m && ai[lo] == bi[lo]) {
        ++lo;
    }
    while (hi_a > lo && hi_b > lo && ai[hi_a - 1] == bi[hi_b - 1]) {
        --hi_a, --hi_b;
    }
    const std::span<const int> mid_a(ai.data() + lo, hi_a - lo), mid_b(bi.data() + lo, hi_b - lo);
    std::vector<char> mid_del(mid_a.size(), 0), mid_ins(mid_b.size(), 0);
    Differ differ(mid_a, mid_b, mid_del, mid_ins);
    const auto [x, y] = differ.reach(hi_a - lo, hi_b - lo, cap);
    differ.diff(0, x, 0, y);
    std::fill(mid_del.begin() + x, mid_del.end(), 1);
    std::fill(mid_ins.begin() + y, mid_ins.end(), 1);
    std::copy(mid_del.begin(), mid_del.end(), del.begin() + lo);
    std::copy(mid_ins.begin(), mid_ins.end(), ins.begin() + lo);

    std::vector<Change> changes;
    for (std::int64_t i = 0, j = 0; i < n || j < m;) {
        if ((i < n && del[i]) || (j < m && ins[j])) {
            Change c{i, i, j, j};
            while (c.a1 < n && del[c.a1]) {
                ++c.a1;
            }
            while (c.b1 < m && ins[c.b1]) {
                ++c.b1;
            }
            changes.push_back(c);
            i = c.a1, j = c.b1;
        } else {
            ++i, ++j;
        }
    }

    constexpr std::int64_t context = 3;
    std::string out = "--- " + std::string(old_name) + "\n+++ " + std::string(new_name) + "\n";
    for (std::size_t h = 0; h < changes.size();) {
        std::size_t e = h + 1;
        while (e < changes.size() && changes[e].a0 - changes[e - 1].a1 <= 2 * context) {
            ++e;
        }
        const Change& first = changes[h];
        const Change& last = changes[e - 1];
        const std::int64_t a0 = std::max<std::int64_t>(0, first.a0 - context);
        const std::int64_t a1 = std::min(n, last.a1 + context);
        const std::int64_t b0 = first.b0 - (first.a0 - a0), b1 = last.b1 + (a1 - last.a1);
        out += "@@ -";
        hunk_range(out, a0, a1 - a0);
        out += " +";
        hunk_range(out, b0, b1 - b0);
        out += " @@\n";
        std::int64_t i = a0;
        for (std::size_t c = h; c < e; ++c) {
            for (; i < changes[c].a0; ++i) {
                out.append(" ").append(a[i]).append("\n");
            }
            for (; i < changes[c].a1; ++i) {
                out.append("-").append(a[i]).append("\n");
            }
            for (std::int64_t j = changes[c].b0; j < changes[c].b1; ++j) {
                out.append("+").append(b[j]).append("\n");
            }
        }
        for (; i < a1; ++i) {
            out.append(" ").append(a[i]).append("\n");
        }
        h = e;
    }
    return out;
}

std::string errno_text(int err) { return std::generic_category().message(err); }

// 0 or the errno of a failed mkdir, with the component in `where`; an existing directory is left as it is.
int make_dirs(const std::filesystem::path& dir, std::string& where) {
    std::filesystem::path at;
    for (const std::filesystem::path& part : dir) {
        if (part.empty()) {
            continue;
        }
        at /= part;
        if (::mkdir(at.c_str(), 0700) != 0 && errno != EEXIST) {
            where = at.string();
            return errno;
        }
    }
    return 0;
}

// 0 or the errno.
int write_file(const std::string& path, std::string_view text) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        return errno;
    }
    std::size_t done = 0;
    while (done < text.size()) {
        const ssize_t n = ::write(fd, text.data() + done, text.size() - done);
        if (n < 0) {
            const int err = errno;
            if (err == EINTR) {
                continue;
            }
            ::close(fd);
            return err;
        }
        done += static_cast<std::size_t>(n);
    }
    return ::close(fd) != 0 ? errno : 0;
}

}  // namespace

CacheDump::CacheDump(Options options, const Codec& codec) : options_(std::move(options)), codec_(codec) {
    if (!options_.dir.empty()) {
        writer_ = std::thread([this] { write_loop(); });
    }
}

CacheDump::~CacheDump() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) {
        writer_.join();
    }
}

std::optional<DumpNames> CacheDump::dump(
    DumpSide old_side, DumpSide new_side, std::string_view entry, std::string_view tag) {
    if (options_.dir.empty()) {
        return std::nullopt;
    }
    const std::string time = utc_time(options_.now());
    Job job{.old_side = std::move(old_side), .new_side = std::move(new_side)};
    DumpNames paths;
    bool dropped = false;
    {
        const std::lock_guard lock(mutex_);
        std::string base = time + "-" + sanitized(entry) + std::string(tag);
        if (const int n = ++used_[base]; n > 1) {
            base += "-" + std::to_string(n);
        }
        const std::filesystem::path dir(options_.dir);
        job.old_name = base + ".old.txt";
        job.new_name = base + ".new.txt";
        job.paths = {
            .old_dump = (dir / job.old_name).string(),
            .new_dump = (dir / job.new_name).string(),
            .diff = (dir / (base + ".diff.txt")).string()};
        paths = job.paths;
        if (queue_.size() >= max_pending) {
            dropped = true;
        } else {
            queue_.push_back(std::move(job));
        }
    }
    if (dropped) {
        warn(
            "cache_dump_dropped",
            paths.old_dump + ": " + std::to_string(max_pending) + " dumps pending, this one is not written");
    } else {
        cv_.notify_one();
    }
    return paths;
}

void CacheDump::warn(std::string_view code, std::string_view message) const {
    if (options_.warn) {
        options_.warn(code, message);
    }
}

void CacheDump::write_loop() {
    // Best effort, as the stdin reader's: the result is ignored.
    const std::vector<int>& cpus = options_.cpus;
    if (!cpus.empty() && std::all_of(cpus.begin(), cpus.end(), [](int c) { return c >= 0 && c < CPU_SETSIZE; })) {
        const cpu_set_t set = dense::detail::cpu_set_from(cpus, true);
        (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }
    std::unique_lock lock(mutex_);
    for (;;) {
        cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
        if (queue_.empty()) {
            return;  // stopping, drained
        }
        Job job = std::move(queue_.front());
        queue_.pop_front();
        lock.unlock();
        try {
            write(job);
        } catch (const std::exception& e) {
            warn("cache_dump_failed", job.paths.old_dump + ": " + e.what());
        } catch (...) {
            warn("cache_dump_failed", job.paths.old_dump + ": an unknown exception");
        }
        lock.lock();
    }
}

void CacheDump::write(Job& job) {
    const std::string old_text = marked_text(job.old_side, codec_);
    const std::string new_text = marked_text(job.new_side, codec_);
    job.old_side = {};
    job.new_side = {};
    std::string where;
    if (const int err = make_dirs(options_.dir, where); err != 0) {
        warn("cache_dump_failed", job.paths.old_dump + ": mkdir " + where + ": " + errno_text(err));
        return;
    }
    const auto written = [this](const std::string& path, std::string_view text) {
        const int err = write_file(path, text);
        if (err != 0) {
            warn("cache_dump_failed", path + ": " + errno_text(err));
        }
        return err == 0;
    };
    if (written(job.paths.old_dump, old_text) && written(job.paths.new_dump, new_text)) {
        written(job.paths.diff, unified_diff(old_text, new_text, job.old_name, job.new_name, max_diff_lines));
    }
}

}  // namespace ttiom::engine
