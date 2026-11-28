// SPDX-License-Identifier: Apache-2.0

// CacheDump (006-CACHE/BREAK-LOG/BREAK-DUMPS) on ByteCodec (one id per byte, 3 + b) with a fixed clock: names,
// marked texts, modes, errors, the queue limit and the bounded diff, read back from the files it writes. Every diff is
// checked with support/patch.hpp's applier; the minimality check uses the test's own LCS.

#include <doctest/doctest.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/cache_dump.hpp"
#include "support/patch.hpp"
#include "temp_dir.hpp"
#include "ttiom/engine/codec.hpp"

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define TTIOM_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define TTIOM_SANITIZED 1
#endif

using namespace std::chrono;
using ttiom::engine::ByteCodec;
using ttiom::engine::CacheDump;
using ttiom::engine::DumpMark;
using ttiom::engine::DumpNames;
using ttiom::engine::DumpSide;
using ttiom::test::TempDir;
using ttiom::test::engine::apply_diff;
using ttiom::test::engine::parse_diff;
using ttiom::test::engine::read_file;
using ttiom::test::engine::text_lines;
using Ids = std::vector<std::int32_t>;

namespace {

const ByteCodec byte_codec;
const system_clock::time_point fixed = sys_days{2026y / 11 / 28} + 16h + 59min + 49s + 123ms;
constexpr std::string_view stamp = "20261128T165949.123Z";

Ids ids_of(std::string_view text) { return byte_codec.encode_plain(text); }

struct Warnings {
    std::mutex mutex;
    std::vector<std::pair<std::string, std::string>> list;
    auto sink() {
        return [this](std::string_view code, std::string_view message) {
            const std::lock_guard lock(mutex);
            list.emplace_back(code, message);
        };
    }
};

CacheDump::Options options(const std::string& dir, Warnings& w) {
    return {.dir = dir, .warn = w.sink(), .cpus = {}, .now = [] { return fixed; }};
}

DumpSide side(std::string_view text, std::vector<DumpMark> marks = {}) { return {ids_of(text), std::move(marks)}; }

// The three files of one dump, written by a CacheDump destroyed (drained) at once.
struct Written {
    DumpNames names;
    std::string old_text, new_text, diff;
};

Written write_one(const std::string& dir, DumpSide old_side, DumpSide new_side) {
    Warnings w;
    std::optional<DumpNames> names;
    {
        CacheDump dump(options(dir, w), byte_codec);
        names = dump.dump(std::move(old_side), std::move(new_side), "e", "");
    }
    REQUIRE(names);
    CHECK(w.list.empty());
    return {*names, read_file(names->old_dump), read_file(names->new_dump), read_file(names->diff)};
}

std::string numbered(std::string_view prefix, int n, int from = 1) {
    std::string out;
    for (int k = from; k < from + n; ++k) {
        out += std::string(prefix) + std::to_string(k) + "\n";
    }
    return out;
}

// The diff applied to the old file gives the new one.
void check_applies(const Written& w) {
    const std::optional<std::string> applied = apply_diff(w.old_text, w.diff);
    REQUIRE(applied);
    CHECK(*applied == w.new_text);
}

// Its '-' and '+' lines.
std::size_t differing(std::string_view diff) {
    const std::vector<std::string> lines = text_lines(diff);
    return static_cast<std::size_t>(std::count_if(
        lines.begin() + std::min<std::ptrdiff_t>(2, std::ssize(lines)), lines.end(), [](const std::string& l) {
            return !l.empty() && (l[0] == '-' || l[0] == '+');
        }));
}

std::size_t lcs(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    std::vector<std::vector<std::size_t>> t(a.size() + 1, std::vector<std::size_t>(b.size() + 1, 0));
    for (std::size_t i = 1; i <= a.size(); ++i) {
        for (std::size_t j = 1; j <= b.size(); ++j) {
            t[i][j] = a[i - 1] == b[j - 1] ? t[i - 1][j - 1] + 1 : std::max(t[i - 1][j], t[i][j - 1]);
        }
    }
    return t[a.size()][b.size()];
}

unsigned mode_of(const std::string& path) {
    struct stat st{};
    REQUIRE(::stat(path.c_str(), &st) == 0);
    return st.st_mode & 0777U;
}

// ByteCodec whose decoder() first waits for open(): holds the writer inside its first job.
class GatedCodec final : public ttiom::engine::Codec {
public:
    std::vector<std::int32_t> encode(std::string_view t) const override { return byte_codec.encode(t); }
    std::vector<std::int32_t> encode_plain(std::string_view t) const override { return byte_codec.encode_plain(t); }
    std::optional<std::int32_t> special(std::string_view t) const override { return byte_codec.special(t); }
    bool is_special(std::int32_t id) const override { return byte_codec.is_special(id); }
    std::string token_bytes(std::int32_t id) const override { return byte_codec.token_bytes(id); }
    std::unique_ptr<ttiom::engine::PieceDecoder> decoder() const override {
        std::unique_lock lock(mutex_);
        entered_ = true;
        cv_.notify_all();
        cv_.wait(lock, [this] { return open_; });
        return byte_codec.decoder();
    }
    void wait_entered() const {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] { return entered_; });
    }
    void open() const {
        const std::lock_guard lock(mutex_);
        open_ = true;
        cv_.notify_all();
    }

private:
    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    mutable bool entered_ = false, open_ = false;
};

}  // namespace

TEST_SUITE("cache_dump") {
    TEST_CASE("dump names its three files <dir>/<time>-<entry><tag>.{old,new,diff}.txt and writes them") {
        const TempDir tmp;
        const std::string dir = tmp.path("a/b/dumps");
        Warnings w;
        std::optional<DumpNames> names;
        {
            CacheDump dump(options(dir, w), byte_codec);
            names = dump.dump(side("one\n"), side("two\n"), "e1", "-x");
        }
        REQUIRE(names);
        const std::string base = dir + "/" + std::string(stamp) + "-e1-x";
        CHECK(names->old_dump == base + ".old.txt");
        CHECK(names->new_dump == base + ".new.txt");
        CHECK(names->diff == base + ".diff.txt");
        CHECK(w.list.empty());
        CHECK(read_file(names->old_dump) == "one\n");
        CHECK(read_file(names->new_dump) == "two\n");
        const std::string name = std::string(stamp) + "-e1-x";
        CHECK(
            read_file(names->diff) == "--- " + name + ".old.txt\n+++ " + name + ".new.txt\n@@ -1 +1 @@\n-one\n+two\n");
        // Modes: every directory it made 0700, the files 0600.
        CHECK(mode_of(tmp.path("a")) == 0700);
        CHECK(mode_of(tmp.path("a/b")) == 0700);
        CHECK(mode_of(dir) == 0700);
        CHECK(mode_of(names->old_dump) == 0600);
        CHECK(mode_of(names->new_dump) == 0600);
        CHECK(mode_of(names->diff) == 0600);
    }

    TEST_CASE("a base name used again gets -2, -3; entries are sanitized, cut to 64 and anon when empty") {
        const TempDir tmp;
        const std::string dir = tmp.path("d");
        Warnings w;
        std::vector<DumpNames> names;
        {
            CacheDump dump(options(dir, w), byte_codec);
            for (const std::string_view entry : std::vector<std::string_view>{"e", "e", "e", "a/b:c", "", {}}) {
                names.push_back(*dump.dump(side("x\n"), side("y\n"), entry, ""));
            }
            names.push_back(*dump.dump(side("x\n"), side("y\n"), std::string(70, 'z'), ""));
            names.push_back(*dump.dump(side("x\n"), side("y\n"), "e", "-x"));  // another base name
        }
        const std::string at = dir + "/" + std::string(stamp) + "-";
        CHECK(names[0].old_dump == at + "e.old.txt");
        CHECK(names[1].old_dump == at + "e-2.old.txt");
        CHECK(names[2].new_dump == at + "e-3.new.txt");
        CHECK(names[2].diff == at + "e-3.diff.txt");
        CHECK(names[3].old_dump == at + "a_b_c.old.txt");
        CHECK(names[4].old_dump == at + "anon.old.txt");
        CHECK(names[5].old_dump == at + "anon-2.old.txt");
        CHECK(names[6].old_dump == at + std::string(64, 'z') + ".old.txt");
        CHECK(names[7].old_dump == at + "e-x.old.txt");
        CHECK(w.list.empty());
        for (const DumpNames& n : names) {
            CHECK(std::filesystem::exists(n.old_dump));
            CHECK(std::filesystem::exists(n.new_dump));
            CHECK(std::filesystem::exists(n.diff));
        }
        // The diff names the base names, not the paths.
        CHECK(read_file(names[1].diff).rfind("--- " + std::string(stamp) + "-e-2.old.txt\n+++ ", 0) == 0);
    }

    TEST_CASE("marks: sorted by position, ties in given order, each on a line of its own") {
        const TempDir tmp;
        // "ab\ncd" with marks at 4 (mid-line), 0, past the end, and two ties at 3 (a line start).
        const Ids text = ids_of("ab\ncd");
        Ids with_special = text;
        with_special.insert(with_special.begin() + 1, *byte_codec.special("<｜User｜>"));
        const Written w = write_one(
            tmp.path("d"),
            {text, {{4, "mid"}, {0, "system m=0"}, {9, "end"}, {3, "t1"}, {3, "t2"}}},
            {with_special, {{2, "break"}}});
        CHECK(w.old_text == "⟦system m=0 @0⟧\nab\n⟦t1 @3⟧\n⟦t2 @3⟧\nc\n⟦mid @4⟧\nd\n⟦end @9⟧\n");
        CHECK(w.new_text == "a<｜User｜>\n⟦break @2⟧\nb\ncd\n");
        check_applies(w);
    }

    TEST_CASE("an existing file is cache_dump_failed with File exists; the rest of the dump is not written") {
        const TempDir tmp;
        const std::string dir = tmp.path("d");
        std::filesystem::create_directory(dir);
        const std::string old_file = dir + "/" + std::string(stamp) + "-e.old.txt";
        tmp.write("d/" + std::string(stamp) + "-e.old.txt", "there\n");
        Warnings w;
        std::optional<DumpNames> names;
        {
            CacheDump dump(options(dir, w), byte_codec);
            names = dump.dump(side("x\n"), side("y\n"), "e", "");
        }
        REQUIRE(names);
        REQUIRE(w.list.size() == 1);
        CHECK(w.list[0].first == "cache_dump_failed");
        CHECK(w.list[0].second == old_file + ": File exists");
        CHECK(read_file(old_file) == "there\n");
        CHECK_FALSE(std::filesystem::exists(names->new_dump));
        CHECK_FALSE(std::filesystem::exists(names->diff));
    }

    TEST_CASE("a directory under a regular file is one cache_dump_failed naming the old file and Not a directory") {
        const TempDir tmp;
        tmp.write("plain-file", "");
        const std::string dir = tmp.path("plain-file/dumps");
        Warnings w;
        std::optional<DumpNames> names;
        {
            CacheDump dump(options(dir, w), byte_codec);
            names = dump.dump(side("x\n"), side("y\n"), "e", "");
        }
        REQUIRE(names);
        REQUIRE(w.list.size() == 1);
        CHECK(w.list[0].first == "cache_dump_failed");
        CHECK(w.list[0].second == names->old_dump + ": mkdir " + dir + ": Not a directory");
    }

    TEST_CASE("without a dir: no thread, nullopt, nothing created") {
        Warnings w;
        CacheDump dump(options("", w), byte_codec);
        CHECK_FALSE(dump.dump(side("x\n"), side("y\n"), "e", ""));
        CHECK(w.list.empty());
    }

    TEST_CASE("over 16 pending dumps: the extra one is cache_dump_dropped, still named; the rest drain") {
        const TempDir tmp;
        const std::string dir = tmp.path("d");
        const GatedCodec gated;
        Warnings w;
        std::vector<DumpNames> names;
        {
            CacheDump dump(options(dir, w), gated);
            names.push_back(*dump.dump(side("x\n"), side("y\n"), "e", ""));
            gated.wait_entered();  // the writer holds the first job
            for (std::size_t k = 0; k < CacheDump::max_pending + 1; ++k) {
                names.push_back(*dump.dump(side("x\n"), side("y\n"), "e", ""));
            }
            {
                const std::lock_guard lock(w.mutex);
                REQUIRE(w.list.size() == 1);
                CHECK(w.list[0].first == "cache_dump_dropped");
                CHECK(w.list[0].second.rfind(names.back().old_dump + ": ", 0) == 0);
            }
            gated.open();
        }
        CHECK(w.list.size() == 1);
        REQUIRE(names.size() == 18);
        CHECK(names.back().old_dump == dir + "/" + std::string(stamp) + "-e-18.old.txt");
        for (std::size_t k = 0; k < 17; ++k) {
            CHECK(std::filesystem::exists(names[k].diff));
        }
        CHECK_FALSE(std::filesystem::exists(names.back().old_dump));
    }

    TEST_CASE("diff shapes as diff -u writes them") {
        const TempDir tmp;
        const std::string name = std::string(stamp) + "-e";
        const std::string head = "--- " + name + ".old.txt\n+++ " + name + ".new.txt\n";
        int k = 0;
        const auto check_diff = [&](const std::string& old_text, const std::string& new_text, const std::string& body) {
            const Written w = write_one(tmp.path("d" + std::to_string(k++)), side(old_text), side(new_text));
            CHECK(w.diff == head + body);
            check_applies(w);
        };
        // Two changes 3 lines apart share one hunk; a third 8 lines further gets its own.
        std::string changed = numbered("l", 20);
        changed.replace(changed.find("l4\n"), 3, "X\n");
        changed.replace(changed.find("l8\n"), 3, "Y\n");
        changed.replace(changed.find("l17\n"), 4, "Z\n");
        check_diff(
            numbered("l", 20),
            changed,
            "@@ -1,11 +1,11 @@\n l1\n l2\n l3\n-l4\n+X\n l5\n l6\n l7\n-l8\n+Y\n l9\n l10\n l11\n"
            "@@ -14,7 +14,7 @@\n l14\n l15\n l16\n-l17\n+Z\n l18\n l19\n l20\n");
        check_diff(numbered("l", 5), "N\n" + numbered("l", 5), "@@ -1,3 +1,4 @@\n+N\n l1\n l2\n l3\n");
        check_diff(numbered("l", 5), numbered("l", 4), "@@ -2,4 +2,3 @@\n l2\n l3\n l4\n-l5\n");
        check_diff("", "a\nb\n", "@@ -0,0 +1,2 @@\n+a\n+b\n");
        check_diff("a\nb\n", "", "@@ -1,2 +0,0 @@\n-a\n-b\n");
        check_diff("a\nb\n", "a\nb\n", "");
    }

    TEST_CASE("random small texts: the diff applies and is minimal") {
        const TempDir tmp;
        std::mt19937 rng(20261128);
        for (int round = 0; round < 60; ++round) {
            const auto text = [&rng] {
                std::string t;
                const int n = static_cast<int>(rng() % 41);
                for (int k = 0; k < n; ++k) {
                    t += static_cast<char>('a' + rng() % 3);
                    t += '\n';
                }
                return t;
            };
            const std::string old_text = text(), new_text = text();
            CAPTURE(old_text);
            CAPTURE(new_text);
            const Written w = write_one(tmp.path("d" + std::to_string(round)), side(old_text), side(new_text));
            check_applies(w);
            const auto a = text_lines(old_text), b = text_lines(new_text);
            CHECK(differing(w.diff) == a.size() + b.size() - 2 * lcs(a, b));
        }
    }

    TEST_CASE("30,000 lines differing in every line: one hunk, written in at most 2 s") {
        const TempDir tmp;
        const std::string old_text = numbered("o", 30'000), new_text = numbered("n", 30'000);
        const auto start = steady_clock::now();
        const Written w = write_one(tmp.path("d"), side(old_text), side(new_text));
        const double s = duration<double>(steady_clock::now() - start).count();
        MESSAGE("30,000 differing lines: " << s << " s");
        const auto parsed = parse_diff(w.diff);
        REQUIRE(parsed);
        CHECK(parsed->hunks.size() == 1);
        check_applies(w);
#if defined(NDEBUG) && !defined(TTIOM_SANITIZED)
        if (TTIOM_TEST_TIMEOUT_FACTOR == 1) {
            CHECK(s <= 2.0);
        }
#endif
    }

    TEST_CASE("past 10,000 differing lines the rest is one hunk to the end") {
        const TempDir tmp;
        // Blocks of 4 changed lines with 7 unchanged between: each block its own hunk, 8 differing lines each.
        std::string old_text, new_text;
        for (int k = 0; k < 30'000; ++k) {
            const bool changed = k % 11 >= 7;
            old_text += "c" + std::to_string(k) + "\n";
            new_text += (changed ? "n" : "c") + std::to_string(k) + "\n";
        }
        const Written w = write_one(tmp.path("d"), side(old_text), side(new_text));
        check_applies(w);
        const auto parsed = parse_diff(w.diff);
        REQUIRE(parsed);
        const std::size_t hunks = parsed->hunks.size();
        REQUIRE(hunks > 1);
        // Every hunk but the last is one exact block; together they hold at most 10,000 differing lines, and the last
        // runs to the end of both files with no context line of its own after the cut.
        std::size_t before = 0;
        for (std::size_t h = 0; h + 1 < hunks; ++h) {
            for (const std::string& l : parsed->hunks[h].body) {
                before += l[0] != ' ';
            }
            CHECK(parsed->hunks[h].old_count == 10);
        }
        CHECK(before <= static_cast<std::size_t>(CacheDump::max_diff_lines));
        CHECK(before > static_cast<std::size_t>(CacheDump::max_diff_lines) - 16);
        const auto& last = parsed->hunks.back();
        CHECK(last.old_start - 1 + last.old_count == 30'000);
        CHECK(last.new_start - 1 + last.new_count == 30'000);
        CHECK(last.old_count > 15'000);
    }
}
