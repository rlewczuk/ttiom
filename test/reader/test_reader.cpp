// SPDX-License-Identifier: Apache-2.0

// ttiom::reader::Reader through its public API over temp files and the part-I/O hook
// (005-SSD-STREAMING/HOST-TIER/READER acceptance.md). Parts are held at latches, never timed by sleeps.

#include <doctest/doctest.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "reader/calibration.hpp"
#include "reader/disks.hpp"
#include "engine/cache_reads.hpp"
#include "reader_test.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/reader/reader.hpp"

namespace fs = std::filesystem;
using namespace ttiom::reader;
using ttiom::FileRange;
using ttiom::io::AlignedBuffer;
using ttiom::test::reader::dev_of;
using ttiom::test::reader::map_dev;
using ttiom::test::reader::set_identity;
using ttiom::test::reader::TempDir;
using Status = ReadResult::Status;

namespace {

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;

// A sparse file of `size` bytes (nothing written).
fs::path sparse_file(const fs::path& dir, const std::string& name, std::uint64_t size) {
    const fs::path p = dir / name;
    const int fd = ::open(p.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::ftruncate(fd, static_cast<off_t>(size)) == 0);
    ::close(fd);
    return p;
}

// A file of `size` bytes whose 8-byte word i is i * 0x9E3779B97F4A7C15.
fs::path pattern_file(const fs::path& dir, std::uint64_t size) {
    std::vector<std::uint64_t> words(size / 8);
    for (std::size_t i = 0; i < words.size(); ++i) {
        words[i] = i * 0x9E3779B97F4A7C15ULL;
    }
    const fs::path p = dir / "pattern.bin";
    std::ofstream(p, std::ios::binary)
        .write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(size));
    return p;
}

std::string disk_of(const fs::path& p) {
    struct stat st{};
    REQUIRE(::stat(p.c_str(), &st) == 0);
    return ttiom::reader::detail::whole_disk(st.st_dev, "/sys").name;
}

struct Started {
    Ticket ticket;
    std::uint64_t offset, size;
    int drive = 0;
    fs::path file{};
};

// The part-I/O hook: records each start in order and holds the part until released (by start index).
// `after` runs on the pool thread once the part is released (fill dst, throw, set a clock).
struct Hook {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<Started> started;
    std::size_t released = 0;
    bool hold = true;
    std::function<void(const PartRead&, std::size_t index)> after;

    std::function<void(const PartRead&)> fn() {
        return [this](const PartRead& p) {
            std::unique_lock lk(mu);
            const std::size_t i = started.size();
            started.push_back({p.ticket, p.offset, p.dst.size(), p.drive, p.file.path()});
            cv.notify_all();
            cv.wait(lk, [&] { return !hold || i < released; });
            auto a = after;
            lk.unlock();
            if (a) {
                a(p, i);
            }
        };
    }
    void wait_started(std::size_t n) {
        std::unique_lock lk(mu);
        REQUIRE(cv.wait_for(lk, std::chrono::seconds(10), [&] { return started.size() >= n; }));
    }
    void release(std::size_t n) {
        const std::lock_guard lk(mu);
        released += n;
        cv.notify_all();
    }
    void release_all() {
        const std::lock_guard lk(mu);
        hold = false;
        cv.notify_all();
    }
    std::vector<Started> starts() {
        const std::lock_guard lk(mu);
        return started;
    }
};

// The done callbacks' results.
struct Results {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<ReadResult> got;

    std::function<void(const ReadResult&)> fn() {
        return [this](const ReadResult& r) {
            const std::lock_guard lk(mu);
            got.push_back(r);
            cv.notify_all();
        };
    }
    std::vector<ReadResult> wait(std::size_t n) {
        std::unique_lock lk(mu);
        REQUIRE(cv.wait_for(lk, std::chrono::seconds(10), [&] { return got.size() >= n; }));
        return got;
    }
    std::vector<ReadResult> of(Ticket t) {
        const std::lock_guard lk(mu);
        std::vector<ReadResult> out;
        for (const auto& r : got) {
            if (r.ticket == t) {
                out.push_back(r);
            }
        }
        return out;
    }
};

// One reader over one coded file, with the hook; releases the hook before the reader goes.
struct Rig {
    TempDir tmp;
    fs::path file;
    Hook hook;
    Results results;
    std::optional<Reader> reader;
    std::vector<AlignedBuffer> buffers;

    explicit Rig(std::uint64_t size, int depth = 1, std::uint64_t part_bytes = 4 * MiB, bool with_hook = true) {
        file = sparse_file(tmp.path, "coded.bin", size);
        ReaderFiles f;
        f.coded = {file};
        if (with_hook) {
            f.part_io = hook.fn();
        }
        ReaderConfig c;
        c.depth = {{disk_of(file), depth}};
        c.part_bytes = part_bytes;
        fs::create_directories(tmp.path / "cache");
        c.cache_dirs = {tmp.path / "cache"};  // on the pack's drive
        reader.emplace(f, c);
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    ~Rig() {
        hook.release_all();
        reader.reset();
    }
    // The reader, until a case resets it. clang-tidy does not model REQUIRE: its NOLINT is here, once.
    Reader& r() {
        REQUIRE(reader);
        return *reader;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    }
    std::span<std::byte> buffer(std::uint64_t size) {
        buffers.emplace_back(size);
        return buffers.back().span();
    }
    Ticket read(std::uint64_t offset, std::uint64_t size, Priority p, ByteClass c) {
        return r().submit(
            {.range = {0, offset, size}, .dst = buffer(size), .priority = p, .cls = c, .done = results.fn()});
    }
    // A cache read of cache/<name> (a sparse file of file_size bytes, made on first use).
    std::deque<ttiom::io::DirectReader> cache_files;
    Ticket cache_read(std::uint64_t offset, std::uint64_t size, std::uint64_t file_size = 16 * MiB) {
        if (cache_files.empty()) {
            cache_files.emplace_back(sparse_file(tmp.path / "cache", "object.bin", file_size));
        }
        return r().submit(CacheRead{
            .file = cache_files.front(), .dir = 0, .offset = offset, .dst = buffer(size), .done = results.fn()});
    }
};

ByteClass class_of(Priority p) {
    return p == Priority::demand      ? ByteClass::demand
           : p == Priority::promotion ? ByteClass::promotion
                                      : ByteClass::prefetch;
}

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("reader: parts of at most part_bytes, whole pages, in order; demand whole") {
        const std::uint64_t size = 12 * MiB;  // 12,582,912 B, sparse
        for (const auto [p, c] :
             {std::pair{Priority::promotion, ByteClass::promotion},
              std::pair{Priority::prefetch, ByteClass::prefetch},
              std::pair{Priority::prefetch, ByteClass::fill}}) {
            for (const std::uint64_t part : {4096 * KiB, 68 * KiB}) {
                CAPTURE(part);
                Rig rig(size, 1, part);
                rig.hook.release_all();
                const Ticket t = rig.read(0, size, p, c);
                const auto r = rig.results.wait(1);
                CHECK(r[0].status == Status::done);
                CHECK(r[0].bytes == size);
                const auto s = rig.hook.starts();
                std::uint64_t at = 0;
                for (const auto& x : s) {
                    CHECK(x.ticket == t);
                    CHECK(x.offset == at);
                    CHECK(x.size <= part);
                    CHECK(x.size % 4096 == 0);
                    at += x.size;
                }
                CHECK(at == size);
                CHECK(s.size() == (size + part - 1) / part);
                CHECK(s[0].size == (part == 68 * KiB ? 69632 : 4194304));
            }
        }
        Rig rig(size);
        rig.hook.release_all();
        rig.read(0, size, Priority::demand, ByteClass::demand);
        rig.results.wait(1);
        const auto s = rig.hook.starts();
        REQUIRE(s.size() == 1);
        CHECK(s[0].size == size);
    }

    TEST_CASE("reader: part_bytes is floored to whole pages") {
        Rig rig(1 * MiB, 1, 69632 + 100);
        rig.hook.release_all();
        rig.read(0, 1 * MiB, Priority::prefetch, ByteClass::prefetch);
        rig.results.wait(1);
        CHECK(rig.hook.starts()[0].size == 69632);
    }

    TEST_CASE("reader: a demand read starts first once one held lane frees") {
        for (const int depth : {1, 3}) {
            CAPTURE(depth);
            Rig rig(64 * MiB, depth);
            const auto parts = static_cast<std::uint64_t>(depth) + 4;
            rig.read(0, parts * 4 * MiB, Priority::prefetch, ByteClass::prefetch);
            rig.hook.wait_started(static_cast<std::size_t>(depth));
            rig.read(32 * MiB, 16 * MiB, Priority::promotion, ByteClass::promotion);  // 4 parts
            const Ticket d = rig.read(48 * MiB, 4 * MiB, Priority::demand, ByteClass::demand);
            CHECK(rig.r().snapshot().queued[0] == 4 * MiB);
            CHECK(rig.r().snapshot().queued[1] == 16 * MiB);
            CHECK(rig.r().snapshot().queued[2] == 4 * (4 * MiB));
            rig.hook.release(1);
            rig.hook.wait_started(static_cast<std::size_t>(depth) + 1);
            CHECK(rig.hook.starts()[static_cast<std::size_t>(depth)].ticket == d);
        }
    }

    TEST_CASE("reader: demand, then Promotion, then prefetch, FIFO inside a priority") {
        Rig rig(1 * MiB);
        rig.read(0, 4096, Priority::prefetch, ByteClass::prefetch);
        rig.hook.wait_started(1);
        std::vector<Ticket> order(6);
        const Priority ps[] = {
            Priority::prefetch,
            Priority::promotion,
            Priority::demand,
            Priority::prefetch,
            Priority::promotion,
            Priority::demand};
        std::vector<Ticket> t;
        t.reserve(6);
        for (int i = 0; i < 6; ++i) {
            t.push_back(rig.read(static_cast<std::uint64_t>(i + 1) * 4096, 4096, ps[i], class_of(ps[i])));
        }
        rig.hook.release_all();
        rig.results.wait(7);
        const auto s = rig.hook.starts();
        REQUIRE(s.size() == 7);
        const std::vector<Ticket> want = {t[2], t[5], t[1], t[4], t[0], t[3]};
        for (std::size_t i = 0; i < want.size(); ++i) {
            CHECK(s[i + 1].ticket == want[i]);
        }
    }

    TEST_CASE("reader: bytes land in dst, every class, 1 to 3 parts, through DirectReader") {
        TempDir tmp;
        const std::uint64_t size = 8 * MiB;
        const fs::path file = pattern_file(tmp.path, size);
        std::vector<std::byte> want(size);
        std::ifstream(file, std::ios::binary)
            .read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(size));
        ReaderFiles f;
        f.coded = {file};
        ReaderConfig c;
        c.part_bytes = 1 * MiB;
        Results results;
        std::vector<AlignedBuffer> bufs;
        struct Want {
            std::uint64_t offset, size;
            Priority p;
            ByteClass c;
        };
        const std::vector<Want> reads = {
            {4096, 3 * MiB, Priority::demand, ByteClass::demand},
            {3 * MiB + 4096, 3 * MiB, Priority::promotion, ByteClass::promotion},
            {1 * MiB, 2 * MiB - 4096, Priority::prefetch, ByteClass::prefetch},
            {7 * MiB, 1 * MiB, Priority::prefetch, ByteClass::fill},
        };
        {
            Reader reader(f, c);
            for (const auto& r : reads) {
                bufs.emplace_back(r.size);
                reader.submit(
                    {.range = {0, r.offset, r.size},
                     .dst = bufs.back().span(),
                     .priority = r.p,
                     .cls = r.c,
                     .done = results.fn()});
            }
            for (const auto& r : results.wait(reads.size())) {
                CHECK(r.status == Status::done);
            }
            MESSAGE("O_DIRECT on TMPDIR: " << ttiom::io::DirectReader(file).direct());
        }
        for (std::size_t i = 0; i < reads.size(); ++i) {
            CAPTURE(i);
            CHECK(std::memcmp(bufs[i].data(), want.data() + reads[i].offset, reads[i].size) == 0);
        }
    }

    TEST_CASE("reader: a failing part fails the read once, its later parts never start") {
        Rig rig(12 * MiB);
        rig.hook.after = [](const PartRead& p, std::size_t) {
            if (p.offset == 4 * MiB) {
                throw std::runtime_error("injected");
            }
        };
        rig.hook.release_all();
        const Ticket t = rig.read(0, 12 * MiB, Priority::prefetch, ByteClass::prefetch);
        const auto r = rig.results.wait(1);
        CHECK(r[0].ticket == t);
        CHECK(r[0].status == Status::failed);
        CHECK(r[0].bytes == 4 * MiB);
        rig.reader.reset();
        CHECK(rig.hook.starts().size() == 2);
        CHECK(rig.results.of(t).size() == 1);
    }

    TEST_CASE("reader: submit refuses bad requests") {
        Rig rig(1 * MiB);
        AlignedBuffer buf(2 * MiB);
        const auto submit = [&](FileRange range, std::span<std::byte> dst, Priority p, ByteClass c) {
            return rig.r().submit({.range = range, .dst = dst, .priority = p, .cls = c, .done = {}});
        };
        const auto d = buf.span().first(4096);
        CHECK_THROWS_AS(submit({0, 100, 4096}, d, Priority::demand, ByteClass::demand), std::invalid_argument);
        CHECK_THROWS_AS(
            submit({0, 0, 100}, buf.span().first(100), Priority::demand, ByteClass::demand), std::invalid_argument);
        CHECK_THROWS_AS(
            submit({0, 0, 4096}, buf.span().subspan(8, 4096), Priority::demand, ByteClass::demand),
            std::invalid_argument);
        CHECK_THROWS_AS(
            submit({0, 0, 4096}, buf.span().first(8192), Priority::demand, ByteClass::demand), std::invalid_argument);
        CHECK_THROWS_AS(
            submit({0, 1 * MiB - 4096, 8192}, buf.span().first(8192), Priority::demand, ByteClass::demand),
            std::invalid_argument);
        CHECK_THROWS_AS(
            submit({1, 0, 4096}, d, Priority::demand, ByteClass::demand), std::invalid_argument);  // no Host Pack
        CHECK_THROWS_AS(submit({2, 0, 4096}, d, Priority::demand, ByteClass::demand), std::invalid_argument);
        for (const auto [p, c] :
             {std::pair{Priority::demand, ByteClass::promotion},
              std::pair{Priority::demand, ByteClass::fill},
              std::pair{Priority::promotion, ByteClass::demand},
              std::pair{Priority::promotion, ByteClass::fill},
              std::pair{Priority::prefetch, ByteClass::demand}}) {
            CHECK_THROWS_AS(submit({0, 0, 4096}, d, p, c), std::invalid_argument);
        }
        CHECK(rig.hook.starts().empty());
    }

    TEST_CASE("reader: the destructor with reads queued and started returns after every done ran once") {
        Rig rig(16 * MiB);
        std::vector<Ticket> t = {
            rig.read(0, 8 * MiB, Priority::prefetch, ByteClass::prefetch),
            rig.read(8 * MiB, 4 * MiB, Priority::promotion, ByteClass::promotion),
            rig.read(12 * MiB, 4 * MiB, Priority::demand, ByteClass::demand)};
        rig.hook.wait_started(1);
        std::thread closer([&] { rig.reader.reset(); });
        rig.hook.release_all();
        closer.join();
        for (const Ticket x : t) {
            CHECK(rig.results.of(x).size() == 1);
        }
        CHECK(rig.results.got.size() == 3);
    }

    // Regression (v-001 F1): the destructor queued an already-cancelled ticket for settling a second time.
    TEST_CASE("reader: the destructor after unsettled cancels runs every done once") {
        Rig rig(16 * MiB);
        const Ticket blocker = rig.read(0, 4096, Priority::demand, ByteClass::demand);
        rig.hook.wait_started(1);
        const Ticket t = rig.read(4 * MiB, 8 * MiB, Priority::prefetch, ByteClass::prefetch);
        const Ticket q = rig.read(12 * MiB, 4 * MiB, Priority::promotion, ByteClass::promotion);
        CHECK_FALSE(rig.r().cancel(t));  // never started: queued for settling, the lane is still held
        CHECK(rig.r().cancel(blocker));  // in flight: its part settles it
        std::atomic<bool> closing = false;
        std::thread closer([&] {
            closing = true;
            rig.reader.reset();
        });
        while (!closing) {
            std::this_thread::yield();
        }
        // Give the destructor time to mark its cancels before the lane frees. Too short only makes the case pass
        // without exercising the race; it cannot make it fail.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        rig.hook.release_all();
        closer.join();
        for (const Ticket x : {blocker, t, q}) {
            const auto r = rig.results.of(x);
            REQUIRE(r.size() == 1);
            CHECK(r[0].status == Status::cancelled);
        }
        CHECK(rig.results.got.size() == 3);
        CHECK(rig.hook.starts().size() == 1);
    }

    TEST_CASE("reader: raise joins a prefetch: its unstarted parts go before a queued Promotion, read once") {
        Rig rig(16 * MiB);
        const Ticket j = rig.read(0, 12 * MiB, Priority::prefetch, ByteClass::prefetch);
        rig.hook.wait_started(1);
        const Ticket p = rig.read(12 * MiB, 4 * MiB, Priority::promotion, ByteClass::promotion);
        rig.r().raise(j, Priority::demand);
        rig.r().raise(j, Priority::prefetch);    // lower: nothing
        rig.r().raise(12345, Priority::demand);  // unknown: nothing
        CHECK(rig.r().snapshot().queued[0] == 8 * MiB);
        CHECK(rig.r().snapshot().queued[2] == 0);
        rig.hook.release_all();
        rig.results.wait(2);
        const auto s = rig.hook.starts();
        REQUIRE(s.size() == 4);
        CHECK(s[0].ticket == j);
        CHECK(s[1].ticket == j);
        CHECK(s[2].ticket == j);
        CHECK(s[3].ticket == p);
        std::uint64_t at = 0;
        for (int i = 0; i < 3; ++i) {
            CHECK(s[static_cast<std::size_t>(i)].offset == at);  // each byte once
            at += s[static_cast<std::size_t>(i)].size;
        }
        CHECK(at == 12 * MiB);
        const auto r = rig.results.of(j);
        REQUIRE(r.size() == 1);
        CHECK(r[0].status == Status::done);
        CHECK(r[0].bytes == 12 * MiB);
        rig.r().raise(j, Priority::demand);  // finished: nothing
    }

    TEST_CASE("reader: cancel drops the unstarted parts; done once with cancelled") {
        Rig rig(16 * MiB);
        rig.hook.after = [](const PartRead& p, std::size_t) { std::fill(p.dst.begin(), p.dst.end(), std::byte{0xAB}); };
        const Ticket t = rig.read(0, 16 * MiB, Priority::prefetch, ByteClass::prefetch);
        rig.hook.wait_started(1);
        CHECK(rig.r().cancel(t));
        CHECK(rig.r().snapshot().queued[2] == 0);
        rig.hook.release_all();
        const auto r = rig.results.wait(1);
        CHECK(r[0].status == Status::cancelled);
        CHECK(r[0].bytes == 4 * MiB);
        const auto* first = rig.buffers[0].data();
        CHECK(std::all_of(first, first + 4 * MiB, [](std::byte b) { return b == std::byte{0xAB}; }));
        CHECK_FALSE(rig.r().cancel(t));  // finished
        rig.reader.reset();
        CHECK(rig.hook.starts().size() == 1);
        CHECK(rig.results.of(t).size() == 1);
    }

    TEST_CASE("reader: cancel before any start returns false, done once with cancelled") {
        Rig rig(16 * MiB);
        const Ticket blocker = rig.read(0, 4096, Priority::demand, ByteClass::demand);
        rig.hook.wait_started(1);
        const Ticket t = rig.read(4 * MiB, 8 * MiB, Priority::prefetch, ByteClass::prefetch);
        CHECK_FALSE(rig.r().cancel(t));
        rig.hook.release_all();
        rig.results.wait(2);
        const auto r = rig.results.of(t);
        REQUIRE(r.size() == 1);
        CHECK(r[0].status == Status::cancelled);
        CHECK(r[0].bytes == 0);
        CHECK(r[0].queue_ms == 0);
        CHECK(rig.results.of(blocker)[0].status == Status::done);
        rig.reader.reset();
        CHECK(rig.hook.starts().size() == 1);
    }
}

namespace {

// A clock the hooks set: seconds.
struct FakeClock {
    std::mutex mu;
    double t = 100.0;
    std::function<double()> fn() {
        return [this] {
            const std::lock_guard lk(mu);
            return t;
        };
    }
    void set(double v) {
        const std::lock_guard lk(mu);
        t = v;
    }
};

ttiom::reader::calibration::Entry calibrated(const std::string& serial, int depth, double rate) {
    return {
        .model = "FAKE SSD",
        .serial = serial,
        .disk = "nvme7n1",  // informative only: matching is by model and serial
        .depth = depth,
        .rate_bps = rate,
        .latency = {{9'125'888, 8}, {11'337'728, 9}, {18'800'640, 14}},
        .points = {},
        .seconds = 5,
        .time = "2026-11-20T12:00:00Z",
        .ttiom = "ttiom test"};
}

// Collects the warn calls' codes and messages.
struct Warnings {
    std::vector<std::pair<std::string, std::string>> got;
    std::function<void(std::string_view, std::string_view)> fn() {
        return [this](std::string_view code, std::string_view message) { got.emplace_back(code, message); };
    }
};

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("reader: stats per class and drive, demand count; snapshot's queued bytes per priority") {
        Rig rig(16 * MiB, 1, 4096);
        const Ticket blocker = rig.read(0, 4096, Priority::prefetch, ByteClass::prefetch);
        rig.hook.wait_started(1);
        rig.read(1 * MiB, 8192, Priority::demand, ByteClass::demand);
        rig.read(2 * MiB, 3 * (4 * KiB), Priority::promotion, ByteClass::promotion);
        const Ticket p = rig.read(3 * MiB, 5 * (4 * KiB), Priority::prefetch, ByteClass::prefetch);
        rig.read(4 * MiB, 7 * (4 * KiB), Priority::prefetch, ByteClass::fill);
        auto q = rig.r().snapshot().queued;
        CHECK(q[0] == 8192);
        CHECK(q[1] == 3 * 4096);
        CHECK(q[2] == 12 * 4096);  // fill under prefetch
        rig.r().raise(p, Priority::promotion);
        q = rig.r().snapshot().queued;
        CHECK(q[1] == 8 * 4096);
        CHECK(q[2] == 7 * 4096);
        rig.hook.release_all();
        rig.results.wait(5);
        CHECK(rig.r().snapshot().queued == std::array<std::uint64_t, 3>{});
        const ReaderStats s = rig.r().stats();
        const std::array<std::uint64_t, kByteClasses> want = {8192, 3 * (4 * KiB), 6 * (4 * KiB), 7 * (4 * KiB), 0};
        CHECK(s.bytes == want);
        REQUIRE(s.drive_bytes.size() == 1);
        CHECK(s.drive_bytes[0] == want);
        CHECK(s.demand_reads == 1);
        CHECK(s.demand_ms_max >= 0);
        CHECK(s.demand_ms_sum == s.demand_ms_max);
        CHECK(rig.results.of(blocker)[0].status == Status::done);
    }

    TEST_CASE("reader: the measured rate follows the busy-time mean, depth 1 and 2") {
        const auto expect = [](double rate, bool first, double bytes, double dt) {
            const double sample = bytes / dt;
            return first ? sample : rate + (1 - std::exp(-dt)) * (sample - rate);
        };
        SUBCASE("depth 1, with idle gaps") {
            FakeClock clock;
            TempDir tmp;
            Hook hook;
            Results results;
            ReaderFiles f;
            f.coded = {sparse_file(tmp.path, "c.bin", 16 * MiB)};
            f.part_io = hook.fn();
            f.now = clock.fn();
            hook.release_all();
            const std::vector<double> durations = {0.010, 0.020, 0.500, 0.002, 1.5};
            std::size_t i = 0;
            hook.after = [&](const PartRead&, std::size_t k) {
                const std::lock_guard lk(clock.mu);
                clock.t += durations[k];
            };
            ReaderConfig c;
            c.depth = {{disk_of(f.coded[0]), 1}};
            std::optional<Reader> reader(std::in_place, f, c);
            CHECK(reader->snapshot().drive_rate_bps[0] == 0);
            double rate = 0;
            AlignedBuffer buf(1 * MiB);
            for (i = 0; i < durations.size(); ++i) {
                reader->submit(
                    {.range = {0, 0, 1 * MiB},
                     .dst = buf.span(),
                     .priority = Priority::demand,
                     .cls = ByteClass::demand,
                     .done = results.fn()});
                results.wait(i + 1);
                rate = expect(rate, i == 0, 1 * MiB, durations[i]);
                CHECK(reader->snapshot().drive_rate_bps[0] == doctest::Approx(rate).epsilon(0.01));
                clock.set(clock.fn()() + 3.0);  // idle: not part of the busy time
            }
            reader.reset();
        }
        SUBCASE("depth 2, overlapping parts") {
            FakeClock clock;
            TempDir tmp;
            Hook hook;
            Results results;
            ReaderFiles f;
            f.coded = {sparse_file(tmp.path, "c.bin", 16 * MiB)};
            f.part_io = hook.fn();
            f.now = clock.fn();
            std::vector<double> ends;
            hook.after = [&](const PartRead&, std::size_t k) { clock.set(ends[k]); };
            ReaderConfig c;
            c.depth = {{disk_of(f.coded[0]), 2}};
            std::optional<Reader> reader(std::in_place, f, c);
            AlignedBuffer a(2 * MiB), b(1 * MiB), d(1 * MiB);
            ends = {100.1, 100.3, 100.35};
            reader->submit(
                {.range = {0, 0, 2 * MiB},
                 .dst = a.span(),
                 .priority = Priority::demand,
                 .cls = ByteClass::demand,
                 .done = results.fn()});
            reader->submit(
                {.range = {0, 4 * MiB, 1 * MiB},
                 .dst = b.span(),
                 .priority = Priority::demand,
                 .cls = ByteClass::demand,
                 .done = results.fn()});
            hook.wait_started(2);  // both started at 100.0, in either order
            const auto first = static_cast<double>(hook.starts()[0].size);
            const auto second = static_cast<double>(hook.starts()[1].size);
            CHECK(reader->snapshot().drive_rate_bps[0] == 0);
            hook.release(1);
            results.wait(1);
            double rate = expect(0, true, first, 0.1);
            CHECK(reader->snapshot().drive_rate_bps[0] == doctest::Approx(rate).epsilon(0.01));
            reader->submit(
                {.range = {0, 8 * MiB, 1 * MiB},
                 .dst = d.span(),
                 .priority = Priority::demand,
                 .cls = ByteClass::demand,
                 .done = results.fn()});  // starts at 100.1
            hook.wait_started(3);
            hook.release(1);  // the second part ends at 100.3: busy since the first's end
            results.wait(2);
            rate = expect(rate, false, second, 0.2);
            CHECK(reader->snapshot().drive_rate_bps[0] == doctest::Approx(rate).epsilon(0.01));
            hook.release(1);  // the third: started 100.1, previous end 100.3 -> 0.05 s
            results.wait(3);
            rate = expect(rate, false, 1 * MiB, 0.05);
            CHECK(reader->snapshot().drive_rate_bps[0] == doctest::Approx(rate).epsilon(0.01));
            hook.release_all();
            reader.reset();
        }
    }

    TEST_CASE("reader: drives are whole disks; the Engram drive's depth; lanes") {
        TempDir tmp;
        const fs::path coded = sparse_file(tmp.path, "coded.bin", 1 * MiB);
        const fs::path host = sparse_file(tmp.path, "host.bin", 1 * MiB);
        const fs::path engram = sparse_file(tmp.path, "engram.bin", 1 * MiB);
        const fs::path elsewhere = "/proc/self/exe";  // the test binary: usually another st_dev than TMPDIR
        const fs::path elsewhere_file = fs::canonical(elsewhere);
        const bool two_devs = dev_of(elsewhere_file) != dev_of(coded);

        const fs::path sysfs = tmp.path / "sys";
        map_dev(sysfs, dev_of(coded), "nvme9n1", true);
        if (two_devs) {
            map_dev(sysfs, dev_of(elsewhere_file), "nvme8n1", false);
        }
        ReaderFiles f;
        f.coded = {coded};
        f.host = {host};
        f.engram = engram;
        f.sysfs = sysfs;
        {
            const Reader r(f, {});
            REQUIRE(r.drives().size() == 1);  // coded and host on one disk
            CHECK(r.disk(0) == "nvme9n1");
            CHECK(r.engram_drive() == 0);
            CHECK(r.drives()[0].depth == 1);  // 2 - 1
            CHECK(r.drives()[0].rate_bps == 0);
            CHECK(r.drives()[0].card_links == 0);
            CHECK(r.lanes(Pack::coded) == 1);
            CHECK(r.lanes(Pack::host) == 1);
            CHECK(r.holds(0, Pack::host));
        }
        ReaderConfig one;
        one.depth = {{"nvme9n1", 1}};
        CHECK(Reader(f, one).drives()[0].depth == 1);
        ReaderConfig three;
        three.engram_drive_depth = 3;
        CHECK(Reader(f, three).drives()[0].depth == 3);
        CHECK(Reader(f, three).lanes(Pack::coded) == 3);

        f.host = {};
        f.engram.clear();
        {
            const Reader r(f, {});
            CHECK(r.drives()[0].depth == 2);
            CHECK(r.engram_drive() == -1);
            CHECK(r.lanes(Pack::host) == 0);
        }

        if (!two_devs) {
            MESSAGE("TMPDIR and the test binary share a device: the two-disk cases are skipped");
            return;
        }
        f.host = {elsewhere_file};
        f.engram = engram;
        ReaderConfig depths;
        depths.depth = {{"nvme8n1", 4}};
        {
            const Reader r(f, depths);
            REQUIRE(r.drives().size() == 2);
            CHECK(r.disk(1) == "nvme8n1");
            CHECK(r.drives()[0].depth == 1);
            CHECK(r.drives()[1].depth == 4);
            CHECK(r.lanes(Pack::coded) == 1);
            CHECK(r.lanes(Pack::host) == 4);
            CHECK_FALSE(r.holds(0, Pack::host));
        }
        const fs::path bare = tmp.path / "sys2";  // the binary's device unmapped: a tmpfs-like st_dev
        map_dev(bare, dev_of(coded), "nvme9n1", true);
        f.sysfs = bare;
        const Reader r(f, {});
        const dev_t e = dev_of(elsewhere_file);
        CHECK(r.disk(1) == "dev-" + std::to_string(major(e)) + ":" + std::to_string(minor(e)));
    }

    TEST_CASE("reader: a reader.depth disk that matches no drive throws, listing the drives") {
        TempDir tmp;
        const fs::path sysfs = tmp.path / "sys";
        ReaderFiles f;
        f.coded = {sparse_file(tmp.path, "coded.bin", 1 * MiB)};
        f.sysfs = sysfs;
        map_dev(sysfs, dev_of(f.coded[0]), "nvme9n1", true);
        ReaderConfig c;
        c.depth = {{"nosuch", 2}};
        try {
            const Reader r(f, c);
            FAIL("no throw");
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            CHECK(what.find("reader.depth") != std::string::npos);
            CHECK(what.find("'nosuch'") != std::string::npos);
            CHECK(what.find("nvme9n1") != std::string::npos);
        }
    }

    TEST_CASE("reader: parse_depth") {
        CHECK(parse_depth("auto").empty());
        using V = std::vector<std::pair<std::string, int>>;
        CHECK(parse_depth("nvme0n1=1") == V{{"nvme0n1", 1}});
        CHECK(parse_depth("nvme0n1=1,nvme2n1=8") == V{{"nvme0n1", 1}, {"nvme2n1", 8}});
        for (const char* bad :
             {"", "nvme0n1", "=2", "nvme0n1=0", "nvme0n1=-1", "nvme0n1=2x", "a=1,", "a=1,a=2", "Auto"}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(parse_depth(bad), std::invalid_argument);
        }
    }

    TEST_CASE("reader: pool threads run on reader.cpus; an unpinnable list warns once") {
        cpu_set_t mask;
        REQUIRE(sched_getaffinity(0, sizeof mask, &mask) == 0);
        int cpu = -1;
        for (int c = 0; c < CPU_SETSIZE && cpu < 0; ++c) {
            if (CPU_ISSET(c, &mask)) {
                cpu = c;
            }
        }
        REQUIRE(cpu >= 0);
        TempDir tmp;
        ReaderFiles f;
        f.coded = {sparse_file(tmp.path, "coded.bin", 16 * MiB)};
        std::mutex mu;
        std::vector<int> ran_on;
        std::vector<bool> mask_ok;
        f.part_io = [&](const PartRead&) {
            cpu_set_t m;
            pthread_getaffinity_np(pthread_self(), sizeof m, &m);
            const std::lock_guard lk(mu);
            ran_on.push_back(sched_getcpu());
            mask_ok.push_back(CPU_COUNT(&m) == 1 && CPU_ISSET(cpu, &m));
        };
        std::vector<std::string> warnings;
        ReaderConfig c;
        c.cpus = {cpu};
        c.depth = {{disk_of(f.coded[0]), 3}};
        c.warn = [&](std::string_view code, std::string_view) {
            if (code != "reader_uncalibrated") {  // TMPDIR's drive has no calibration file here
                warnings.emplace_back(code);
            }
        };
        {
            Reader r(f, c);
            Results results;
            AlignedBuffer buf(16 * MiB);
            r.submit(
                {.range = {0, 0, 16 * MiB},
                 .dst = buf.span(),
                 .priority = Priority::prefetch,
                 .cls = ByteClass::prefetch,
                 .done = results.fn()});
            results.wait(1);
        }
        CHECK(warnings.empty());
        REQUIRE(ran_on.size() == 4);
        for (std::size_t i = 0; i < ran_on.size(); ++i) {
            CHECK(ran_on[i] == cpu);
            CHECK(mask_ok[i]);
        }

        int offline = -1;  // a CPU below CPU_SETSIZE that is not configured
        for (int k = CPU_SETSIZE - 1; k >= 0 && offline < 0; --k) {
            if (!fs::exists("/sys/devices/system/cpu/cpu" + std::to_string(k))) {
                offline = k;
            }
        }
        REQUIRE(offline >= 0);
        c.cpus = {offline};
        {
            const Reader r(f, c);
        }
        CHECK(warnings == std::vector<std::string>{"reader_cpus_ignored"});
    }
}

TEST_SUITE("reader") {
    TEST_CASE("reader: a matching calibration entry gives the depth, the rate, the latencies; reader.depth wins") {
        namespace cal = ttiom::reader::calibration;
        TempDir tmp;
        const fs::path sysfs = tmp.path / "sys";
        ReaderFiles f;
        f.coded = {sparse_file(tmp.path, "coded.bin", 1 * MiB)};
        f.engram = sparse_file(tmp.path, "engram.bin", 1 * MiB);
        f.sysfs = sysfs;
        map_dev(sysfs, dev_of(f.coded[0]), "nvme9n1", true);
        set_identity(sysfs, "nvme9n1", "FAKE SSD", "S1");
        cal::write_entry(tmp.path, calibrated("S0", 8, 9e9));  // another drive's entry first
        cal::write_entry(tmp.path, calibrated("S1", 4, 1.5e9));
        Warnings w;
        ReaderConfig c;
        c.warn = w.fn();
        {
            const Reader r(f, c);
            REQUIRE(r.drives().size() == 1);
            CHECK(r.drives()[0].depth == 3);  // the Engram drive: 4 - 1
            CHECK(r.drives()[0].rate_bps == 1.5e9);
            CHECK(r.snapshot().drive_rate_bps[0] == 1.5e9);  // seeded, before any read
            CHECK(r.record_latency_ms(0, 18'800'640) == 14);
            CHECK(r.record_latency_ms(0, 15'069'184) == doctest::Approx(11.5).epsilon(1e-9));
        }
        f.engram.clear();
        CHECK(Reader(f, c).drives()[0].depth == 4);
        c.depth = {{"nvme9n1", 6}};
        CHECK(Reader(f, c).drives()[0].depth == 6);
        CHECK(w.got.empty());

        cal::write_entry(tmp.path, calibrated("S1", 1, 1.5e9));  // depth 1 on the Engram drive: still 1
        f.engram = tmp.path / "engram.bin";
        CHECK(Reader(f, {}).drives()[0].depth == 1);
    }

    TEST_CASE(
        "reader: an uncalibrated drive gets depth 2, rate 0 and one reader_uncalibrated naming it and its depth") {
        namespace cal = ttiom::reader::calibration;
        TempDir tmp;
        const fs::path sysfs = tmp.path / "sys";
        ReaderFiles f;
        f.coded = {sparse_file(tmp.path, "coded.bin", 1 * MiB)};
        f.sysfs = sysfs;
        map_dev(sysfs, dev_of(f.coded[0]), "nvme9n1", true);
        set_identity(sysfs, "nvme9n1", "FAKE SSD", "S1");
        cal::write_entry(tmp.path, calibrated("OTHER", 4, 1.5e9));
        Warnings w;
        ReaderConfig c;
        c.warn = w.fn();
        {
            const Reader r(f, c);
            CHECK(r.drives()[0].depth == 2);
            CHECK(r.drives()[0].rate_bps == 0);
            CHECK(r.snapshot().drive_rate_bps[0] == 0);
            CHECK(r.record_latency_ms(0, 18'800'640) == 0);
        }
        REQUIRE(w.got.size() == 1);
        CHECK(w.got[0].first == "reader_uncalibrated");
        CHECK_MESSAGE(w.got[0].second.find("nvme9n1 (depth 2)") != std::string::npos, w.got[0].second);

        // The message names the depth the drive runs at: the Engram drive's is one less.
        f.engram = f.coded[0];
        w.got.clear();
        {
            const Reader r(f, c);
            CHECK(r.drives()[0].depth == 1);
        }
        REQUIRE(w.got.size() == 1);
        CHECK_MESSAGE(w.got[0].second.find("nvme9n1 (depth 1)") != std::string::npos, w.got[0].second);
        f.engram.clear();

        const fs::path elsewhere_file = fs::canonical("/proc/self/exe");
        if (dev_of(elsewhere_file) == dev_of(f.coded[0])) {
            MESSAGE("TMPDIR and the test binary share a device: the two-drive warning case is skipped");
            return;
        }
        map_dev(sysfs, dev_of(elsewhere_file), "nvme8n1", false);
        f.host = {elsewhere_file};
        w.got.clear();
        {
            const Reader r(f, c);
            REQUIRE(r.drives().size() == 2);
        }
        REQUIRE(w.got.size() == 1);
        // cppcheck-suppress containerOutOfBounds // Reader's constructor refilled w.got (its warning callback)
        CHECK(w.got[0].first == "reader_uncalibrated");
        CHECK(w.got[0].second.find("nvme9n1") != std::string::npos);
        CHECK(w.got[0].second.find("nvme8n1") != std::string::npos);
    }

    TEST_CASE("reader: a malformed calibration file or another version throws naming the file") {
        TempDir tmp;
        ReaderFiles f;
        f.coded = {sparse_file(tmp.path, "coded.bin", 1 * MiB)};
        const fs::path file = tmp.path / ttiom::reader::calibration::kFileName;
        for (const char* text : {"{oops", R"({"version": 2, "drives": []})"}) {
            CAPTURE(text);
            std::ofstream(file, std::ios::trunc) << text;
            try {
                const Reader r(f, {});
                FAIL("no throw");
            } catch (const std::runtime_error& e) {
                CHECK_MESSAGE(std::string(e.what()).find(file.string()) != std::string::npos, e.what());
            }
        }
    }
}

namespace {

// Two copies of one coded file on two fake disks (disk_of): <tmp>/a/coded.bin on fake0n1, the symlink <tmp>/b/coded.bin
// to it on fake1n1; one lane each, the hook on every part, 1 MiB parts (005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES).
struct Copies {
    TempDir tmp;
    std::array<fs::path, 2> file;
    Hook hook;
    Results results;
    std::optional<Reader> reader;
    std::vector<AlignedBuffer> buffers;

    // tweak: changes the files and config before the reader is built.
    explicit Copies(
        bool round_robin,
        std::uint64_t size = 8 * MiB,
        const std::function<void(ReaderFiles&, ReaderConfig&)>& tweak = {}) {
        fs::create_directories(tmp.path / "a");
        fs::create_directories(tmp.path / "b");
        file[0] = sparse_file(tmp.path / "a", "coded.bin", size);
        file[1] = tmp.path / "b" / "coded.bin";
        fs::create_symlink(file[0], file[1]);
        ReaderFiles f;
        f.coded = {file[0], file[1]};
        f.sysfs = tmp.path / "sys";
        f.disk_of = [a = tmp.path / "a"](const fs::path& p) { return p.parent_path() == a ? "fake0n1" : "fake1n1"; };
        f.part_io = hook.fn();
        ReaderConfig c;
        c.depth = {{"fake0n1", 1}, {"fake1n1", 1}};
        c.part_bytes = 1 * MiB;
        c.round_robin = round_robin;
        if (tweak) {
            tweak(f, c);
        }
        reader.emplace(f, c);
    }
    Copies(const Copies&) = delete;
    Copies& operator=(const Copies&) = delete;
    ~Copies() {
        hook.release_all();
        reader.reset();
    }
    Reader& r() {
        REQUIRE(reader);
        return *reader;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    }
    Ticket read(std::uint64_t offset, std::uint64_t size, Priority p, ByteClass c) {
        buffers.emplace_back(size);
        return r().submit(
            {.range = {0, offset, size}, .dst = buffers.back().span(), .priority = p, .cls = c, .done = results.fn()});
    }
    // The starts on one drive, in order.
    std::vector<Started> on(int drive) {
        std::vector<Started> out;
        for (const auto& s : hook.starts()) {
            if (s.drive == drive) {
                out.push_back(s);
            }
        }
        return out;
    }
};

// A fake sysfs PCI tree under <sysfs> for Copies' disks (005-SSD-STREAMING/HOST-TIER/REPLICAS/SHARED-LINK § Flag):
// fake0n1's controller below 00:01.4, fake1n1's and card 0's below 00:02.1; with_card: the tenstorrent class link.
void fake_links(const fs::path& sysfs, bool with_card) {
    const fs::path root = sysfs / "devices/pci0000:00";
    const fs::path nvme0 = root / "0000:00:01.4/0000:02:00.0/nvme/nvme0";
    const fs::path nvme1 = root / "0000:00:02.1/0000:04:00.0/0000:05:00.0/nvme/nvme1";
    const fs::path card = root / "0000:00:02.1/0000:04:00.0/0000:05:08.0/0000:0b:00.0";
    for (const auto& d : {nvme0, nvme1, card}) {
        fs::create_directories(d);
    }
    fs::create_directories(sysfs / "block/fake0n1");
    fs::create_directories(sysfs / "block/fake1n1");
    fs::create_symlink(nvme0, sysfs / "block/fake0n1/device");
    fs::create_symlink(nvme1, sysfs / "block/fake1n1/device");
    if (with_card) {
        fs::create_directories(sysfs / "class/tenstorrent/tenstorrent!0");
        fs::create_symlink(card, sysfs / "class/tenstorrent/tenstorrent!0/device");
    }
}

// Copies with fake_links and cfg.cards = cards.
auto linked(bool with_card, std::vector<int> cards) {
    return [with_card, cards = std::move(cards)](ReaderFiles& f, ReaderConfig& c) {
        fake_links(f.sysfs, with_card);
        c.cards = cards;
    };
}

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("reader shared link: card_links from sysfs; none without the card class or cards; > 32 cards throw") {
        {
            Copies c(false, 8 * MiB, linked(true, {0}));
            REQUIRE(c.r().drives().size() == 2);
            CHECK(c.r().drives()[0].card_links == 0);
            CHECK(c.r().drives()[1].card_links == 1);
        }
        {
            Copies c(false, 8 * MiB, linked(false, {0}));
            CHECK(c.r().drives()[0].card_links == 0);
            CHECK(c.r().drives()[1].card_links == 0);
        }
        {
            Copies c(false, 8 * MiB, linked(true, {}));
            CHECK(c.r().drives()[0].card_links == 0);
            CHECK(c.r().drives()[1].card_links == 0);
        }
        CHECK_THROWS_AS(Copies(false, 8 * MiB, linked(true, std::vector<int>(33, 0))), std::invalid_argument);
    }

    TEST_CASE("reader shared link: during_upload at submit follows card 0's count; uploading checks the card") {
        Copies c(false, 8 * MiB, linked(true, {0}));
        const Ticket before = c.read(0, 4096, Priority::demand, ByteClass::demand);  // held until after the true
        c.hook.wait_started(1);
        c.r().uploading(0, true);
        c.hook.release(1);
        const Ticket on1 = c.read(0, 4096, Priority::demand, ByteClass::demand);
        c.r().uploading(0, true);
        c.r().uploading(0, false);
        const Ticket on2 = c.read(0, 4096, Priority::demand, ByteClass::demand);
        c.r().uploading(0, false);
        const Ticket off = c.read(0, 4096, Priority::demand, ByteClass::demand);
        c.hook.release_all();
        c.results.wait(4);
        const auto flag = [&](Ticket t) {
            const auto r = c.results.of(t);
            REQUIRE(r.size() == 1);
            CHECK(r[0].status == Status::done);
            return r[0].during_upload;
        };
        CHECK_FALSE(flag(before));
        CHECK(flag(on1));
        CHECK(flag(on2));
        CHECK_FALSE(flag(off));
        CHECK_THROWS_AS(c.r().uploading(1, true), std::out_of_range);
        CHECK_THROWS_AS(c.r().uploading(-1, true), std::out_of_range);
    }

    TEST_CASE("reader copies: a 3-part prefetch on two empty drives of equal rate uses both, each its own copy") {
        Copies c(false);
        c.hook.release_all();
        const Ticket t = c.read(0, 3 * MiB, Priority::prefetch, ByteClass::prefetch);
        const auto r = c.results.wait(1);
        CHECK(r[0].ticket == t);
        CHECK(r[0].status == Status::done);
        CHECK(r[0].bytes == 3 * MiB);
        REQUIRE(c.r().drives().size() == 2);
        CHECK(c.r().disk(0) == "fake0n1");
        CHECK(c.r().disk(1) == "fake1n1");
        CHECK(c.r().lanes(Pack::coded) == 2);
        // Placed one by one: drive 0 (a tie), drive 1 (drive 0 has 1 MiB queued), drive 0 (a tie again).
        const auto s0 = c.on(0), s1 = c.on(1);
        REQUIRE(s0.size() == 2);
        REQUIRE(s1.size() == 1);
        CHECK(s0[0].offset == 0);
        CHECK(s1[0].offset == 1 * MiB);
        CHECK(s0[1].offset == 2 * MiB);
        for (const auto& s : s0) {
            CHECK(s.file == c.file[0]);
        }
        CHECK(s1[0].file == c.file[1]);
        const auto stats = c.r().stats();
        REQUIRE(stats.drive_bytes.size() == 2);
        CHECK(stats.drive_bytes[0][static_cast<std::size_t>(ByteClass::prefetch)] == 2 * MiB);
        CHECK(stats.drive_bytes[1][static_cast<std::size_t>(ByteClass::prefetch)] == 1 * MiB);
        CHECK(stats.drive_rate_bps.size() == 2);
        CHECK(c.r().snapshot().queued == std::array<std::uint64_t, 3>{});
    }

    TEST_CASE("reader copies: raise moves a read's parts on both drives before a Promotion queued earlier on each") {
        Copies c(
            true);  // round robin: blocker 0 -> 0, blocker 1 -> 1, Promotion -> 0, 1, the prefetch's parts 0, 1, 0, 1
        const Ticket b0 = c.read(0, 4096, Priority::demand, ByteClass::demand);
        const Ticket b1 = c.read(0, 4096, Priority::demand, ByteClass::demand);
        c.hook.wait_started(2);
        const Ticket p = c.read(4 * MiB, 2 * MiB, Priority::promotion, ByteClass::promotion);
        const Ticket j = c.read(0, 4 * MiB, Priority::prefetch, ByteClass::prefetch);
        CHECK(c.r().snapshot().queued[2] == 4 * MiB);
        c.r().raise(j, Priority::demand);
        CHECK(c.r().snapshot().queued[0] == 4 * MiB);
        CHECK(c.r().snapshot().queued[2] == 0);
        c.hook.release_all();
        c.results.wait(4);
        for (const int d : {0, 1}) {
            CAPTURE(d);
            const auto s = c.on(d);
            REQUIRE(s.size() == 4);
            CHECK(s[0].ticket == (d == 0 ? b0 : b1));
            CHECK(s[1].ticket == j);
            CHECK(s[2].ticket == j);
            CHECK(s[3].ticket == p);
        }
        const auto r = c.results.of(j);
        REQUIRE(r.size() == 1);
        CHECK(r[0].status == Status::done);
        CHECK(r[0].bytes == 4 * MiB);
        CHECK(c.results.of(p).size() == 1);
        CHECK(c.r().snapshot().queued == std::array<std::uint64_t, 3>{});
    }

    TEST_CASE("reader copies: a cancel starts none of its unstarted parts on any drive; done once") {
        SUBCASE("none started") {
            Copies c(true);
            const Ticket b0 = c.read(0, 4096, Priority::demand, ByteClass::demand);
            const Ticket b1 = c.read(0, 4096, Priority::demand, ByteClass::demand);
            c.hook.wait_started(2);
            const Ticket j = c.read(0, 4 * MiB, Priority::prefetch, ByteClass::prefetch);
            CHECK_FALSE(c.r().cancel(j));
            CHECK(c.r().snapshot().queued == std::array<std::uint64_t, 3>{});
            c.hook.release_all();
            c.results.wait(3);
            c.reader.reset();
            CHECK(c.hook.starts().size() == 2);
            const auto r = c.results.of(j);
            REQUIRE(r.size() == 1);
            CHECK(r[0].status == Status::cancelled);
            CHECK(r[0].bytes == 0);
            CHECK(c.results.of(b0).size() == 1);
            CHECK(c.results.of(b1).size() == 1);
        }
        SUBCASE("one part in flight on the other drive") {
            Copies c(true);
            const Ticket b = c.read(0, 4096, Priority::demand, ByteClass::demand);  // drive 0
            c.hook.wait_started(1);
            const Ticket j = c.read(0, 4 * MiB, Priority::prefetch, ByteClass::prefetch);  // drives 1, 0, 1, 0
            c.hook.wait_started(2);
            CHECK(c.hook.starts()[1].drive == 1);
            CHECK(c.r().cancel(j));
            CHECK(c.r().snapshot().queued == std::array<std::uint64_t, 3>{});
            c.hook.release_all();
            c.results.wait(2);
            c.reader.reset();
            CHECK(c.hook.starts().size() == 2);
            const auto r = c.results.of(j);
            REQUIRE(r.size() == 1);
            CHECK(r[0].status == Status::cancelled);
            CHECK(r[0].bytes == 1 * MiB);
            CHECK(c.results.of(b).size() == 1);
        }
    }

    TEST_CASE("reader copies: a failed part on one drive stops the read's unstarted parts on the other; done once") {
        Copies c(true);
        std::mutex mu;
        std::condition_variable cv;
        bool go = false;
        Ticket b = 0, j = 0;
        c.hook.after = [&](const PartRead& p, std::size_t) {
            std::unique_lock lk(mu);
            if (p.ticket == b) {
                cv.wait(lk, [&] { return go; });  // holds drive 0's lane until the read has failed
            } else if (p.ticket == j) {
                throw std::runtime_error("injected");
            }
        };
        {
            const std::lock_guard lk(mu);
            b = c.read(0, 4096, Priority::demand, ByteClass::demand);  // drive 0
        }
        c.hook.release_all();
        c.hook.wait_started(1);
        {
            const std::lock_guard lk(mu);
            j = c.read(0, 4 * MiB, Priority::prefetch, ByteClass::prefetch);  // drives 1, 0, 1, 0
        }
        const auto r = c.results.wait(1);
        CHECK(r[0].ticket == j);
        CHECK(r[0].status == Status::failed);
        CHECK(r[0].bytes == 0);
        CHECK(c.r().snapshot().queued == std::array<std::uint64_t, 3>{});
        {
            const std::lock_guard lk(mu);
            go = true;
        }
        cv.notify_all();
        c.results.wait(2);
        c.reader.reset();
        CHECK(c.hook.starts().size() == 2);
        CHECK(c.results.of(j).size() == 1);
        CHECK(c.results.of(b).size() == 1);
    }

    TEST_CASE("reader copies: the destructor with parts queued on both drives runs every done once") {
        Copies c(true);
        const Ticket b0 = c.read(0, 4096, Priority::demand, ByteClass::demand);
        const Ticket b1 = c.read(0, 4096, Priority::demand, ByteClass::demand);
        c.hook.wait_started(2);
        const Ticket j = c.read(0, 4 * MiB, Priority::prefetch, ByteClass::prefetch);
        const Ticket k = c.read(0, 2 * MiB, Priority::promotion, ByteClass::promotion);
        CHECK_FALSE(c.r().cancel(k));
        std::thread closer([&] { c.reader.reset(); });
        c.hook.release_all();
        closer.join();
        for (const Ticket x : {b0, b1, j, k}) {
            CHECK(c.results.of(x).size() == 1);
        }
        CHECK(c.results.got.size() == 4);
    }
}

TEST_SUITE("reader") {
    TEST_CASE("reader cache: demand, cache, Promotion, prefetch on one held lane, FIFO inside a priority") {
        Rig rig(1 * MiB);
        rig.read(0, 4096, Priority::prefetch, ByteClass::prefetch);
        rig.hook.wait_started(1);
        const Ticket pf = rig.read(4096, 4096, Priority::prefetch, ByteClass::prefetch);
        const Ticket pr = rig.read(8192, 4096, Priority::promotion, ByteClass::promotion);
        const Ticket c1 = rig.cache_read(0, 4096);
        const Ticket d = rig.read(12288, 4096, Priority::demand, ByteClass::demand);
        const Ticket c2 = rig.cache_read(4096, 4096);
        CHECK(rig.r().snapshot().queued == std::array<std::uint64_t, 3>{4096, 4096, 4096});  // cache bytes left out
        rig.hook.release_all();
        rig.results.wait(6);
        const auto s = rig.hook.starts();
        REQUIRE(s.size() == 6);
        const std::vector<Ticket> want = {d, c1, c2, pr, pf};
        for (std::size_t i = 0; i < want.size(); ++i) {
            CHECK(s[i + 1].ticket == want[i]);
        }
    }

    TEST_CASE("reader cache: parts of part_bytes on the dir's drive, a short last part, the file's bytes") {
        TempDir tmp;
        fs::create_directories(tmp.path / "cache");
        const std::uint64_t part = 64 * KiB, size = 3 * part + 1000;
        const fs::path file = pattern_file(tmp.path / "cache", 4 * part);
        std::vector<std::byte> want(size);
        std::ifstream(file, std::ios::binary)
            .read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(size));
        Hook hook;
        hook.release_all();
        hook.after = [](const PartRead& p, std::size_t) {
            CHECK(p.cache);
            p.file.read(p.offset, p.dst);
        };
        ReaderFiles f;
        f.coded = {sparse_file(tmp.path, "coded.bin", 1 * MiB)};
        f.part_io = hook.fn();
        ReaderConfig c;
        c.part_bytes = part;
        c.cache_dirs = {tmp.path / "cache"};
        Results results;
        AlignedBuffer buf(size);
        {
            Reader reader(f, c);
            const ttiom::io::DirectReader object(file);
            const Ticket t = reader.submit(
                CacheRead{.file = object, .dir = 0, .offset = 0, .dst = buf.span().first(size), .done = results.fn()});
            const auto r = results.wait(1);
            CHECK(r[0].ticket == t);
            CHECK(r[0].status == Status::done);
            CHECK(r[0].bytes == size);
            CHECK(reader.cache_drive(0) == 0);
            CHECK(reader.stats().bytes[static_cast<std::size_t>(ByteClass::cache)] == size);
        }
        const auto s = hook.starts();
        REQUIRE(s.size() == 4);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(s[i].offset == i * part);
            CHECK(s[i].size == (i < 3 ? part : 1000));
            CHECK(s[i].drive == 0);
            CHECK(s[i].file == file);
        }
        CHECK(std::memcmp(buf.data(), want.data(), size) == 0);
    }

    TEST_CASE("reader cache: a demand read waits at most for the cache part in service") {
        Rig rig(16 * MiB, 1, 1 * MiB);
        const Ticket c = rig.cache_read(0, 4 * MiB);
        rig.hook.wait_started(1);
        const Ticket d = rig.read(0, 4096, Priority::demand, ByteClass::demand);
        rig.hook.release(1);
        rig.hook.wait_started(2);
        const auto s = rig.hook.starts();
        CHECK(s[0].ticket == c);
        CHECK(s[1].ticket == d);
        rig.hook.release_all();
        rig.results.wait(2);
        CHECK(rig.results.of(c)[0].bytes == 4 * MiB);
    }

    TEST_CASE("reader cache: submit refuses an unknown dir, unaligned offset or dst, empty dst, a range past the end") {
        Rig rig(1 * MiB);
        AlignedBuffer buf(2 * MiB);
        const ttiom::io::DirectReader object(sparse_file(rig.tmp.path / "cache", "o.bin", 1 * MiB));
        const auto submit = [&](std::uint32_t dir, std::uint64_t offset, std::span<std::byte> dst) {
            return rig.r().submit(CacheRead{.file = object, .dir = dir, .offset = offset, .dst = dst, .done = {}});
        };
        CHECK_THROWS_AS(submit(1, 0, buf.span().first(4096)), std::invalid_argument);
        CHECK_THROWS_AS(submit(0, 100, buf.span().first(4096)), std::invalid_argument);
        CHECK_THROWS_AS(submit(0, 0, buf.span().subspan(8, 4096)), std::invalid_argument);
        CHECK_THROWS_AS(submit(0, 0, buf.span().first(0)), std::invalid_argument);
        CHECK_THROWS_AS(submit(0, 1 * MiB - 4096, buf.span().first(4097)), std::invalid_argument);
        CHECK_THROWS_AS(submit(0, 2 * MiB, buf.span().first(4096)), std::invalid_argument);
        CHECK(rig.hook.starts().empty());
        rig.hook.release_all();
        submit(0, 1 * MiB - 4096, buf.span().first(4096));  // the last page: valid
        rig.r().submit(
            CacheRead{.file = object, .dir = 0, .offset = 0, .dst = buf.span().first(100), .done = rig.results.fn()});
        rig.results.wait(1);
    }

    TEST_CASE("reader cache: stats count completed cache parts of failed and cancelled reads; raise, cancel, fail") {
        Rig rig(16 * MiB, 1, 1 * MiB);
        rig.hook.after = [](const PartRead& p, std::size_t i) {
            if (i == 5) {  // the second part of the failing read
                CHECK(p.cache);
                throw std::runtime_error("injected");
            }
        };
        const Ticket blocker = rig.read(0, 4096, Priority::demand, ByteClass::demand);
        rig.hook.wait_started(1);
        const Ticket raised = rig.cache_read(0, 2 * MiB);  // raised to demand: before the queued Promotion
        const Ticket pr = rig.read(1 * MiB, 4096, Priority::promotion, ByteClass::promotion);
        rig.r().raise(raised, Priority::promotion);  // lower: nothing
        rig.r().raise(raised, Priority::demand);
        CHECK(rig.r().snapshot().queued[0] == 2 * MiB);
        rig.hook.release(3);  // the blocker and the raised read's two parts
        rig.hook.wait_started(4);
        CHECK(rig.hook.starts()[3].ticket == pr);
        rig.hook.release(1);
        rig.results.wait(3);
        const Ticket failing = rig.cache_read(0, 3 * MiB);
        rig.hook.wait_started(5);
        rig.hook.release(1);
        rig.hook.wait_started(6);
        rig.hook.release(1);  // index 5 throws
        rig.results.wait(4);
        const Ticket cancelled = rig.cache_read(4 * MiB, 3 * MiB);
        rig.hook.wait_started(7);
        CHECK(rig.r().cancel(cancelled));
        rig.hook.release_all();
        rig.results.wait(5);
        const ReaderStats st = rig.r().stats();
        CHECK(st.bytes[static_cast<std::size_t>(ByteClass::cache)] == 4 * MiB);
        CHECK(st.drive_bytes[0][static_cast<std::size_t>(ByteClass::cache)] == 4 * MiB);
        rig.reader.reset();
        const auto one = [&](Ticket t, Status st, std::uint64_t bytes) {
            const auto r = rig.results.of(t);
            REQUIRE(r.size() == 1);
            CHECK(r[0].status == st);
            CHECK(r[0].bytes == bytes);
        };
        one(blocker, Status::done, 4096);
        one(raised, Status::done, 2 * MiB);
        one(failing, Status::failed, 1 * MiB);
        one(cancelled, Status::cancelled, 1 * MiB);
        CHECK(rig.hook.starts().size() == 7);
    }
}

TEST_SUITE("reader") {
    TEST_CASE("reader cache: a dir on a disk with no pack gets a drive after the pack drives, hidden from the Policy") {
        Warnings w;
        Copies c(false, 8 * MiB, [&](ReaderFiles& f, ReaderConfig& cfg) {
            fs::create_directories(f.sysfs.parent_path() / "c");
            cfg.cache_dirs = {f.sysfs.parent_path() / "c", f.sysfs.parent_path() / "a"};
            f.disk_of = [root = f.sysfs.parent_path()](const fs::path& p) {
                return p == root / "c"                                    ? "fake2n1"
                       : p.parent_path() == root / "a" || p == root / "a" ? "fake0n1"
                                                                          : "fake1n1";
            };
            cfg.depth.emplace_back("fake2n1", 3);  // a depth for a cache-only disk is valid
            cfg.warn = w.fn();
        });
        REQUIRE(c.r().drives().size() == 2);
        REQUIRE(c.r().all_drives().size() == 3);
        CHECK(c.r().all_drives()[2].depth == 3);
        CHECK(c.r().disk(2) == "fake2n1");
        CHECK(c.r().cache_drive(0) == 2);
        CHECK(c.r().cache_drive(1) == 0);
        CHECK_THROWS_AS(c.r().cache_drive(2), std::out_of_range);
        CHECK(c.r().snapshot().drive_rate_bps.size() == 2);
        CHECK(c.r().lanes(Pack::coded) == 2);
        REQUIRE(w.got.size() == 1);
        CHECK(w.got[0].first == "reader_uncalibrated");
        CHECK(w.got[0].second.find("fake2n1") == std::string::npos);  // that warning is about pack drives
        const ttiom::io::DirectReader object(sparse_file(c.tmp.path / "c", "o.bin", 2 * MiB));
        c.buffers.emplace_back(2 * MiB);
        c.r().submit(
            CacheRead{.file = object, .dir = 0, .offset = 0, .dst = c.buffers.back().span(), .done = c.results.fn()});
        c.hook.wait_started(1);
        CHECK(c.r().snapshot().queued == std::array<std::uint64_t, 3>{});  // one part queued, left out
        c.hook.release_all();
        c.results.wait(1);
        const auto s = c.r().stats();
        REQUIRE(s.drive_bytes.size() == 3);
        CHECK(s.drive_bytes[2][static_cast<std::size_t>(ByteClass::cache)] == 2 * MiB);
        CHECK(c.on(2).size() == 2);
    }
}

TEST_SUITE("reader") {
    // SSD-READS: the engine's read interface (src/engine/cache_reads.hpp) over a real Reader and real files.
    TEST_CASE("reader cache: ReaderObjectReader reads files of two dirs byte-exact; done(false) for a bad file") {
        TempDir tmp;
        // b nested in a, on a disk of its own: the longest prefix wins, seen by the drive that reads it
        const fs::path a = tmp.path / "a", b = tmp.path / "a" / "b";
        fs::create_directories(b);
        const std::uint64_t size = 3 * 64 * KiB;
        const fs::path fa = pattern_file(a, size);
        fs::copy_file(fa, b / "object.bin");
        ReaderFiles f;
        f.coded = {sparse_file(tmp.path, "coded.bin", 1 * MiB)};
        f.disk_of = [b](const fs::path& p) { return p == b ? "fake1n1" : "fake0n1"; };
        ReaderConfig c;
        c.part_bytes = 64 * KiB;
        c.cache_dirs = {a, b};
        std::vector<std::byte> want(size);
        std::ifstream(fa, std::ios::binary)
            .read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(size));
        Reader reader(f, c);
        ttiom::engine::ReaderObjectReader objects(reader, {a, b});
        Results results;  // only the latch: ticket 0 stands for "ok", 1 for "failed"
        const auto done = [&](bool ok) {
            results.fn()({.ticket = ok ? 0u : 1u, .status = {}, .bytes = 0, .queue_ms = 0, .read_ms = 0});
        };
        AlignedBuffer ba(size), bb(size - 4096);
        CHECK(objects.read(fa, 0, ba.span(), done) != 0);
        CHECK(objects.read(b / "object.bin", 4096, bb.span(), done) != 0);
        AlignedBuffer bad(4096);
        CHECK(objects.read(a / "missing.bin", 0, bad.span(), done) == 0);
        CHECK(objects.read(tmp.path / "coded.bin", 0, bad.span(), done) == 0);  // outside the dirs
        CHECK(objects.read(fa, size, bad.span(), done) == 0);                   // past the end
        objects.cancel(0);
        const auto r = results.wait(5);
        CHECK(std::count_if(r.begin(), r.end(), [](const ReadResult& x) { return x.ticket == 0; }) == 2);
        CHECK(std::memcmp(ba.data(), want.data(), size) == 0);
        CHECK(std::memcmp(bb.data(), want.data() + 4096, size - 4096) == 0);
        const ReaderStats s = reader.stats();
        CHECK(s.bytes[static_cast<std::size_t>(ByteClass::cache)] == 2 * size - 4096);
        REQUIRE(reader.cache_drive(0) != reader.cache_drive(1));
        const auto cache_bytes = [&](std::uint32_t dir) {
            return s.drive_bytes.at(reader.cache_drive(dir))[static_cast<std::size_t>(ByteClass::cache)];
        };
        CHECK(cache_bytes(0) == size);
        CHECK(cache_bytes(1) == size - 4096);
    }
}
