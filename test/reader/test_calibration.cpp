// SPDX-License-Identifier: Apache-2.0

// reader::calibration (005-SSD-STREAMING/HOST-TIER/READER-CALIBRATION acceptance.md): the choice rule on
// research/ssd-throughput.md's rows, the latency interpolation, the sweep over a sparse temp file, the drive key on a
// fake sysfs tree, the calibration file's read and merged atomic write, and run() over sparse pack copies.

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "reader/calibration.hpp"
#include "reader_test.hpp"

namespace fs = std::filesystem;
using namespace ttiom::reader::calibration;
using ttiom::reader::ReaderFiles;
using ttiom::test::reader::dev_of;
using ttiom::test::reader::map_dev;
using ttiom::test::reader::set_identity;
using ttiom::test::reader::TempDir;

namespace {

// The sweeps' window S per point. A sweep keeps only reads that end inside S, and a point with none throws. The first
// read of each thread touches its fresh 18,800,640 B buffer: 11-14 ms at depth 8 and 29-46 ms at depth 16 in the
// default build, 77-83 ms and 134-166 ms under TSan (2026-11-21, load 15), ~6x and so beyond
// TTIOM_TEST_TIMEOUT_FACTOR's 3. A sanitizer build (factor > 1) gets 2 x 0.05 s x the factor: 0.3 s under TSan, ≥ 1.8x
// its worst first read. That is the first try only: a thread descheduled for ~40 ms on a loaded machine still misses
// it (005-SSD-STREAMING/READER-CALIBRATION-DEPTH2-FLAKY: "no read of 18800640 B at depth 2 ended within 0.050000 s" at
// load 50), so the sweeping cases double S on a missed point (with_window).
constexpr double kSweepSeconds = TTIOM_TEST_TIMEOUT_FACTOR == 1 ? 0.05 : 0.1 * TTIOM_TEST_TIMEOUT_FACTOR;

// Calls f(S) for S = kSweepSeconds, 2S, … (kWindowTries tries) while it throws only because a point kept no read (the
// "ended within" error of run(), or of `f` for a sweep), with a MESSAGE naming the try, S and the load; every other
// error, and the last try's, propagates. A missed window writes no calibration file, so a repeat starts clean.
constexpr int kWindowTries = 5;  // 0.05 … 0.8 s in the default build: 16x the window, ~50x a quiet first read

std::string loadavg() {
    std::ifstream in("/proc/loadavg");
    std::string one, five, fifteen;
    in >> one >> five >> fifteen;
    return one + " " + five + " " + fifteen;
}

template <class F>
auto with_window(F&& f) {
    double s = kSweepSeconds;
    for (int i = 1;; ++i, s *= 2) {
        try {
            return f(s);
        } catch (const std::runtime_error& e) {
            if (i == kWindowTries || std::string(e.what()).find(" ended within ") == std::string::npos) {
                throw;
            }
            MESSAGE(
                "window try " << i << " of " << kWindowTries << " missed at S = " << s << " s (load " << loadavg()
                              << "): " << std::string(e.what()));
        }
    }
}

// One 18,800,640 B row of ssd-throughput.md § Results: GB/s at depths 1, 2, 4, 8, 16.
std::vector<Point> row(const std::vector<double>& gbps) {
    std::vector<Point> out;
    out.reserve(gbps.size());
    for (std::size_t i = 0; i < gbps.size(); ++i) {
        out.push_back(
            {.bytes = kChoiceBytes, .depth = kDepths[i], .rate_bps = gbps[i] * 1e9, .p50_ms = 1, .p99_ms = 2});
    }
    return out;
}

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// <dir>/device/model and device/serial as sysfs writes them (padded, newline-terminated).
void fake_disk(const fs::path& dir, const std::string& model, const std::string& serial) {
    fs::create_directories(dir / "device");
    if (!model.empty()) {
        std::ofstream(dir / "device/model") << model << "    \n";
    }
    if (!serial.empty()) {
        std::ofstream(dir / "device/serial") << "  " << serial << "\n";
    }
}

Entry entry(const std::string& serial, int depth) {
    return {
        .model = "INTEL SSDPEKNW020T8",
        .serial = serial,
        .disk = "nvme0n1",
        .depth = depth,
        .rate_bps = 1.31e9,
        .latency = {{9'125'888, 8}, {18'800'640, 14}},
        .points = {{.bytes = 18'800'640, .depth = 1, .rate_bps = 1.31e9, .p50_ms = 14, .p99_ms = 18}},
        .seconds = 5,
        .time = "2026-11-20T12:00:00Z",
        .ttiom = "ttiom 0.1.0 (abc, tt-metal def)"};
}

// A sparse file of `size` bytes in a new directory <dir>/<sub> (nothing written).
fs::path sparse_copy(const fs::path& dir, const std::string& sub, std::uint64_t size) {
    fs::create_directories(dir / sub);
    const fs::path p = dir / sub / "pack.bin";
    const int fd = ::open(p.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(::ftruncate(fd, static_cast<off_t>(size)) == 0);
    ::close(fd);
    return p;
}

void check_throws_naming(const fs::path& dir, const std::string& what) {
    try {
        (void)read_file(dir);
        FAIL("no throw: " << what);
    } catch (const std::runtime_error& e) {
        CHECK_MESSAGE(std::string(e.what()).find(std::string(kFileName)) != std::string::npos, e.what());
    }
}

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("calibration: the choice rule on research's rows; a tie at the peak picks the shallower depth") {
        const Choice a = choose(row({1.31, 1.34, 1.32, 1.28, 1.21}));  // nvme0n1, 660p
        CHECK(a.depth == 1);
        CHECK(a.rate_bps == doctest::Approx(1.31e9));
        const Choice b = choose(row({1.38, 1.47, 1.46, 1.31, 1.24}));  // nvme2n1, 660p
        CHECK(b.depth == 1);
        CHECK(b.rate_bps == doctest::Approx(1.38e9));
        const Choice c = choose(row({0.94, 1.62, 3.11, 3.46, 3.58}));  // nvme1n1, SN3000, first sweep
        CHECK(c.depth == 8);
        CHECK(c.rate_bps == doctest::Approx(3.46e9));
        const Choice tie = choose(row({0.5, 0.8, 2.0, 2.0, 1.0}));
        CHECK(tie.depth == 4);
    }

    TEST_CASE("calibration: latencies are the shallowest depth's p50 per size; the depth uses 18,800,640 B") {
        std::vector<Point> points = row({1.31, 1.34, 1.32, 1.28, 1.21});
        points[0].p50_ms = 14;
        points.push_back({.bytes = 9'125'888, .depth = 1, .rate_bps = 9e8, .p50_ms = 8, .p99_ms = 9});
        points.push_back(
            {.bytes = 9'125'888, .depth = 2, .rate_bps = 9e9, .p50_ms = 3, .p99_ms = 4});  // not the key size
        points.push_back({.bytes = 11'337'728, .depth = 1, .rate_bps = 1e9, .p50_ms = 9, .p99_ms = 10});
        const Choice ch = choose(points);
        CHECK(ch.depth == 1);
        REQUIRE(ch.latency.size() == 3);
        CHECK(ch.latency[0].bytes == 9'125'888);
        CHECK(ch.latency[0].p50_ms == 8);
        CHECK(ch.latency[1].bytes == 11'337'728);
        CHECK(ch.latency[1].p50_ms == 9);
        CHECK(ch.latency[2].bytes == 18'800'640);
        CHECK(ch.latency[2].p50_ms == 14);

        // Without 18,800,640 B points (a file smaller than one record): the largest swept size chooses.
        const std::vector<Point> small = {
            {.bytes = 65536, .depth = 1, .rate_bps = 1e9, .p50_ms = 1, .p99_ms = 1},
            {.bytes = 65536, .depth = 2, .rate_bps = 3e9, .p50_ms = 1, .p99_ms = 1},
            {.bytes = 131072, .depth = 1, .rate_bps = 2e9, .p50_ms = 1, .p99_ms = 1},
            {.bytes = 131072, .depth = 2, .rate_bps = 2.1e9, .p50_ms = 1, .p99_ms = 1}};
        CHECK(choose(small).depth == 1);
    }

    TEST_CASE("calibration: interpolation exact at the points, linear between, extrapolated past the ends") {
        const std::vector<Latency> table = {{9'125'888, 8}, {11'337'728, 9}, {18'800'640, 14}};
        CHECK(interpolate(table, 9'125'888) == 8);
        CHECK(interpolate(table, 11'337'728) == 9);
        CHECK(interpolate(table, 18'800'640) == 14);
        CHECK(interpolate(table, 15'069'184) == doctest::Approx(11.5).epsilon(1e-9));
        // Past the ends: the outer segments' lines.
        const double low_slope = 1.0 / (11'337'728.0 - 9'125'888.0);
        CHECK(interpolate(table, 8'000'000) == doctest::Approx(8 - low_slope * (9'125'888.0 - 8e6)).epsilon(1e-9));
        const double high_slope = 5.0 / (18'800'640.0 - 11'337'728.0);
        CHECK(interpolate(table, 20'000'000) == doctest::Approx(14 + high_slope * (2e7 - 18'800'640.0)).epsilon(1e-9));
        CHECK(interpolate(std::vector<Latency>{{1000, 3}}, 5000) == 3);
        CHECK(interpolate({}, 5000) == 0);
    }
}

TEST_SUITE("reader") {
    TEST_CASE("calibration: the sweep over a sparse temp file, O_DIRECT where allowed; a size past the file skipped") {
        TempDir tmp;
        const fs::path file = tmp.path / "pack.bin";
        {
            const int fd = ::open(file.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
            REQUIRE(fd >= 0);
            REQUIRE(::ftruncate(fd, static_cast<off_t>(8 * MiB)) == 0);  // sparse: nothing written
            ::close(fd);
        }
        const ttiom::io::DirectReader reader(file);
        const int probe = ::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (probe >= 0) {
            ::close(probe);
            CHECK(reader.direct());
        }
        const std::vector<std::uint64_t> sizes = {64 * KiB, 128 * KiB, 16 * MiB};
        const std::vector<int> depths = {1, 2};
        std::vector<Point> seen;
        double window = 0;
        const std::vector<Point> points = with_window([&](double s) {
            seen.clear();
            window = s;
            std::vector<Point> ps = sweep(reader, sizes, depths, s, [&](const Point& p) { seen.push_back(p); });
            for (const Point& p : ps) {
                if (p.rate_bps == 0) {  // sweep() keeps a rate-0 point; run() would throw on it
                    throw std::runtime_error(
                        "no read of " + std::to_string(p.bytes) + " B at depth " + std::to_string(p.depth) +
                        " ended within " + std::to_string(s) + " s");
                }
            }
            return ps;
        });
        REQUIRE(points.size() == 4);  // 16 MiB > the file: skipped
        CHECK(seen.size() == 4);
        for (std::size_t i = 0; i < points.size(); ++i) {
            const Point& p = points[i];
            CAPTURE(p.bytes);
            CAPTURE(p.depth);
            CHECK(p.bytes == sizes[i / 2]);
            CHECK(p.depth == depths[i % 2]);
            CHECK(p.rate_bps > 0);
            CHECK(p.p50_ms > 0);
            CHECK(p.p50_ms <= p.p99_ms);
            // Whole reads only: the rate is a multiple of bytes / S.
            const double reads = p.rate_bps * window / static_cast<double>(p.bytes);
            CHECK(reads == doctest::Approx(std::round(reads)));
        }
    }

    TEST_CASE("calibration: the drive key is sysfs's model and serial, trimmed; neither gives none") {
        TempDir tmp;
        fake_disk(tmp.path / "a", "INTEL SSDPEKNW020T8", "PHNH1234");
        const auto a_opt = drive_key(tmp.path / "a");
        REQUIRE(a_opt);
        const auto& a = *a_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(a.model == "INTEL SSDPEKNW020T8");
        CHECK(a.serial == "PHNH1234");
        fake_disk(tmp.path / "b", "", "S1");
        const auto b = drive_key(tmp.path / "b");
        REQUIRE(b);
        CHECK(b->model.empty());  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        fake_disk(tmp.path / "c", "", "");
        CHECK_FALSE(drive_key(tmp.path / "c"));
        CHECK_FALSE(drive_key({}));
        const std::vector<Entry> es = {entry("X", 1), entry("PHNH1234", 4)};
        REQUIRE(find(es, a) != nullptr);
        CHECK(find(es, a)->depth == 4);
        CHECK(find(es, {"other model", "PHNH1234"}) == nullptr);
    }

    TEST_CASE("calibration: the file's schema; a rewrite replaces the drive's entry, keeps another's; no .tmp") {
        TempDir tmp;
        CHECK(read_file(tmp.path).empty());
        write_entry(tmp.path, entry("A", 1));
        const fs::path file = tmp.path / kFileName;
        const nlohmann::json j = nlohmann::json::parse(slurp(file));
        CHECK(j.at("version") == 1);
        REQUIRE(j.at("drives").size() == 1);
        const auto& d = j.at("drives")[0];
        for (const char* key :
             {"model", "serial", "disk", "depth", "rate_bps", "latency_ms", "points", "seconds", "time", "ttiom"}) {
            CHECK_MESSAGE(d.contains(key), key);
        }
        CHECK(d.at("latency_ms")[1] == nlohmann::json{{"bytes", 18'800'640}, {"p50", 14.0}});
        for (const char* key : {"bytes", "depth", "rate_bps", "p50_ms", "p99_ms"}) {
            CHECK_MESSAGE(d.at("points")[0].contains(key), key);
        }

        write_entry(tmp.path, entry("B", 8));
        write_entry(tmp.path, entry("A", 2));
        const std::vector<Entry> es = read_file(tmp.path);
        REQUIRE(es.size() == 2);
        CHECK(es[0].serial == "A");
        CHECK(es[0].depth == 2);
        CHECK(es[0].latency.size() == 2);
        CHECK(es[0].latency[1].p50_ms == 14);
        CHECK(es[0].points.size() == 1);
        CHECK(es[0].time == "2026-11-20T12:00:00Z");
        CHECK(es[1].serial == "B");
        CHECK(es[1].depth == 8);
        fs::path tmp_file = file;
        tmp_file += ".tmp";
        CHECK_FALSE(fs::exists(tmp_file));

        // A failed write (the .tmp cannot be created) throws naming the file and leaves the old one unchanged.
        const std::string before = slurp(file);
        fs::create_directory(tmp_file);
        try {
            write_entry(tmp.path, entry("C", 4));
            FAIL("no throw");
        } catch (const std::runtime_error& e) {
            CHECK_MESSAGE(std::string(e.what()).find(std::string(kFileName)) != std::string::npos, e.what());
        }
        CHECK(slurp(file) == before);
        CHECK(fs::is_directory(tmp_file));
    }

    TEST_CASE("calibration: a malformed file, a missing field or another version throws naming the file") {
        TempDir tmp;
        const fs::path file = tmp.path / kFileName;
        std::ofstream(file) << "{not json";
        check_throws_naming(tmp.path, "not JSON");
        fs::create_directory(tmp.path / "good");
        write_entry(tmp.path / "good", entry("A", 1));
        const nlohmann::json good = nlohmann::json::parse(slurp(tmp.path / "good" / kFileName));
        nlohmann::json missing = good;
        missing["drives"][0].erase("rate_bps");
        std::ofstream(file, std::ios::trunc) << missing.dump();
        check_throws_naming(tmp.path, "missing field");
        nlohmann::json v2 = good;
        v2["version"] = 2;
        std::ofstream(file, std::ios::trunc) << v2.dump();
        check_throws_naming(tmp.path, "version 2");
        std::ofstream(file, std::ios::trunc) << good.dump();
        CHECK(read_file(tmp.path).size() == 1);
    }

    // Sparse copies (0 bytes written) at S = kSweepSeconds (0.05 s in the default build, doubled on a missed point): 15
    // points of the 20 MiB copy, ≈ 0.8 s and a few KB of JSON a try.
    TEST_CASE("calibration: run sweeps a drive's largest copy, writes every directory on it, skips an unkeyed disk") {
        TempDir tmp;
        ReaderFiles f;
        // The smaller copy comes first and is smaller than 18,800,640 B: a sweep over it would have 10 points.
        const fs::path small = sparse_copy(tmp.path, "a", 12 * MiB);
        const fs::path large = sparse_copy(tmp.path, "b", 20 * MiB);
        f.coded = {small};
        f.host = {large};
        f.sysfs = tmp.path / "sys";
        map_dev(f.sysfs, dev_of(small), "nvme9n1", true);
        set_identity(f.sysfs, "nvme9n1", "FAKE SSD", "S1");
        const fs::path elsewhere = fs::canonical("/proc/self/exe");  // the test binary: usually another st_dev
        const bool two_disks = dev_of(elsewhere) != dev_of(small);
        if (two_disks) {
            map_dev(f.sysfs, dev_of(elsewhere), "nvme8n1", false);  // no device/model nor serial
            f.host.push_back(elsewhere);
        } else {
            MESSAGE("TMPDIR and the test binary share a device: the unkeyed second disk is left out");
        }

        // A malformed file in one directory fails before any sweep; the other directory gets no file.
        std::ofstream(tmp.path / "b" / kFileName) << "{oops";
        int points_seen = 0;
        const auto count = [&](const std::string&, const Point&) { ++points_seen; };
        try {
            (void)run(f, kSweepSeconds, "ttiom test", count);
            FAIL("no throw");
        } catch (const std::runtime_error& e) {
            CHECK_MESSAGE(std::string(e.what()).find((tmp.path / "b").string()) != std::string::npos, e.what());
        }
        CHECK(points_seen == 0);
        CHECK_FALSE(fs::exists(tmp.path / "a" / kFileName));
        fs::remove(tmp.path / "b" / kFileName);

        std::vector<std::string> disks_seen;
        const std::vector<DriveRun> runs = with_window([&](double s) {
            disks_seen.clear();
            return run(f, s, "ttiom test", [&](const std::string& disk, const Point&) { disks_seen.push_back(disk); });
        });
        REQUIRE(runs.size() == (two_disks ? 2 : 1));
        const DriveRun& keyed = runs[0];
        CHECK(keyed.disk == "nvme9n1");
        REQUIRE(keyed.entry);
        const Entry& keyed_entry = *keyed.entry;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(keyed_entry.model == "FAKE SSD");
        CHECK(keyed_entry.serial == "S1");
        CHECK(keyed_entry.ttiom == "ttiom test");
        CHECK(keyed_entry.points.size() == kSizes.size() * kDepths.size());  // the largest copy's sweep
        CHECK(keyed_entry.latency.size() == kSizes.size());
        CHECK(disks_seen == std::vector<std::string>(kSizes.size() * kDepths.size(), "nvme9n1"));
        CHECK(keyed.files == std::vector<fs::path>{tmp.path / "a" / kFileName, tmp.path / "b" / kFileName});
        for (const char* sub : {"a", "b"}) {
            CAPTURE(sub);
            const std::vector<Entry> es = read_file(tmp.path / sub);
            REQUIRE(es.size() == 1);
            CHECK(es[0].serial == "S1");
            CHECK(es[0].depth == keyed_entry.depth);
            CHECK(es[0].points.size() == keyed_entry.points.size());
        }
        if (two_disks) {
            CHECK(runs[1].disk == "nvme8n1");
            CHECK_FALSE(runs[1].entry);
            CHECK(runs[1].files.empty());
            CHECK_FALSE(fs::exists(elsewhere.parent_path() / kFileName));
        }
    }

    TEST_CASE("calibration: run skips a disk with no sysfs model or serial; writes no file") {
        TempDir tmp;
        ReaderFiles f;
        f.coded = {sparse_copy(tmp.path, "a", 12 * MiB)};
        f.sysfs = tmp.path / "sys";
        map_dev(f.sysfs, dev_of(f.coded[0]), "nvme9n1", false);
        int points_seen = 0;
        const std::vector<DriveRun> runs =
            run(f, 0.02, "ttiom test", [&](const std::string&, const Point&) { ++points_seen; });
        REQUIRE(runs.size() == 1);
        CHECK(runs[0].disk == "nvme9n1");
        CHECK_FALSE(runs[0].entry);
        CHECK(runs[0].files.empty());
        CHECK(points_seen == 0);
        CHECK_FALSE(fs::exists(tmp.path / "a" / kFileName));
    }

    TEST_CASE("calibration: a point that keeps no read fails the run naming the disk and the point; no file") {
        TempDir tmp;
        ReaderFiles f;
        f.coded = {sparse_copy(tmp.path, "a", 12 * MiB)};
        f.sysfs = tmp.path / "sys";
        map_dev(f.sysfs, dev_of(f.coded[0]), "nvme9n1", false);
        set_identity(f.sysfs, "nvme9n1", "FAKE SSD", "S1");
        try {
            (void)run(f, 1e-9, "ttiom test");  // no read ends within a nanosecond
            FAIL("no throw");
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            CHECK_MESSAGE(what.find("nvme9n1") != std::string::npos, what);
            CHECK_MESSAGE(what.find("9125888 B at depth 1") != std::string::npos, what);
        }
        CHECK_FALSE(fs::exists(tmp.path / "a" / kFileName));
    }

    // Two fake disks through disk_of (005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES acceptance "Calibration over
    // Replicas"): a Model Directory copy and a Replica copy, sparse; ≈ 1.6 s, a few KB of JSON.
    TEST_CASE(
        "calibration: run over Replicas groups by disk_of, sweeps each disk once, writes each directory its own") {
        TempDir tmp;
        ReaderFiles f;
        const fs::path model = sparse_copy(tmp.path, "model", 20 * MiB);
        const fs::path replica = sparse_copy(tmp.path, "replica", 20 * MiB);
        f.coded = {model, replica};
        f.sysfs = tmp.path / "sys";
        f.disk_of = [&](const fs::path& p) { return p.parent_path() == tmp.path / "model" ? "fake0n1" : "fake1n1"; };
        fake_disk(f.sysfs / "block/fake0n1", "FAKE SSD", "S0");
        fake_disk(f.sysfs / "block/fake1n1", "FAKE SSD", "S1");
        std::vector<std::string> disks_seen;
        const std::vector<DriveRun> runs = with_window([&](double s) {
            disks_seen.clear();
            return run(f, s, "ttiom test", [&](const std::string& disk, const Point&) {
                if (disks_seen.empty() || disks_seen.back() != disk) {
                    disks_seen.push_back(disk);
                }
            });
        });
        CHECK(disks_seen == std::vector<std::string>{"fake0n1", "fake1n1"});  // each disk swept once
        REQUIRE(runs.size() == 2);
        for (std::size_t i = 0; i < 2; ++i) {
            const std::string sub = i == 0 ? "model" : "replica";
            CAPTURE(sub);
            CHECK(runs[i].disk == (i == 0 ? "fake0n1" : "fake1n1"));
            CHECK(runs[i].files == std::vector<fs::path>{tmp.path / sub / kFileName});
            const std::vector<Entry> es = read_file(tmp.path / sub);
            REQUIRE(es.size() == 1);
            CHECK(es[0].serial == (i == 0 ? "S0" : "S1"));
            CHECK(es[0].disk == runs[i].disk);
        }
    }
}
