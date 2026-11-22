// SPDX-License-Identifier: Apache-2.0

// reader::Replicas and its copy check (005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES acceptance "Any Replica layout",
// "Check failures"). Suite reader: the detail check over synthetic files of ≈ 1 MiB. Suite replicas: Replicas::open on
// the mini Model Directory (ctest fixture convert_mini_dir) with Replicas of symlinks on fake disks (disk_of), and a
// Reader over its files().

#include <doctest/doctest.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mini_model_dir.hpp"
#include "reader/replica_check.hpp"
#include "reader_test.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace fs = std::filesystem;
using namespace ttiom::reader;
using ttiom::test::reader::TempDir;

namespace {

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;

// The message of the runtime_error f throws; FAILs without one.
template <class F>
std::string thrown(F&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    FAIL("no throw");
    return {};
}

bool starts(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }

// A file of 1 MiB + 64 KiB of a byte pattern and its entry: the checksum covers the first MiB.
struct Synthetic {
    TempDir tmp;
    fs::path file = tmp.path / "coded-pack.gguf";
    std::vector<std::byte> bytes;
    detail::CopyEntry entry;
    Synthetic() : bytes(MiB + 64 * KiB) {
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::byte>((i * 131 + i / 4096) & 0xFF);
        }
        write();
        entry = {
            .name = "coded-pack.gguf",
            .size = bytes.size(),
            .checksum = ttiom::checksum(std::span(bytes).first(MiB)),
            .header_bytes = MiB};
    }
    void write() const {
        std::ofstream(file, std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    void flip(std::size_t at) {
        bytes[at] ^= std::byte{0x01};
        write();
    }
};

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("replica check: size, then the header checksum; a byte past the header passes") {
        Synthetic s;
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        detail::CopyEntry bigger = s.entry;
        bigger.size += 4096;
        const std::string size = thrown([&] { detail::check_copy(s.file, bigger); });
        CHECK(
            size == "replica " + s.file.string() + ": size " + std::to_string(s.entry.size) + " B, manifest " +
                        std::to_string(bigger.size) + " B");

        for (const std::size_t at : {std::size_t{0}, std::size_t{MiB - 1}}) {
            CAPTURE(at);
            s.flip(at);
            const std::string header = thrown([&] { detail::check_copy(s.file, s.entry); });
            CHECK(starts(header, "replica " + s.file.string() + ": header [0, 1048576) checksum "));
            CHECK(header.find("does not match the manifest's " + s.entry.checksum.hex()) != std::string::npos);
            s.flip(at);
        }
        s.flip(MiB);
        CHECK_NOTHROW(detail::check_copy(s.file, s.entry));

        const fs::path missing = s.tmp.path / "missing.gguf";
        CHECK(starts(
            thrown([&] { detail::check_copy(missing, s.entry); }), "replica " + missing.string() + ": cannot open: "));
    }
}

namespace {

const fs::path mini_dir{TTIOM_CONVERT_MINI_DIR};
constexpr std::array<const char*, 2> kPack = {"coded-pack.gguf", "host-pack.gguf"};

// Replica directories under TMPDIR of symlinks to the mini Model Directory's packs; disk_of maps a file's directory to
// its fake disk (the Model Directory's: fake0n1).
struct Layout {
    TempDir tmp;
    fs::path model;
    std::map<fs::path, std::string> disk{};
    std::vector<fs::path> dirs{};

    explicit Layout(fs::path model_dir = mini_dir / "model") : model(std::move(model_dir)) {}
    // A Replica directory <tmp>/<name> on `on`, with links to the packs listed (0 coded, 1 host).
    fs::path add(const std::string& name, const std::string& on, std::initializer_list<int> packs) {
        const fs::path d = tmp.path / name;
        fs::create_directories(d);
        for (const int p : packs) {
            fs::create_symlink(
                fs::absolute(mini_dir / "model" / kPack[static_cast<std::size_t>(p)]),
                d / kPack[static_cast<std::size_t>(p)]);
        }
        disk[d] = on;
        dirs.push_back(d);
        return d;
    }
    std::function<std::string(const fs::path&)> disk_of() const {
        return [m = disk](const fs::path& p) {
            const auto it = m.find(p.parent_path());
            return it == m.end() ? std::string("fake0n1") : it->second;
        };
    }
    Replicas open(const ttiom::ModelDir& dir) const { return Replicas::open(dir, dirs, tmp.path / "sys", disk_of()); }
};

std::vector<fs::path> paths(std::span<const Copy> copies) {
    std::vector<fs::path> out;
    for (const Copy& c : copies) {
        out.push_back(c.path);
    }
    return out;
}

// A Reader over the Replicas' files, round robin: a prefetch of the first 8 MiB of each pack in 1 MiB parts, every part
// read through the hook, which records its copy's path. Each pack's bytes must equal the Model Directory's, every used
// copy must serve a part, and lanes(pack) is Σ depth over the drives holding a used copy.
void read_through(const Replicas& reps, const fs::path& model) {
    std::mutex mu;
    std::array<std::set<fs::path>, 2> served;
    ReaderFiles f = reps.files();
    f.part_io = [&](const PartRead& p) {
        {
            const std::lock_guard lk(mu);
            served[static_cast<std::size_t>(p.pack)].insert(p.file.path());
        }
        p.file.read(p.offset, p.dst);
    };
    ReaderConfig c;
    c.part_bytes = 1 * MiB;
    c.round_robin = true;  // every holder gets a part whatever the measured rates (the choice: test_choice.cpp)
    std::array<ttiom::io::AlignedBuffer, 2> got{ttiom::io::AlignedBuffer(8 * MiB), ttiom::io::AlignedBuffer(8 * MiB)};
    {
        Reader r(f, c);
        for (const Pack p : {Pack::coded, Pack::host}) {
            const auto copies = reps.copies(p);
            int lanes = 0;
            for (int d = 0; d < static_cast<int>(r.drives().size()); ++d) {
                const bool holds =
                    std::any_of(copies.begin(), copies.end(), [&](const Copy& x) { return x.disk == r.disk(d); });
                CHECK(r.holds(d, p) == holds);
                lanes += holds ? r.drives()[static_cast<std::size_t>(d)].depth : 0;
            }
            CHECK(r.lanes(p) == lanes);
        }
        std::mutex dm;
        std::condition_variable cv;
        int done = 0;
        for (const Pack p : {Pack::coded, Pack::host}) {
            if (reps.copies(p).empty()) {
                continue;
            }
            (void)r.submit(
                {.range = {static_cast<std::uint32_t>(p), 0, 8 * MiB},
                 .dst = got[static_cast<std::size_t>(p)].span(),
                 .priority = Priority::prefetch,
                 .cls = ByteClass::prefetch,
                 .done = [&](const ReadResult& res) {
                     CHECK(res.status == ReadResult::Status::done);
                     const std::lock_guard lk(dm);
                     ++done;
                     cv.notify_all();
                 }});
        }
        std::unique_lock lk(dm);
        const int want =
            static_cast<int>(!reps.copies(Pack::coded).empty()) + static_cast<int>(!reps.copies(Pack::host).empty());
        REQUIRE(cv.wait_for(lk, std::chrono::seconds(10), [&] { return done == want; }));
    }
    for (const Pack p : {Pack::coded, Pack::host}) {
        CAPTURE(static_cast<int>(p));
        const auto copies = reps.copies(p);
        if (copies.empty()) {
            continue;
        }
        const std::vector<fs::path> used = paths(copies);
        CHECK(served[static_cast<std::size_t>(p)] == std::set<fs::path>(used.begin(), used.end()));
        ttiom::io::AlignedBuffer want(8 * MiB);
        ttiom::io::DirectReader(model / kPack[static_cast<std::size_t>(p)]).read(0, want.span());
        CHECK(std::equal(want.span().begin(), want.span().end(), got[static_cast<std::size_t>(p)].span().begin()));
    }
}

}  // namespace

TEST_SUITE("replicas") {
    TEST_CASE("replicas: every layout lists the used copies, the Model Directory's first, and serves reads from each") {
        const ttiom::ModelShape shape = ttiom::test::mini::shape(mini_dir);
        const ttiom::ModelDir dir = ttiom::ModelDir::open(mini_dir / "model", shape);
        REQUIRE(dir.has_host_pack());
        const fs::path model = dir.coded_pack().reader(0).path().parent_path();
        const auto in_model = [&](int p) { return model / kPack[static_cast<std::size_t>(p)]; };
        Layout l(model);
        std::vector<fs::path> coded{in_model(0)}, host{in_model(1)};
        SUBCASE("no Replica") {}
        SUBCASE("the Coded Pack only") { coded.push_back(l.add("r1", "fake1n1", {0}) / kPack[0]); }
        SUBCASE("the Host Pack only") { host.push_back(l.add("r1", "fake1n1", {1}) / kPack[1]); }
        SUBCASE("both") {
            const fs::path d = l.add("r1", "fake1n1", {0, 1});
            coded.push_back(d / kPack[0]);
            host.push_back(d / kPack[1]);
        }
        SUBCASE("mixed: the Coded Pack, then both") {
            coded.push_back(l.add("r1", "fake1n1", {0}) / kPack[0]);
            const fs::path d = l.add("r2", "fake2n1", {0, 1});
            coded.push_back(d / kPack[0]);
            host.push_back(d / kPack[1]);
        }
        SUBCASE("a directory on the Model Directory's disk: checked, not used") {
            (void)l.add("same", "fake0n1", {0, 1});
        }
        const Replicas reps = l.open(dir);
        CHECK(paths(reps.copies(Pack::coded)) == coded);
        CHECK(paths(reps.copies(Pack::host)) == host);
        CHECK(reps.copies(Pack::coded)[0].disk == "fake0n1");
        const ReaderFiles f = reps.files();
        CHECK(f.coded == coded);
        CHECK(f.host == host);
        CHECK(f.engram == dir.engram().path());
        read_through(reps, model);
    }

    TEST_CASE("replicas: a host-pack.gguf in a Replica is ignored while the manifest lists none") {
        const ttiom::test::mini::NoHostPackDir nohost(mini_dir, "reader-replicas");
        const ttiom::ModelDir dir = ttiom::ModelDir::open(nohost.dir, ttiom::test::mini::shape(mini_dir));
        REQUIRE_FALSE(dir.has_host_pack());
        Layout l(nohost.dir);
        const fs::path d = l.add("r1", "fake1n1", {0, 1});
        const Replicas reps = l.open(dir);
        CHECK(
            paths(reps.copies(Pack::coded)) == std::vector<fs::path>{dir.coded_pack().reader(0).path(), d / kPack[0]});
        CHECK(reps.copies(Pack::host).empty());
        CHECK(reps.files().host.empty());
        // Only the Host Pack in a Replica: it holds no pack the manifest lists.
        Layout only_host(nohost.dir);
        const fs::path h = only_host.add("r1", "fake1n1", {1});
        CHECK(thrown([&] {
                  (void)only_host.open(dir);
              }) == "replica " + h.string() + ": holds no pack the manifest lists (coded-pack.gguf)");
    }

    TEST_CASE("replicas: a check failure names the file or directory; the first in list order throws") {
        const ttiom::ModelDir dir = ttiom::ModelDir::open(mini_dir / "model", ttiom::test::mini::shape(mini_dir));
        const fs::path model = dir.coded_pack().reader(0).path().parent_path();
        Layout l(model);
        // A symlink to a sparse file of another size.
        const auto wrong_size = [&](const fs::path& d) {
            const fs::path other = l.tmp.path / ("other-" + d.filename().string() + ".bin");
            const int fd = ::open(other.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
            REQUIRE(fd >= 0);
            REQUIRE(::ftruncate(fd, 4 * MiB) == 0);
            ::close(fd);
            fs::remove(d / kPack[0]);
            fs::create_symlink(other, d / kPack[0]);
        };
        SUBCASE("a wrong-size copy") {
            const fs::path d = l.add("r1", "fake1n1", {0, 1});
            wrong_size(d);
            const std::string what = thrown([&] { (void)l.open(dir); });
            CHECK(starts(what, "replica " + (d / kPack[0]).string() + ": size 4194304 B, manifest "));
        }
        SUBCASE("a wrong-size copy on the Model Directory's disk") {
            const fs::path d = l.add("same", "fake0n1", {0});
            wrong_size(d);
            CHECK(starts(thrown([&] { (void)l.open(dir); }), "replica " + (d / kPack[0]).string() + ": size "));
        }
        SUBCASE("a missing directory, listed before a bad one") {
            const fs::path missing = l.tmp.path / "missing";
            l.dirs.push_back(missing);
            wrong_size(l.add("r1", "fake1n1", {0}));
            CHECK(thrown([&] {
                      (void)l.open(dir);
                  }) == "replica " + missing.string() + ": cannot open the directory: No such file or directory");
        }
        SUBCASE("a directory holding no listed pack") {
            const fs::path d = l.add("r1", "fake1n1", {});
            std::ofstream(d / "notes.txt") << "x";
            CHECK(
                thrown([&] { (void)l.open(dir); }) ==
                "replica " + d.string() + ": holds no pack the manifest lists (coded-pack.gguf, host-pack.gguf)");
        }
    }
}
