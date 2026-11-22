// SPDX-License-Identifier: Apache-2.0

// UsageProfile through load/count/counts/save, on files written field by field
// from docs/formats.md § Usage Profile.

#include <doctest/doctest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

// A fresh directory for one test case.
fs::path case_dir(const std::string& name) {
    const fs::path dir = scratch_dir() / ("profile-" + name);
    fs::remove_all(dir);
    fs::create_directories(dir);
    return dir;
}

// Shipped counts 1000·l + e: every value distinct and known.
ProfileFile shipped_file() {
    ProfileFile p;
    p.tokens = 77;
    p.source = "calibration-set";
    p.counts.resize(std::size_t{40} * 384);
    for (std::size_t l = 0; l < 40; ++l) {
        for (std::size_t e = 0; e < 384; ++e) {
            p.counts[l * 384 + e] = 1000 * l + e;
        }
    }
    return p;
}

// Learned counts e % 7 + l.
ProfileFile learned_file() {
    ProfileFile p;
    p.source = "learned";
    p.counts.resize(std::size_t{40} * 384);
    for (std::size_t l = 0; l < 40; ++l) {
        for (std::size_t e = 0; e < 384; ++e) {
            p.counts[l * 384 + e] = e % 7 + l;
        }
    }
    return p;
}

struct Files {
    fs::path shipped, learned;
};

Files write_both(const fs::path& dir) {
    Files f{dir / "usage-profile.shipped", dir / "usage-profile.learned"};
    write_file(f.shipped, shipped_file().bytes());
    write_file(f.learned, learned_file().bytes());
    return f;
}

// One decode step of `layer` picking experts 0..5.
struct Step {
    std::vector<Expert> experts{0, 1, 2, 3, 4, 5};
    std::vector<float> weights = std::vector<float>(6, 1.0f / 6);
    std::vector<std::uint8_t> on_device = std::vector<std::uint8_t>(6, 0);
    LayerStep view(std::uint16_t layer) const {
        return LayerStep{1, Phase::decode, 0, 1, layer, experts, weights, on_device};
    }
};

bool shipped_only_equal_to_shipped(const UsageProfile& p) {
    for (std::uint16_t l = 0; l < 40; ++l) {
        for (std::uint16_t e = 0; e < 384; ++e) {
            if (p.counts(l)[e] != 1000u * l + e) {
                return false;
            }
        }
    }
    return true;
}

std::uint64_t u64_at(const std::vector<std::uint8_t>& b, std::size_t off) {
    std::uint64_t v = 0;
    std::memcpy(&v, b.data() + off, 8);
    return v;
}

std::string text_at(const std::vector<std::uint8_t>& b, std::size_t off, std::size_t width) {
    std::string s(reinterpret_cast<const char*>(b.data() + off), width);
    return s.substr(0, s.find('\0'));
}

}  // namespace

TEST_SUITE("usage_profile") {
    TEST_CASE("counts are shipped + learned after load") {
        const Files f = write_both(case_dir("sum"));
        const UsageProfile p = UsageProfile::load({.shipped = f.shipped, .learned = f.learned});
        CHECK(p.layers() == 40);
        CHECK(p.experts() == 384);
        CHECK(p.k() == 6);
        REQUIRE(p.counts(0).size() == 384);
        CHECK(p.counts(0)[0] == 0);
        CHECK(p.counts(0)[383] == 383 + 383 % 7);
        CHECK(p.counts(39)[100] == 39'000 + 100 + 100 % 7 + 39);
        CHECK(p.counts(17)[6] == 17'006 + 6 + 17);
    }

    TEST_CASE("shipped_only ignores the learned file and never writes it") {
        const Files f = write_both(case_dir("shipped-only"));
        const auto bytes = read_file(f.learned);
        const auto mtime = fs::last_write_time(f.learned);
        UsageProfile p = UsageProfile::load({.shipped = f.shipped, .learned = f.learned, .shipped_only = true});
        CHECK(shipped_only_equal_to_shipped(p));
        const Step s;
        p.count(s.view(3));
        CHECK(p.counts(3)[0] == 3000);
        CHECK(p.save());
        CHECK(read_file(f.learned) == bytes);
        CHECK(fs::last_write_time(f.learned) == mtime);
    }

    TEST_CASE("counting 1,000 steps, saving and reloading gives the same counts") {
        const fs::path dir = case_dir("round-trip");
        const Files f = write_both(dir);
        const auto shipped_bytes = read_file(f.shipped);
        const auto shipped_mtime = fs::last_write_time(f.shipped);
        UsageProfile p = UsageProfile::load({.shipped = f.shipped, .learned = f.learned});
        const Step s;
        for (int i = 0; i < 1000; ++i) {
            p.count(s.view(static_cast<std::uint16_t>(i % 2 == 0 ? 0 : 5)));
        }
        CHECK(p.counts(0)[0] == 0 + 0 + 1000 / 2);
        CHECK(p.counts(5)[5] == 5005 + 5 + 5 + 1000 / 2);
        CHECK(p.counts(5)[6] == 5006 + 6 + 5);
        REQUIRE(p.save());
        CHECK_FALSE(fs::exists(dir / "usage-profile.learned.tmp"));

        const UsageProfile again = UsageProfile::load({.shipped = f.shipped, .learned = f.learned});
        for (std::uint16_t l = 0; l < 40; ++l) {
            for (std::uint16_t e = 0; e < 384; ++e) {
                REQUIRE(again.counts(l)[e] == p.counts(l)[e]);
            }
        }
        // The learned file: 500 layer-0 steps counted, source learned, k and model from the shipped file.
        const auto b = read_file(f.learned);
        REQUIRE(b.size() == 123'008);
        CHECK(text_at(b, 0, 8) == "TTIOM-UP");
        CHECK(u64_at(b, 32) == 500);
        CHECK(text_at(b, 40, 56) == "learned");
        CHECK(text_at(b, 96, 32) == "DeepSeek-V4.1-Flash-1017");
        CHECK(u64_at(b, 128 + 8 * (5 * 384 + 2)) == 2 % 7 + 5 + 500);
        // The shipped file is untouched.
        CHECK(read_file(f.shipped) == shipped_bytes);
        CHECK(fs::last_write_time(f.shipped) == shipped_mtime);
    }

    TEST_CASE("a failed save warns, returns false and leaves the old file intact") {
        if (::geteuid() == 0) {
            MESSAGE("skipped: a read-only directory cannot refuse root");
            return;
        }
        const fs::path dir = case_dir("read-only-dir");
        const Files f = write_both(dir);
        const auto bytes = read_file(f.learned);
        UsageProfile p = UsageProfile::load({.shipped = f.shipped, .learned = f.learned});
        p.count(Step{}.view(0));
        fs::permissions(dir, fs::perms::owner_read | fs::perms::owner_exec);
        bool saved = true;
        std::string warning;
        {
            const CerrCapture cerr;
            saved = p.save();
            warning = cerr.text();
        }
        fs::permissions(dir, fs::perms::owner_all);
        CHECK_FALSE(saved);
        CHECK(warning.find("ttiom placement: warning") != std::string::npos);
        CHECK(warning.find(f.learned.string()) != std::string::npos);
        CHECK(read_file(f.learned) == bytes);
    }

    TEST_CASE("read_only counts in memory and creates or changes no file") {
        const fs::path dir = case_dir("read-only");
        const fs::path shipped = dir / "usage-profile.shipped";
        write_file(shipped, shipped_file().bytes());
        UsageProfile p = UsageProfile::load({.shipped = shipped, .learned = dir / "learned", .read_only = true});
        p.count(Step{}.view(1));
        CHECK(p.counts(1)[0] == 1001);
        CHECK(p.save());
        CHECK(fs::exists(shipped));
        CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);
    }

    TEST_CASE("a missing learned file gives zeros without a warning") {
        const fs::path dir = case_dir("missing-learned");
        write_file(dir / "s", shipped_file().bytes());
        const CerrCapture cerr;
        const UsageProfile p = UsageProfile::load({.shipped = dir / "s", .learned = dir / "absent"});
        CHECK(shipped_only_equal_to_shipped(p));
        CHECK(cerr.text().empty());
    }

    TEST_CASE("a truncated or wrong-shaped learned file gives a warning and zeros") {
        const fs::path dir = case_dir("bad-learned");
        write_file(dir / "s", shipped_file().bytes());
        auto truncated = learned_file().bytes();
        truncated.resize(truncated.size() - 8);
        ProfileFile fewer_experts = learned_file();
        fewer_experts.experts = 383;
        fewer_experts.counts.resize(std::size_t{40} * 383);
        ProfileFile fewer_layers = learned_file();
        fewer_layers.layers = 39;
        fewer_layers.counts.resize(std::size_t{39} * 384);
        auto bad_magic = learned_file().bytes();
        bad_magic[0] = 'X';
        auto bad_major = learned_file().bytes();
        bad_major[8] = 2;
        for (const auto& bytes : {truncated, fewer_experts.bytes(), fewer_layers.bytes(), bad_magic, bad_major}) {
            write_file(dir / "l", bytes);
            const CerrCapture cerr;
            const UsageProfile p = UsageProfile::load({.shipped = dir / "s", .learned = dir / "l"});
            CHECK(shipped_only_equal_to_shipped(p));
            CHECK(cerr.text().find("ttiom placement: warning") != std::string::npos);
            CHECK(cerr.text().find((dir / "l").string()) != std::string::npos);
        }
    }

    TEST_CASE("the next save replaces a wrong-shaped learned file") {
        const fs::path dir = case_dir("replace-bad");
        write_file(dir / "s", shipped_file().bytes());
        write_file(dir / "l", std::vector<std::uint8_t>(10, 0));
        UsageProfile p = [&] {
            const CerrCapture cerr;
            return UsageProfile::load({.shipped = dir / "s", .learned = dir / "l"});
        }();
        p.count(Step{}.view(0));
        REQUIRE(p.save());
        const UsageProfile again = UsageProfile::load({.shipped = dir / "s", .learned = dir / "l"});
        CHECK(again.counts(0)[0] == 1);
    }

    TEST_CASE("a missing or invalid shipped file throws naming the path") {
        const fs::path dir = case_dir("bad-shipped");
        const auto message = [](const fs::path& shipped) -> std::string {
            try {
                (void)UsageProfile::load(
                    {.shipped = shipped, .learned = shipped.string() + ".learned", .layers = 40, .experts = 384});
            } catch (const std::runtime_error& e) {
                return e.what();
            }
            return "(no exception)";
        };
        CHECK(message(dir / "absent").find((dir / "absent").string()) != std::string::npos);
        auto truncated = shipped_file().bytes();
        truncated.resize(200);
        write_file(dir / "truncated", truncated);
        CHECK(message(dir / "truncated").find((dir / "truncated").string()) != std::string::npos);
        ProfileFile wide = shipped_file();
        wide.experts = 256;
        wide.counts.resize(std::size_t{40} * 256);
        write_file(dir / "wide", wide.bytes());
        CHECK(message(dir / "wide").find((dir / "wide").string()) != std::string::npos);
        ProfileFile short_rows = shipped_file();
        short_rows.layers = 39;
        short_rows.counts.resize(std::size_t{39} * 384);
        write_file(dir / "short", short_rows.bytes());
        CHECK(message(dir / "short").find("39 x 384 counts, want >= 40 x 384") != std::string::npos);
    }

    TEST_CASE("without dimensions in the options the file's are used") {
        const fs::path dir = case_dir("file-dims");
        ProfileFile p = shipped_file();
        p.layers = 3;
        p.experts = 5;
        p.counts.assign(15, 2);
        write_file(dir / "s", p.bytes());
        const UsageProfile u = UsageProfile::load({.shipped = dir / "s", .learned = dir / "l", .shipped_only = true});
        CHECK(u.layers() == 3);
        CHECK(u.experts() == 5);
        CHECK(u.counts(2).size() == 5);
        CHECK_THROWS_AS((void)u.counts(3), std::invalid_argument);
    }

    TEST_CASE("rows past the Backbone are accepted and ignored") {
        const fs::path dir = case_dir("drafter-rows");
        ProfileFile p = shipped_file();
        p.layers = 43;
        p.counts.resize(std::size_t{43} * 384, 9);
        write_file(dir / "s", p.bytes());
        const UsageProfile u =
            UsageProfile::load({.shipped = dir / "s", .learned = dir / "l", .layers = 40, .experts = 384});
        CHECK(u.layers() == 40);
        CHECK(shipped_only_equal_to_shipped(u));
    }

    TEST_CASE("a 32-row step of 3 sessions adds 192 picks, and 32 learned tokens at layer 0 only") {
        const fs::path dir = case_dir("sessions");
        write_file(dir / "s", shipped_file().bytes());
        UsageProfile u = UsageProfile::load({.shipped = dir / "s", .learned = dir / "l"});  // no learned counts
        std::vector<Expert> experts;
        for (std::size_t r = 0; r < 32; ++r) {
            for (std::size_t j = 0; j < 6; ++j) {
                experts.push_back(static_cast<Expert>((r * 6 + j) % 384));  // 192 distinct experts
            }
        }
        const std::vector<float> weights(experts.size(), 0.5f);
        const std::vector<std::uint8_t> on_device(experts.size(), 0);
        std::vector<std::uint32_t> sessions(32);
        std::vector<std::uint64_t> positions(32);
        std::vector<Phase> phases(32);
        for (std::size_t r = 0; r < 32; ++r) {
            sessions[r] = r < 16 ? 1 : (r < 30 ? 2 : 3);
            phases[r] = r < 16 ? Phase::score : (r < 30 ? Phase::prefill : Phase::decode);
            positions[r] = r < 16 ? 100 + r : (r < 30 ? r - 16 : 7);
        }
        for (std::uint16_t layer = 0; layer < 40; ++layer) {
            LayerStep s{1, Phase::score, 100, 32, layer, experts, weights, on_device};
            s.sessions = sessions;
            s.positions = positions;
            s.phases = phases;
            u.count(s);
        }
        for (std::uint16_t l = 0; l < 40; ++l) {
            std::uint64_t added = 0;
            for (std::uint16_t e = 0; e < 384; ++e) {
                added += u.counts(l)[e] - (1000u * l + e);
            }
            CHECK(added == 192);
        }
        REQUIRE(u.save());
        CHECK(u64_at(read_file(dir / "l"), 32) == 32);  // learned tokens: layer 0's rows, not 40 x 32
    }
}
