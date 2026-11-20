// SPDX-License-Identifier: Apache-2.0

// The IQ2_XS and MXFP4 Host Forms on the mini Model Directory (ctest fixture convert_mini_dir): locate and slot sizes
// on real file offsets, and make_host_form's and make_kernel's refusals.

#include <doctest/doctest.h>

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "host/cpu_features.hpp"
#include "host_test.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace fs = std::filesystem;
using ttiom::host::FormKind;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
namespace th = ttiom::test::host;

namespace {

const fs::path mini_dir{TTIOM_CONVERT_MINI_DIR};

nlohmann::json read_json(const fs::path& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error(path.string() + ": cannot open; run the convert_mini_dir test");
    }
    return nlohmann::json::parse(f);
}

ttiom::ModelShape mini_shape() {
    const nlohmann::json s = read_json(mini_dir / "model_shape.json");
    return {
        .layers = s["layers"].get<int>(),
        .experts = s["experts"].get<int>(),
        .hidden = s["hidden"].get<std::uint32_t>(),
        .intermediate = s["intermediate"].get<std::uint32_t>(),
        .ista_tensors = s["ista_tensors"].get<std::uint32_t>()};
}

std::uint64_t pad(std::uint64_t x) { return (x + 4095) / 4096 * 4096; }

// The mini directory without the Host Pack: symlinks to its files under TMPDIR, the manifest without the entry.
// Removed on destruction; only the manifest's KiB are written.
struct NoHostPackDir {
    fs::path dir = fs::temp_directory_path() / ("ttiom-hostform-mini-" + std::to_string(::getpid()));
    NoHostPackDir() {
        fs::remove_all(dir);
        fs::create_directories(dir);
        const fs::path src = mini_dir / "model";
        for (const auto& entry : fs::directory_iterator(src)) {
            const auto name = entry.path().filename();
            if (name != "manifest.json" && name != "host-pack.gguf") {
                fs::create_symlink(fs::absolute(entry.path()), dir / name);
            }
        }
        nlohmann::json m = read_json(src / "manifest.json");
        nlohmann::json& files = m["files"];
        files.erase(
            std::remove_if(
                files.begin(), files.end(), [](const nlohmann::json& f) { return f["name"] == "host-pack.gguf"; }),
            files.end());
        std::ofstream(dir / "manifest.json") << m.dump(2);
    }
    ~NoHostPackDir() { fs::remove_all(dir); }
    NoHostPackDir(const NoHostPackDir&) = delete;
    NoHostPackDir& operator=(const NoHostPackDir&) = delete;
};

}  // namespace

TEST_SUITE("hostform_mini") {
    TEST_CASE("the IQ2_XS form locates every record of the mini Host Pack, and make_kernel refuses its shape") {
        const ttiom::ModelDir dir = ttiom::ModelDir::open(mini_dir / "model", ttiom::MapMode::none, mini_shape());
        REQUIRE(dir.has_host_pack());
        const ttiom::HostPack& pack = dir.host_pack();
        const auto form = ttiom::host::make_host_form(FormKind::iq2_xs, dir);
        CHECK(form->kind() == FormKind::iq2_xs);
        CHECK_FALSE(form->slots_hold_coded_form());
        CHECK(form->scratch_bytes(2048) == 0);
        // docs/formats.md § Host Pack, Records: off(L, E) = D + experts · Σ_{l<L} pad(rec(l)) + E · pad(rec(L))
        const ttiom::ModelShape shape = mini_shape();
        std::uint64_t layer_start = ttiom::HostPack::data_offset;
        int checked = 0;
        for (int l = 0; l < pack.layers(); ++l) {
            const auto types = pack.layer_types(l);
            std::uint64_t rec = 0;
            for (const auto t : types) {
                const auto traits = ttiom::gguf::traits(t);
                rec += std::uint64_t{shape.hidden} * shape.intermediate / traits.block_elems * traits.block_bytes;
            }
            CHECK(pack.rec(l) == rec);
            for (int e = 0; e < pack.experts(); ++e) {
                CAPTURE(l);
                CAPTURE(e);
                const ttiom::FileRange want{
                    static_cast<std::uint32_t>(ttiom::reader::Pack::host), layer_start + e * pad(rec), rec};
                checked += form->locate(l, e) == want && form->slot_bytes(l, e) == pad(rec) ? 1 : 0;
            }
            layer_start += static_cast<std::uint64_t>(pack.experts()) * pad(rec);
        }
        CHECK(checked == pack.layers() * pack.experts());
        ThreadPool pool(ThreadPoolOptions{th::first_cpus(1)});
        try {
            (void)form->make_kernel(pool, 32);
            FAIL("make_kernel accepted the mini shape");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find("5,120 × 2,304") != std::string::npos);
        }
    }

    TEST_CASE("make_host_form(iq2_xs) throws std::runtime_error without a Host Pack") {
        const NoHostPackDir copy;
        const ttiom::ModelDir dir = ttiom::ModelDir::open(copy.dir, ttiom::MapMode::none, mini_shape());
        REQUIRE_FALSE(dir.has_host_pack());
        CHECK_THROWS_WITH_AS(
            (void)ttiom::host::make_host_form(FormKind::iq2_xs, dir),
            doctest::Contains("iq2_xs needs host-pack.gguf"),
            std::runtime_error);
    }

    TEST_CASE(
        "the MXFP4 form locates every Coded Pack region without a Host Pack; make_kernel and the CPU check refuse") {
        namespace hd = ttiom::host::detail;
        const NoHostPackDir copy;
        const ttiom::ModelDir dir = ttiom::ModelDir::open(copy.dir, ttiom::MapMode::none, mini_shape());
        REQUIRE_FALSE(dir.has_host_pack());
        const auto form = ttiom::host::make_host_form(FormKind::mxfp4, dir);
        CHECK(form->kind() == FormKind::mxfp4);
        CHECK(form->slots_hold_coded_form());
        const ttiom::CodedPack& pack = dir.coded_pack();
        int checked = 0;
        for (int l = 0; l < pack.layers(); ++l) {
            for (int e = 0; e < pack.experts(); ++e) {
                const ttiom::CodedExpert& x = pack.expert(l, e);
                const ttiom::FileRange want{
                    static_cast<std::uint32_t>(ttiom::reader::Pack::coded), x.bytes.offset, x.bytes.size};
                checked += form->locate(l, e) == want && form->slot_bytes(l, e) == pad(x.bytes.size) ? 1 : 0;
            }
        }
        CHECK(checked == pack.layers() * pack.experts());
        CHECK(checked > 0);
        ThreadPool pool(ThreadPoolOptions{th::first_cpus(1)});
        CHECK_THROWS_WITH_AS(
            (void)form->make_kernel(pool, 32), doctest::Contains("5,120 × 2,304"), std::invalid_argument);
        for (const char* feature : {"AVX512_BF16", "AVX512DQ"}) {
            CAPTURE(feature);
            hd::CpuFeatures fake = hd::detect_cpu_features();
            (std::string(feature) == "AVX512_BF16" ? fake.avx512bf16 : fake.avx512dq) = false;
            const hd::ScopedCpuFeatures scoped(fake);
            CHECK_THROWS_WITH_AS(
                (void)ttiom::host::make_host_form(FormKind::mxfp4, dir),
                doctest::Contains(feature),
                std::runtime_error);
        }
    }
}
