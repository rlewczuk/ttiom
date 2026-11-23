// SPDX-License-Identifier: Apache-2.0

// The engine's step host_form and its ledger inputs in both Host Forms, on the mini Model Directory (ctest fixture
// convert_mini_dir) without a Host Pack: MXFP4-KERNEL acceptance.md (No Host Pack needed, CPU check, Ledger inputs).

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <set>
#include <string>

#include "engine/memory_ledger.hpp"
#include "host/cpu_features.hpp"
#include "mini_model_dir.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/device_backend.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/reader/reader.hpp"

using ttiom::host::FormKind;
namespace engine = ttiom::engine;

namespace {

const std::filesystem::path mini_dir{TTIOM_CONVERT_MINI_DIR};

engine::DeviceParams params(const char* form, const char* cpus, const char* chunk = "prefill.chunk_tokens=512") {
    engine::ConfigOptions o;
    o.model_dir_env = "/env/model";
    engine::Config c(o);
    c.apply_set(std::string("host.form=") + form);
    c.apply_set(cpus);
    c.apply_set(chunk);
    c.finish();
    return engine::device_params(c);
}

}  // namespace

TEST_SUITE("form_mini") {
    TEST_CASE("host.form=mxfp4 without a Host Pack: one slot size, the scratch, the Coded Pack's floor, the flag") {
        const ttiom::test::mini::NoHostPackDir copy(mini_dir, "engine-form-mini");
        const ttiom::ModelDir dir = ttiom::ModelDir::open(copy.dir, ttiom::test::mini::shape(mini_dir));
        REQUIRE_FALSE(dir.has_host_pack());
        const ttiom::reader::Reader reader(dir, {});
        for (const char* cpus : {"host.cpus=4-6", "host.cpus=4-11"}) {
            CAPTURE(cpus);
            const engine::DeviceParams p = params("mxfp4", cpus);
            REQUIRE(p.host_form == FormKind::mxfp4);
            const auto form = engine::open_host_form(dir, p.host_form);
            CHECK(form->kind() == FormKind::mxfp4);
            const engine::LedgerInputs in = engine::ledger_inputs(p, 0, engine::CapSource::set, dir, *form, reader);
            const std::set<std::uint64_t> sizes(in.slot_bytes.begin(), in.slot_bytes.end());
            CHECK(in.slot_bytes.size() == std::size_t(dir.coded_pack().layers()) * dir.coded_pack().experts());
            CHECK(sizes == std::set<std::uint64_t>{form->slot_bytes(0, 0)});
            CHECK(in.host_form_scratch == form->scratch_bytes(512));
            CHECK(in.host_form_scratch > 0);
            CHECK(reader.lanes(ttiom::reader::Pack::coded) > 0);
            CHECK(in.reserve_floor == reader.lanes(ttiom::reader::Pack::coded) + p.pool.cpus.size());
            CHECK(in.copies_feed_promotions);
        }
        CHECK_THROWS_WITH_AS(
            (void)engine::open_host_form(dir, FormKind::iq2_xs),
            doctest::Contains("host-pack.gguf"),
            engine::DeviceError);
    }

    TEST_CASE("host.form=mxfp4 at a grown chunk: R and the Host Form's scratch at the resolved R") {
        const ttiom::test::mini::NoHostPackDir copy(mini_dir, "engine-form-mini");
        const ttiom::ModelDir dir = ttiom::ModelDir::open(copy.dir, ttiom::test::mini::shape(mini_dir));
        const ttiom::reader::Reader reader(dir, {});
        const engine::DeviceParams p = params("mxfp4", "host.cpus=4-6", "prefill.chunk_tokens=8192");
        const auto form = engine::open_host_form(dir, p.host_form);
        const engine::LedgerInputs in = engine::ledger_inputs(p, 0, engine::CapSource::set, dir, *form, reader);
        CHECK(in.chunk_tokens == 8192);  // split_memory's prefill_window: 170,514 B × R (test_memory_ledger)
        CHECK(in.host_form_scratch == form->scratch_bytes(8192));
        CHECK(in.host_form_scratch > form->scratch_bytes(2048));
    }

    TEST_CASE("host.form=mxfp4: the CPU check fails the step, naming the missing feature once under host_form") {
        namespace hd = ttiom::host::detail;
        const ttiom::test::mini::NoHostPackDir copy(mini_dir, "engine-form-mini");
        const ttiom::ModelDir dir = ttiom::ModelDir::open(copy.dir, ttiom::test::mini::shape(mini_dir));
        CHECK_NOTHROW((void)engine::open_host_form(dir, FormKind::mxfp4));
        hd::CpuFeatures fake = hd::detect_cpu_features();
        fake.avx512bf16 = false;
        const hd::ScopedCpuFeatures scoped(fake);
        try {
            (void)engine::open_host_form(dir, FormKind::mxfp4);
            FAIL("open_host_form did not throw");
        } catch (const engine::DeviceError& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.rfind("host_form: HostForm (mxfp4): ", 0) == 0);
            CHECK(what.find("host_form", 1) == std::string::npos);
            CHECK(what.find("AVX512_BF16") != std::string::npos);
        }
    }
}
