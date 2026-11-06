// SPDX-License-Identifier: Apache-2.0

// dense_attn_full (long): ATTN's breadth on dense-fast's 9 layers. The golden comparison of attn.cpp's first two
// cases at layers 0 and 1 (window-only) and 2 and 20 (compressed-layer RoPE) over every dense_fast() schedule of s2
// and c1, REF's per-layer number beside each point; and sparse_sdpa alone, through attend, on REF's
// kernels/sparse_attn cases (docs/REFDATA.md § kernels/sparse_attn).

#include <doctest/doctest.h>

#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "attn_golden.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/attention/output.hpp"
#include "dense/step_tables.hpp"
#include "fixture.hpp"
#include "golden.hpp"
#include "metrics.hpp"
#include "ref_dump.hpp"
#include "ref_report.hpp"

using namespace ttiom::test::dense;
using ttiom::test::bf16_to_float;
using ttiom::test::RefDump;
namespace attn = ttiom::dense::attn;

namespace {

const std::vector<std::string> kWindowPoints{"attn.qr", "attn.q", "attn.kv", "attn.o", "attn.o_a", "attn.out"};
const std::vector<std::string> kCompressedPoints{"attn.q", "attn.kv"};

void golden_layers(Blocks& b, const Golden& g) {
    for (const int layer : {0, 1}) {
        CAPTURE(layer);
        attn_golden::golden_case(b, g, layer, kWindowPoints, true, true);
    }
    for (const int layer : {2, 20}) {
        CAPTURE(layer);
        attn_golden::golden_case(b, g, layer, kCompressedPoints, false, false);
    }
}

}  // namespace

TEST_CASE("ATTN full: golden s2 at layers 0, 1, 2 and 20") {
    BlocksCase c;
    golden_layers(*c, c->s2);
}

TEST_CASE("ATTN full: golden c1 at layers 0, 1, 2 and 20") {
    BlocksCase c;
    golden_layers(*c, c->c1);
}

// q [1,16,64,512], kv [1,N,512] bf16 standard normal, attn_sink f32 in [-4, 4], topk_idxs int32 [1,16,k] (unique per
// row, -1 slots anywhere; row 0 all -1), o bf16 [1,16,64,512]. Bounds: rel. L2 <= 2.5e-2, max abs <= 3.5e-2 (1.25 x
// the measured 2.7e-2: sparse_sdpa keeps its scores in bf16; E1's 0.0029 was on inputs of std 0.5).
TEST_CASE("ATTN full: sparse_sdpa on REF's kernels/sparse_attn cases") {
    BlocksCase c;
    ttnn::MeshDevice& device = c->stack.device();
    constexpr std::uint32_t M = 16, H = attn::kHeads, D = attn::kHeadDim;
    for (const char* name : {"n900_topk640", "n4096_topk640", "n300_topk128"}) {
        CAPTURE(name);
        const RefDump dump =
            RefDump::open(refdata_dir() / "kernels" / "sparse_attn" / (std::string(name) + ".safetensors"));
        const auto q = dump.data<std::uint16_t>("q");
        const auto kv = dump.data<std::uint16_t>("kv");
        const auto sink = dump.data<float>("attn_sink");
        const auto idx = dump.data<std::int32_t>("topk_idxs");
        const auto o = dump.data<std::uint16_t>("o");
        const auto N = static_cast<std::uint32_t>(dump.shape("kv")[1]);
        const auto k = static_cast<std::uint32_t>(dump.shape("topk_idxs")[2]);

        // q as [1, H, M, D] (sparse_sdpa's head-major form); the list with the -1 slots compacted to a sentinel tail,
        // and row 0 (all -1, no valid key) given index 0 and left out of the comparison.
        std::vector<bfloat16> q_hm(q.size());
        for (std::uint32_t m = 0; m < M; ++m) {
            for (std::uint32_t h = 0; h < H; ++h) {
                for (std::uint32_t d = 0; d < D; ++d) {
                    q_hm[((static_cast<std::size_t>(h) * M + m) * D) + d] =
                        std::bit_cast<bfloat16>(q[((static_cast<std::size_t>(m) * H + h) * D) + d]);
                }
            }
        }
        std::vector<bfloat16> kv_host(kv.size());
        for (std::size_t i = 0; i < kv.size(); ++i) {
            kv_host[i] = std::bit_cast<bfloat16>(kv[i]);
        }
        std::vector<std::uint32_t> list(static_cast<std::size_t>(M) * k, ttiom::dense::kSentinel);
        for (std::uint32_t m = 0; m < M; ++m) {
            std::size_t n = 0;
            for (std::uint32_t j = 0; j < k; ++j) {
                const std::int32_t e = idx[(static_cast<std::size_t>(m) * k) + j];
                if (e >= 0) {
                    list[(static_cast<std::size_t>(m) * k) + n++] = static_cast<std::uint32_t>(e);
                }
            }
            if (n == 0) {
                list[static_cast<std::size_t>(m) * k] = 0;
            }
        }
        const auto bf16 = ttnn::DataType::BFLOAT16;
        const ttnn::Tensor q_d = attn::upload(device, std::move(q_hm), ttnn::Shape({1, H, M, D}), bf16);
        const ttnn::Tensor kv_d = attn::upload(device, std::move(kv_host), ttnn::Shape({1, 1, N, D}), bf16);
        const ttnn::Tensor list_d =
            attn::upload(device, std::move(list), ttnn::Shape({1, 1, M, k}), ttnn::DataType::UINT32);
        const ttnn::Tensor sink_d = attn::scaled_sink(device, sink);
        const std::vector<bfloat16> out = attn::attend(q_d, kv_d, list_d, sink_d).to_vector<bfloat16>();
        REQUIRE(out.size() == o.size());

        std::vector<float> got, want;
        for (std::uint32_t m = 1; m < M; ++m) {
            for (std::uint32_t h = 0; h < H; ++h) {
                for (std::uint32_t d = 0; d < D; ++d) {
                    got.push_back(out[((static_cast<std::size_t>(h) * M + m) * D) + d]);
                    want.push_back(bf16_to_float(o[((static_cast<std::size_t>(m) * H + h) * D) + d]));
                }
            }
        }
        const Metrics metrics = compare(got, want);
        std::clog << report_line(std::string("sparse_attn ") + name, metrics, std::nullopt) << "\n";
        CHECK(metrics.nonfinite_equal);
        CHECK(metrics.rel_l2 <= 2.5e-2);
        CHECK(metrics.max_abs <= 3.5e-2);
    }
}
