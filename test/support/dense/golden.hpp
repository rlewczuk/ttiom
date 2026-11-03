// SPDX-License-Identifier: Apache-2.0
//
// The golden model sets (docs/REFDATA.md § Model sets) read by absolute position,
// the points they lack derived on the host, and the model constants the tests need.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "host_tensor.hpp"
#include "metrics.hpp"
#include "ref_dump.hpp"

namespace ttiom::test::dense {

// DeepSeek-V4.1-Flash-1017 inference/config.json; a test copy (TABLES owns the engine's).
inline constexpr int kLayers = 40;
inline constexpr int kWindow = 128;
inline constexpr std::array<int, kLayers> kCompressRatio = {0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                                                            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
inline constexpr std::array<int, 4> kKvSources = {2, 8, 14, 20};
inline constexpr std::array<int, 8> kIndexSources = {2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr int kIndexTopk = 512;
inline constexpr int kCandidateSource = 20;
inline constexpr int kCandidateBlock = 8;
inline constexpr int kCandidateTopBlocks = 2048;
inline constexpr int kExperts = 384;
inline constexpr int kPicks = 6;
inline constexpr int kHc = 4;
inline constexpr int kDim = 5120;
inline constexpr int kVocab = 129280;

// The layer of top.safetensors.
inline constexpr int kTop = -1;

// require_path("TTIOM_DATA_DIR") / "refdata"; throws std::runtime_error naming it unless it is a directory.
std::filesystem::path refdata_dir();
// A whole point of one file: BF16 (widened exactly) or F32.
HostTensor<float> to_float(const RefDump& dump, std::string_view point);
// A whole point of one file: I32, I64 or BOOL.
HostTensor<std::int64_t> to_index(const RefDump& dump, std::string_view point);

// The fp32 sum of routed.each [R, K, D] (pick order) over the picks [R, K] in ascending expert id, from +0.
HostTensor<float> derive_routed_out(const HostTensor<float>& each, const HostTensor<std::int64_t>& picks);
// Block.hc_post with B dropped: y[r, j] = post[r, j] x[r] + sum over i ascending of comb[r, i, j] residual[r, i],
// in fp32, rounded to bf16 (to nearest even) and returned as fp32. x [R, D], residual [R, H, D], post [R, H],
// comb [R, H, H].
HostTensor<float> hc_post(
    const HostTensor<float>& x,
    const HostTensor<float>& residual,
    const HostTensor<float>& post,
    const HostTensor<float>& comb);

// A golden model set, refdata/model/real/<set>, read by absolute position 0 .. end() - 1: position p < n_tokens
// from prefill/ (row p - first_pos), p >= n_tokens from decode/{p - n_tokens}/ (row 0). Files open on first use and
// stay open. Move-only; not thread-safe. Errors throw std::runtime_error naming the set, file, layer and point.
class Golden {
public:
    static Golden open(std::string_view set);

    const std::string& set() const { return set_; }
    std::int64_t n_tokens() const { return n_tokens_; }
    int n_decode() const { return n_decode_; }
    std::int64_t end() const { return n_tokens_ + n_decode_; }
    // The fed ids: the prompt, then the first n_decode decode ids (teacher forcing).
    const std::vector<std::int32_t>& tokens() const { return tokens_; }

    // layer kTop for top.safetensors
    const RefDump& prefill(int layer) const;
    const RefDump& decode(int step, int layer) const;

    // Whether positions [first, first + count) of a positional point are held; never throws.
    bool holds(int layer, std::string_view point, std::int64_t first, std::int64_t count) const;
    // [count, ...] rows of a positional BF16 or F32 point (rows) or I32, I64 or BOOL point (index_rows).
    HostTensor<float> rows(int layer, std::string_view point, std::int64_t first, std::int64_t count) const;
    HostTensor<std::int64_t> index_rows(
        int layer, std::string_view point, std::int64_t first, std::int64_t count) const;

    // Compressed rows j0 .. j0 + n - 1 of a KV source: "cache.compress_kv" or "cache.index_k". Rows before the
    // prefill's count come from its cache point, row j from the decode step (j + 1) ratio - 1 - n_tokens.
    HostTensor<float> compressed(int layer, std::string_view point, std::int64_t first, std::int64_t count) const;
    // attn.topk in golden column order, split into absolute window positions and compressed rows; -1 pads.
    AttnTopk attn_topk(int layer, std::int64_t first, std::int64_t count) const;
    // The file's routed.out where it holds the rows, else derive_routed_out(routed.each, router.picks).
    HostTensor<float> routed_out(int layer, std::int64_t first, std::int64_t count) const;
    // The streams after the attention's hc_post: hc_post(attn.out, in, attn.mix.post, attn.mix.comb).
    HostTensor<float> post_attn_streams(int layer, std::int64_t first, std::int64_t count) const;

private:
    Golden() = default;

    struct Place {
        const RefDump* file;
        std::int64_t row;
    };
    const RefDump* file(int step, int layer, bool required) const;  // step -1: prefill
    // The file and row of position p, or nullptr where not held; throws when `required`.
    Place place(int layer, std::string_view point, std::int64_t p, bool required) const;
    template <class T, class Read>
    HostTensor<T> gather(int layer, std::string_view point, std::int64_t first, std::int64_t count, Read&& read) const;
    std::string where(int step, int layer) const;

    std::string set_;
    std::filesystem::path dir_;
    std::int64_t n_tokens_ = 0;
    int n_decode_ = 0;
    std::vector<std::int32_t> tokens_;
    mutable std::map<std::pair<int, int>, RefDump> files_;
};

}  // namespace ttiom::test::dense
