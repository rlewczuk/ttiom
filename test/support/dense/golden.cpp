// SPDX-License-Identifier: Apache-2.0

#include "golden.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_paths.hpp"

namespace ttiom::test::dense {

namespace {

float round_to_bf16(float f) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
    if (std::isnan(f)) {
        bits |= 0x00400000u;  // quiet
    } else {
        bits += 0x7fffu + ((bits >> 16) & 1u);
    }
    return std::bit_cast<float>(bits & 0xffff0000u);
}

[[noreturn]] void bad_shapes(const char* what, const std::string& detail) {
    throw std::invalid_argument(std::string(what) + ": " + detail);
}

std::string shape_string(const std::vector<std::int64_t>& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        out += (i ? ", " : "") + std::to_string(shape[i]);
    }
    return out + "]";
}

void check_shape(
    const char* what, const char* name, const std::vector<std::int64_t>& got, const std::vector<std::int64_t>& want) {
    if (got != want) {
        bad_shapes(what, std::string(name) + " is " + shape_string(got) + ", not " + shape_string(want));
    }
}

bool has(const RefDump& dump, const std::string& name) {
    try {
        dump.shape(name);
        return true;
    } catch (const std::out_of_range&) {
        return false;
    }
}

// Points with no position: compressed rows, and the caches after the prefill.
bool positional(std::string_view point) {
    return point != "attn.latent" && point != "attn.compress_kv" && point != "indexer.k" &&
           !point.starts_with("cache.");
}

std::int64_t row_size_of(const std::vector<std::int64_t>& shape) {
    return std::accumulate(shape.begin() + 1, shape.end(), std::int64_t{1}, std::multiplies<>());
}

std::vector<std::int64_t> require(const RefDump& dump, const std::string& name) {
    if (!has(dump, name)) {
        throw std::runtime_error(dump.path().string() + ": no point " + name);
    }
    return dump.shape(name);
}

// Rows [row, row + n) of a float point (BF16 widened, F32) appended to out.
void append_float(
    const RefDump& dump, const std::string& name, std::int64_t row, std::int64_t n, std::vector<float>& out) {
    const std::int64_t size = row_size_of(dump.shape(name));
    const auto begin = static_cast<std::size_t>(row * size), count = static_cast<std::size_t>(n * size);
    const std::string& dtype = dump.dtype(name);
    if (dtype == "BF16") {
        const auto src = dump.data<std::uint16_t>(name).subspan(begin, count);
        const std::size_t at = out.size();
        out.resize(at + count);
        std::transform(src.begin(), src.end(), out.begin() + static_cast<std::ptrdiff_t>(at), bf16_to_float);
    } else if (dtype == "F32") {
        const auto d = dump.data<float>(name).subspan(begin, count);
        out.insert(out.end(), d.begin(), d.end());
    } else {
        throw std::runtime_error(dump.path().string() + ": point " + name + " is " + dtype + ", not BF16 or F32");
    }
}

// Rows [row, row + n) of an index point (I32, I64, BOOL) appended to out.
void append_index(
    const RefDump& dump, const std::string& name, std::int64_t row, std::int64_t n, std::vector<std::int64_t>& out) {
    const std::int64_t size = row_size_of(dump.shape(name));
    const auto begin = static_cast<std::size_t>(row * size), count = static_cast<std::size_t>(n * size);
    const std::string& dtype = dump.dtype(name);
    auto add = [&](auto span) {
        for (auto x : span.subspan(begin, count)) {
            out.push_back(static_cast<std::int64_t>(x));
        }
    };
    if (dtype == "I32") {
        add(dump.data<std::int32_t>(name));
    } else if (dtype == "I64") {
        add(dump.data<std::int64_t>(name));
    } else if (dtype == "BOOL") {
        add(dump.data<std::uint8_t>(name));
    } else {
        throw std::runtime_error(dump.path().string() + ": point " + name + " is " + dtype + ", not I32, I64 or BOOL");
    }
}

nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(path.string() + ": cannot open");
    }
    try {
        return nlohmann::json::parse(in);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
}

}  // namespace

std::filesystem::path refdata_dir() {
    const auto dir = require_path("TTIOM_DATA_DIR") / "refdata";
    if (!std::filesystem::is_directory(dir)) {
        throw std::runtime_error(
            dir.string() + " is not a directory: TTIOM_DATA_DIR must hold refdata/ (docs/REFDATA.md)");
    }
    return dir;
}

HostTensor<float> to_float(const RefDump& dump, std::string_view point) {
    const std::string name(point);
    HostTensor<float> out{require(dump, name), {}};
    append_float(dump, name, 0, out.shape.empty() ? 1 : out.shape[0], out.data);
    return out;
}

HostTensor<std::int64_t> to_index(const RefDump& dump, std::string_view point) {
    const std::string name(point);
    HostTensor<std::int64_t> out{require(dump, name), {}};
    append_index(dump, name, 0, out.shape.empty() ? 1 : out.shape[0], out.data);
    return out;
}

Golden Golden::open(std::string_view set) {
    Golden g;
    g.set_ = set;
    g.dir_ = refdata_dir() / "model" / "real" / g.set_;
    if (!std::filesystem::is_directory(g.dir_)) {
        throw std::runtime_error("no golden set " + g.set_ + ": " + g.dir_.string() + " is not a directory");
    }
    const auto manifest = read_json(g.dir_ / "manifest.json");
    const auto ids = read_json(g.dir_ / "ids.json");
    try {
        g.n_tokens_ = manifest.at("prompt").at("n_tokens").get<std::int64_t>();
        g.n_decode_ = manifest.at("prompt").at("n_decode").get<int>();
        const auto prompt = ids.at("prompt").get<std::vector<std::int32_t>>();
        const auto decode = ids.at("decode").get<std::vector<std::int32_t>>();
        if (static_cast<std::int64_t>(prompt.size()) != g.n_tokens_ ||
            static_cast<std::int64_t>(decode.size()) < g.n_decode_) {
            throw std::runtime_error("ids.json does not hold n_tokens and n_decode ids");
        }
        g.tokens_ = prompt;
        g.tokens_.insert(g.tokens_.end(), decode.begin(), decode.begin() + g.n_decode_);
    } catch (const std::exception& e) {
        throw std::runtime_error("golden set " + g.set_ + ": " + e.what());
    }
    return g;
}

std::string Golden::where(int step, int layer) const {
    char phase[32];
    std::snprintf(phase, sizeof phase, step < 0 ? "prefill" : "decode/%02d", step);
    return set_ + " " + phase + " " + (layer == kTop ? std::string("top") : "L" + std::to_string(layer));
}

const RefDump* Golden::file(int step, int layer, bool required) const {
    const auto key = std::pair{step, layer};
    if (const auto it = files_.find(key); it != files_.end()) {
        return &it->second;
    }
    char name[32];
    std::snprintf(name, sizeof name, layer == kTop ? "top.safetensors" : "L%02d.safetensors", layer);
    char sub[16];
    std::snprintf(sub, sizeof sub, "%02d", step);
    const auto path = step < 0 ? dir_ / "prefill" / name : dir_ / "decode" / sub / name;
    if (!std::filesystem::is_regular_file(path)) {
        if (required) {
            throw std::runtime_error(where(step, layer) + ": no file " + path.string());
        }
        return nullptr;
    }
    return &files_.emplace(key, RefDump::open(path)).first->second;
}

const RefDump& Golden::prefill(int layer) const { return *file(-1, layer, true); }

const RefDump& Golden::decode(int step, int layer) const {
    if (step < 0 || step >= n_decode_) {
        throw std::runtime_error(
            where(step, layer) + ": no decode step " + std::to_string(step) + " of " + std::to_string(n_decode_));
    }
    return *file(step, layer, true);
}

Golden::Place Golden::place(int layer, std::string_view point, std::int64_t p, bool required) const {
    const int step = p < n_tokens_ ? -1 : static_cast<int>(p - n_tokens_);
    const std::string name(point);
    auto fail = [&](const std::string& what) -> Place {
        if (!required) {
            return {nullptr, 0};
        }
        throw std::runtime_error(where(step, layer) + " " + name + " position " + std::to_string(p) + ": " + what);
    };
    if (!positional(point)) {
        return fail("not a positional point; read it with to_float(prefill(layer), point)");
    }
    if (p < 0 || p >= end()) {
        return fail("outside the set's positions 0.." + std::to_string(end() - 1));
    }
    const RefDump* f = required ? file(step, layer, true) : file(step, layer, false);
    if (f == nullptr) {
        return fail("no file");
    }
    if (!has(*f, name)) {
        return fail("the file has no such point");
    }
    std::int64_t first_pos = 0;
    try {
        first_pos = std::stoll(f->metadata("first_pos." + name));
    } catch (const std::out_of_range&) {
        first_pos = std::stoll(f->metadata("first_pos"));
    }
    const std::int64_t row = p - first_pos, rows = f->shape(name).at(0);
    if (row < 0 || row >= rows) {
        return fail(
            "not held: the file holds positions " + std::to_string(first_pos) + ".." +
            std::to_string(first_pos + rows - 1));
    }
    return {f, row};
}

bool Golden::holds(int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    try {
        for (std::int64_t p = first; p < first + count; ++p) {
            if (place(layer, point, p, false).file == nullptr) {
                return false;
            }
        }
        return count >= 0;
    } catch (const std::exception&) {
        return false;
    }
}

template <class T, class Read>
HostTensor<T> Golden::gather(
    int layer, std::string_view point, std::int64_t first, std::int64_t count, Read&& read) const {
    const std::string name(point);
    HostTensor<T> out{{count}, {}};
    for (std::int64_t p = first; p < first + count;) {
        const Place at = place(layer, point, p, true);
        const auto& shape = at.file->shape(name);
        if (p == first) {
            out.shape.insert(out.shape.end(), shape.begin() + 1, shape.end());
            out.data.reserve(static_cast<std::size_t>(count * out.row_size()));
        } else if (!std::equal(shape.begin() + 1, shape.end(), out.shape.begin() + 1, out.shape.end())) {
            throw std::runtime_error(
                where(-1, layer) + " " + name + " position " + std::to_string(p) +
                ": the row width differs from the earlier positions'");
        }
        // the rest of this file's rows in one copy
        const std::int64_t n = std::min(first + count - p, shape[0] - at.row);
        read(*at.file, name, at.row, n, out.data);
        p += n;
    }
    return out;
}

HostTensor<float> Golden::rows(int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    return gather<float>(layer, point, first, count, append_float);
}

HostTensor<std::int64_t> Golden::index_rows(
    int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    return gather<std::int64_t>(layer, point, first, count, append_index);
}

HostTensor<float> Golden::compressed(int layer, std::string_view point, std::int64_t first, std::int64_t count) const {
    const std::string cache_name(point);
    const char* decode_name = point == "cache.compress_kv" ? "attn.compress_kv"
                              : point == "cache.index_k"   ? "indexer.k"
                                                           : nullptr;
    if (decode_name == nullptr || layer < 0 || layer >= kLayers ||
        std::find(kKvSources.begin(), kKvSources.end(), layer) == kKvSources.end()) {
        throw std::runtime_error(
            where(-1, layer) + " " + cache_name +
            ": compressed reads cache.compress_kv or cache.index_k of a KV source");
    }
    const std::int64_t ratio = kCompressRatio[static_cast<std::size_t>(layer)];
    const RefDump& cache = prefill(layer);
    const auto shape = require(cache, cache_name);
    HostTensor<float> out{{count, shape.at(1)}, {}};
    for (std::int64_t j = first; j < first + count; ++j) {
        if (j >= 0 && j < shape[0]) {
            append_float(cache, cache_name, j, 1, out.data);
            continue;
        }
        const std::int64_t step = (j + 1) * ratio - 1 - n_tokens_;
        if (j < 0 || step >= n_decode_) {
            throw std::runtime_error(
                where(-1, layer) + " " + cache_name + ": compressed row " + std::to_string(j) +
                " is in neither the prefill's cache nor a decode step");
        }
        const RefDump& f = decode(static_cast<int>(step), layer);
        if (require(f, decode_name) != std::vector<std::int64_t>{1, shape[1]}) {
            throw std::runtime_error(f.path().string() + ": " + decode_name + " does not hold one new row");
        }
        append_float(f, decode_name, 0, 1, out.data);
    }
    return out;
}

AttnTopk Golden::attn_topk(int layer, std::int64_t first, std::int64_t count) const {
    std::vector<std::vector<std::int64_t>> window, comp;
    auto split = [&](std::span<const std::int64_t> row, std::int64_t p) {
        std::vector<std::int64_t> w, c;
        if (p < n_tokens_) {  // one prefill call over T: window positions, then T + compressed row
            const std::int64_t width = std::min<std::int64_t>(n_tokens_, kWindow);
            w.assign(row.begin(), row.begin() + width);
            for (std::int64_t v : row.subspan(static_cast<std::size_t>(width))) {
                c.push_back(v >= 0 ? v - n_tokens_ : -1);
            }
        } else {  // decode: ring slots, then window_size + compressed row
            for (std::int64_t s : row.first(kWindow)) {
                w.push_back(s >= 0 ? p - ((p - s) % kWindow + kWindow) % kWindow : -1);
            }
            for (std::int64_t v : row.subspan(kWindow)) {
                c.push_back(v >= 0 ? v - kWindow : -1);
            }
        }
        window.push_back(std::move(w));
        comp.push_back(std::move(c));
    };
    const std::int64_t prefill_end = std::min(first + count, n_tokens_);
    if (first < prefill_end) {
        const HostTensor<std::int64_t> t = index_rows(layer, "attn.topk", first, prefill_end - first);
        for (std::int64_t r = 0; r < t.rows(); ++r) {
            split(t.row(r), first + r);
        }
    }
    for (std::int64_t p = std::max(first, n_tokens_); p < first + count; ++p) {
        split(index_rows(layer, "attn.topk", p, 1).row(0), p);
    }
    auto pack = [count](const std::vector<std::vector<std::int64_t>>& rows) {
        std::size_t width = 0;
        for (const auto& r : rows) {
            width = std::max(width, r.size());
        }
        HostTensor<std::int64_t> t{{count, static_cast<std::int64_t>(width)}, {}};
        for (const auto& r : rows) {
            t.data.insert(t.data.end(), r.begin(), r.end());
            t.data.insert(t.data.end(), width - r.size(), -1);
        }
        return t;
    };
    return {pack(window), pack(comp)};
}

HostTensor<float> Golden::routed_out(int layer, std::int64_t first, std::int64_t count) const {
    if (holds(layer, "routed.out", first, count)) {
        return rows(layer, "routed.out", first, count);
    }
    return derive_routed_out(rows(layer, "routed.each", first, count), index_rows(layer, "router.picks", first, count));
}

HostTensor<float> Golden::post_attn_streams(int layer, std::int64_t first, std::int64_t count) const {
    return hc_post(
        rows(layer, "attn.out", first, count),
        rows(layer, "in", first, count),
        rows(layer, "attn.mix.post", first, count),
        rows(layer, "attn.mix.comb", first, count));
}

HostTensor<float> derive_routed_out(const HostTensor<float>& each, const HostTensor<std::int64_t>& picks) {
    if (each.shape.size() != 3) {
        bad_shapes("derive_routed_out", "routed.each is " + shape_string(each.shape) + ", not [R, K, D]");
    }
    const std::int64_t rows = each.shape[0], k = each.shape[1], dim = each.shape[2];
    check_shape("derive_routed_out", "router.picks", picks.shape, {rows, k});
    HostTensor<float> out{{rows, dim}, std::vector<float>(static_cast<std::size_t>(rows * dim), 0.0f)};
    std::vector<std::int64_t> order(static_cast<std::size_t>(k));
    for (std::int64_t r = 0; r < rows; ++r) {
        const auto p = picks.row(r);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
            return p[static_cast<std::size_t>(a)] < p[static_cast<std::size_t>(b)];
        });
        float* y = out.data.data() + r * dim;
        const auto e = each.row(r);
        for (std::int64_t j : order) {
            for (std::int64_t d = 0; d < dim; ++d) {
                y[d] += e[static_cast<std::size_t>(j * dim + d)];
            }
        }
    }
    return out;
}

HostTensor<float> hc_post(
    const HostTensor<float>& x,
    const HostTensor<float>& residual,
    const HostTensor<float>& post,
    const HostTensor<float>& comb) {
    if (x.shape.size() != 2 || residual.shape.size() != 3) {
        bad_shapes(
            "hc_post",
            "x " + shape_string(x.shape) + " and residual " + shape_string(residual.shape) +
                " are not [R, D] and [R, H, D]");
    }
    const std::int64_t rows = x.shape[0], dim = x.shape[1], hc = residual.shape[1];
    check_shape("hc_post", "residual", residual.shape, {rows, hc, dim});
    check_shape("hc_post", "post", post.shape, {rows, hc});
    check_shape("hc_post", "comb", comb.shape, {rows, hc, hc});
    HostTensor<float> out{{rows, hc, dim}, std::vector<float>(static_cast<std::size_t>(rows * hc * dim))};
    for (std::int64_t r = 0; r < rows; ++r) {
        const auto xr = x.row(r), res = residual.row(r), pr = post.row(r), cr = comb.row(r);
        for (std::int64_t j = 0; j < hc; ++j) {
            float* y = out.data.data() + (r * hc + j) * dim;
            for (std::int64_t d = 0; d < dim; ++d) {
                float sum = cr[static_cast<std::size_t>(j)] * res[static_cast<std::size_t>(d)];
                for (std::int64_t i = 1; i < hc; ++i) {
                    sum = sum + cr[static_cast<std::size_t>(i * hc + j)] * res[static_cast<std::size_t>(i * dim + d)];
                }
                y[d] = round_to_bf16(pr[static_cast<std::size_t>(j)] * xr[static_cast<std::size_t>(d)] + sum);
            }
        }
    }
    return out;
}

}  // namespace ttiom::test::dense
