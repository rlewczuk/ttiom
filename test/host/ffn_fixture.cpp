// SPDX-License-Identifier: Apache-2.0

#include "ffn_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <thread>

#include "host/kernels.hpp"
#include "meta_gguf.hpp"
#include "oracle.hpp"
#include "synthetic.hpp"

namespace ttiom::test::host {

namespace hd = ttiom::host::detail;

const Pairing pairings[4] = {
    {hd::type_iq2_xxs, hd::type_iq2_xxs},  // ISTA layer 0
    {hd::type_iq2_s, hd::type_iq2_xs},     // 17
    {hd::type_iq2_xs, hd::type_iq3_xxs},   // 23
    {hd::type_iq2_s, hd::type_iq2_s},      // 25
};

const SyntheticModel& SyntheticModel::get() {
    static const SyntheticModel model;
    return model;
}

SyntheticModel::SyntheticModel() : metadata_(ffn_metadata(4).read()) {
    std::vector<std::thread> threads;
    for (int l = 0; l < 4; ++l) {
        for (int m = 0; m < 3; ++m) {
            const int type = m == 2 ? pairings[l].down : pairings[l].gate_up;
            const int k = m == 2 ? inter : hidden;
            const int n = m == 2 ? hidden : inter;
            const std::size_t slice = static_cast<std::size_t>(n) * (k / hd::qk_k) * block_bytes(type);
            buffers_[l][m].resize(slice * n_experts);
            IstaExperts t{};
            t.type = static_cast<gguf::Type>(type);
            t.ne = {static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(n), n_experts};
            t.bytes = FileRange{};
            t.slice_size = slice;
            experts_.push_back(t);
            data_.push_back(buffers_[l][m].data());
            threads.emplace_back([this, l, m, type, slice] {
                Rng rng(0xC01D0000ULL + static_cast<std::uint64_t>(l) * 3 + static_cast<std::uint64_t>(m));
                fill_random_blocks(type, buffers_[l][m].data(), slice * n_experts / block_bytes(type), rng);
            });
        }
    }
    for (auto& t : threads) {
        t.join();
    }
}

hd::ExpertSource SyntheticModel::source() const { return hd::ExpertSource{&metadata_, experts_, data_}; }

namespace {

std::vector<float> random_x(int n_rows, double scale, Rng& rng) {
    std::vector<float> x(static_cast<std::size_t>(n_rows) * hidden);
    for (auto& v : x) {
        v = static_cast<float>(scale * rng.normal());
    }
    return x;
}

}  // namespace

Batch decode_batch(std::uint64_t seed, double x_scale, int n) {
    Rng rng(seed);
    Batch b;
    b.n_rows = 1;
    b.x = random_x(1, x_scale, rng);
    std::vector<int> experts(static_cast<std::size_t>(n));
    std::iota(experts.begin(), experts.end(), 0);
    for (int i = 0; i < 6; ++i) {
        std::swap(
            experts[static_cast<std::size_t>(i)],
            experts[static_cast<std::size_t>(i) + rng.below(static_cast<std::size_t>(n - i))]);
        b.picks.push_back({0, experts[static_cast<std::size_t>(i)], static_cast<float>(rng.uniform(0.05, 0.5))});
    }
    return b;
}

Batch prefill_batch(std::uint64_t seed, double x_scale) {
    Rng rng(seed);
    Batch b;
    b.n_rows = 512;
    b.x = random_x(b.n_rows, x_scale, rng);
    const int usable = b.n_rows - 1;  // row 511 gets no pick
    std::vector<int> load(static_cast<std::size_t>(usable), 0);
    std::vector<int> rows(static_cast<std::size_t>(usable));
    std::vector<std::uint64_t> key(static_cast<std::size_t>(usable));
    for (int e = n_experts - 1; e >= 0; --e) {
        // the e + 1 least loaded rows, ties broken at random
        std::iota(rows.begin(), rows.end(), 0);
        for (auto& k : key) {
            k = rng.next();
        }
        std::sort(rows.begin(), rows.end(), [&](int a, int c) {
            const auto ua = static_cast<std::size_t>(a);
            const auto uc = static_cast<std::size_t>(c);
            return load[ua] != load[uc] ? load[ua] < load[uc] : key[ua] < key[uc];
        });
        for (int i = 0; i <= e; ++i) {
            const int r = rows[static_cast<std::size_t>(i)];
            ++load[static_cast<std::size_t>(r)];
            b.picks.push_back({r, e, static_cast<float>(rng.uniform(0.05, 0.5))});
        }
    }
    for (std::size_t i = b.picks.size(); i > 1; --i) {
        std::swap(b.picks[i - 1], b.picks[rng.below(i)]);
    }
    return b;
}

Batch spread_batch(std::uint64_t seed, double x_scale, int experts) {
    Rng rng(seed);
    Batch b;
    b.n_rows = 512;
    b.x = random_x(b.n_rows, x_scale, rng);
    const int usable = b.n_rows - 1;  // row 511 gets no pick
    std::vector<int> load(static_cast<std::size_t>(usable), 0);
    std::vector<int> rows(static_cast<std::size_t>(usable));
    std::vector<std::uint64_t> key(static_cast<std::size_t>(usable));
    for (int e = experts - 1; e >= 0; --e) {
        // the least loaded rows, ties broken at random
        std::iota(rows.begin(), rows.end(), 0);
        for (auto& k : key) {
            k = rng.next();
        }
        std::sort(rows.begin(), rows.end(), [&](int a, int c) {
            const auto ua = static_cast<std::size_t>(a);
            const auto uc = static_cast<std::size_t>(c);
            return load[ua] != load[uc] ? load[ua] < load[uc] : key[ua] < key[uc];
        });
        const int n = e == 0 ? 1 : 4 * e + 4;
        for (int i = 0; i < n; ++i) {
            const int r = rows[static_cast<std::size_t>(i)];
            ++load[static_cast<std::size_t>(r)];
            b.picks.push_back({r, e, static_cast<float>(rng.uniform(0.05, 0.5))});
        }
    }
    for (std::size_t i = b.picks.size(); i > 1; --i) {
        std::swap(b.picks[i - 1], b.picks[rng.below(i)]);
    }
    return b;
}

Batch skewed_batch(std::uint64_t seed, double x_scale, int n) {
    constexpr int big = 9;
    Rng rng(seed);
    Batch b;
    b.n_rows = 300;
    b.x = random_x(b.n_rows, x_scale, rng);
    std::vector<int> rows(static_cast<std::size_t>(b.n_rows));
    std::iota(rows.begin(), rows.end(), 0);
    for (std::size_t i = rows.size(); i > 1; --i) {
        std::swap(rows[i - 1], rows[rng.below(i)]);
    }
    for (int i = 0; i < 260; ++i) {
        b.picks.push_back({rows[static_cast<std::size_t>(i)], big, static_cast<float>(rng.uniform(0.05, 0.5))});
    }
    for (int r = 0; r < b.n_rows; ++r) {
        const int e = static_cast<int>(rng.below(static_cast<std::size_t>(n - 1)));
        b.picks.push_back({r, e < big ? e : e + 1, static_cast<float>(rng.uniform(0.05, 0.5))});
    }
    for (std::size_t i = b.picks.size(); i > 1; --i) {
        std::swap(b.picks[i - 1], b.picks[rng.below(i)]);
    }
    return b;
}

Batch groups_batch(std::uint64_t seed, double x_scale, int n) {
    constexpr int shared = 5;
    Rng rng(seed);
    Batch b;
    b.n_rows = 32;
    b.x = random_x(b.n_rows, x_scale, rng);
    std::vector<int> others;  // every expert but the shared one
    for (int e = 0; e < n; ++e) {
        if (e != shared) {
            others.push_back(e);
        }
    }
    for (int r = 0; r < b.n_rows; ++r) {
        const int from_others = r < 12 ? 5 : 6;
        if (r < 12) {
            b.picks.push_back({r, shared, static_cast<float>(rng.uniform(0.05, 0.5)), r});
        }
        for (int i = 0; i < from_others; ++i) {
            const auto at = static_cast<std::size_t>(i);
            std::swap(others[at], others[at + rng.below(others.size() - at)]);
            b.picks.push_back({r, others[at], static_cast<float>(rng.uniform(0.05, 0.5)), r});
        }
    }
    return b;
}

Batch one_expert_batch(std::uint64_t seed, double x_scale, int n_rows, int expert) {
    Rng rng(seed);
    Batch b;
    b.n_rows = n_rows;
    b.x = random_x(n_rows, x_scale, rng);
    for (int r = 0; r < n_rows; ++r) {
        b.picks.push_back({r, expert, static_cast<float>(rng.uniform(0.05, 0.5))});
    }
    return b;
}

OracleFfn oracle_ffn(int layer, const Batch& batch) {
    const SyntheticModel& model = SyntheticModel::get();
    const auto source = model.source();
    const IstaExperts& gate = source.experts[3 * static_cast<std::size_t>(layer)];
    const IstaExperts& up = source.experts[3 * static_cast<std::size_t>(layer) + 1];
    const IstaExperts& down = source.experts[3 * static_cast<std::size_t>(layer) + 2];
    const std::byte* gate_data = source.data[3 * static_cast<std::size_t>(layer)];
    const std::byte* up_data = source.data[3 * static_cast<std::size_t>(layer) + 1];
    const std::byte* down_data = source.data[3 * static_cast<std::size_t>(layer) + 2];
    const double limit = 10.0;

    OracleFfn out;
    out.y.assign(static_cast<std::size_t>(batch.n_rows) * hidden, 0.0);
    std::size_t gate_over = 0;
    std::size_t up_over = 0;
    std::size_t values = 0;
    std::vector<std::byte> q(hidden / hd::qk_k * hd::q8k_block_bytes);
    for (int e = 0; e < n_experts; ++e) {
        std::vector<const ttiom::host::ColdPick*> mine;
        for (const auto& p : batch.picks) {
            if (p.expert == e) {
                mine.push_back(&p);
            }
        }
        if (mine.empty()) {
            continue;
        }
        std::sort(mine.begin(), mine.end(), [](auto* a, auto* b) { return a->row < b->row; });
        const int n = static_cast<int>(mine.size());
        std::vector<double> xd(static_cast<std::size_t>(n) * hidden);
        for (int i = 0; i < n; ++i) {
            hd::quantize_q8k(
                batch.x.data() + static_cast<std::size_t>(mine[static_cast<std::size_t>(i)]->row) * hidden,
                q.data(),
                hidden);
            dequantize_q8k(q.data(), hidden / hd::qk_k, xd.data() + static_cast<std::size_t>(i) * hidden);
        }
        std::vector<double> g(static_cast<std::size_t>(n) * inter);
        std::vector<double> u(g.size());
        oracle_matmul_f64(
            static_cast<int>(gate.type),
            gate_data + static_cast<std::size_t>(e) * gate.slice_size,
            gate.slice_size / inter,
            hidden / hd::qk_k,
            0,
            inter,
            n,
            xd.data(),
            g.data());
        oracle_matmul_f64(
            static_cast<int>(up.type),
            up_data + static_cast<std::size_t>(e) * up.slice_size,
            up.slice_size / inter,
            hidden / hd::qk_k,
            0,
            inter,
            n,
            xd.data(),
            u.data());
        std::vector<double> hd64(static_cast<std::size_t>(n) * inter);
        std::vector<float> h32(inter);
        std::vector<std::byte> hq(inter / hd::qk_k * hd::q8k_block_bytes);
        for (int i = 0; i < n; ++i) {
            const double w = mine[static_cast<std::size_t>(i)]->weight;
            for (int j = 0; j < inter; ++j) {
                const std::size_t idx = static_cast<std::size_t>(i) * inter + static_cast<std::size_t>(j);
                gate_over += g[idx] > limit ? 1 : 0;
                up_over += std::abs(u[idx]) > limit ? 1 : 0;
                ++values;
                const double gj = std::min(g[idx], limit);
                const double uj = std::clamp(u[idx], -limit, limit);
                h32[static_cast<std::size_t>(j)] = static_cast<float>(w * (gj / (1.0 + std::exp(-gj)) * uj));
            }
            hd::quantize_q8k(h32.data(), hq.data(), inter);
            dequantize_q8k(hq.data(), inter / hd::qk_k, hd64.data() + static_cast<std::size_t>(i) * inter);
        }
        std::vector<double> ye(static_cast<std::size_t>(n) * hidden);
        oracle_matmul_f64(
            static_cast<int>(down.type),
            down_data + static_cast<std::size_t>(e) * down.slice_size,
            down.slice_size / hidden,
            inter / hd::qk_k,
            0,
            hidden,
            n,
            hd64.data(),
            ye.data());
        for (int i = 0; i < n; ++i) {
            double* y = out.y.data() + static_cast<std::size_t>(mine[static_cast<std::size_t>(i)]->row) * hidden;
            for (int c = 0; c < hidden; ++c) {
                y[c] += ye[static_cast<std::size_t>(i) * hidden + static_cast<std::size_t>(c)];
            }
        }
    }
    out.gate_over = static_cast<double>(gate_over) / static_cast<double>(values);
    out.up_over = static_cast<double>(up_over) / static_cast<double>(values);
    return out;
}

RowErrors row_errors(const std::vector<float>& y, const OracleFfn& want, const Batch& batch) {
    std::vector<bool> has(static_cast<std::size_t>(batch.n_rows), false);
    for (const auto& p : batch.picks) {
        has[static_cast<std::size_t>(p.row)] = true;
    }
    RowErrors e;
    int counted = 0;
    for (int r = 0; r < batch.n_rows; ++r) {
        const std::size_t off = static_cast<std::size_t>(r) * hidden;
        if (!has[static_cast<std::size_t>(r)]) {
            e.empty_rows_zero = e.empty_rows_zero && std::all_of(
                                                         y.begin() + static_cast<std::ptrdiff_t>(off),
                                                         y.begin() + static_cast<std::ptrdiff_t>(off + hidden),
                                                         [](float v) { return v == 0.0F; });
            continue;
        }
        const double err = rel_l2(y.data() + off, want.y.data() + off, hidden);
        e.mean += err;
        e.max = std::max(e.max, err);
        ++counted;
    }
    e.mean /= std::max(counted, 1);
    return e;
}

}  // namespace ttiom::test::host
