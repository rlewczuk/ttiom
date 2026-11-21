// SPDX-License-Identifier: Apache-2.0

#include "record_fixture.hpp"

#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

#include "host/kernels.hpp"
#include "meta_gguf.hpp"
#include "synthetic.hpp"

namespace ttiom::test::host {

namespace hd = ttiom::host::detail;

void AlignedBytes::Free::operator()(std::byte* p) const { std::free(p); }

AlignedBytes::AlignedBytes(std::size_t bytes) : size((bytes + 4095) / 4096 * 4096) {
    p.reset(static_cast<std::byte*>(std::aligned_alloc(4096, size)));
    if (!p) {
        throw std::bad_alloc();
    }
}

const RecordModel& RecordModel::get() {
    static const RecordModel model;
    return model;
}

RecordModel::RecordModel() : metadata_(ffn_metadata(4).read()) {
    layout_.experts = record_experts;
    layout_.expert_used_count = 6;
    std::uint64_t total = 0;
    for (int l = 0; l < 4; ++l) {
        hd::RecordLayer rl;
        for (int m = 0; m < 3; ++m) {
            const int type = m == 2 ? pairings[l].down : pairings[l].gate_up;
            const int k = m == 2 ? inter : hidden;
            const int n = m == 2 ? hidden : inter;
            rl.types[static_cast<std::size_t>(m)] = static_cast<gguf::Type>(type);
            rl.bytes[static_cast<std::size_t>(m)] = static_cast<std::uint64_t>(n) * (k / hd::qk_k) * block_bytes(type);
        }
        rl.clamp = 10.0F;
        rl.rec = rl.bytes[0] + rl.bytes[1] + rl.bytes[2];
        layout_.layers.push_back(rl);
        layer_start_.push_back(total);
        total += record_experts * ((rl.rec + 4095) / 4096 * 4096);
    }
    records_ = std::make_unique<AlignedBytes>(total);
    std::vector<std::thread> threads;
    for (int l = 0; l < 4; ++l) {
        for (int m = 0; m < 3; ++m) {
            const int type = m == 2 ? pairings[l].down : pairings[l].gate_up;
            const int k = m == 2 ? inter : hidden;
            const int n = m == 2 ? hidden : inter;
            const std::size_t slice = layout_.layers[static_cast<std::size_t>(l)].bytes[static_cast<std::size_t>(m)];
            buffers_[l][m].resize(slice * record_experts);
            IstaExperts t{};
            t.type = static_cast<gguf::Type>(type);
            t.ne = {static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(n), record_experts};
            t.bytes = FileRange{};
            t.slice_size = slice;
            experts_.push_back(t);
            data_.push_back(buffers_[l][m].data());
            threads.emplace_back([this, l, m, type, slice] {
                Rng rng(0x2EC0000ULL + static_cast<std::uint64_t>(l) * 3 + static_cast<std::uint64_t>(m));
                fill_random_blocks(type, buffers_[l][m].data(), slice * record_experts / block_bytes(type), rng);
                const auto& rl = layout_.layers[static_cast<std::size_t>(l)];
                std::size_t at = 0;
                for (int i = 0; i < m; ++i) {
                    at += rl.bytes[static_cast<std::size_t>(i)];
                }
                for (int e = 0; e < record_experts; ++e) {
                    std::memcpy(
                        const_cast<std::byte*>(record(l, e)) + at,
                        buffers_[l][m].data() + static_cast<std::size_t>(e) * slice,
                        slice);
                }
            });
        }
    }
    for (auto& t : threads) {
        t.join();
    }
}

hd::ExpertSource RecordModel::source() const { return hd::ExpertSource{&metadata_, experts_, data_}; }

std::uint64_t RecordModel::rec(int layer) const { return layout_.layers.at(static_cast<std::size_t>(layer)).rec; }

std::uint64_t RecordModel::pad_rec(int layer) const { return (rec(layer) + 4095) / 4096 * 4096; }

const std::byte* RecordModel::record(int layer, int expert) const {
    return records_->data() + layer_start_.at(static_cast<std::size_t>(layer)) +
           static_cast<std::size_t>(expert) * pad_rec(layer);
}

std::vector<ttiom::host::ColdPick> with_records(std::vector<ttiom::host::ColdPick> picks, int layer) {
    const RecordModel& model = RecordModel::get();
    for (auto& p : picks) {
        p.record = model.record(layer, p.expert);
    }
    return picks;
}

}  // namespace ttiom::test::host
