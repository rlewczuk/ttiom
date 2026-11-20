// SPDX-License-Identifier: Apache-2.0

// MoeStep's narrow seams over the Expert Cache, both Expert FFNs and MOE's own device work, so that its logic runs on
// the host with fakes (src/moe/testing.hpp); src/moe/adapters.cpp holds the real ones.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom::moe {

class HotSeam {  // HotExpertFfn
public:
    virtual ~HotSeam() = default;
    virtual std::uint64_t scan_bytes(int slots) const = 0;
    virtual void allocate_scan(std::span<const std::uint16_t> slots) = 0;
    virtual int write_picks(int layer, int R, std::span<const HotPick> picks) = 0;  // the writes it made
    virtual void enqueue(int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, ttnn::Tensor& out) = 0;
};

class ColdSeam {  // host::ColdExpertFfn
public:
    virtual ~ColdSeam() = default;
    // As ColdExpertFfn's: start returns at once; wait returns once y is complete (at once with no run in flight).
    virtual void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const host::ColdPick> picks,
        std::span<float> y,
        int spin_us) = 0;
    virtual host::JobTimes wait() = 0;
};

// A ColdSeam over a Host Form's kernel (src/moe/adapters.cpp): start forwards with no wave reads, wait forwards.
std::unique_ptr<ColdSeam> make_cold_seam(std::unique_ptr<host::HostKernel> kernel);

class CacheSeam {  // ExpertCache
public:
    virtual ~CacheSeam() = default;
    virtual int slot(int layer, int expert) const = 0;
    virtual const SlotTensors& slots(int layer) const = 0;
    virtual std::vector<placement::Result> commit() = 0;
    virtual void apply(const placement::Decisions&) = 0;
    virtual void pause_writes() = 0;
    virtual void resume_writes() = 0;
    virtual void start_initial_load(std::function<void(const InitialLoadReport&)> done) = 0;
    virtual void wait_initial_load() = 0;
    virtual void freeze() = 0;
    virtual ExpertCache* real() = 0;  // nullptr on fakes
};

// MOE's own buffers and device work, per shape R (32 or chunk_tokens): the Hot sum (fp32 [1,1,R,5120] TILE) and the
// Cold staging (fp32 [1,1,R,5120] ROW_MAJOR), both zero-filled at allocation.
class DeviceWork {
public:
    virtual ~DeviceWork() = default;
    virtual ttnn::Tensor& hot_sum(int R) = 0;
    virtual void zero_hot(int R) = 0;  // device: the Hot sum = +0.0
    // host: staging rows [first_row, first_row + rows) = rows × 5120 values of src; an empty src writes zeros.
    virtual void write_cold(int R, int first_row, int rows, std::span<const float> src) = 0;
    virtual void combine(int R, ttnn::Tensor& out) = 0;  // device: out = Hot sum + tilized staging, one add
    virtual void wait_device() = 0;                      // host: CQ0's work so far has finished
};

// Made once; prepare() asks it for the rest in the order of docs/architecture.md § 4.3 item 4.
class Backend {
public:
    virtual ~Backend() = default;
    virtual void bind(ttnn::MeshDevice& /*device*/) {}  // the public prepare(), before the rest
    virtual std::unique_ptr<HotSeam> make_hot(int max_rows) = 0;
    virtual std::unique_ptr<ColdSeam> make_cold(int max_rows) = 0;
    virtual std::unique_ptr<DeviceWork> make_device_work(int decode_rows, int chunk_tokens) = 0;
    virtual placement::Budgets budgets() = 0;
    virtual std::unique_ptr<CacheSeam> make_cache(const placement::Placement&) = 0;  // the last device allocation
};

}  // namespace ttiom::moe
