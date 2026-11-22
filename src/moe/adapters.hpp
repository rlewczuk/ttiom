// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

#include "moe/seams.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::moe {

// A HostReads that records each demand-class read's result under its destination before it forwards the done, for
// HostSeam::demand_result; everything else passes through. The record is guarded: dones run on reader threads. It
// keeps one result per destination, the last, so a later read into the same slot would overwrite a leased read's:
// the job's wave reads bypass it (ReaderSeam), and MOE records their results itself.
class DemandReads final : public HostReads {
public:
    explicit DemandReads(HostReads& inner) : inner_(inner) {}
    reader::Ticket submit(reader::ReadRequest) override;
    void raise(reader::Ticket t, reader::Priority p) override { inner_.raise(t, p); }
    bool cancel(reader::Ticket t) override { return inner_.cancel(t); }
    int lanes(reader::Pack p) const override { return inner_.lanes(p); }
    // The last demand-class result into dst whose done has run, removed; nullopt: none.
    std::optional<reader::ReadResult> take(const std::byte* dst);

private:
    HostReads& inner_;
    std::mutex m_;
    std::map<const std::byte*, reader::ReadResult> done_;
};

// The Coded Pack's layers and experts, and k from its ttiom-coded.config.inference (n_activated_experts): the real
// Backend's dims(), and the engine's routing trace's.
placement::TraceDims pack_dims(const CodedPack&);

// The real Backend: HotExpertFfn and the ExpertCache on the Model Directory's Coded Pack, which ModelDir::open
// requires (docs/architecture.md § 5), the Host Form's kernel over the HostCache's slots (records: HostForm::locate)
// and MOE's TTNN buffers on the device that bind() gives; both caches read through the Reader. References outlive it.
std::unique_ptr<Backend> make_backend(
    const ModelDir&,
    const host::HostForm&,
    host::ThreadPool&,
    const ExpertCacheConfig&,
    reader::Reader&,
    const HostCacheConfig&);

}  // namespace ttiom::moe
