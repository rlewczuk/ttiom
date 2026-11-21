// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "moe/seams.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::moe {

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
