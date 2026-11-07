// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "moe/seams.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::moe {

// The real Backend: HotExpertFfn, ColdExpertFfn (from the Model Directory's Host Variants), ExpertCache and MOE's
// TTNN buffers on the device that bind() gives. References outlive it.
std::unique_ptr<Backend> make_backend(const ModelDir&, host::ThreadPool&, const ExpertCacheConfig&);

}  // namespace ttiom::moe
