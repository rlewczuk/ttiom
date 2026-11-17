// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "moe/seams.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::moe {

// The real Backend: the Hot Experts' FFN and the ExpertCache of config.form (HotExpertFfn on the Device Pack, or
// CodedHotExpertFfn on the Coded Pack: the one place that picks the mode, docs/architecture.md § 5.4), ColdExpertFfn
// (from the Model Directory's Host Variants) and MOE's TTNN buffers on the device that bind() gives. Under coded it
// throws LoadError when the Model Directory has no Coded Pack. References outlive it.
std::unique_ptr<Backend> make_backend(const ModelDir&, host::ThreadPool&, const ExpertCacheConfig&);

}  // namespace ttiom::moe
