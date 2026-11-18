// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "moe/seams.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::moe {

// The real Backend: CodedHotExpertFfn and the ExpertCache on the Model Directory's Coded Pack (docs/architecture.md
// § 5.4), ColdExpertFfn (from its Host Variants) and MOE's TTNN buffers on the device that bind() gives. It throws
// LoadError when the Model Directory has no Coded Pack. References outlive it.
std::unique_ptr<Backend> make_backend(const ModelDir&, host::ThreadPool&, const ExpertCacheConfig&);

}  // namespace ttiom::moe
