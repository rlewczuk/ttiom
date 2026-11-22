// SPDX-License-Identifier: Apache-2.0

// make_host_form: the one choice point of the Host Forms (docs/architecture.md § 10.5).

#include "ttiom/host/host_form.hpp"

#include <memory>
#include <stdexcept>

#include "host/iq2xs_form.hpp"
#include "host/mxfp4_form.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::host {

std::unique_ptr<HostForm> make_host_form(FormKind kind, const ModelDir& dir) {
    switch (kind) {
        case FormKind::iq2_xs:
            if (!dir.has_host_pack()) {
                throw std::runtime_error(
                    "HostForm (iq2_xs): needs host-pack.gguf in the Model Directory; run ttiom-convert host-pack");
            }
            return detail::make_iq2xs_form(dir.host_pack());
        case FormKind::mxfp4: return detail::make_mxfp4_form(dir.coded_pack());
    }
    throw std::invalid_argument("make_host_form: unknown form");
}

}  // namespace ttiom::host
