// SPDX-License-Identifier: Apache-2.0

#include "server/held_response.hpp"

namespace ttiom::server {

bool HeldResponse::on_headers_due() {
    return response_.headers_sent() || response_.start_chunked(200, "application/json");
}

bool HeldResponse::on_keepalive_due() { return response_.headers_sent() && response_.write("\n"); }

bool HeldResponse::finish(std::string_view json) {
    if (!response_.headers_sent()) {
        return response_.send(200, "application/json", json);
    }
    return response_.write(json) && response_.finish();
}

void HeldResponse::fail(const ErrorReply& reply) {
    if (!response_.headers_sent()) {
        send_error(response_, reply);
    } else {
        response_.access().error_code = reply.code;
        response_.abort();
    }
}

}  // namespace ttiom::server
