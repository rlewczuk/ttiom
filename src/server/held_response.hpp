// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

#include "server/response.hpp"
#include "server/scheduler.hpp"

namespace ttiom::server {

// A non-streaming response under the header rule (SCHEDULER spec § Non-streaming): before the first keep-alive it is
// one plain response with its real status; after it, 200 chunked application/json with "\n" keep-alive chunks, then
// the JSON as the last chunk, or a closed connection without the last chunk on a failure. Every bool: false =
// disconnect. On the handler's thread only.
class HeldResponse {
public:
    explicit HeldResponse(Response& response) : response_(response) {}

    bool on_headers_due();    // 200, Transfer-Encoding: chunked, Content-Type: application/json
    bool on_keepalive_due();  // one "\n" chunk
    bool finish(std::string_view json);
    void fail(const ErrorReply& reply);

private:
    Response& response_;
};

}  // namespace ttiom::server
