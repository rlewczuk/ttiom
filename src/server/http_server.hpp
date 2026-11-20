// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "server/http_error.hpp"
#include "server/http_settings.hpp"
#include "server/log.hpp"
#include "server/request.hpp"
#include "server/response.hpp"
#include "server/router.hpp"
#include "server/transport.hpp"

namespace ttiom::server {

// The HTTP/1.1 server (HTTP spec): one accept thread per listener, one thread per connection running read →
// checks → body → handler → response, keep-alive or close. A handler runs on its connection's thread.
class Server {
public:
    Server(Log& log, HttpSettings settings, Router router, std::vector<ListenerSpec> listeners);  // binds; BindError
    ~Server();                                                                                    // close_all()
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    void start();                                                      // accept threads; one `listening` line each
    std::vector<std::pair<std::string, std::uint16_t>> bound() const;  // scheme, real port
    // Listeners closed, idle connections closed; a running handler goes on and its connection closes after it.
    void stop_accepting();
    void close_all();  // stop_accepting(), interrupt() every connection, join every thread

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom::server
