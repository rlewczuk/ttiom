# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

# The scripted fake engine (FAKE-ENGINE): build/test/server/ttiom-fake-engine, on ttiom_protocol only.
add_executable(ttiom_fake_engine
        fake_engine/config.cpp
        fake_engine/config.hpp
        fake_engine/main.cpp
        fake_engine/model.cpp
        fake_engine/model.hpp
        fake_engine/script.cpp
        fake_engine/script.hpp
)
set_target_properties(ttiom_fake_engine PROPERTIES OUTPUT_NAME ttiom-fake-engine)
target_compile_definitions(ttiom_fake_engine PRIVATE TTIOM_PROJECT_VERSION="${PROJECT_VERSION}")
target_link_libraries(ttiom_fake_engine PRIVATE ttiom_protocol nlohmann_json::nlohmann_json Threads::Threads)

# The server's tests (003-SERVER), one executable shared by every server Sub-issue.
add_executable(test_server
        fake_engine_command.hpp
        fake_scripts.hpp
        handler_probe.hpp
        http_fixture.hpp
        json_schema_check.cpp
        json_schema_check.hpp
        run_fixture.hpp
        scheduler_route.hpp
        spec_keys.hpp
        sse.hpp
        test_cache.cpp
        test_cache_api.cpp
        test_cache_api_e2e.cpp
        server_render.hpp
        test_cache_break.cpp
        test_cache_break_e2e.cpp
        test_render_check.cpp
        test_chat_completions.cpp
        e2e_helpers.hpp
        responses_keys.hpp
        test_responses.cpp
        test_responses_compact.cpp
        test_client.cpp
        test_client.hpp
        test_command_line.cpp
        test_config.cpp
        test_constrained_e2e.cpp
        test_fake_engine.cpp
        test_generation.cpp
        test_http_binary.cpp
        test_http_connections.cpp
        test_http_framing.cpp
        test_http_limits.cpp
        test_http_logs.cpp
        test_http_server.cpp
        test_http_writers.cpp
        test_json_schema_check.cpp
        test_log.cpp
        test_run.cpp
        test_scheduler.cpp
        test_tls.cpp
        tls_cert.cpp
        tls_cert.hpp
        test_supervisor.cpp
)

# Parent death (test_supervisor.cpp): a process with a Supervisor that the test can SIGKILL.
add_executable(ttiom_supervisor_parent supervisor_parent.cpp)
target_link_libraries(ttiom_supervisor_parent PRIVATE ttiom_server)
# Child setup (test_supervisor.cpp): records the child's /proc status just before it execs the fake.
add_executable(ttiom_exec_status exec_status.cpp)

# The process cases run build/ttiom-server through test/support/subprocess.hpp (from ttiom_test_main).
# build/ttiom --fake-backend: three Chat Completions cases (test_chat_completions.cpp).
add_dependencies(test_server ttiom ttiom-server ttiom_fake_engine ttiom_supervisor_parent ttiom_exec_status)
target_compile_definitions(test_server
    PRIVATE
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
        TTIOM_SERVER_BIN="$<TARGET_FILE:ttiom-server>"
        TTIOM_FAKE_ENGINE_BIN="$<TARGET_FILE:ttiom_fake_engine>"
        TTIOM_SUPERVISOR_PARENT_BIN="$<TARGET_FILE:ttiom_supervisor_parent>"
        TTIOM_EXEC_STATUS_BIN="$<TARGET_FILE:ttiom_exec_status>"
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_PROJECT_VERSION="${PROJECT_VERSION}"
)

target_link_libraries(test_server
    PRIVATE
        ttiom_test_main
        ttiom_server
        ttiom_protocol
        ttiom_grammar
)

ttiom_add_test(NAME host_server_config COMMAND test_server --test-suite=config LABEL host)
ttiom_add_test(NAME host_server_http COMMAND test_server --test-suite=http LABEL host)
ttiom_add_test(NAME host_fake_engine COMMAND test_server --test-suite=fake_engine LABEL host)
ttiom_add_test(NAME host_server_tls COMMAND test_server --test-suite=tls LABEL host)
ttiom_add_test(NAME host_server_supervisor COMMAND test_server --test-suite=supervisor LABEL host)
ttiom_add_test(NAME host_server_scheduler COMMAND test_server --test-suite=scheduler LABEL host)
ttiom_add_test(NAME host_server_run COMMAND test_server --test-suite=run LABEL host)
ttiom_add_test(NAME host_server_generation COMMAND test_server --test-suite=generation LABEL host)
ttiom_add_test(NAME host_server_chat_completions COMMAND test_server --test-suite=chat_completions LABEL host)
ttiom_add_test(NAME host_server_chat_completions_e2e COMMAND test_server --test-suite=chat_completions_e2e LABEL host)
ttiom_add_test(NAME host_server_responses COMMAND test_server --test-suite=responses LABEL host)
ttiom_add_test(NAME host_server_responses_e2e COMMAND test_server --test-suite=responses_e2e LABEL host)
ttiom_add_test(NAME host_server_responses_compact COMMAND test_server --test-suite=responses_compact LABEL host)
ttiom_add_test(NAME host_server_cache_break COMMAND test_server --test-suite=cache_break LABEL host)
ttiom_add_test(NAME host_server_cache_break_e2e COMMAND test_server --test-suite=cache_break_e2e LABEL host)
ttiom_add_test(NAME host_server_render_check COMMAND test_server --test-suite=render_check,render_check_e2e LABEL host)
ttiom_add_test(NAME host_server_cache COMMAND test_server --test-suite=cache_identity,cache_e2e LABEL host)
ttiom_add_test(NAME host_server_cache_api COMMAND test_server --test-suite=cache_api LABEL host)
ttiom_add_test(NAME host_server_cache_api_e2e COMMAND test_server --test-suite=cache_api_e2e LABEL host)
ttiom_add_test(NAME host_server_constrained_e2e COMMAND test_server --test-suite=constrained_e2e,json_schema_check
        LABEL host)
# Their timing bounds go through slack(), which sanitizer builds (TTIOM_TEST_TIMEOUT_FACTOR 3) must widen too.
set_property(TEST host_server_supervisor host_server_scheduler host_server_run host_server_generation
        host_server_chat_completions host_server_chat_completions_e2e host_server_responses host_server_responses_e2e
        host_server_responses_compact host_server_constrained_e2e host_server_cache host_server_cache_break
        host_server_cache_break_e2e host_server_cache_api host_server_cache_api_e2e host_server_render_check
        APPEND PROPERTY ENVIRONMENT
        "TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}")

# The Open Responses compliance suite (003-SERVER/COMPACT): its 9 host tests against ttiom-server on the fake engine,
# opt-in (bun and the OR checkout, path options). Run:
#   set -a; . .cswd/machine.env; set +a; ctest --test-dir build -R '^server_or_compliance$' --output-on-failure
# Budgets: the first run (installing node_modules in the OR checkout) <= 5 min and <= 1 GiB written, later runs
# <= 60 s and <= 16 MiB. Measured 2026-11-22 at load 9.5, io full avg60 2.6: the first run 2.0 s and 553 MiB
# (bun's cache ~/.bun/install/cache 78 -> 538 MiB, the rest node_modules), a later run 0.14 s and 8 KiB.
ttiom_add_test(NAME server_or_compliance
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/or_compliance.sh --server $<TARGET_FILE:ttiom-server>
                --fake $<TARGET_FILE:ttiom_fake_engine>
                --script ${PROJECT_SOURCE_DIR}/test/data/server/or_compliance.script.json
        LABEL long TIMEOUT 600 NEEDS TTIOM_OPENRESPONSES_DIR TTIOM_BUN)
