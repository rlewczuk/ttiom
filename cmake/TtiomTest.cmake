# SPDX-License-Identifier: Apache-2.0
#
# ttiom_add_test(): how every test is registered.
#
#   ttiom_add_test(NAME <n> COMMAND <cmd> [args...] LABEL host|device|model|long
#                  [TIMEOUT <s>] [LOCKS device|ram ...] [NEEDS TTIOM_<X> ...]
#                  [WORKING_DIRECTORY <dir>] [OUTPUT <dir> INPUTS <path> ...])
#
# - The test runs through ttiom-test-guard.sh, which skips it (exit 77) while a
#   NEEDS option is empty or a lock is missing from TTIOM_LOCKS_HELD (in a build
#   configured with TTIOM_TEST_TAKE_LOCKS=ON it takes the missing locks through
#   scripts/device-run instead; see its header). The label device implies LOCKS device.
# - A test with LOCKS device gets the target ttiom_device_probe (test/support), when it is
#   defined, as the guard's --probe: after a failed device test in the same device-run job,
#   the next one probes the device and resets it when it is hung.
# - host and device are the default set, which the Quickcheck runs; model and long are
#   opt-in. A test case over 10 s needs a one-line reason here; one over 22.5 min is
#   model or long, with its run command in a comment (docs/TESTING_MANUAL.md
#   § Test duration). A default test case writes ≤ 8 MiB to disk (8–64 MiB with a
#   reason in the test), the default set ≤ 768 MiB; an opt-in test gives its bytes in
#   that comment (§ Test disk writes).
# - TIMEOUT defaults to 180 s (host, device), 5400 s (long) or 10800 s (model), and is
#   multiplied by TTIOM_TEST_TIMEOUT_FACTOR. The guard gets that limit. With
#   TTIOM_TEST_TAKE_LOCKS=ON, a test with locks gets 960 s more as its ctest TIMEOUT
#   (two 300 s lock waits, the 30 s kill grace, a 300 s reset, 30 s slack), so that
#   its device-run, not ctest, stops it and resets the device. Without it, ctest's
#   TIMEOUT is the limit itself.
# - OUTPUT: a test that generates <dir> for other tests (a FIXTURES_SETUP) from the
#   INPUTS files and directories alone. <dir> is a symlink into the cache every checkout
#   of the machine shares ($TTIOM_TMP_DIR/ttiom-cache), keyed on the SHA-256 of the
#   command and the inputs; the test runs only when that entry is missing, writing the
#   <dir> its command names into a new entry; otherwise it passes without running. Name
#   every file the command reads: the generator, the code it imports, uv.lock, committed
#   data. One over 64 MiB says why at its registration (docs/TESTING_MANUAL.md § Test disk
#   writes).
# - Every non-empty path option reaches the test, so the cache wins over ctest's
#   environment.
# - A COMMAND that starts with an executable target runs that target's file, as in
#   add_test(). When it is one of this project's own targets and
#   TTIOM_TEST_WRAPPER is set, the wrapper goes first. Define the target before
#   the call.

include_guard(GLOBAL)
include(${CMAKE_CURRENT_LIST_DIR}/TtiomOptions.cmake)

# The INPUTS every OUTPUT test whose command is Python names: the ttiom package and its locked dependencies.
get_filename_component(_ttiom_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(TTIOM_PYTHON_INPUTS ${_ttiom_root}/python/src ${_ttiom_root}/python/pyproject.toml ${_ttiom_root}/python/uv.lock)

function(ttiom_add_test)
    cmake_parse_arguments(PARSE_ARGV 0 arg "" "NAME;LABEL;TIMEOUT;WORKING_DIRECTORY;OUTPUT" "COMMAND;LOCKS;NEEDS;INPUTS")
    set(where "ttiom_add_test(${arg_NAME})")
    if(arg_UNPARSED_ARGUMENTS)
        list(JOIN arg_UNPARSED_ARGUMENTS " " unexpected)
        message(FATAL_ERROR "${where}: unexpected arguments: ${unexpected}")
    endif()
    foreach(keyword IN LISTS arg_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "${where}: ${keyword} has no value")
    endforeach()
    foreach(keyword NAME COMMAND)
        if("${arg_${keyword}}" STREQUAL "")
            message(FATAL_ERROR "${where}: ${keyword} is missing")
        endif()
    endforeach()
    if("${arg_LABEL}" STREQUAL "")
        message(FATAL_ERROR "${where}: LABEL is missing; use one of host, device, model, long")
    endif()
    _ttiom_require_one_of("${where}" LABEL "${arg_LABEL}" host device model long)

    set(guard_args --name ${arg_NAME})
    get_property(path_options GLOBAL PROPERTY _ttiom_path_options)
    foreach(option IN LISTS arg_NEEDS)
        _ttiom_require_one_of("${where}" NEEDS "${option}" ${path_options})
        list(APPEND guard_args --needs ${option})
    endforeach()
    foreach(lock IN LISTS arg_LOCKS)
        _ttiom_require_one_of("${where}" LOCKS "${lock}" device ram)
    endforeach()
    if(arg_LABEL STREQUAL "device")
        list(APPEND arg_LOCKS device)
    endif()
    # In the order the locks are taken.
    foreach(lock device ram)
        if(lock IN_LIST arg_LOCKS)
            list(APPEND guard_args --lock ${lock})
        endif()
    endforeach()

    if("device" IN_LIST arg_LOCKS AND TARGET ttiom_device_probe)
        list(APPEND guard_args --probe $<TARGET_FILE:ttiom_device_probe>)
    endif()

    if(("${arg_OUTPUT}" STREQUAL "") AND NOT ("${arg_INPUTS}" STREQUAL ""))
        message(FATAL_ERROR "${where}: INPUTS needs OUTPUT")
    endif()
    if(NOT "${arg_OUTPUT}" STREQUAL "")
        if("${arg_INPUTS}" STREQUAL "")
            message(FATAL_ERROR "${where}: OUTPUT needs INPUTS")
        endif()
        list(APPEND guard_args --output ${arg_OUTPUT})
        foreach(input IN LISTS arg_INPUTS)
            list(APPEND guard_args --input ${input})
        endforeach()
    endif()

    set(timeout_host 180)
    set(timeout_device 180)
    set(timeout_model 10800)
    set(timeout_long 5400)
    set(timeout ${timeout_${arg_LABEL}})
    if(NOT "${arg_TIMEOUT}" STREQUAL "")
        if(NOT arg_TIMEOUT MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "${where}: TIMEOUT ${arg_TIMEOUT} is not a positive integer")
        endif()
        set(timeout ${arg_TIMEOUT})
    endif()
    math(EXPR timeout "${timeout} * ${TTIOM_TEST_TIMEOUT_FACTOR}")
    list(APPEND guard_args --timeout ${timeout})
    if(TTIOM_TEST_TAKE_LOCKS AND NOT "${arg_LOCKS}" STREQUAL "")
        list(APPEND guard_args --take-locks)
        math(EXPR timeout "${timeout} + 960")
    endif()

    set(command ${arg_COMMAND})
    list(POP_FRONT command program)
    if(TARGET ${program})
        get_target_property(type ${program} TYPE)
        if(type STREQUAL "EXECUTABLE")
            get_target_property(imported ${program} IMPORTED)
            if(NOT imported)
                list(APPEND guard_args --wrap)
            endif()
            set(program $<TARGET_FILE:${program}>)
        endif()
    endif()

    set(directory)
    if(NOT "${arg_WORKING_DIRECTORY}" STREQUAL "")
        set(directory WORKING_DIRECTORY ${arg_WORKING_DIRECTORY})
    endif()
    add_test(NAME ${arg_NAME}
        COMMAND ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ttiom-test-guard.sh ${guard_args} -- ${program} ${command}
        ${directory})
    set_tests_properties(${arg_NAME} PROPERTIES LABELS ${arg_LABEL} TIMEOUT ${timeout} SKIP_RETURN_CODE 77)

    set(environment)
    foreach(option IN LISTS path_options)
        if(NOT "${${option}}" STREQUAL "")
            list(APPEND environment "${option}=set:${${option}}")
        endif()
    endforeach()
    if(NOT "${environment}" STREQUAL "")
        set_property(TEST ${arg_NAME} PROPERTY ENVIRONMENT_MODIFICATION ${environment})
    endif()
endfunction()

function(_ttiom_require_one_of where keyword value)
    if(NOT value IN_LIST ARGN)
        list(JOIN ARGN ", " allowed)
        message(FATAL_ERROR "${where}: ${keyword} ${value} is not one of ${allowed}")
    endif()
endfunction()
