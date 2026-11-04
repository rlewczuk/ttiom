# SPDX-License-Identifier: Apache-2.0
#
# ttiom_add_test(): how every test is registered.
#
#   ttiom_add_test(NAME <n> COMMAND <cmd> [args...] LABEL host|device|model|long
#                  [TIMEOUT <s>] [LOCKS device|ram ...] [NEEDS TTIOM_<X> ...]
#                  [WORKING_DIRECTORY <dir>])
#
# - The test runs through ttiom-test-guard.sh, which skips it (exit 77) while a
#   NEEDS option is empty or a lock is missing from TTIOM_LOCKS_HELD (in a build
#   configured with TTIOM_TEST_TAKE_LOCKS=ON it takes the missing locks through
#   scripts/device-run instead; see its header). The label device implies LOCKS device.
# - host and device are the default set, which the Quickcheck runs; model and long are
#   opt-in. A test case over 5 s needs a one-line reason here; one over 15 min is
#   model or long, with its run command in a comment (docs/TESTING_MANUAL.md
#   § Test duration).
# - TIMEOUT defaults to 120 s (host, device), 3600 s (long) or 7200 s (model), and is
#   multiplied by TTIOM_TEST_TIMEOUT_FACTOR. The guard gets that limit. With
#   TTIOM_TEST_TAKE_LOCKS=ON, a test with locks gets 960 s more as its ctest TIMEOUT
#   (two 300 s lock waits, the 30 s kill grace, a 300 s reset, 30 s slack), so that
#   its device-run, not ctest, stops it and resets the device. Without it, ctest's
#   TIMEOUT is the limit itself.
# - Every non-empty path option reaches the test, so the cache wins over ctest's
#   environment.
# - A COMMAND that starts with an executable target runs that target's file, as in
#   add_test(). When it is one of this project's own targets and
#   TTIOM_TEST_WRAPPER is set, the wrapper goes first. Define the target before
#   the call.

include_guard(GLOBAL)
include(${CMAKE_CURRENT_LIST_DIR}/TtiomOptions.cmake)

function(ttiom_add_test)
    cmake_parse_arguments(PARSE_ARGV 0 arg "" "NAME;LABEL;TIMEOUT;WORKING_DIRECTORY" "COMMAND;LOCKS;NEEDS")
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

    set(timeout_host 120)
    set(timeout_device 120)
    set(timeout_model 7200)
    set(timeout_long 3600)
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
