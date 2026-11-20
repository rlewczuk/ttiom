# SPDX-License-Identifier: Apache-2.0
#
# cmake -DNM=<nm> -DOBJECTS=<obj;...> -DSOURCES=<src|...> -P check-no-static-init.cmake
#
# Fails when an object built from one of SOURCES has a dynamic initializer
# (_GLOBAL__sub_I_*). In a TU compiled with ISA flags such an initializer runs that ISA's
# instructions before main, ahead of the CPU check, so a CPU without them dies with
# SIGILL instead of getting the check's error.

foreach(var NM OBJECTS SOURCES)
    if("${${var}}" STREQUAL "")
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

string(REPLACE "|" ";" SOURCES "${SOURCES}")
set(checked 0)
set(bad "")
foreach(src IN LISTS SOURCES)
    get_filename_component(name "${src}" NAME)
    set(found "")
    foreach(obj IN LISTS OBJECTS)
        get_filename_component(obj_name "${obj}" NAME)
        if(obj_name MATCHES "^${name}\\.(o|obj)$")
            list(APPEND found "${obj}")
        endif()
    endforeach()
    if(NOT found)
        message(FATAL_ERROR "no object for ${src}")
    endif()
    foreach(obj IN LISTS found)
        execute_process(COMMAND "${NM}" "${obj}" OUTPUT_VARIABLE symbols RESULT_VARIABLE rc)
        if(NOT rc EQUAL 0)
            message(FATAL_ERROR "${NM} ${obj} failed (${rc})")
        endif()
        if(symbols MATCHES "_GLOBAL__sub_I_")
            list(APPEND bad "${src}")
        endif()
        math(EXPR checked "${checked} + 1")
    endforeach()
endforeach()

if(bad)
    list(JOIN bad "\n  " bad_list)
    message(FATAL_ERROR "dynamic initializer in an ISA TU (make its tables constant data):\n  ${bad_list}")
endif()
message(STATUS "${checked} ISA objects, no dynamic initializer")
