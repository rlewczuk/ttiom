# SPDX-License-Identifier: Apache-2.0
#
# The path options (README "Path options") and the test timeout factor. The path
# options default to empty and are never read from the environment: a preset or
# -D sets them. ttiom_add_test() passes the non-empty ones to every test; no
# option reaches a compile definition.

include_guard(GLOBAL)

set(TTIOM_MODEL_DIR "" CACHE PATH "The Model Directory")
set(TTIOM_DATA_DIR "" CACHE PATH "Large test fixtures and outputs")
set(TTIOM_LOCK_DIR "" CACHE PATH "The directory of device.lock and ram.lock")
set(TTIOM_DEVICE_RESET "" CACHE FILEPATH "The device reset command")
set(TTIOM_CHECKPOINT_DIR "" CACHE PATH "The original checkpoint (development only)")
set(TTIOM_ISTA_DIR "" CACHE PATH "The ISTA GSQ-RCO GGUF (development only)")

set(TTIOM_TEST_TIMEOUT_FACTOR 1 CACHE STRING "Every test TIMEOUT is multiplied by this positive integer")
if(NOT TTIOM_TEST_TIMEOUT_FACTOR MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "TTIOM_TEST_TIMEOUT_FACTOR must be a positive integer, not '${TTIOM_TEST_TIMEOUT_FACTOR}'")
endif()

# The path options in the order above, for ttiom_add_test().
set_property(GLOBAL PROPERTY _ttiom_path_options
    TTIOM_MODEL_DIR TTIOM_DATA_DIR TTIOM_LOCK_DIR TTIOM_DEVICE_RESET TTIOM_CHECKPOINT_DIR TTIOM_ISTA_DIR)
