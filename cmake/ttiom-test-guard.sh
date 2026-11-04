#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The command of every test that ttiom_add_test() registers. Its command line is
# private to cmake/TtiomTest.cmake:
#
#   ttiom-test-guard.sh --name TEST [--wrap] [--needs VAR]... [--lock LOCK]... -- CMD [ARGS...]
#
# It skips the test (exit 77, its SKIP_RETURN_CODE) while a --needs variable is
# empty, or a --lock is missing from TTIOM_LOCKS_HELD, the comma list of locks that
# scripts/device-run holds. Otherwise it execs CMD, so the exit status and signals
# pass through. With --wrap, TTIOM_TEST_WRAPPER (split into words) goes first.
# CMD gets TTIOM_TEST_NAME=TEST, the name its per-case times carry (test/support/test_times.hpp).

set -u

name= wrap= needs=() locks=()
while [ $# -gt 0 ]; do
    case $1 in
        --name) name=$2; shift 2 ;;
        --wrap) wrap=1; shift ;;
        --needs) needs+=("$2"); shift 2 ;;
        --lock) locks+=("$2"); shift 2 ;;
        --) shift; break ;;
        *) echo "ttiom-test-guard: unknown argument '$1'" >&2; exit 64 ;;
    esac
done
[ $# -gt 0 ] || { echo "ttiom-test-guard: no command" >&2; exit 64; }

for var in "${needs[@]}"; do
    if [ -z "${!var:-}" ]; then
        echo "SKIP: $name needs $var"
        exit 77
    fi
done

# Parsed like python/tests/conftest.py: split on commas, spaces stripped, empty items ignored.
IFS=$', \t' read -ra held <<< "${TTIOM_LOCKS_HELD:-}"
for lock in "${locks[@]}"; do
    if [[ " ${held[*]} " != *" $lock "* ]]; then
        echo "SKIP: $name needs the $lock lock; run it through scripts/device-run --$lock"
        exit 77
    fi
done

export TTIOM_TEST_NAME=$name
if [ -n "$wrap" ] && [ -n "${TTIOM_TEST_WRAPPER:-}" ]; then
    read -ra wrapper <<< "$TTIOM_TEST_WRAPPER"
    exec "${wrapper[@]}" "$@"
fi
exec "$@"
