#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The command of every test that ttiom_add_test() registers. Its command line is
# private to cmake/TtiomTest.cmake:
#
#   ttiom-test-guard.sh --name TEST --timeout S [--wrap] [--take-locks] [--needs VAR]... [--lock LOCK]... -- CMD [ARGS...]
#
# It skips the test (exit 77, its SKIP_RETURN_CODE) while a --needs variable is
# empty, or a --lock is missing from TTIOM_LOCKS_HELD, the comma list of locks that
# scripts/device-run holds. Otherwise it execs CMD, so the exit status and signals
# pass through. With --wrap, TTIOM_TEST_WRAPPER (split into words) goes first.
# CMD gets TTIOM_TEST_NAME=TEST, the name its per-case times carry (test/support/test_times.hpp).
#
# With --take-locks (TTIOM_TEST_TAKE_LOCKS=ON), a missing lock is taken instead: the guard runs
# itself again through scripts/device-run with the test's locks, --timeout S and
# --wait $TTIOM_TEST_LOCK_WAIT (default 300 s), so each test holds only its own
# locks, and a failing device test gets its own reset. A lock that stays busy
# fails the test (device-run's exit 75).

set -u

name= timeout= wrap= take_locks= needs=() locks=()
args=("$@")
while [ $# -gt 0 ]; do
    case $1 in
        --name) name=$2; shift 2 ;;
        --timeout) timeout=$2; shift 2 ;;
        --wrap) wrap=1; shift ;;
        --take-locks) take_locks=1; shift ;;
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
        if [ -n "$take_locks" ]; then
            take=()
            for l in "${locks[@]}"; do take+=("--$l"); done
            exec "$(dirname "$(realpath "$0")")/../scripts/device-run" "${take[@]}" --timeout "$timeout" \
                --wait "${TTIOM_TEST_LOCK_WAIT:-300}" -- "$0" "${args[@]}"
        fi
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
