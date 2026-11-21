# SPDX-License-Identifier: Apache-2.0
# Stand-ins for scripts/device-run in test_supervisor.cpp, run as `/bin/sh engine_wrapper.sh MODE [ARG] CMD...`:
#   lines        3 device-run: lines to stderr and one non-JSON line to stdout, then exec CMD
#   trap MARK    CMD in the background; on SIGTERM: create MARK, SIGKILL CMD, exit 3 after 300 ms
#   exit N       exit N
mode=$1
shift
case $mode in
lines)
    for i in 1 2 3; do echo "device-run: wrapper line $i" >&2; done
    echo "wrapper text on stdout"
    exec "$@"
    ;;
trap)
    mark=$1
    shift
    trap ': >"$mark"; kill -9 $child; sleep 0.3; exit 3' TERM
    # A background job's stdin is /dev/null unless redirected.
    exec 3<&0
    "$@" <&3 3<&- &
    child=$!
    exec 3<&-
    wait $child
    exit $?
    ;;
exit)
    exit "$1"
    ;;
esac
echo "engine_wrapper.sh: unknown mode $mode" >&2
exit 64
