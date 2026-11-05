# SPDX-License-Identifier: Apache-2.0
#
# Sourced by scripts/quickcheck and scripts/fullcheck: finds the checkout, loads
# the machine values and provides the build helpers and load1. Locks and resets are
# scripts/device-run's.
# Sets: top (this checkout), main (the main checkout).

die() { echo "${0##*/}: $*" >&2; exit 64; }

top=$(git rev-parse --show-toplevel 2>/dev/null) || die "run inside the ttiom repository"
main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")

# Machine values: the environment wins over the machine env file.
env_file=${TTIOM_ENV:-$main/.cswd/machine.env}
if [ -f "$env_file" ]; then
    saved_env=$(export -p)
    set -a; . "$env_file"; set +a
    eval "$saved_env" 2>/dev/null
fi
export CCACHE_BASEDIR=$main CCACHE_NOHASHDIR=1
# Temp files of the tests and tools go to this checkout's own directory under TTIOM_TMP_DIR
# when it is set, which scripts/clean-tmp removes (docs/TESTING_MANUAL.md § Test temp files).
# OpenMPI (initialised by tt-metal) puts its shared-memory segments there too, not in /dev/shm.
if [ -n "${TTIOM_TMP_DIR:-}" ]; then
    mkdir -p "$TTIOM_TMP_DIR/${top##*/}" 2>/dev/null || die "cannot create the temp directory $TTIOM_TMP_DIR/${top##*/} (TTIOM_TMP_DIR)"
    export TMPDIR=$TTIOM_TMP_DIR/${top##*/}
    export OMPI_MCA_btl_sm_backing_directory=${OMPI_MCA_btl_sm_backing_directory:-$TMPDIR}
fi

# log_step LOG NAME [CMD...]: a step's header line in LOG, for reading the order and times.
log_step() {
    local log=$1 name=$2; shift 2
    echo "== $(date +%T) $name:$(printf ' %q' "$@")" >> "$log"
}

# configure_build BUILD_DIR LOG [CMAKE_ARGS...]: configure from the default preset on
# first use, then build.
configure_build() {
    local build=$1 log=$2; shift 2
    if [ ! -f "$build/CMakeCache.txt" ]; then
        local cmd=(cmake -S "$top" --preset default -B "$build")
        command -v ccache >/dev/null && cmd+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
        cmd+=("$@")
        log_step "$log" configure "${cmd[@]}"
        "${cmd[@]}" >> "$log" 2>&1 || return 1
    fi
    log_step "$log" build cmake --build "$build" --parallel
    cmake --build "$build" --parallel >> "$log" 2>&1
}


# load1: the 1-minute load, the first field of ${TTIOM_LOADAVG:-/proc/loadavg} (the
# variable is a test hook), or "?" when it cannot be read. Never fails.
load1() {
    local l=
    { read -r l _ < "${TTIOM_LOADAVG:-/proc/loadavg}"; } 2>/dev/null
    [[ $l =~ ^[0-9]+(\.[0-9]+)?$ ]] || l='?'
    echo "$l"
}
