# SPDX-License-Identifier: Apache-2.0
#
# Sourced by scripts/quickcheck and scripts/fullcheck: finds the checkout, loads
# the machine values and provides the build helpers, load1 and io_full60. Locks and resets are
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
# first use, then build. ccache's settings are in the launcher, not the environment, so they
# live in the build dir and a plain `cmake --build` compiles as the scripts do: one __FILE__
# form (relative to the build dir) for every object, which doctest's file order relies on.
# base_dir=$main and hash_dir=false share the cache across Worktrees; max_size=$TTIOM_CCACHE_SIZE
# (machine.env) when set, so the shared cache keeps the objects other Worktrees built. It links
# with mold when ${TTIOM_MOLD-$(command -v mold)} names one (the variable is a test hook; "" is
# no mold): every libttiom change relinks ~80 test executables. A build dir with an older ccache
# launcher, or without a linker type while mold is there, is reconfigured once (ninja then
# recompiles all, as ccache hits, and relinks).
configure_build() {
    local build=$1 log=$2; shift 2
    local launcher= mold=${TTIOM_MOLD-$(command -v mold)}
    if command -v ccache >/dev/null; then
        launcher="ccache;base_dir=$main;hash_dir=false"
        [ -n "${TTIOM_CCACHE_SIZE:-}" ] && launcher+=";max_size=$TTIOM_CCACHE_SIZE"
    fi
    if [ ! -f "$build/CMakeCache.txt" ]; then
        local cmd=(cmake -S "$top" --preset default -B "$build")
        [ -n "$launcher" ] && cmd+=(-DCMAKE_CXX_COMPILER_LAUNCHER="$launcher")
        [ -n "$mold" ] && cmd+=(-DCMAKE_LINKER_TYPE=MOLD)
        cmd+=("$@")
        log_step "$log" configure "${cmd[@]}"
        "${cmd[@]}" >> "$log" 2>&1 || return 1
    else
        local changes=() cached
        cached=$(sed -n 's/^CMAKE_CXX_COMPILER_LAUNCHER:[^=]*=//p' "$build/CMakeCache.txt")
        [[ -n $launcher && $cached == ccache* && $cached != "$launcher" ]] &&
            changes+=(-DCMAKE_CXX_COMPILER_LAUNCHER="$launcher")
        [[ -n $mold ]] && ! grep -q '^CMAKE_LINKER_TYPE:[^=]*=.' "$build/CMakeCache.txt" &&
            changes+=(-DCMAKE_LINKER_TYPE=MOLD)
        if [ ${#changes[@]} -gt 0 ]; then
            local cmd=(cmake -S "$top" -B "$build" "${changes[@]}")
            log_step "$log" reconfigure "${cmd[@]}"
            "${cmd[@]}" >> "$log" 2>&1 || return 1
        fi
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

# io_full60: the I/O pressure, the avg60 field of the `full` line of
# ${TTIOM_PRESSURE_IO:-/proc/pressure/io} (the variable is a test hook): the percentage of
# the last minute in which every non-idle task waited on I/O. "?" when it cannot be read
# (no PSI in the kernel). Never fails.
io_full60() {
    local kind rest v=
    {
        while read -r kind rest; do
            [ "$kind" = full ] || continue
            [[ " $rest " =~ \ avg60=([^ ]*)\  ]] && v=${BASH_REMATCH[1]}
            break
        done < "${TTIOM_PRESSURE_IO:-/proc/pressure/io}"
    } 2>/dev/null
    [[ $v =~ ^[0-9]+(\.[0-9]+)?$ ]] || v='?'
    echo "$v"
}
