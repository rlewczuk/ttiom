# SPDX-License-Identifier: Apache-2.0
#
# Sourced by scripts/quickcheck and scripts/fullcheck: finds the checkout, loads
# the machine values and provides the build and device-lock helpers.
# Sets: top (this checkout), main (the main checkout), lock_dir.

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
lock_dir=${TTIOM_LOCK_DIR:-$main/.cswd/locks}
[ -n "${TTIOM_DEVICE_RESET:-}" ] || die "TTIOM_DEVICE_RESET is not set (see AGENTS.md, Environment)"
mkdir -p "$lock_dir" || die "cannot create $lock_dir"
export CCACHE_BASEDIR=$main CCACHE_NOHASHDIR=1

# configure_build BUILD_DIR LOG [CMAKE_ARGS...]: configure on first use, then build.
configure_build() {
    local build=$1 log=$2; shift 2
    if [ ! -f "$build/CMakeCache.txt" ]; then
        local args=(-S "$top" -B "$build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=ON "$@")
        command -v ninja >/dev/null && args+=(-G Ninja)
        command -v ccache >/dev/null && args+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
        cmake "${args[@]}" >> "$log" 2>&1 || return 1
    fi
    cmake --build "$build" --parallel >> "$log" 2>&1
}

# take_lock NAME FD: wait up to 10 minutes for <lock_dir>/NAME.lock on file descriptor FD.
# Commands run while holding it must close FD (FD>&-) so children do not keep the lock.
take_lock() {
    eval "exec $2>\"\$lock_dir/$1.lock\""
    flock -E 75 -w 600 "$2"
}

# reset_device: run the reset command (call while holding the device lock).
reset_device() {
    timeout 300 "$TTIOM_DEVICE_RESET" 9>&- 8>&-
}
