#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The command of every test that ttiom_add_test() registers. Its command line is
# private to cmake/TtiomTest.cmake:
#
#   ttiom-test-guard.sh --name TEST --timeout S [--wrap] [--take-locks] [--needs VAR]... [--lock LOCK]...
#                       [--output DIR --input PATH...] -- CMD [ARGS...]
#
# It skips the test (exit 77, its SKIP_RETURN_CODE) while a --needs variable is
# empty, or a --lock is missing from TTIOM_LOCKS_HELD, the comma list of locks that
# scripts/device-run holds. Otherwise it execs CMD, so the exit status and signals
# pass through. With --wrap, TTIOM_TEST_WRAPPER (split into words) goes first.
# CMD gets TTIOM_TEST_NAME=TEST, the name its per-case times and writes carry
# (test/support/test_times.hpp).
#
# While TTIOM_TEST_WRITES names a file, CMD runs as a child instead, and the guard
# appends "<bytes>\tTEST\t-" to that file: the write_bytes of CMD and everything it
# reaped (docs/TESTING_MANUAL.md § Test disk writes). A test with --lock device also gets
# "<bytes>\tTEST\t(tt-metal cache)": the sizes of the files under tt-metal's kernel cache
# ($TT_METAL_CACHE/tt-metal-cache, else ~/.cache/tt-metal-cache) that changed while it ran
# (tt-metal rewrites its kernels at every device open), found in the directories the run can
# have touched (tt_metal_rewritten below), an estimate, since another process may write there too
# and a key rewritten without a device open is missed; CMD gets that directory as
# TTIOM_TEST_TT_METAL_CACHE, for its per-case lines. The exit status passes through,
# a signal that killed CMD kills the guard too, and TERM and INT are passed on to CMD.
#
# With --output DIR (a test that generates DIR for other tests, from the --input files
# and directories alone), DIR is a symlink to an entry of the cache every checkout of the
# machine shares, $TTIOM_TMP_DIR/ttiom-cache/TEST-<key>. The key is the SHA-256 of TEST,
# CMD and the --input contents (__pycache__ left out), with DIR, its parent and the working
# directory (the checkout) named alike in every checkout. CMD runs only when the entry is
# missing: then it runs as a child, with DIR in its arguments replaced by a new temp dir
# in the cache, which on exit 0 is made read only and renamed into the entry. Otherwise
# DIR is linked to the entry and the test passes without running, so that deterministic
# inputs are written once per machine, not per run (docs/TESTING_MANUAL.md § Test disk
# writes). Each use touches TEST-<key>.used; writing an entry removes TEST's entries
# unused for 24 h. While measuring, a run also appends "<bytes>\tTEST\t(generated)".
#
# With --take-locks (TTIOM_TEST_TAKE_LOCKS=ON), a missing lock is taken instead: the guard runs
# itself again through scripts/device-run with the test's locks, --timeout S and
# --wait $TTIOM_TEST_LOCK_WAIT (default 300 s), so each test holds only its own
# locks, and a failing device test gets its own reset. A lock that stays busy
# fails the test (device-run's exit 75).

set -u

name= timeout= wrap= take_locks= needs=() locks=() output= inputs=()
args=("$@")
while [ $# -gt 0 ]; do
    case $1 in
        --name) name=$2; shift 2 ;;
        --timeout) timeout=$2; shift 2 ;;
        --wrap) wrap=1; shift ;;
        --take-locks) take_locks=1; shift ;;
        --needs) needs+=("$2"); shift 2 ;;
        --lock) locks+=("$2"); shift 2 ;;
        --output) output=$2; shift 2 ;;
        --input) inputs+=("$2"); shift 2 ;;
        --) shift; break ;;
        *) echo "ttiom-test-guard: unknown argument '$1'" >&2; exit 64 ;;
    esac
done
[ $# -gt 0 ] || { echo "ttiom-test-guard: no command" >&2; exit 64; }
[ -z "$output" ] || [ ${#inputs[@]} -gt 0 ] || { echo "ttiom-test-guard: --output needs an --input" >&2; exit 64; }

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

# The key of --output: TEST, CMD and the contents of the --input files, in order, with the
# paths that differ between checkouts and build trees named alike.
same() {
    local s=$1
    s=${s//"$output"/@OUTPUT@}
    s=${s//"$(dirname "$output")"/@OUTPUT_PARENT@}
    printf '%s\0' "${s//"$PWD"/@CHECKOUT@}"
}
inputs_key() {
    local path arg
    {
        for arg in "$name" "$@"; do same "$arg"; done
        for path in "${inputs[@]}"; do
            same "$path"
            if [ -d "$path" ]; then
                (cd -P "$path" && find . -name __pycache__ -prune -o -type f -print0 | LC_ALL=C sort -z |
                    xargs -0 -r sha256sum)
            else
                sha256sum < "$path"
            fi
        done
    } | sha256sum | cut -d' ' -f1
}
if [ -n "$output" ]; then
    for path in "${inputs[@]}"; do
        [ -e "$path" ] || { echo "ttiom-test-guard: $name: no input $path" >&2; exit 64; }
    done
    cache=${TTIOM_TMP_DIR:-${TMPDIR:-/tmp}}/ttiom-cache
    entry=$cache/$name-$(inputs_key "$@")
    mkdir -p "$cache"
    # A shared lock on the cache directory while a run checks for its entry and touches its stamp, an exclusive one
    # while a run evicts (python/tests/conftest.py takes the same), so no entry goes between the check and the touch.
    # Where flock is missing or refused (e.g. NFS, for an exclusive lock through a read-only fd), it goes on without
    # the lock, as conftest.py does: that window is then open again.
    exec {cache_lock}<"$cache"
    flock -s "$cache_lock" 2>/dev/null || :
    if [ -d "$entry" ]; then
        touch "$entry.used"
        exec {cache_lock}<&-
        [ -L "$output" ] || rm -rf "$output"
        ln -sfn "$entry" "$output"
        echo "$name: $output is up to date ($entry: inputs and command unchanged); not run"
        [ -z "${TTIOM_TEST_WRITES:-}" ] || printf '0\t%s\t-\n' "$name" >> "$TTIOM_TEST_WRITES"
        exit 0
    fi
    exec {cache_lock}<&-
    rm -rf "$output" "$output.inputs"
    work=$(mktemp -d "$cache/.$name-XXXXXXXX")
    set -- "${@//"$output"/$work}"
fi

export TTIOM_TEST_NAME=$name
cmd=("$@")
if [ -n "$wrap" ] && [ -n "${TTIOM_TEST_WRAPPER:-}" ]; then
    read -ra wrapper <<< "$TTIOM_TEST_WRAPPER"
    cmd=("${wrapper[@]}" "$@")
fi
[ -n "${TTIOM_TEST_WRITES:-}" ] || [ -n "$output" ] || exec "${cmd[@]}"

# Measuring the writes (docs/TESTING_MANUAL.md § Test disk writes), or --output: CMD runs as a child, so that
# its write_bytes (with those of everything it reaped) reach this shell's /proc/$$/io once it is
# reaped. TERM and INT are passed on to it; the async child gets SIGINT and SIGQUIT back (bash
# ignores them in background jobs) and keeps the guard's stdin.
written() {
    local field value
    while read -r field value; do
        [ "$field" != write_bytes: ] || { echo "$value"; return; }
    done < /proc/$$/io
}
# The sizes of the files under tt-metal's cache $1 newer than the stamp file $2. Not a walk of the whole cache
# (~150,000 files, ~0.2 s), nor of a whole build key (~20,000 files, ~0.05 s): only what the window can have touched,
# ~0.02 s. A top directory whose own mtime moved (a new key, a new pch/<hash>) is walked in full. A key whose
# kernels/cq_*/<hash>/ directories' mtime moved was opened (every device open recompiles tt-metal's dispatch kernels);
# in it, tt-metal recreates the generated headers of each kernel it compiles in kernels/<kernel>/<hash>/ and rewrites
# its big files in place, which moves no other directory's mtime, so only those <hash> directories whose mtime moved
# are walked, and the key's other directories (firmware/) in full. A key rewritten with no device open in the window
# is missed (docs/TESTING_MANUAL.md § Test disk writes).
tt_metal_rewritten() {
    local cache=$1 since=$2 dir top cq=() walk=() kernels=()
    local -A tops=() keys=()
    shopt -s nullglob
    cq=("$cache"/*/kernels/cq_*/)
    while IFS= read -r -d '' dir; do
        tops[$dir]=1
        walk+=("$dir")
    done < <(find "$cache" -mindepth 1 -maxdepth 1 -type d -newer "$since" -print0 2>/dev/null)
    while IFS= read -r -d '' dir; do
        dir=${dir#"$cache"/}
        top=$cache/${dir%%/*}
        [ -n "${tops[$top]:-}" ] || keys[$top]=1
    done < <([ ${#cq[@]} -eq 0 ] || find "${cq[@]}" -mindepth 1 -maxdepth 1 -type d -newer "$since" -print0 2>/dev/null)
    for top in "${!keys[@]}"; do
        for dir in "$top"/*; do
            [ "$dir" = "$top/kernels" ] || walk+=("$dir")
        done
        kernels+=("$top/kernels")
    done
    shopt -u nullglob
    while IFS= read -r -d '' dir; do
        walk+=("$dir")
    done < <([ ${#kernels[@]} -eq 0 ] ||
        find "${kernels[@]}" -mindepth 2 -maxdepth 2 -type d -newer "$since" -print0 2>/dev/null)
    {
        find "$cache" -maxdepth 1 -type f -newer "$since" -printf '%s\n' 2>/dev/null
        [ ${#walk[@]} -eq 0 ] || find "${walk[@]}" -type f -newer "$since" -printf '%s\n' 2>/dev/null
    } | awk '{ s += $1 } END { printf "%d", s }'
}
tt_metal_cache= tt_metal_since=
if [ -n "${TTIOM_TEST_WRITES:-}" ] && [[ " ${locks[*]} " == *" device "* ]]; then
    # Where tt-metal keeps it (its rtoptions.cpp and jit_build/build.cpp).
    tt_metal_cache=${TT_METAL_CACHE:+$TT_METAL_CACHE/tt-metal-cache}
    tt_metal_cache=${tt_metal_cache:-$HOME/.cache/tt-metal-cache}
    tt_metal_since=$(mktemp)
    # Back 50 ms: file times are of the kernel's coarse clock, and find -newer is strict, so a directory that gets an
    # entry in the stamp's own tick (a new key at once) would not count otherwise.
    back=$((${EPOCHREALTIME/[.,]/} - 50000))
    touch -d "@${back:0:-6}.${back: -6}" "$tt_metal_since"
    export TTIOM_TEST_TT_METAL_CACHE=$tt_metal_cache  # each case's share, left out of its line (test_times.hpp)
fi
before=$(written) child=
trap '[ -z "$child" ] || kill -TERM "$child" 2>/dev/null' TERM
trap '[ -z "$child" ] || kill -INT "$child" 2>/dev/null' INT
(trap - INT QUIT; exec "${cmd[@]}") <&0 &
child=$!
while :; do
    wait "$child"; status=$?
    # A trapped signal ends wait early, with the child still running (or not yet reaped).
    kill -0 "$child" 2>/dev/null || break
done
if [ -n "${TTIOM_TEST_WRITES:-}" ]; then
    bytes=$(($(written) - before))
    printf '%s\t%s\t-\n' "$bytes" "$name" >> "$TTIOM_TEST_WRITES"
    [ -z "$output" ] || printf '%s\t%s\t(generated)\n' "$bytes" "$name" >> "$TTIOM_TEST_WRITES"
    if [ -n "$tt_metal_since" ]; then
        rewritten=$(tt_metal_rewritten "$tt_metal_cache" "$tt_metal_since")
        printf '%s\t%s\t(tt-metal cache)\n' "$rewritten" "$name" >> "$TTIOM_TEST_WRITES"
        rm -f "$tt_metal_since"
    fi
fi
if [ -n "$output" ]; then
    if [ "$status" -eq 0 ]; then
        find "$work" -type f -exec chmod a-w {} +
        exec {cache_lock}<"$cache"
        flock -x "$cache_lock" 2>/dev/null || :
        mv -T "$work" "$entry" 2>/dev/null || rm -rf "$work"  # another checkout's came first
        if [ -d "$entry" ]; then
            touch "$entry.used"
            ln -sfn "$entry" "$output"
            # TEST's other entries, and the temp dirs of a killed run, unused for 24 h.
            for old in "$cache/$name"-* "$cache/.$name"-*; do
                [[ $old =~ /\.?$name-([0-9a-f]{64}|[[:alnum:]]{8})$ ]] && [ "$old" != "$entry" ] || continue
                stamp=$old.used
                [ -e "$stamp" ] || stamp=$old
                [ -n "$(find "$stamp" -maxdepth 0 -mmin -1440 2>/dev/null)" ] || rm -rf "$old" "$old.used"
            done
        else
            echo "ttiom-test-guard: $name: the cache entry $entry could not be put in place" >&2
            status=1
        fi
        exec {cache_lock}<&-
    else
        rm -rf "$work"
    fi
fi
# A child killed by a signal kills the guard by the same signal, as exec would show it to ctest
# (an exit status of 128 + a signal number cannot be told apart from it, and is shown as that signal too).
# Not the signals whose default action is not to end the process (CHLD, CONT, the stops, URG, WINCH).
signal=$((status - 128))
if [ "$signal" -ge 1 ] && [ "$signal" -le 64 ] && [[ ! " 17 18 19 20 21 22 23 28 " =~ " $signal " ]]; then
    trap - "$signal" 2>/dev/null
    kill -s "$signal" $$ 2>/dev/null
fi
exit "$status"
