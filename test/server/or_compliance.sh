#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The Open Responses compliance suite against ttiom-server (003-SERVER/COMPACT spec § OR compliance suite).
#
#   or_compliance.sh --server BIN --fake BIN --script FILE      host mode: a ttiom-server on the fake engine
#   or_compliance.sh --base-url URL [--api-key KEY] [--model ID] a running server (key default $TTIOM_API_KEY)
#
# Needs TTIOM_BUN (bun) and TTIOM_OPENRESPONSES_DIR (the OR checkout); exit 77 naming the one missing. Installs the
# checkout's node_modules when absent (bun install --frozen-lockfile --ignore-scripts: the root `prepare` would run
# husky and set the checkout's git hooks). Exit: the suite's code (0 all passed, 1 a failure), 1 when the install or
# the server start fails, 64 usage.

set -euo pipefail

server='' fake='' script='' base_url='' api_key=${TTIOM_API_KEY:-} model=deepseek-v4.1-flash
while [ $# -gt 0 ]; do
    case $1 in
        --server) server=$2; shift 2 ;;
        --fake) fake=$2; shift 2 ;;
        --script) script=$2; shift 2 ;;
        --base-url) base_url=$2; shift 2 ;;
        --api-key) api_key=$2; shift 2 ;;
        --model) model=$2; shift 2 ;;
        *) echo "or_compliance: unknown argument '$1'" >&2; exit 64 ;;
    esac
done
if [ -z "$base_url" ] && { [ -z "$server" ] || [ -z "$fake" ] || [ -z "$script" ]; }; then
    echo "or_compliance: give --server, --fake and --script, or --base-url" >&2
    exit 64
fi

bun=${TTIOM_BUN:-}
dir=${TTIOM_OPENRESPONSES_DIR:-}
if [ -z "$bun" ] || [ ! -x "$bun" ]; then
    echo "SKIP: TTIOM_BUN ('$bun') is not an executable bun"
    exit 77
fi
if [ ! -f "$dir/bin/compliance-test.ts" ]; then
    echo "SKIP: TTIOM_OPENRESPONSES_DIR ('$dir') has no bin/compliance-test.ts"
    exit 77
fi

if [ ! -d "$dir/node_modules" ]; then
    echo "or_compliance: installing the suite's dependencies in $dir/node_modules"
    if ! (cd "$dir" && "$bun" install --frozen-lockfile --ignore-scripts); then
        echo "or_compliance: bun install failed" >&2
        exit 1
    fi
fi

tmp='' pid=''
cleanup() {
    if [ -n "$pid" ]; then
        kill -TERM "$pid" 2>/dev/null || :
        wait "$pid" 2>/dev/null || :
    fi
}
trap cleanup EXIT

if [ -z "$base_url" ]; then
    api_key=or-compliance-key
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/or-compliance.XXXXXX")
    log=$tmp/server.log
    "$server" --set listen.http=127.0.0.1:0 --set responses.dialect=openresponses \
        --set 'auth.keys=["'"$api_key"'"]' \
        --set "engine.command=[\"$fake\",\"--fake-backend\"]" \
        --set "engine.set=[\"fake.script=$script\"]" > "$log" 2>&1 &
    pid=$!
    port=
    deadline=$((SECONDS + 30))
    while :; do
        if [ -z "$port" ]; then
            port=$(sed -n 's/.*"type":"listening".*"address":"127\.0\.0\.1:\([0-9]*\)".*/\1/p' "$log" | head -n 1)
        fi
        if [ -n "$port" ] && curl -fsS -o /dev/null "http://127.0.0.1:$port/health" 2>/dev/null; then
            break
        fi
        if [ $SECONDS -ge $deadline ] || ! kill -0 "$pid" 2>/dev/null; then
            echo "or_compliance: the server did not get healthy in 30 s; its log:" >&2
            cat "$log" >&2
            exit 1
        fi
        sleep 0.1
    done
    base_url=http://127.0.0.1:$port/v1
fi

tests=basic-response,assistant-phase,response-output-phase-schema,streaming-response,system-prompt,tool-calling
tests+=,multi-turn,compact-response,compact-missing-model
status=0
(cd "$dir" && "$bun" run bin/compliance-test.ts --base-url "$base_url" --api-key "$api_key" --model "$model" \
    --filter "$tests") || status=$?
if [ -n "$tmp" ]; then
    cleanup
    pid=
    if [ "$status" -ne 0 ]; then
        echo "or_compliance: the server's log:" >&2
        cat "$log" >&2
    else
        rm -rf "$tmp"
    fi
fi
exit "$status"
