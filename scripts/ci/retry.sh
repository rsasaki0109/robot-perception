#!/usr/bin/env bash
# Runs a command that needs the network until it succeeds, five times at most
# within about four minutes: servers that answer 503 often do so for a while.
#
# usage: retry.sh COMMAND [ARGUMENT...]
#
# Only for downloads. A test that fails must not be repeated until it passes.
# The waits in seconds are in $RETRY_WAITS. Exit code: that of the last try.
set -uo pipefail
for wait in ${RETRY_WAITS-10 30 60 120} last; do
    "$@"
    status=$?
    if [ "$status" -eq 0 ] || [ "$wait" = last ]; then
        exit "$status"
    fi
    echo "retry.sh: exit code $status, again in $wait s: $*" >&2
    sleep "$wait"
done
