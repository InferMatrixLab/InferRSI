#!/bin/sh
# Shared by the Buildkite host and the three image builds.
set -eu

for attempt in 1 2 3; do
    if git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 "$@"; then
        exit 0
    else
        status=$?
    fi
    if [ "$attempt" -eq 3 ]; then
        printf 'Git failed after %s attempts (exit %s)\n' "$attempt" "$status" >&2
        exit "$status"
    fi
    delay=$((attempt * 5))
    printf 'Git attempt %s/3 failed (exit %s); retrying in %ss\n' "$attempt" "$status" "$delay" >&2
    sleep "$delay"
done
