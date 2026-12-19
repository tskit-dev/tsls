#!/bin/bash
# Single-process batches. Profile the fourth pair on long runs if requested.
set -eu
dir=$(dirname "$0")
mode=$1
shift
mkdir -p predictions perf
for n in "$@"; do
    label=$mode$n
    : >"$label.log"
    /usr/bin/time -f '%e %M %U %S' -o "$label.time" timeout 10h \
        python "$dir/../arg_scaling.py" "$n" "$mode" predictions --targets 4 \
        --data . >"$label.log" &
    timer=$!
    if [[ ${PROFILE:-0} == 1 && $n -ge 10000 ]]; then
        while [[ $(wc -l < "$label.log") -lt 3 ]]; do
            kill -0 "$timer"
            sleep 0.1
        done
        pid=$(pgrep -P "$(pgrep -P "$timer")")
        sudo -n perf stat -x, -o "perf/$label.stat" \
            -e cycles:u,instructions:u,cache-misses:u -p "$pid" &
        stat=$!
        sudo -n perf record -F 199 -e cycles:u -o "perf/$label.data" -p "$pid" &
        record=$!
        wait "$stat"
        wait "$record"
    fi
    wait "$timer"
done
