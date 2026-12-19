#!/bin/bash
set -eu
dir=$(dirname "$0")
mkdir -p perf
mode=$1
shift
for n in "$@"; do
    case "$n" in
        10) repeats=6 ;;
        100) repeats=3 ;;
        *) repeats=1 ;;
    esac
    python "$dir/profile_panel.py" "$n" "$repeats" 3 "$mode" >perf/"$mode$n".log &
    pid=$!
    until grep -q '^State:.*T (stopped)' "/proc/$pid/status"; do
        kill -0 "$pid"
        sleep 0.1
    done
    sudo -n perf stat -x, -o perf/"$mode$n".stat -e cycles:u,instructions:u,cache-misses:u -p "$pid" &
    stat=$!
    sudo -n perf record -F 199 -e cycles:u -o perf/"$mode$n".data -p "$pid" &
    record=$!
    sleep 1
    kill -CONT "$pid"
    wait "$pid"
    wait "$stat"
    wait "$record"
    cat perf/"$mode$n".log perf/"$mode$n".stat
done
