#!/usr/bin/env bash
# Run from the worktree root. Keep one lock through the final idle check.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../foundation/device.sh"
source "$here/../foundation/server.sh"
root=$(realpath -m "${1:?new run directory}")
mkdir "$root"
test -z "$(git status --porcelain)"
test "$(git -C "$consolidation" rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
test -z "$(git -C "$consolidation" status --porcelain)"
export RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
trap stop_study EXIT
shift
if (( $# == 0 )); then set -- 1 0; fi
for mode in "$@"; do
    [[ "$mode" == 1 || "$mode" == 0 ]]
    out="$root/$mode"
    mkdir "$out"
    export CARGO_TARGET_DIR=target/$mode M40LLM_ENABLE_CUBLAS="$mode"
    cargo test --locked --release --features cuda,server --test head128_boundary \
        --no-run --message-format=json > "$out/build.jsonl" 2> "$out/build.log"
    binary=$(jq -ers '[.[] | select(.target.name=="head128_boundary" and .executable) |
        .executable] | if length==1 then .[0] else error("test binary") end' "$out/build.jsonl")
    test -x "$binary"
    test "$("$binary" --list | grep -c '^benchmark_dense_head128_context_boundary: test$')" = 1
    {
        meta
        rustc --version
        echo "cargo test --locked --release --features cuda,server --test head128_boundary"
        sha256sum "$binary" tests/head128_boundary.rs
        cuobjdump -lelf "$binary"
    } > "$out/before"
    grep -q sm_52 "$out/before"
    bash "$consolidation/docs/experiments/2026-11-21-protocol/host-load.sh" "$$" > "$out/host-load.log" &
    monitor_pids+=("$!")
    nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu --format=csv --loop-ms=250 > "$out/gpu.csv" &
    monitor_pids+=("$!")
    nvidia-smi -i "$gpu" --query-compute-apps=timestamp,pid,used_gpu_memory --format=csv --loop-ms=250 > "$out/processes.csv" &
    monitor_pids+=("$!")
    date +%s%N > "$out/cli-test.start-ns"
    /usr/bin/time -v -o "$out/time" timeout -k 30 900 "$binary" --ignored --exact \
        benchmark_dense_head128_context_boundary --test-threads=1 --nocapture > "$out/log" 2>&1
    date +%s%N > "$out/cli-test.end-ns"
    stop_study
    monitor_pids=()
    snap > "$out/after"
    # A standalone test has a CLI window and no server PID files.
    bash -O nullglob "$here/../foundation/gpu-owners.sh" "$out" > "$out/owners.tsv"
    grep 'test result: ok. 1 passed' "$out/log"
    grep '^{' "$out/log" | jq -cs 'map(select(.kind=="boundary_trial")) |
        group_by(.cache_length) | map({length:.[0].cache_length,ms:map(.cuda_event_ms)})' |
        tee "$out/events.json"
    jq -e 'map(.length)==[8192,8193] and ((map(.ms|length)|unique) as $n | $n==[5] or $n==[10])' "$out/events.json"
done
