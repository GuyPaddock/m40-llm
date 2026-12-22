#!/usr/bin/env bash
# Run from the worktree root. Keep one lock through the final idle check.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../foundation/device.sh"
source "$here/../foundation/server.sh"
root=$(realpath -m "${1:?new run directory}")
source "$here/arms.sh"
target=${2:?test binary}
test_name=${3:?test case}
arm=${4:?execution arm}
mode=${5:?cuBLAS}
[[ "$mode" == 1 || "$mode" == 0 ]]
deadline=900
clear_flags
select_q8_arm "$arm"
export M40LLM_LONG_CONTEXT_ATTENTION=0 M40LLM_RESEARCH_CASE=short
export M40LLM_FORCE_M40=1 M40LLM_Q8_PROMPT_MANIFEST="$manifest"
model_hash=4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d
manifest_hash=a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1
export M40LLM_Q8_GENERATION_MODEL="$HOME/.ollama/models/blobs/sha256-$model_hash"
mkdir "$root"
test -z "$(git status --porcelain)"
test "$(git -C "$consolidation" rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
test -z "$(git -C "$consolidation" status --porcelain)"
export RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=12
trap stop_study EXIT
out="$root"
export CARGO_TARGET_DIR=target/$mode M40LLM_ENABLE_CUBLAS="$mode"
cargo test --locked --release --features cuda,server --test "$target" \
    --no-run --message-format=json > "$out/build.jsonl" 2> "$out/build.log"
binary=$(jq -ers --arg target "$target" '[.[] | select(.target.name==$target and .executable) |
    .executable] | if length==1 then .[0] else error("test binary") end' "$out/build.jsonl")
test -x "$binary"
test "$("$binary" --list | grep -Fxc "$test_name: test")" = 1
{
    meta
    rustc --version
    sha256sum "$M40LLM_Q8_GENERATION_MODEL" "$manifest" > "$out/inputs.sha256"
    cat "$out/inputs.sha256"
    grep -q "^$model_hash " "$out/inputs.sha256"
    grep -q "^$manifest_hash " "$out/inputs.sha256"
    jq -ce --arg case short '.cases[]|select(.name==$case)' "$manifest" > "$out/case.json"
    echo "cargo test --locked --release --features cuda,server --test $target -- --ignored --exact $test_name"
    sha256sum "$binary" "tests/$target.rs"
    cuobjdump -lelf "$binary"
    cuobjdump --dump-resource-usage "$binary"
} > "$out/before"
grep -q sm_52 "$out/before"
bash "$consolidation/docs/experiments/2026-11-21-protocol/host-load.sh" "$$" > "$out/host-load.log" &
monitor_pids+=("$!")
nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu --format=csv --loop-ms=250 > "$out/gpu.csv" &
monitor_pids+=("$!")
nvidia-smi -i "$gpu" --query-compute-apps=timestamp,pid,used_gpu_memory --format=csv --loop-ms=250 > "$out/processes.csv" &
monitor_pids+=("$!")
date +%s%N > "$out/cli-test.start-ns"
/usr/bin/time -v -o "$out/time" timeout -k 30 "$deadline" "$binary" --ignored --exact \
    "$test_name" --test-threads=1 --nocapture > "$out/log" 2>&1
date +%s%N > "$out/cli-test.end-ns"
stop_study
monitor_pids=()
snap > "$out/after"
# A standalone test has a CLI window and no server PID files.
bash -O nullglob "$here/../foundation/gpu-owners.sh" "$out" > "$out/owners.tsv"
grep 'test result: ok. 1 passed' "$out/log"
