#!/usr/bin/env bash
# Usage from the integration worktree: bash PATH/qualify.sh NEW_DIRECTORY
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/device.sh"
root=$(realpath -m "$1")
mkdir "$root"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu --format=csv --loop-ms=500 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" || true; wait || true' EXIT
snap > "$root/before"
(source "$here/retrieval.sh" "$root/retrieval") > "$root/retrieval.log" 2>&1
(source "$here/gemma.sh" "$root/gemma") > "$root/gemma.log" 2>&1
for cohort in tiny-default tiny-dense; do
    bash "$here/run.sh" "$cohort" "$root/$cohort" > "$root/$cohort.log" 2>&1
done
snap > "$root/after"
