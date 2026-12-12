#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../foundation/device.sh"
root=$(realpath -m "$1")
mkdir "$root"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu --format=csv --loop-ms=500 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" || true; wait || true' EXIT
snap > "$root/before"
(source "$here/../foundation/gemma.sh" "$root/gemma" "$RAW/b/combined") > "$root/gemma.log" 2>&1
for cohort in tiny-default tiny-dense; do
    bash "$here/../foundation/run.sh" "$cohort" "$root/$cohort" "$RAW/b/combined" > "$root/$cohort.log" 2>&1
done
snap > "$root/after"
