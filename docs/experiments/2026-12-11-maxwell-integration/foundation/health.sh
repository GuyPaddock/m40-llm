#!/usr/bin/env bash
# Diagnostic only. Preserve the original serving screen independently.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/device.sh"
source "$here/server.sh"
base_sha=$(awk 'NR==1{print $1}' "$RAW/a/control.sha256")
candidate_sha=$(awk 'NR==1{print $1}' "$RAW/a/combined/cuda,server-1.sha256")
health_poll_seconds=0.025
start_study "$1" "$HOME/.cache/m40-llm/models/TinyLlama-1.1B-Chat-v1.0.f16.gguf" \
    76bd2d476450b35a43d294470b091e21d81624a4f3d70d2542c07bd8fbefad93
for trial in warm 0 1 2 3 4; do
    order=(0 1)
    if [[ "$trial" == 1 || "$trial" == 3 ]]; then order=(1 0); fi
    for arm in "${order[@]}"; do
        label="pair-$trial-$arm"
        if [[ $arm == 0 ]]; then exe=$main_bin; else exe=$candidate_bin; fi
        start_server "$exe" "$label" --kv-compress-mode off
        check_gpu_owners
        ns=$(($(date -d "$(head -1 "$out/$label.ready")" +%s%N) - $(<"$out/$label.launch-ns")))
        stop_server
        check_gpu_owners
        printf '%s\t%s\n' "$label" "$ns" >> "$out/ns.tsv"
    done
done
gpu_snapshot > "$out/complete.txt"
