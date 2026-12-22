#!/usr/bin/env bash
# Inspect pinned source trees, never mutable branch names during replay.
set -euo pipefail
while read -r name revision _; do
    helper=$(git show "$revision:cuda/kernels.cu" | awk '
        /int m40llm_memcpy_h2d\(/{body=1}
        body {print}
        body && /^    }/{body=0}')
    grep -q cudaMemcpyHostToDevice <<< "$helper"
    if grep -qF 'cudaStreamSynchronize(nullptr)' <<< "$helper"; then
        status=wait
    else
        status=no-wait
    fi
    printf '%s\t%s\t%s\n' "$name" "$revision" "$status"
done < "${1:?pinned source list}"
