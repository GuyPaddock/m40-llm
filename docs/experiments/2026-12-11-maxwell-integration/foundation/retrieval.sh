#!/usr/bin/env bash
# Execute the optional KV harness in its own process for each cuBLAS build.
set -euo pipefail
out=$1
mkdir "$out"
matrix="$RAW/a/combined"
export M40LLM_LONG_CONTEXT_RETRIEVAL_MODEL="$M40LLM_RESEARCH_TINY_MODEL"
export M40LLM_KV_QUALITY_TARGETS=64 M40LLM_KV_QUALITY_MODES=off,block-select-exact
for b in 1 0; do
    export M40LLM_ENABLE_CUBLAS=$b
    exe=$(grep '/kv_compression_long_context-' "$matrix/cuda,server-$b.tests")
    {
        meta
        grep -F "  $exe" "$matrix/cuda,server-$b.sha256" | sha256sum -c -
        grep -F "$M40LLM_RESEARCH_TINY_MODEL" "$matrix/cuda,server-1.models" | sha256sum -c -
        "$exe" --nocapture --test-threads=1
        snap
    } > "$out/$b.log" 2>&1
    grep -F 'selected KV quality model:' "$out/$b.log"
    grep -F 'test result: ok. 1 passed' "$out/$b.log"
done
