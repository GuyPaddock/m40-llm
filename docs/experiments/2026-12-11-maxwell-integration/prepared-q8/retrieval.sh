#!/usr/bin/env bash
# Reproduce the 16-token qualification. A separate fixed 32-token
# diagnostic tests the truncation explanation without a timing comparison.
set -euo pipefail
source docs/experiments/2026-12-11-maxwell-integration/foundation/device.sh
bdir=${1:-"$RAW/d/cumulative/recheck"}
test "$(git rev-parse HEAD)" = "$(cat "$bdir/combined/revision")"
test -z "$(git status --porcelain)"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu --format=csv --loop-ms=500 > "$bdir/retrieval-gpu.csv" &
monitor=$!
nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_gpu_memory --format=csv --loop-ms=500 > "$bdir/retrieval-apps.csv" &
apps=$!
trap 'kill "$monitor" "$apps" || true; wait || true' EXIT
for cap in 16 32; do
   export M40LLM_KV_QUALITY_MAX_TOKENS=$cap
   out="$bdir/retrieval-$cap"
   mkdir "$out"
   matrix="$bdir/combined"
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
done
