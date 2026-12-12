#!/usr/bin/env bash
# Set RAW and build the matrix from a clean integration revision first.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export M40LLM_Q8_GENERATION_MODEL="$HOME/.ollama/models/blobs/sha256-4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d"
export M40LLM_Q8_PROMPT_MANIFEST=$PWD/../research-1121/consolidation/docs/experiments/2026-11-21-protocol/performance-contexts.json
test "$(git -C ../research-1121/consolidation rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
test -z "$(git -C ../research-1121/consolidation status --porcelain)"
sha256sum "$M40LLM_Q8_GENERATION_MODEL" "$M40LLM_Q8_PROMPT_MANIFEST" > "$RAW/b/combined/qwen.models"
grep -q '^4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d ' "$RAW/b/combined/qwen.models"
bash "$here/../foundation/test-matrix.sh" b/combined cuda,server-1 cuda,server-0 cuda-1 cuda-0
bash "$here/../foundation/audit-matrix.sh" "$RAW/b/combined"
for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
    log="$RAW/b/combined/$tag.log"
    for mode in Off BlockSelectExact; do
        for repeat in 0 1; do
            grep -F "repeat=$repeat mode=$mode " "$log"
        done
    done
    grep -F 'projections=252' "$log"
    for n in 65 2060 8197; do
        grep -F "historical=$n current=$((n+1)) suffix_exact=true" "$log"
    done
done
