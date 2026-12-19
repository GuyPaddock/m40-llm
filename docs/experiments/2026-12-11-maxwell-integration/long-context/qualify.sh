#!/usr/bin/env bash
# From the cumulative checkout. Never append to an existing measurement.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
foundation="$here/../foundation"
native="$here/../native"
baseline="$RAW/b/combined"
matrix="$RAW/c/combined"
test "$(cat "$baseline/revision")" = 3595748693ef93d48492db7c43d72aa038021678
git diff --exit-code 3595748693ef93d48492db7c43d72aa038021678 7cc4647876f223da184801e37c09bdd69ed128e6 -- src cuda Cargo.toml Cargo.lock build.rs
git diff --exit-code b71ab2de7ec793354904edda8d6619a79791dbee HEAD -- src cuda tests Cargo.toml Cargo.lock build.rs
test -z "$(git status --porcelain)"
case "${1:?build, matrix, gemma, tiny-default, tiny-dense, qwen-default or qwen-dense}" in
    build)
        bash "$foundation/build-matrix.sh" c/combined
        ;;
    matrix)
        test -f "$matrix/built"
        export M40LLM_Q8_GENERATION_MODEL="$HOME/.ollama/models/blobs/sha256-4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d"
        export M40LLM_Q8_PROMPT_MANIFEST=$PWD/../research-1121/consolidation/docs/experiments/2026-11-21-protocol/performance-contexts.json
        sha256sum "$M40LLM_Q8_GENERATION_MODEL" "$M40LLM_Q8_PROMPT_MANIFEST" > "$matrix/qwen.models"
        cmp "$matrix/qwen.models" "$baseline/qwen.models"
        export M40LLM_RESEARCH_CASE=short M40LLM_LONG_CONTEXT_ATTENTION=0
        bash "$foundation/test-matrix.sh" c/combined cuda,server-1 cuda,server-0 cuda-1 cuda-0
        bash "$here/check-matrix.sh" "$matrix"
        ;;
    gemma)
        source "$foundation/device.sh"
        snap
        (source "$foundation/gemma.sh" "$RAW/c/gemma" "$matrix")
        snap
        ;;
    tiny-default|tiny-dense)
        source "$foundation/device.sh"
        snap
        bash "$foundation/run.sh" "$1" "$RAW/c/$1" "$matrix" "$baseline"
        bash "$foundation/gpu-owners.sh" "$RAW/c/$1" > "$RAW/c/$1/owners.tsv"
        snap
        ;;
    qwen-default|qwen-dense)
        bash "$native/qwen.sh" "$RAW/c/$1" "${1#qwen-}" "$matrix" "$baseline"
        ;;
    *) exit 2 ;;
esac
