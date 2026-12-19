#!/usr/bin/env bash
# From the cumulative checkout. Never append to an existing measurement.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
foundation="$here/../foundation"
native="$here/../native"
baseline="$RAW/c/combined"
matrix="$RAW/d/cumulative/recheck/combined"
test "$(cat "$baseline/revision")" = 8cd79fd6b2ca3be308963f97b687e94f2f4541fd
git diff --exit-code 8cd79fd6b2ca3be308963f97b687e94f2f4541fd 9ef774e5edd88c28d38462da1dc7a8ec25be6cc3 -- src cuda Cargo.toml Cargo.lock build.rs
git diff --exit-code c54342409d26f9345efbaa89ffecd04ba98b6e25 HEAD -- src cuda tests Cargo.toml Cargo.lock build.rs
test -z "$(git status --porcelain)"
case "${1:?build, parity, matrix, retrieval, gemma, tiny-default, tiny-dense, qwen-default, qwen-dense or qwen-enabled}" in
    parity)
        bash "$here/parity.sh" "$RAW/d/cumulative/recheck/parity"
        ;;
    retrieval)
        bash "$here/retrieval.sh"
        ;;
    qwen-enabled)
        bash "$native/qwen.sh" "$RAW/d/cumulative/recheck/$1" default "$matrix" "$matrix" native down-token
        ;;
    build)
        bash "$foundation/build-matrix.sh" d/cumulative/recheck/combined
        ;;
    matrix)
        test -f "$matrix/built"
        export M40LLM_Q8_GENERATION_MODEL="$HOME/.ollama/models/blobs/sha256-4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d"
        export M40LLM_Q8_PROMPT_MANIFEST=$PWD/../research-1121/consolidation/docs/experiments/2026-11-21-protocol/performance-contexts.json
        sha256sum "$M40LLM_Q8_GENERATION_MODEL" "$M40LLM_Q8_PROMPT_MANIFEST" > "$matrix/qwen.models"
        cmp "$matrix/qwen.models" "$baseline/qwen.models"
        export M40LLM_RESEARCH_CASE=short M40LLM_LONG_CONTEXT_ATTENTION=0
        bash "$foundation/test-matrix.sh" d/cumulative/recheck/combined cuda,server-1 cuda,server-0 cuda-1 cuda-0
        bash "$here/../long-context/check-matrix.sh" "$matrix"
        for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
            log="$matrix/$tag.log"
            for name in pageable_upload_is_ready_for_both_consumer_streams \
                device_greedy_respects_stable_softmax_ties qwen_preparation_owns_only_admitted_tensors \
                dispatch_uses_only_selected_single_rows greedy_readback_preserves_prompt_sampling_and_stop; do
                grep -q "^test .*$name " "$log"
            done
            grep -q '^{"kind":"dispatch","split":0}$' "$log"
        done
        ;;
    gemma)
        source "$foundation/device.sh"
        snap
        (source "$foundation/gemma.sh" "$RAW/d/cumulative/recheck/gemma" "$matrix")
        snap
        ;;
    tiny-default|tiny-dense)
        source "$foundation/device.sh"
        snap
        bash "$foundation/run.sh" "$1" "$RAW/d/cumulative/recheck/$1" "$matrix" "$baseline"
        bash "$foundation/gpu-owners.sh" "$RAW/d/cumulative/recheck/$1" > "$RAW/d/cumulative/recheck/$1/owners.tsv"
        snap
        ;;
    qwen-default|qwen-dense)
        bash "$native/qwen.sh" "$RAW/d/cumulative/recheck/$1" "${1#qwen-}" "$matrix" "$baseline"
        ;;
    *) exit 2 ;;
esac
