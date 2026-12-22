#!/usr/bin/env bash
# From the cumulative checkout. Never append to an existing measurement.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
foundation="$here/../foundation"
native="$here/../native"
baseline="$RAW/d/cumulative/recheck/combined"
matrix="$RAW/e/cumulative/combined"
test "$(cat "$baseline/revision")" = 18895a778036dd9fca3f45572866da8f9b216c6c
git diff --exit-code 18895a778036dd9fca3f45572866da8f9b216c6c c9426a0d8d904dc1a2f57d636521f5145ae4576a -- src cuda Cargo.toml Cargo.lock build.rs
git diff --exit-code 1668b5a9e37d99199d9715a8047a4183167df850 HEAD -- src cuda tests Cargo.toml Cargo.lock build.rs
test -z "$(git status --porcelain)"
case "${1:?build, parity, matrix, retrieval, gemma, tiny-default, tiny-dense, qwen-default, qwen-dense or qwen-enabled}" in
    parity)
        bash "$here/parity.sh" "$RAW/e/cumulative/parity"
        ;;
    retrieval)
        bash "$here/../prepared-q8/retrieval.sh" "$RAW/e/cumulative"
        ;;
    qwen-enabled)
        bash "$native/qwen.sh" "$RAW/e/cumulative/$1" default "$matrix" "$matrix" down-token joint-token
        cmp "$RAW/e/cumulative/$1/ids-1.json" "$RAW/d/cumulative/recheck/qwen-enabled/ids-1.json"
        ;;
    build)
        bash "$foundation/build-matrix.sh" e/cumulative/combined
        ;;
    matrix)
        test -f "$matrix/built"
        export M40LLM_Q8_GENERATION_MODEL="$HOME/.ollama/models/blobs/sha256-4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d"
        export M40LLM_Q8_PROMPT_MANIFEST=$PWD/../research-1121/consolidation/docs/experiments/2026-11-21-protocol/performance-contexts.json
        sha256sum "$M40LLM_Q8_GENERATION_MODEL" "$M40LLM_Q8_PROMPT_MANIFEST" > "$matrix/qwen.models"
        cmp "$matrix/qwen.models" "$baseline/qwen.models"
        export M40LLM_RESEARCH_CASE=short M40LLM_LONG_CONTEXT_ATTENTION=0
        bash "$foundation/test-matrix.sh" e/cumulative/combined cuda,server-1 cuda,server-0 cuda-1 cuda-0
        bash "$here/../long-context/check-matrix.sh" "$matrix"
        for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
            log="$matrix/$tag.log"
            for name in joint_gate_up_preserves_native_order_and_guards \
                joint_rejects_bad_plans_before_upload_and_drops_partial_owners \
                joint_qwen_owns_and_executes_exact_pairs pageable_upload_is_ready_for_both_consumer_streams \
                device_greedy_respects_stable_softmax_ties qwen_preparation_owns_only_admitted_tensors \
                dispatch_uses_only_selected_single_rows greedy_readback_preserves_prompt_sampling_and_stop; do
                grep -q "^test .*$name " "$log"
            done
            grep -q '^{"kind":"dispatch","split":0}$' "$log"
            grep -q '^{"joint":0,"kind":"compound"}$' "$log"
        done
        ;;
    gemma)
        source "$foundation/device.sh"
        snap
        (source "$foundation/gemma.sh" "$RAW/e/cumulative/gemma" "$matrix")
        snap
        ;;
    tiny-default|tiny-dense)
        source "$foundation/device.sh"
        snap
        bash "$foundation/run.sh" "$1" "$RAW/e/cumulative/$1" "$matrix" "$baseline"
        bash "$foundation/gpu-owners.sh" "$RAW/e/cumulative/$1" > "$RAW/e/cumulative/$1/owners.tsv"
        snap
        ;;
    qwen-default|qwen-dense)
        bash "$native/qwen.sh" "$RAW/e/cumulative/$1" "${1#qwen-}" "$matrix" "$baseline"
        ;;
    *) exit 2 ;;
esac
