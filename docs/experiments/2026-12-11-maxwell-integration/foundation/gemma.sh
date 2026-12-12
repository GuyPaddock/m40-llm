#!/usr/bin/env bash
# Run from the integration checkout while holding the workspace GPU lock.
set -euo pipefail
out=$1
matrix=${2:-"$RAW/a/combined"}
mkdir "$out"
nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,utilization.gpu --format=csv --loop-ms=500 > "$out/gpu.csv" &
monitor=$!
nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_gpu_memory --format=csv --loop-ms=500 > "$out/processes.csv" &
apps=$!
trap 'kill "$monitor" "$apps" || true; wait || true' EXIT
git diff --exit-code "$(cat "$matrix/revision")" HEAD -- src cuda Cargo.toml Cargo.lock build.rs
test -z "$(git status --porcelain)"
sha256sum -c "$matrix/cuda,server-1.models" > "$out/model-checks"
prompt='Hello! Are you there?'
limit_prompt=$(perl -e 'print " a" x 32766')
for arm in base 1 0; do
    export M40LLM_ENABLE_CUBLAS=$arm
    if [[ $arm == base ]]; then
        export M40LLM_ENABLE_CUBLAS=1
        bin="$RAW/control/target/release/m40-llm"
        if [[ -n ${2:-} ]]; then
            bin="$RAW/a/combined/cuda,server-1.bin"
            test "$(cat "$RAW/a/combined/revision")" = 155d1f9fa90d5f1c2f165889db53f39af3d97d83
        fi
        test "$(git -C "$RAW/control" rev-parse HEAD)" = fc67a2f705208a8e0515852b39ab11763c081657
        test -z "$(git -C "$RAW/control" status --porcelain)"
    else
        bin="$matrix/cuda,server-$arm.bin"
    fi
    for quant in Q8_0 UD-Q8_K_XL; do
        model="../gemma-4-12b-it-$quant.gguf"
        label="$out/$quant-$arm"
        {
            meta
            git -C "$RAW/control" rev-parse HEAD
            cat "$RAW/a/combined/revision" "$matrix/revision"
            sha256sum "$bin"
            cuobjdump -lelf "$bin" | grep sm_52
            grep -F "$model" "$matrix/cuda,server-1.models"
            echo "release --locked --features cuda,server"
        } > "$label.preflight"
        if "$bin" generate "$model" "$limit_prompt" --prompt-format raw --max-tokens 2 --top-k 1 --seed 0 --require-sm52 > "$label.limit-out" 2> "$label.limit-err"; then
            exit 1
        fi
        grep -F 'Gemma 4 prompt (32767 tokens) and output budget (2) exceed the 32768-token context limit' "$label.limit-err"
        test ! -s "$label.limit-out"
        snap > "$label.before"
        "$bin" generate "$model" "$prompt" --prompt-format auto --max-tokens 8 --top-k 1 --seed 0 --require-sm52 > "$label.stdout" 2> "$label.stderr"
        grep -F 'prompt_tokens=19,' "$label.stderr"
        test -s "$label.stdout"
        cmp "$out/Q8_0-base.stdout" "$label.stdout"
        snap > "$label.after"
    done
done
