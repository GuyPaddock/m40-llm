#!/usr/bin/env bash
# Run from the integration checkout under the shared M40 lock.
set -euo pipefail
source "$(dirname "$0")/server.sh"
cohort=$1
base_sha=$(awk 'NR==1{print $1}' "$RAW/a/control.sha256")
candidate_sha=$(awk 'NR==1{print $1}' "$RAW/a/combined/cuda,server-1.sha256")
tiny_hash=76bd2d476450b35a43d294470b091e21d81624a4f3d70d2542c07bd8fbefad93
build="$RAW/a/combined"
if [[ -n ${3:-} ]]; then
    build=$3
    main_bin=$candidate_bin
    base_sha=$candidate_sha
    candidate_bin="$build/cuda,server-1.bin"
    candidate_sha=$(awk 'NR==1{print $1}' "$build/cuda,server-1.sha256")
fi
if [[ -n ${4:-} ]]; then
    baseline=$4
    test -f "$baseline/built"
    test ! -s "$baseline/status"
    main_bin="$baseline/cuda,server-1.bin"
    base_sha=$(awk 'NR==1{print $1}' "$baseline/cuda,server-1.sha256")
fi
binary_args=()
case "$cohort" in
    tiny-dense) binary_args+=(--kv-compress-mode off) ;;
    tiny-default) ;;
    *) exit 2 ;;
esac
start_study "$2" "$HOME/.cache/m40-llm/models/TinyLlama-1.1B-Chat-v1.0.f16.gguf" "$tiny_hash" "$build"
if [[ -n ${4:-} ]]; then cat "$baseline/revision" >> "$out/preflight.txt"; fi
admission="$workspace/main-baseline/docs/experiments/2026-11-21-main-baseline/models.jsonl.gz"
test "$(git -C "$workspace/main-baseline" rev-parse HEAD)" = dd81f0501e099eb94fff5353ec0b62c03cb3ac9c
test -z "$(git -C "$workspace/main-baseline" status --porcelain)"
gzip -dc "$admission" | jq -cs --arg h "$tiny_hash" 'map(select(.sha256==$h and .mapped_all and .mapped_head))|if length==1 then .[0] else error("TinyLlama admission") end' > "$out/model.json"
jq '.inputs[0] | {prompt,prompt_format:"raw",seed:0,top_k:1,max_tokens:128,stream:false,include_metrics:true}' "$out/model.json" > "$out/request.json"
layers=22
cp "$serving_study/tiny-input-ids.json" "$out/phase4-prompt-ids.json"
jq -e --slurpfile expected "$out/phase4-prompt-ids.json" \
    '.inputs[0].ids == $expected[0].ids and .inputs[0].stop_ids == $expected[0].stop_ids' "$out/model.json"
jq '.stream=true|del(.include_metrics)' "$out/request.json" > "$out/stream-request.json"
sha256sum "$out/"{request,stream-request,phase4-prompt-ids}.json >> "$out/preflight.txt"
prompt=$(jq -r '.prompt' "$out/request.json"; printf x)
prompt=${prompt%x}
prompt=${prompt%$'\n'}
choose() {
    clear_flags
    if [[ "$1" == 0 ]]; then binary="$main_bin"; else binary="$candidate_bin"; fi
}
run_cli() {
    local label=$1
    check_gpu_owners
    gpu_snapshot > "$out/$label.before"
    env | rg "^(M40LLM_|CUDA_)" | sort > "$out/$label.env"
    local args=(generate "$model" "$prompt" --prompt-format raw --max-tokens 128 --top-k 1 --seed 0 --require-sm52 "${binary_args[@]}")
    printf '%q ' "$binary" "${args[@]}" > "$out/$label.command"
    date +%s%N > "$out/$label.start-ns"
    /usr/bin/time -f 'wall_s=%e user_s=%U sys_s=%S peak_rss_kib=%M' -o "$out/$label.time" \
        "$binary" "${args[@]}" > "$out/$label.stdout" 2> "$out/$label.stderr"
    date +%s%N > "$out/$label.end-ns"
    gpu_snapshot > "$out/$label.after"
    check_gpu_owners
}
verify_trace() {
    local file=$1
    rg -q "mapped $layers standard layers" "$file"
    rg -q "full-layer forward enabled layers=$layers" "$file"
    rg -F "prompt_tokens=46 prompt_head=$(jq -c '.ids[:32]' "$out/phase4-prompt-ids.json" | sed 's/,/, /g') prompt_tail=$(jq -c '.ids[-16:]' "$out/phase4-prompt-ids.json" | sed 's/,/, /g')" "$file"
    rg 'sampled token id=[0-9]+' "$file" | sed -E 's/.*sampled token id=([0-9]+).*/\1/' | jq -s '.' > "$2"
    jq -e 'length==128 and index(2)==null' "$2"
}
for arm in 0 1; do
    choose "$arm"
    export M40LLM_DECODE_LOG=1 M40LLM_TOKENIZER_DIAG=1
    run_cli "cli-$arm"
    verify_trace "$out/cli-$arm.stderr" "$out/cli-ids-$arm.json"
    start_server "$binary" "trace-$arm" "${binary_args[@]}"
    call_clients "calibrate-$arm" 0 "$out/request.json"
    verify_trace "$out/trace-$arm.log" "$out/ids-$arm.json"
    cmp "$out/ids-$arm.json" "$out/cli-ids-$arm.json"
    cmp "$out/cli-$arm.stdout" <(jq -j '.records[0].response.output' "$out/calibrate-$arm.json")
    stop_server
    choose "$arm"
    start_server "$binary" "stream-$arm" "${binary_args[@]}"
    call_clients "stream-warm-$arm" 0 "$out/stream-request.json"
    call_clients "stream-measured-$arm" 0 "$out/stream-request.json"
    stop_server
    cmp "$out/cli-$arm.stdout" <(jq -j '.records[0].output' "$out/stream-measured-$arm.json")
done
cmp "$out/ids-0.json" "$out/ids-1.json"
cmp "$out/cli-0.stdout" "$out/cli-1.stdout"
series() {
    local phase=$1 begin=$2 end=$3 trial arm label
    for ((trial=begin;trial<end;trial++)); do
        for arm in "$((trial%2))" "$((1-trial%2))"; do
            label="$phase-$trial-$arm"
            choose "$arm"
            run_cli "cli-$label"
            cmp "$out/cli-0.stdout" "$out/cli-$label.stdout"
            start_server "$binary" "server-$label" "${binary_args[@]}"
            call_clients "warm-$label" 0 "$out/request.json"
            call_clients "$label" 0 "$out/request.json"
            call_clients "stream-warm-$label" 0 "$out/stream-request.json"
            call_clients "stream-$label" 0 "$out/stream-request.json"
            stop_server
            for prefix in warm- ''; do
                cmp "$out/cli-0.stdout" <(jq -j '.records[0].response.output' "$out/$prefix$label.json")
                cmp "$out/cli-0.stdout" <(jq -j '.records[0].output' "$out/stream-$prefix$label.json")
            done
            jq -ce --arg label "$label" --argjson arm "$arm" \
                '{label:$label,arm:$arm,http_seconds:(.records[0].wall_ms/1000),metrics:{prompt_tokens:46,generated_tokens:128,stop_reason:"length"},metric_source:"companion IDs"}' \
                "$out/$label.json" >> "$out/timings.jsonl"
        done
    done
}
series pair 0 5
"$stats" "$out/timings.jsonl" > "$out/screen.json"
decision=$(jq -r .next "$out/screen.json")
if [[ "$decision" == extend ]]; then
    series pair 5 10
    "$stats" "$out/timings.jsonl" > "$out/extended.json"
    decision=$(jq -r .next "$out/extended.json")
fi
if [[ "$decision" == confirm ]]; then
    series confirm 0 20
    "$stats" --confirmation "$out/timings.jsonl" > "$out/confirmation.json"
fi
gpu_snapshot > "$out/complete.txt"
bash "$serving_study/replay.sh" "$out" > "$out/replay.json"
