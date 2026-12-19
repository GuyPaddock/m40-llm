#!/usr/bin/env bash
# Native baseline using the November serving protocol with current-main prompt IDs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../foundation/device.sh"
source "$here/../foundation/server.sh"
matrix="$RAW/b/combined"
main_bin="$matrix/cuda,server-1.bin"
candidate_bin="$main_bin"
candidate_sha=$(awk 'NR==1{print $1}' "$matrix/cuda,server-1.sha256")
base_sha="$candidate_sha"
# Optional paired builds compare a fixed cache policy on the two binaries.
# With no additional arguments keep the original Phase B cache comparison.
comparison=${2:-cache}
if [[ "$comparison" != cache ]]; then
    [[ "$comparison" == dense || "$comparison" == default ]]
    matrix=${3:?new build directory}
    baseline=${4:?predecessor build directory}
    test -f "$baseline/built"
    test ! -s "$baseline/status"
    main_bin="$baseline/cuda,server-1.bin"
    base_sha=$(awk 'NR==1{print $1}' "$baseline/cuda,server-1.sha256")
    candidate_bin="$matrix/cuda,server-1.bin"
    candidate_sha=$(awk 'NR==1{print $1}' "$matrix/cuda,server-1.sha256")
fi
# Optional named execution arms are restricted to matched cache policies.
if (( $# > 4 )); then
    [[ "$comparison" != cache && $# == 6 ]]
    source "$here/../prepared-q8/arms.sh"
    execution_arms=("$5" "$6")
fi
qwen_hash=4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d
start_study "$1" "$HOME/.ollama/models/blobs/sha256-$qwen_hash" "$qwen_hash" "$matrix"
if [[ "$comparison" != cache ]]; then cat "$baseline/revision" >> "$out/preflight.txt"; fi
test "$(git -C "$workspace/main-baseline" rev-parse HEAD)" = dd81f0501e099eb94fff5353ec0b62c03cb3ac9c
test -z "$(git -C "$workspace/main-baseline" status --porcelain)"
admission="$workspace/main-baseline/docs/experiments/2026-11-21-main-baseline/models.jsonl.gz"
gzip -dc "$admission" | jq -ces --arg h "$qwen_hash" \
    'map(select(.sha256==$h and .context==32768))|if length==1 then .[0].inputs[0] else error("missing Qwen control") end' > "$out/main-prompt-ids.json"
jq -e '.cases[]|select(.name=="short")' "$manifest" > "$out/case.json"
jq -e --slurpfile current "$out/main-prompt-ids.json" \
    '$current[0] as $r | .request.prompt==$r.prompt and $r.length==66 and
    $r.ids==([151643]+.prompt_ids) and $r.stop_ids==[151643,151645]' "$out/case.json"
# The November replay requires this filename. Its content is the current-main trace.
cp "$out/main-prompt-ids.json" "$out/phase4-prompt-ids.json"
jq .request "$out/case.json" > "$out/request.json"
jq '.stream=true|del(.include_metrics)' "$out/request.json" > "$out/stream-request.json"
sha256sum "$admission" "$out/"{case,main-prompt-ids,request,stream-request}.json >> "$out/preflight.txt"
prompt_count=66
layers=36
stop_ids=$(jq -c .stop_ids "$out/main-prompt-ids.json")
configure() {
    clear_flags
    if declare -p execution_arms >/dev/null 2>&1; then
        select_q8_arm "${execution_arms[$1]}"
    fi
    binary="$candidate_bin"
    binary_args=()
    if [[ "$comparison" != cache && "$1" == 0 ]]; then binary="$main_bin"; fi
    if [[ "$comparison" == dense || ( "$comparison" == cache && "$1" == 1 ) ]]; then
        binary_args+=(--kv-compress-mode off)
    fi
}
# Untimed separate CLI ID trace and streamed HTTP timing companion for each arm.
for arm in 0 1; do
    configure "$arm"
    export M40LLM_DECODE_LOG=1 M40LLM_TOKENIZER_DIAG=1
    prompt=$(jq -r '.prompt' "$out/request.json"; printf x)
    prompt=${prompt%x}
    prompt=${prompt%$'\n'}
    maximum=$(jq .max_tokens "$out/request.json")
    check_gpu_owners
    gpu_snapshot > "$out/cli-$arm.before"
    printf '%q ' "$binary" generate "$model" "$prompt" --prompt-format raw --max-tokens "$maximum" --top-k 1 --seed 0 --require-sm52 "${binary_args[@]}" > "$out/cli-$arm.command"
    env | grep -E '^(M40LLM_|CUDA_)' | sort > "$out/cli-$arm.env"
    date +%s%N > "$out/cli-$arm.start-ns"
    /usr/bin/time -f 'wall_s=%e user_s=%U sys_s=%S peak_rss_kib=%M' -o "$out/cli-$arm.time" \
        "$binary" generate "$model" "$prompt" --prompt-format raw --max-tokens "$maximum" --top-k 1 --seed 0 --require-sm52 "${binary_args[@]}" > "$out/cli-$arm.stdout" 2> "$out/cli-$arm.stderr"
    date +%s%N > "$out/cli-$arm.end-ns"
    gpu_snapshot > "$out/cli-$arm.after"
    start_server "$binary" "trace-$arm" "${binary_args[@]}"
    call_clients "calibrate-$arm" 0 "$out/request.json"
    for f in "$out/trace-$arm.log" "$out/cli-$arm.stderr"; do
        rg -q "mapped $layers standard layers" "$f"
        rg -q "(full-layer forward|packed prefix prefill) enabled layers=$layers" "$f"
        rg -F "prompt_tokens=66 prompt_head=$(jq -c '.ids[:32]' "$out/main-prompt-ids.json" | sed 's/,/, /g') prompt_tail=$(jq -c '.ids[-16:]' "$out/main-prompt-ids.json" | sed 's/,/, /g')" "$f"
    done
    cmp "$out/cli-$arm.stdout" <(jq -j '.records[0].response.output' "$out/calibrate-$arm.json")
    rg 'sampled token id=[0-9]+' "$out/trace-$arm.log" | sed -E 's/.*sampled token id=([0-9]+).*/\1/' | jq -s '.' > "$out/ids-$arm.json"
    rg 'sampled token id=[0-9]+' "$out/cli-$arm.stderr" | sed -E 's/.*sampled token id=([0-9]+).*/\1/' | jq -s '.' > "$out/cli-ids-$arm.json"
    cmp "$out/ids-$arm.json" "$out/cli-ids-$arm.json"
    jq -e --argjson stop "$stop_ids" --argjson cap "$maximum" 'length>0 and length<=$cap and
        (length==$cap or (.[-1] as $id | ($stop|index($id))!=null))' "$out/ids-$arm.json" >/dev/null
    stop_server
    configure "$arm"
    start_server "$binary" "stream-$arm" "${binary_args[@]}"
    call_clients "stream-warm-$arm" 0 "$out/stream-request.json"
    call_clients "stream-measured-$arm" 0 "$out/stream-request.json"
    stop_server
    for kind in warm measured; do
        cmp "$out/cli-$arm.stdout" <(jq -j '.records[0].output' "$out/stream-$kind-$arm.json")
    done
done
signature_equal=true
if ! cmp -s "$out/ids-0.json" "$out/ids-1.json"; then signature_equal=false; fi
if [[ "$comparison" != cache ]]; then
    test "$signature_equal" == true
    cmp "$out/cli-0.stdout" "$out/cli-1.stdout"
fi
# One server resident at a time. Both arms get a full warmup per fresh process.
series() {
    local phase=$1 begin=$2 end=$3 trial arm label
    for ((trial=begin;trial<end;trial++)); do
        for arm in "$((trial%2))" "$((1-trial%2))"; do
            label="$phase-$trial-$arm"
            configure "$arm"
            start_server "$binary" "server-$label" "${binary_args[@]}"
            call_clients "warm-$label" 0 "$out/request.json"
            cmp "$out/cli-$arm.stdout" <(jq -j '.records[0].response.output' "$out/warm-$label.json")
            call_clients "$label" 0 "$out/request.json"
            stop_server
            jq -ce --arg label "$label" --argjson arm "$arm" --argjson prompt "$prompt_count" --argjson stop "$stop_ids" \
                --slurpfile ids "$out/ids-$arm.json" --slurpfile ref "$out/calibrate-$arm.json" \
                '.records[0] as $r | $ids[0] as $seq | ($seq|length) as $count |
                if $r.response.output != $ref[0].records[0].response.output then error("timed output differs from token trace") else . end |
                (if ($stop|index($seq[-1]))==null then "length" else "stop" end) as $reason |
                ($r.response.metrics // {prompt_tokens:$prompt,generated_tokens:$count,stop_reason:$reason}) as $m |
                if $m.prompt_tokens!=$prompt or $m.generated_tokens!=$count or $m.stop_reason!=$reason then error("token accounting differs") else
                {label:$label,arm:$arm,http_seconds:($r.wall_ms/1000),metrics:$m,metric_source:(if $r.response.metrics then "server" else "companion IDs" end)} end' \
                "$out/$label.json" >> "$out/timings.jsonl"
        done
    done
}
series pair 0 5
if [[ "$signature_equal" == true ]]; then
    "$stats" "$out/timings.jsonl" > "$out/screen.json"
    decision=$(jq -r .next "$out/screen.json")
    if [[ "$decision" == extend ]]; then series pair 5 10; "$stats" "$out/timings.jsonl" > "$out/extended.json"; decision=$(jq -r .next "$out/extended.json"); fi
    if [[ "$decision" == confirm ]]; then series confirm 0 20; "$stats" --confirmation "$out/timings.jsonl" > "$out/confirmation.json"; fi
else
    jq -n '{equivalent_work:false,reason:"different greedy IDs; independent arm measurements only"}' > "$out/screen.json"
fi
check_gpu_owners
stop_study
trap - EXIT
bash "$here/../foundation/gpu-owners.sh" "$out" > "$out/owners.tsv"
gpu_snapshot > "$out/complete.txt"
bash "$serving_study/replay.sh" "$out" > "$out/replay.json"
