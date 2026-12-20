#!/usr/bin/env bash
# Run from the main-based fairness worktree. All clients share one server.
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
phase=${1:?head64-baseline, head128-baseline or compare}
requested_out=${2:?new output directory}
build=$(realpath "${3:?checked server build directory}")
binary=$(realpath "$build/m40-llm")
here=docs/experiments/2026-12-11-maxwell-integration
source "$here/foundation/device.sh"
source "$here/foundation/server.sh"
nov=$(realpath ../research-1121/prefill-chunking/docs/experiments/2026-11-21-prefill-fairness)
report=$(realpath ../research-1121/prefill-fairness/target/cpu/release/examples/research_fairness_report)
manifest_sha=a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1
case "$phase" in
    head64-baseline)
        model=$(realpath "$M40LLM_RESEARCH_TINY_MODEL")
        digest=76bd2d476450b35a43d294470b091e21d81624a4f3d70d2542c07bd8fbefad93
        ;;
    head128-baseline|compare)
        digest=4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d
        model=$(realpath "$HOME/.ollama/models/blobs/sha256-$digest")
        ;;
    *) echo "Invalid fairness study $phase" >&2; exit 2 ;;
esac
out=$(realpath -m "$requested_out")
mkdir "$out"
clear_flags
test -z "$(git status --porcelain)"
test -z "$(git -C "$consolidation" status --porcelain)"
test "$(git -C "$consolidation" rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
git diff --quiet "$(<"$build/revision")" HEAD -- src cuda Cargo.lock Cargo.toml build.rs
(cd "$build" && sha256sum -c SHA256SUMS)
if [[ "$phase" == compare ]]; then
    test -s "$build/cublas-1.pass" && test -s "$build/cublas-0.pass"
fi
if curl -fsS --max-time 1 "$url/health" > /dev/null 2>&1; then
    echo "Port occupied" >&2
    exit 1
fi
{
    echo "$phase"
    meta
    cat "$build/revision"
    cuobjdump -lelf "$binary" | rg sm_52
    printf '%s  %s\n' "$manifest_sha" "$manifest" "$digest" "$model" | sha256sum -c -
    sha256sum "$manifest" "$model" "$binary" "$client" "$report"
} > "$out/preflight.txt"

jq -c '.cases[] | select(.name=="short") | .request | .max_tokens=128' "$manifest" > "$out/short.json"
jq -c '.cases[] | select(.name=="medium") | .request | .max_tokens=32' "$manifest" > "$out/medium-full.json"
if [[ "$phase" == head64-baseline ]]; then
    python3 - "$out/medium-full.json" "$out/medium.json" <<'PY'
import json
import sys
from pathlib import Path
request = json.loads(Path(sys.argv[1]).read_text())
words = request["prompt"].split()
request["prompt"] = " ".join(words[:len(words)//2])
Path(sys.argv[2]).write_text(json.dumps(request) + "\n")
PY
else
    cp "$out/medium-full.json" "$out/medium.json"
fi
short="$out/short.json"
medium="$out/medium.json"
sha256sum "$short" "$medium" > "$out/requests.sha256"

export M40LLM_FAIRNESS_MODEL="$model" M40LLM_FAIRNESS_SHORT="$short" M40LLM_FAIRNESS_MEDIUM="$medium"
select_inputs=server::scheduler_metrics::record_fairness_prompt_ids
test -x "$build/server-tests"
test "$("$build/server-tests" --list | rg -Fxc "$select_inputs: test")" = 1
"$build/server-tests" --ignored --exact "$select_inputs" --nocapture \
    > "$out/prompt-tokenization.log" 2>&1
rg 'test result: ok. 1 passed' "$out/prompt-tokenization.log"
rg -o '\{.*\}' "$out/prompt-tokenization.log" | jq -s . > "$out/prompt-ids.json"
jq -e 'length == 2 and (map(.case) == ["short","medium"]) and
    all(.[]; (.prompt_ids|length)>0)' "$out/prompt-ids.json" >/dev/null

trap stop_study EXIT
bash "$consolidation/docs/experiments/2026-11-21-protocol/host-load.sh" "$$" > "$out/host-load.log" &
monitor_pids+=("$!")
nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu --format=csv --loop-ms=250 > "$out/gpu.csv" &
monitor_pids+=("$!")
nvidia-smi -i "$gpu" --query-compute-apps=timestamp,pid,used_gpu_memory --format=csv --loop-ms=250 > "$out/processes.csv" &
monitor_pids+=("$!")

schedule() {
    local label=$1 timing=$2 variant=$3
    clear_flags
    export M40LLM_SERVER_BATCH_DECODE=1 M40LLM_SERVER_BATCH_PREFILL=1 M40LLM_SERVER_BATCH_DECODE_SLOTS=4
    export M40LLM_RESEARCH_GENERATION_METRICS=1
    if [[ "$timing" == diagnostic ]]; then export M40LLM_RESEARCH_TOKEN_TIMINGS=1; fi
    if [[ "$variant" == candidate ]]; then export M40LLM_RESEARCH_DENSE_PREFILL_CHUNKS=1; fi
    start_server "$binary" "$label" --kv-compress-mode off
    call_clients "$label-warm" 0 "$short"
}
diagnostic() {
    "$report" "$out" --client-run "$1" --diagnostic > "$out/$1.clocks.json"
}

schedule calibration diagnostic baseline
call_clients calibration 0 "$short"
delay=$(jq -er '.records[0].response.metrics.token_elapsed_ms[3]|select(.>0)|ceil+25' "$out/calibration.json")
echo "$delay" > "$out/stagger-ms.txt"
stop_server

variants=(baseline)
if [[ "$phase" == compare ]]; then variants+=(candidate); fi
for variant in "${variants[@]}"; do
    schedule "control-$variant-server" diagnostic "$variant"
    call_clients "one-$variant" "0" "$short"
    call_clients "two-$variant" "0,0" "$short" "$short"
    call_clients "four-$variant" "0,0,0,0" "$short" "$short" "$short" "$short"
    stop_server
    for name in one two four; do diagnostic "$name-$variant"; done
done
if [[ "$phase" != compare ]]; then
    schedule mixed-baseline-server diagnostic baseline
    call_clients mixed-baseline "0,$delay" "$short" "$medium"
    stop_server
    diagnostic mixed-baseline
else
    for name in one two four; do
        jq -es 'map(.records|map(.response.metrics|[.prompt_tokens,.generated_tokens,.stop_reason,.sampled_ids])) |
            .[0]==.[1] and (.[0]|length)>0' "$out"/"$name"-{baseline,candidate}.json >/dev/null
    done
    for timing in diagnostic primary; do
        for i in 0 1 2 3 4; do
            arms=(baseline candidate)
            if ((i % 2 == 1)); then arms=(candidate baseline); fi
            for variant in "${arms[@]}"; do
                label="$timing-$i-$variant"
                schedule "$label-server" "$timing" "$variant"
                call_clients "$label" "0,$delay" "$short" "$medium"
                stop_server
                if [[ "$timing" == diagnostic ]]; then
                    diagnostic "$label"
                else
                    jq -es -f "$nov/responses.jq" "$out"/{diagnostic,primary}-"$i-$variant.json" > "$out/$label.replay.json"
                    jq -e '.work_matches' "$out/$label.replay.json" >/dev/null
                fi
            done
            if [[ "$timing" == diagnostic ]]; then
                jq -es 'map(.records|map(.response.metrics|[.prompt_tokens,.generated_tokens,.stop_reason,.sampled_ids])) |
                    .[0]==.[1] and (.[0]|map(.[1]))==[128,32]' "$out"/diagnostic-"$i"-{baseline,candidate}.json >/dev/null
            fi
        done
    done
fi
stop_study
monitor_pids=()
snap > "$out/complete.txt"
bash -O nullglob "$here/foundation/gpu-owners.sh" "$out" > "$out/owners.tsv"
if [[ "$phase" == compare ]]; then
    python3 "$nov/score-chunking.py" "$out" > "$out/summary.json"
    python3 "$script_dir/replay-fairness.py" --require-dispatch "$out" > "$out/replay.json"
    test "$(jq -er .decision "$out/summary.json")" = "$(jq -er .decision "$out/replay.json")"
else
    python3 "$script_dir/replay-fairness.py" --baseline "$out" > "$out/baseline.json"
fi
