#!/usr/bin/env bash
# Read-only replay. Supply the raw directory or an extracted archive.
set -euo pipefail
export LC_ALL=C TZ=America/New_York
here=$(cd "$(dirname "$0")" && pwd)
tools=$(realpath "${1:?November consolidation checkout}")
foundation=$(realpath "${3:-$here/../foundation}")
stats="$tools/target/release/examples/research_http_pairs"
serving="$tools/docs/experiments/2026-11-21-serving-baseline"
test "$(git -C "$tools" rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
test -z "$(git -C "$tools" status --porcelain)"
cd "${2:?extracted evidence}"
model=4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d
binary=776af2065efcfd2b27a71649559c10a87cc3ab25de13f136df635eb67026f8ac
test "$(cat serving-build/revision)" = 029a2f4da6d56ee17caa7da8d187f636ad80d201
test ! -s serving-build/status
grep -q "^$binary " serving-build/cuda,server-1.sha256
for mode in 1 0; do
    for stage in owner admission-02 projection dispatch greedy-02 generate; do
        case "$stage" in owner) n=4 ;; admission-02) n=7 ;; *) n=1 ;; esac
        log="$stage/$mode.log"
        grep -q "test result: ok. $n passed; 0 failed; 0 ignored;" "$log"
        grep -q 'sm_52' "$log"
        grep -q "^M40LLM_ENABLE_CUBLAS=$mode$" "$log"
        grep -q "^$(sha256sum "$stage/sources.patch" | cut -d' ' -f1) " "$log"
    done
    test "$(grep -c 'native=\[956301312, 947912704.*group8=\[0, 947912704' "projection/$mode.log")" = 2
    test "$(grep -c 'enable=true trace=false launches=1 d2h=12200580' "generate/$mode.log")" = 2
done
for run in parity-01/* diagnostics-01/*; do
    grep -q 'test result: ok. 1 passed; 0 failed;' "$run/log"
    grep -q sm_52 "$run/before"
    grep -q "^$model " "$run/inputs.sha256"
    grep -q '^a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1 ' "$run/inputs.sha256"
    bash -O nullglob "$foundation/gpu-owners.sh" "$run" | cmp - "$run/owners.tsv"
done
for item in native-1 down-1 head-1 both-1 both-0; do
    run=parity-01/$item
    case "$item" in
        native-1) n=0; bytes=0 ;;
        down-1) n=36; bytes=862322688 ;;
        head-1) n=1; bytes=330612736 ;;
        both-*) n=37; bytes=1192935424 ;;
    esac
    grep '^{' "$run/log" | jq -ces --argjson n "$n" --argjson bytes "$bytes" '
        def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
        select(one("dispatch").split==584*$n and one("preparation").stats.resident_bytes==$bytes and
          one("admission").weights==3279519744 and one("admission").capacity==1024 and
          one("state").positions==576 and one("state").rows==512 and
          one("state").logits=="4d82242de42986771d291b0e7fdb45fd71b7c87e61d93cffeb04535266ec3733" and
          one("state").valid_kv=="338bed292de87de4e3f91df4a7b26c6d24be03866f39d3abb63a37216a8822be") |
        {ids:one("outcome").ids,text:one("outcome").text,state:one("state")}' |
        cmp - parity-01/native-1/signature
done
for item in native-0 native-1 both-0 both-1; do
    log=parity-01/generate-$item/log
    test "$(grep -c 'enable=true trace=false launches=1' "$log")" = 2
    test "$(grep -c 'enable=true trace=true launches=0' "$log")" = 2
done
grep -h '^{' diagnostics-01/operator-{down,head}/log | jq -s -f "$here/operators.jq" | cmp - "$here/operators.json"
for arm in native down head both token down-token both-token; do
    run=diagnostics-01/companion-$arm
    case "$arm" in *token) greedy=511 ;; *) greedy=0 ;; esac
    case "$arm" in down*) n=36 ;; head) n=1 ;; both*) n=37 ;; *) n=0 ;; esac
    grep '^{' "$run/log" | jq -es --argjson n "$n" --argjson greedy "$greedy" '
        map(select(.kind=="companion"))|select(length==1)|.[0]|
        select(.split==577*$n and .greedy==$greedy and .kv==912010896 and
            (.prompt|length)==66 and (.ids|length)==512)' | cmp - "$run/record.json"
    jq .ids "$run/record.json" | cmp - predecessor/ids-0.json
    jq .prompt "$run/record.json" | cmp - <(jq .ids predecessor/main-prompt-ids.json)
done
echo "Model and operator audit passed"
# Check the actual recorded flags independently of cohort directory names.
source "$here/arms.sh"
verify_arm() (
    local arm=$1 expected=$2 log
    select_q8_arm "$expected"
    for log in "$cohort/cli-$arm.env" "$cohort/trace-$arm.start" "$cohort/stream-$arm.start" "$cohort"/server-*-"$arm".start; do
        grep -Fxq "M40LLM_CUDA_GREEDY_ARGMAX=$M40LLM_CUDA_GREEDY_ARGMAX" "$log"
        grep -Fxq "M40LLM_Q8_EXECUTION_WEIGHTS=$M40LLM_Q8_EXECUTION_WEIGHTS" "$log"
        if [[ $M40LLM_Q8_EXECUTION_WEIGHTS == split ]]; then
            grep -Fxq "M40LLM_Q8_EXECUTION_FAMILIES=$M40LLM_Q8_EXECUTION_FAMILIES" "$log"
            grep -Fxq "M40LLM_Q8_EXECUTION_BUDGET_MB=$M40LLM_Q8_EXECUTION_BUDGET_MB" "$log"
        fi
    done
)
for cohort in predecessor http-{down,head,both,token,both-token,add-head,add-token,add-down,add-head-token}; do
    echo "Replaying $cohort"
    case $cohort in
        predecessor) verify_arm 0 native; verify_arm 1 native ;;
        http-both-token) verify_arm 0 both; verify_arm 1 both-token ;;
        http-add-head) verify_arm 0 down; verify_arm 1 both ;;
        http-add-token) verify_arm 0 down; verify_arm 1 down-token ;;
        http-add-down) verify_arm 0 token; verify_arm 1 down-token ;;
        http-add-head-token) verify_arm 0 down-token; verify_arm 1 both-token ;;
        *) verify_arm 0 native; verify_arm 1 "${cohort#http-}" ;;
    esac
    grep -q "^$binary " "$cohort/preflight.txt"
    cmp predecessor/ids-0.json "$cohort/ids-0.json"
    jq -es 'all(.[]; .metrics.prompt_tokens==66 and .metrics.generated_tokens==512 and .metrics.stop_reason=="length")' "$cohort/timings.jsonl" >/dev/null
    bash "$foundation/gpu-owners.sh" "$cohort" | cmp - "$cohort/owners.tsv"
    bash "$serving/replay.sh" "$cohort" | cmp - "$cohort/replay.json"
    head -10 "$cohort/timings.jsonl" | "$stats" /dev/stdin | cmp - "$cohort/screen.json"
    if test -e "$cohort/extended.json"; then
        "$stats" "$cohort/timings.jsonl" | cmp - "$cohort/extended.json"
    fi
    if test -e "$cohort/confirmation.json"; then
        "$stats" "$cohort/timings.jsonl" --confirmation | cmp - "$cohort/confirmation.json"
    fi
    cmp "$cohort/ids-0.json" "$cohort/ids-1.json"
    cmp "$cohort/cli-0.stdout" "$cohort/cli-1.stdout"
    for arm in 0 1; do
        for log in "trace-$arm.log" "cli-$arm.stderr"; do
            sed -nE 's/.*sampled token id=([0-9]+).*/\1/p' "$cohort/$log" | jq -s . | cmp - "$cohort/ids-$arm.json"
        done
        for kind in calibrate stream-measured; do
            jq -j '.records[0] | (.response.output // .output)' "$cohort/$kind-$arm.json" | cmp - "$cohort/cli-$arm.stdout"
        done
    done
    while read -r trial; do
        arm=${trial##*-}
        jq -j '.records[0].response.output' "$cohort/warm-$trial.json" | cmp - "$cohort/cli-$arm.stdout"
    done < <(jq -r .label "$cohort/timings.jsonl")
done
