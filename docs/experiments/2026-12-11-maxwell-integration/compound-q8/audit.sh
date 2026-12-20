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
revision=c4f2a3fb1412aa7226aabd1066488f4756821f4f
binary=43aea0d72758eb89ac78ca28eefc26f3354b4616ea3926c767c27c19409470e7
test "$(cat serving-build/revision)" = "$revision"
test ! -s serving-build/status
grep -q "^$binary " serving-build/cuda,server-1.sha256
for mode in 1 0; do
    for stage in joint admission packed; do
        count=1
        if [[ $stage == admission ]]; then count=5; fi
        log="$stage/$mode.log"
        grep -q "test result: ok. $count passed; 0 failed; 0 ignored;" "$log"
        grep -q sm_52 "$log"
        grep -q "^M40LLM_ENABLE_CUBLAS=$mode$" "$log"
        grep -q "^$(sha256sum "$stage/sources.patch" | cut -d' ' -f1) " "$log"
        grep -q "^$model " "$stage/model.sha256"
    done
    for arm in down joint retained packed; do
        run="parity/$arm-$mode"
        test "$(head -1 "$run/before")" = eb12c4d02311e57b7d4f838bae44f380cf9ed873
        grep -q 'test result: ok. 1 passed;' "$run/log"
        grep -q sm_52 "$run/before"
        grep -q "^M40LLM_ENABLE_CUBLAS=$mode$" "$run/before"
        grep -q "^$model " "$run/inputs.sha256"
        grep -q '^a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1 ' "$run/inputs.sha256"
        bash -O nullglob "$foundation/gpu-owners.sh" "$run" | cmp - "$run/owners.tsv"
        jqargs=(--arg arm "$arm")
        grep '^{' "$run/log" | jq -ces "${jqargs[@]}" '
            def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
            (if $arm=="packed" then 21024 else 0 end) as $packed |
            (if $arm=="joint" or $arm=="retained" then 36 else 0 end) as $pairs |
            (if $arm=="retained" then 108 else 36 end) as $tensors |
            one("preparation").stats as $prep | one("dispatch") as $ops |
            select($prep.tensors==$tensors and $prep.pairs==$pairs and
                $prep.resident_bytes==23953408*($tensors+2*$pairs) and
                $ops.split==21024 and $ops.joint==584*$pairs and
                $ops.packed_qkv==$packed and $ops.packed_out==$packed and
                one("admission").weights==3279519744 and one("admission").capacity==1024 and
                one("state").positions==576 and one("state").rows==512) |
            {ids:one("outcome").ids,text:one("outcome").text,state:one("state")}' |
            cmp - "$run/signature"
        echo "cedfa8c17271eea3640c28939065542eb158a055a5359630e36ea3605f05db27  $run/signature" | sha256sum -c -
    done
done
verify_arm() (
    local side=$1 policy=$2 file
    for file in "$cohort/cli-$side.env" "$cohort/trace-$side.start" "$cohort/stream-$side.start" "$cohort"/server-*-"$side".start; do
        grep -E '^M40LLM_(CUDA_GREEDY_ARGMAX|Q8_.*)=' "$file" | sort | cmp - <(
            {
                echo M40LLM_CUDA_GREEDY_ARGMAX=1
                echo M40LLM_Q8_EXECUTION_WEIGHTS=split
                echo M40LLM_Q8_EXECUTION_FAMILIES=down
                case "$policy" in
                    down|packed) echo M40LLM_Q8_EXECUTION_BUDGET_MB=823 ;;
                    retained) echo M40LLM_Q8_EXECUTION_BUDGET_MB=4112 ;;
                    joint) echo M40LLM_Q8_EXECUTION_BUDGET_MB=2468 ;;
                esac
                case "$policy" in
                    joint|retained)
                        echo M40LLM_Q8_FFN_KERNEL=joint-shared-scales-128
                        if [[ $policy == retained ]]; then echo M40LLM_Q8_FFN_OWNERSHIP=retain-split
                        else echo M40LLM_Q8_FFN_OWNERSHIP=joint-only; fi ;;
                    packed) echo M40LLM_Q8_ATTN_PROJECTIONS=packed-blocks ;;
                esac
            } | sort
        )
    done
)
for cohort in http-joint http-ownership http-packed; do
    grep -q "^$binary " "$cohort/preflight.txt"
    grep -q "^$model " "$cohort/preflight.txt"
    grep -q "^$revision$" "$cohort/preflight.txt"
    case "$cohort" in
        http-ownership) verify_arm 0 retained; verify_arm 1 joint ;;
        *) verify_arm 0 down; verify_arm 1 "${cohort#http-}" ;;
    esac
    echo "dc80455deb953a9dc384d26bcd01511d7d5014a68357c908882fdf494f353711  $cohort/ids-0.json" | sha256sum -c -
    expected='[66,512,"length"]'
    jq -e --argjson expected "$expected" '.workload==$expected' "$cohort/screen.json" >/dev/null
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
