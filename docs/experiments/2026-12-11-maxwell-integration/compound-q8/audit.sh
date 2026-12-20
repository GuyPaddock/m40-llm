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
revision=3e5b850f3bbcad3c66dc305301206b6731b0294c
for mode in 1 0; do
    for stage in joint admission; do
        count=1
        if [[ $stage == admission ]]; then count=5; fi
        log="$stage/$mode.log"
        grep -q "test result: ok. $count passed; 0 failed; 0 ignored;" "$log"
        grep -q sm_52 "$log"
        grep -q "^M40LLM_ENABLE_CUBLAS=$mode$" "$log"
        grep -q "^$(sha256sum "$stage/sources.patch" | cut -d' ' -f1) " "$log"
        grep -q "^$model " "$stage/model.sha256"
    done
    for arm in down joint generate-joint; do
        run="parity/$arm-$mode"
        test "$(head -1 "$run/before")" = 1668b5a9e37d99199d9715a8047a4183167df850
        grep -q 'test result: ok. 1 passed;' "$run/log"
        grep -q sm_52 "$run/before"
        grep -q "^M40LLM_ENABLE_CUBLAS=$mode$" "$run/before"
        grep -q "^$model " "$run/inputs.sha256"
        grep -q '^a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1 ' "$run/inputs.sha256"
        bash -O nullglob "$foundation/gpu-owners.sh" "$run" | cmp - "$run/owners.tsv"
        if [[ $arm == generate-joint ]]; then
            for policy in Off BlockSelectExact; do
                grep -q "mode=$policy enable=true trace=false launches=1 d2h=12200580 joint=756" "$run/log"
                grep -q "mode=$policy enable=true trace=true launches=0 .* joint=756" "$run/log"
                grep -q "mode=$policy enable=true trace=false launches=0 .* joint=756" "$run/log"
            done
            continue
        fi
        pairs=0
        if [[ $arm == joint ]]; then pairs=36; fi
        grep '^{' "$run/log" | jq -ces --argjson p "$pairs" '
            def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
            one("preparation").stats as $prep |
            select($prep.tensors==36 and $prep.pairs==$p and
                $prep.resident_bytes==862322688+47906816*$p and $prep.pair_bytes==47906816*$p and
                one("dispatch").split==21024 and one("compound").joint==584*$p and
                one("admission").weights==3279519744 and one("admission").capacity==1024 and
                one("state").positions==576 and one("state").rows==512) |
            {ids:one("outcome").ids,text:one("outcome").text,state:one("state")}' |
            cmp - "$run/signature"
        echo "cedfa8c17271eea3640c28939065542eb158a055a5359630e36ea3605f05db27  $run/signature" | sha256sum -c -
    done
done
binary=$(awk 'NR==1{print $1}' combined/cuda,server-1.sha256)
test "$binary" = d360ba916ceab30abb377b82bac39b55cba01f02d29fa667ce210df79bb3ee12
test "$(cat combined/revision)" = "$revision"
bash "$foundation/../long-context/check-matrix.sh" combined
for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
    for name in joint_gate_up_preserves_native_order_and_guards joint_qwen_owns_and_executes_exact_pairs \
        joint_rejects_bad_plans_before_upload_and_drops_partial_owners pageable_upload_is_ready_for_both_consumer_streams \
        device_greedy_respects_stable_softmax_ties qwen_preparation_owns_only_admitted_tensors \
        dispatch_uses_only_selected_single_rows greedy_readback_preserves_prompt_sampling_and_stop; do
        grep -q "^test .*$name " "combined/$tag.log"
    done
    grep -q '^{"kind":"dispatch","split":0}$' "combined/$tag.log"
    grep -q '^{"joint":0,"kind":"compound"}$' "combined/$tag.log"
done
for mode in 1 0; do
    test "$(grep -c 'status=Fail' "retrieval-16/$mode.log")" = 4
    test "$(grep -c 'status=Pass' "retrieval-32/$mode.log")" = 4
done
for format in Q8_0 UD-Q8_K_XL; do
    for arm in base 1 0; do
        prefix="gemma/$format-$arm"
        cmp "$prefix.stdout" <(printf 'Hello! Yes, I am here.')
        grep -q '32767 tokens.*budget (2).*32768-token context limit' "$prefix.limit-err"
        test ! -s "$prefix.limit-out"
    done
done
for cohort in tiny-default tiny-dense qwen-default qwen-dense qwen-enabled; do
    echo "Replaying $cohort"
    grep -q "^$binary " "$cohort/preflight.txt"
    grep -q "^$revision$" "$cohort/preflight.txt"
    if [[ $cohort == qwen-enabled ]]; then
        cmp qwen-default/ids-0.json "$cohort/ids-0.json"
        for arm in 0 1; do
            for log in "$cohort/cli-$arm.env" "$cohort/trace-$arm.start" "$cohort/stream-$arm.start" "$cohort"/server-*-"$arm".start; do
                grep -Fxq M40LLM_CUDA_GREEDY_ARGMAX=1 "$log"
                grep -Fxq M40LLM_Q8_EXECUTION_WEIGHTS=split "$log"
                grep -Fxq M40LLM_Q8_EXECUTION_FAMILIES=down "$log"
                if [[ $arm == 0 ]]; then
                    grep -Fxq M40LLM_Q8_EXECUTION_BUDGET_MB=823 "$log"
                    if grep -q '^M40LLM_Q8_FFN_' "$log"; then exit 1; fi
                else
                    grep -Fxq M40LLM_Q8_EXECUTION_BUDGET_MB=2468 "$log"
                    grep -Fxq M40LLM_Q8_FFN_KERNEL=joint-shared-scales-128 "$log"
                    grep -Fxq M40LLM_Q8_FFN_OWNERSHIP=joint-only "$log"
                fi
            done
        done
    else
        grep -q '^6d447bc3f4b9a3efe8bbf6fc09f658e616ad58b7e89a4971ea090a660e049fae ' "$cohort/preflight.txt"
        if grep -qE '^M40LLM_(CUDA_GREEDY_ARGMAX=|Q8_)' "$cohort"/*.start "$cohort"/cli-*.env; then exit 1; fi
    fi
    case "$cohort" in
        tiny-*) expected='[46,128,"length"]' ;;
        qwen-*) expected='[66,512,"length"]' ;;
    esac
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
