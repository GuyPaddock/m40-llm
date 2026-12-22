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
original=19a4407d1e55c749d24a2132ab942452bc1113ad
revision=18895a778036dd9fca3f45572866da8f9b216c6c
test "$(cat combined/revision)" = "$original"
failed=combined/cuda,server-1.log
grep -q 'device_greedy_respects_stable_softmax_ties.*panicked' "$failed"
grep -qF 'left: Some(3)' "$failed"
grep -qF 'right: Some(511)' "$failed"
grep -qF '48 passed; 1 failed' "$failed"
for mode in 1 0; do
    for run in main-upload before-upload fixed-upload; do
        log="$run/$mode.log"
        expected=$original
        if [[ $run == main-upload ]]; then expected=fc67a2f705208a8e0515852b39ab11763c081657; fi
        test "$(head -1 "$log")" = "$expected"
        grep -q "^$(sha256sum cuda_transfer_order.rs | cut -d' ' -f1)  tests/cuda_transfer_order.rs" "$log"
        grep -q "^$(sha256sum "$run/source.patch" | cut -d' ' -f1) " "$log"
        grep -q "^M40LLM_ENABLE_CUBLAS=$mode" "$log"
        grep -q sm_52 "$log"
        if [[ $run == fixed-upload ]]; then
            grep -q 'test-exit=0' "$log"
            grep -q 'test result: ok. 1 passed' "$log"
        else
            grep -q 'test-exit=101' "$log"
            grep -q 'decode stale upload: 151936 floats, iteration 1, index .* got 0, expected' "$log"
        fi
    done
    grep -q 'test result: ok. 49 passed; 0 failed;' "fixed-upload-lib/$mode.log"
    grep -q 'device_greedy_respects_stable_softmax_ties ... ok' "fixed-upload-lib/$mode.log"
    for stage in admission projection greedy generation; do
        case "$stage" in projection) n=2 ;; admission) n=7 ;; *) n=1 ;; esac
        log="$stage/$mode.log"
        grep -q "test result: ok. $n passed; 0 failed; 0 ignored;" "$log"
        grep -q 'sm_52' "$log"
        grep -q "^M40LLM_ENABLE_CUBLAS=$mode$" "$log"
        grep -q "^$(sha256sum "$stage/sources.patch" | cut -d' ' -f1) " "$log"
    done
    test "$(grep -c 'enable=true trace=false launches=1 d2h=12200580' "generation/$mode.log")" = 2
done
check_parity() (
    cd "$1"
    local revision=$2
    for run in parity/*; do
        test "$(head -1 "$run/before")" = "$revision"
        grep -q 'test result: ok. 1 passed; 0 failed;' "$run/log"
        grep -q sm_52 "$run/before"
        grep -q "^$model " "$run/inputs.sha256"
        grep -q '^a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1 ' "$run/inputs.sha256"
        bash -O nullglob "$foundation/gpu-owners.sh" "$run" | cmp - "$run/owners.tsv"
    done
    for item in native-1 down-1 down-0; do
        run=parity/$item
        case "$item" in
            native-1) n=0; bytes=0 ;;
            down-*) n=36; bytes=862322688 ;;
        esac
        grep '^{' "$run/log" | jq -ces --argjson n "$n" --argjson bytes "$bytes" '
            def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
            select(one("dispatch").split==584*$n and one("preparation").stats.resident_bytes==$bytes and
              one("admission").weights==3279519744 and one("admission").capacity==1024 and
              one("state").positions==576 and one("state").rows==512 and
              one("state").logits=="4d82242de42986771d291b0e7fdb45fd71b7c87e61d93cffeb04535266ec3733" and
              one("state").valid_kv=="338bed292de87de4e3f91df4a7b26c6d24be03866f39d3abb63a37216a8822be") |
            {ids:one("outcome").ids,text:one("outcome").text,state:one("state")}' |
            cmp - parity/native-1/signature
    done
    for item in down-0 down-1; do
        log=parity/generate-$item/log
        test "$(grep -c 'enable=true trace=false launches=1' "$log")" = 2
        test "$(grep -c 'enable=true trace=true launches=0' "$log")" = 2
    done
)
check_parity . "$original"
check_parity recheck "$revision"
cmp parity/native-1/signature recheck/parity/native-1/signature
cd recheck
binary=$(awk 'NR==1{print $1}' combined/cuda,server-1.sha256)
test "$binary" = 6d447bc3f4b9a3efe8bbf6fc09f658e616ad58b7e89a4971ea090a660e049fae
test "$(cat combined/revision)" = "$revision"
bash "$foundation/../long-context/check-matrix.sh" combined
for tag in cuda,server-1 cuda,server-0 cuda-1 cuda-0; do
    for name in pageable_upload_is_ready_for_both_consumer_streams \
        device_greedy_respects_stable_softmax_ties qwen_preparation_owns_only_admitted_tensors \
        dispatch_uses_only_selected_single_rows greedy_readback_preserves_prompt_sampling_and_stop; do
        grep -q "^test .*$name " "combined/$tag.log"
    done
    grep -q '^{"kind":"dispatch","split":0}$' "combined/$tag.log"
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
test "$(head -1 long/1/before)" = 6b8f0dc35982dac17dfb0c806514c4e1556593f0
grep -q 'test result: ok. 1 passed' long/1/log
bash -O nullglob "$foundation/gpu-owners.sh" long/1 | cmp - long/1/owners.tsv
grep '^{' long/1/log | jq -ces --slurpfile ref long/oracle.json \
    --slurpfile boundary long/reference-transition.json '
    def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
    one("outcome") as $out |
    select(one("dispatch").split==0 and one("preparation").stats.resident_bytes==0 and
        one("admission").capacity==8448 and $out.policy=="1" and $out.case=="long" and
        one("transition")==$boundary[0] and $out.ids==$ref[0].ids and
        ($out.deadline_exceeded|not) and $out.elapsed_with_drain_s<=3600 and
        ($out.ids|length)==128 and $out.text==$ref[0].text and one("state")==$ref[0].state) |
    {deadline:"PASS",completed:128,elapsed_s:$out.elapsed_with_drain_s}' | cmp - long/result.json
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
for cohort in tiny-default tiny-dense qwen-default qwen-dense qwen-enabled qwen-down qwen-token; do
    echo "Replaying $cohort"
    grep -q "^$binary " "$cohort/preflight.txt"
    if [[ $cohort == qwen-enabled || $cohort == qwen-down || $cohort == qwen-token ]]; then
        verify_arm 0 native
        jq -e '.passes_november_speed_gate and .pairs==5 and .next=="complete"' "$cohort/screen.json" >/dev/null
        case "$cohort" in qwen-enabled) verify_arm 1 down-token ;; *) verify_arm 1 "${cohort#qwen-}" ;; esac
        cmp qwen-default/ids-0.json "$cohort/ids-0.json"
    else
        grep -q '^5418c414f9ab346ab11efe2df4114361b5e08d22dab3d4386daf823f0eeb4460 ' "$cohort/preflight.txt"
        if grep -qE '^M40LLM_(CUDA_GREEDY_ARGMAX|Q8_EXECUTION_WEIGHTS)=' "$cohort"/*.start "$cohort"/cli-*.env; then exit 1; fi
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
