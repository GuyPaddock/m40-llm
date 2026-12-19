#!/usr/bin/env bash
# Replay the archived C diagnostics without GPU or model access.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "${1:?raw C directory}")
checkout=$(realpath "${2:?pinned November consolidation worktree}")
test "$(git -C "$checkout" rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
reader="$checkout/target/release/examples/research_http_pairs"
manifest="$checkout/docs/experiments/2026-11-21-protocol/performance-contexts.json"
test "$(sha256sum "$manifest" | cut -d' ' -f1)" = a3d3b51c9ce58eb893a74d0efece48f49a112e0a290ce457ddbcdf00530288c1
export TZ=America/New_York
audit() {
    local run=$1 revision=$2 mode=$3 owners=owners.tsv
    if [[ "$run" == */baseline-01/1 ]]; then owners=owners-recovered.tsv; fi
    test "$(head -1 "$run/before")" = "$revision"
    grep -q '^e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  -$' "$run/before"
    grep -qx "M40LLM_ENABLE_CUBLAS=$mode" "$run/before"
    grep -q 'sm_52.cubin' "$run/before"
    grep -q '^GPU-e590a24b-e805-dbcd-2e8b-b991dfe1f852, 580.196.07,' "$run/after"
    grep -q 'test result: ok. 1 passed' "$run/log"
    grep -q 'Exit status: 0' "$run/time"
    test -s "$run/host-load.log"
    test -s "$run/gpu.csv"
    bash -O nullglob "$here/../foundation/gpu-owners.sh" "$run" | cmp - "$run/$owners"
}
audit "$root/baseline-01/1" 6f316696c7fa750086b935ab91486d541c61ee67 1
audit "$root/baseline-02/0" 10bac0da695fe554ef5cd74d35439a57e2653c18 0
for mode in 1 0; do
    for suite in reference graph paired; do
        run="$root/$suite-01/$mode"
        audit "$run" 1788e72d806e97d602f7f34419997c583278e77b "$mode"
        grep -A1 'Function attention_last_token_gqa_long_head128_kernel:' "$run/before" |
            grep 'REG:32 STACK:0 SHARED:33808 LOCAL:0' >/dev/null
    done
    sed -n 's/^[^{]*\({.*}\)$/\1/p' "$root/reference-01/$mode/log" | jq -es '
        length==12 and all(.[]; .kind=="reference" and .max_abs_error<0.001) and
        ([.[]|select(.policy=="0")|.length]==[8191,8192,8193,8197,8448,8449]) and
        ([.[]|select(.policy=="1")|.length]==[8191,8192,8193,8197,8448,8449])' >/dev/null
    grep -q 'capacity=8449 comparisons=22 unequal_elements=0 guards_inputs_cleanup=pass' "$root/graph-01/$mode/log"
    grep -q 'capacity=8193 comparisons=30 unequal_elements=0 guards_inputs_cleanup=pass' "$root/graph-01/$mode/log"
done
bash "$here/operator.sh" "$root" "$reader" | cmp - "$root/operator.jsonl"
echo "Operator, FP64 and graph records verified"
for name in short long medium; do
    cohort="$root/$name-01"
    for run in "$cohort"/pair-* "$cohort"/confirm-*; do
        [[ -d "$run" ]] || continue
        arm=${run##*-}
        audit "$run/1" 91dc51c0778642f7cc5bcf43dc6df7c43839242c 1
        grep -qx "M40LLM_LONG_CONTEXT_ATTENTION=$arm" "$run/1/before"
        grep -qx "M40LLM_RESEARCH_CASE=$name" "$run/1/before"
        grep -q '^4420ccb0f1d9e12811d04ae2a28ec881469305f813c62d86c10e595ef8e0111d ' "$run/1/inputs.sha256"
        jq -ce --arg name "$name" '.cases[]|select(.name==$name)' "$manifest" | cmp - "$run/1/case.json"
        record="$run/record.json"
        sed -n 's/^[^{]*\({.*}\)$/\1/p' "$run/1/log" | jq -es --slurpfile result "$record" '
          map(select(.kind!="prefill" and .kind!="deadline")) |
          .==([$result[0].admission,$result[0].out,$result[0].transition,$result[0].state]|map(select(.!=null)))' >/dev/null
        jq -cS .transition "$record" | cmp - "$cohort/pair-0-0/transition.json"
        if jq -e '.out.deadline_exceeded' "$record" >/dev/null; then
            test "$name" = long
            grep -qx "$(basename "$run")" "$cohort/censored"
            jq -e '.out.last_end<=3600 and .out.elapsed_with_drain_s>3600' "$record" >/dev/null
        else
            jq -e '.out.elapsed_with_drain_s<=3600 and (.out.ids|length)==.state.rows and
                .state.positions==.out.processed' "$record" >/dev/null
            jq -cS '{state,ids:.out.ids,text:.out.text}' "$record" | cmp - "$run/signature.json"
            if [[ ! -s "$cohort/censored" ]]; then cmp "$cohort/pair-0-0/signature.json" "$run/signature.json"; fi
            jq -ce --arg label "$(basename "$run")" --slurpfile response "$record" -s '
                map(select(.label==$label)) | length==1 and .[0].http_seconds==$response[0].out.elapsed_with_drain_s
                and .[0].metrics.generated_tokens==($response[0].out.ids|length)' "$cohort/reader-input.jsonl" >/dev/null
        fi
    done
    if [[ -s "$cohort/censored" ]]; then
        test ! -e "$cohort/screen.json"
        for arm in 0 1; do
            jq -e '.transition.length==8193' "$cohort/pair-0-$arm/record.json" >/dev/null
        done
        echo "$name transition verified, no paired estimate"
        continue
    fi
    head -10 "$cohort/reader-input.jsonl" | "$reader" /dev/stdin | cmp - "$cohort/screen.json"
    if [[ -f "$cohort/extended.json" ]]; then
        "$reader" "$cohort/reader-input.jsonl" | cmp - "$cohort/extended.json"
    fi
    if [[ -f "$cohort/confirmation.json" ]]; then
        "$reader" "$cohort/reader-input.jsonl" --confirmation | cmp - "$cohort/confirmation.json"
    fi
    echo "$name states, outputs and paired timings verified"
done
oracle="$root/oracle-01"
candidate="$root/long-01/pair-0-1"
audit "$oracle/1" d3e99694eb9f97d92abaab703d3143435e57d260 1
grep -qx 'M40LLM_LONG_CONTEXT_ATTENTION=0' "$oracle/1/before"
cmp "$candidate/1/case.json" "$oracle/1/case.json"
cmp "$candidate/1/inputs.sha256" "$oracle/1/inputs.sha256"
grep '^{' "$oracle/1/log" | jq -es --slurpfile result "$candidate/record.json" '
    $result[0] as $ref | map(select(.kind=="outcome")) as $outputs |
    ($outputs|length)==1 and $outputs[0].oracle and $outputs[0].policy=="0" and
    $outputs[0].ids==$ref.out.ids and $outputs[0].text==$ref.out.text and
    [.[]|select(.kind=="oracle_progress")|.step]==[range(128)] and
    [.[]|select(.kind=="oracle_progress")|.id]==$ref.out.ids and
    [.[]|select(.kind=="transition")]==[$ref.transition] and
    [.[]|select(.kind=="state")]==[$ref.state] and
    $ref.state.rows==128 and $ref.state.positions==8324' >/dev/null
cmp "$candidate/signature.json" "$oracle/signature.json"
echo "Untimed scalar reference matches full candidate output and state"
