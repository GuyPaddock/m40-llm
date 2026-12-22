#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?fresh cohort}
mkdir "$root"
for arm in down joint; do
    pairs=0; bytes=862322688
    if [[ $arm == joint ]]; then pairs=36; bytes=2586968064; fi
    for mode in 1 0; do
        out="$root/$arm-$mode"
        echo "$(date --iso-8601=ns) $arm $mode"
        bash "$here/../prepared-q8/run-test.sh" "$out" qwen_long_context qwen_dense_request "$arm" "$mode"
        grep '^{' "$out/log" |
            jq -ces --argjson p "$pairs" --argjson bytes "$bytes" '
            def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
            {load:one("admission"),prep:one("preparation").stats,split:one("dispatch").split,
              joint:one("compound").joint,out:one("outcome"),state:one("state")} |
            select(.prep.resident_bytes==$bytes and .prep.tensors==36 and .prep.pairs==$p and
              .prep.pair_bytes==($p*47906816) and .split==21024 and .joint==($p*584) and
              .load.weights==3279519744 and .load.warm_positions==8 and
              (.out.deadline_exceeded|not) and (.out.ids|length)==512 and
              .state.positions==576 and .state.rows==512 and
              .state.logits=="4d82242de42986771d291b0e7fdb45fd71b7c87e61d93cffeb04535266ec3733" and
              .state.valid_kv=="338bed292de87de4e3f91df4a7b26c6d24be03866f39d3abb63a37216a8822be")
            ' > "$out/record.json"
        jq -c '{ids:.out.ids,text:.out.text,state}' "$out/record.json" > "$out/signature"
        echo "cedfa8c17271eea3640c28939065542eb158a055a5359630e36ea3605f05db27  $out/signature" | sha256sum -c -
        jq -c '{prep,split,joint,state}' "$out/record.json"
    done
done
for mode in 1 0; do
    bash "$here/../prepared-q8/run-test.sh" "$root/generate-joint-$mode" q8_greedy_generation \
        greedy_readback_preserves_prompt_sampling_and_stop joint "$mode"
done
