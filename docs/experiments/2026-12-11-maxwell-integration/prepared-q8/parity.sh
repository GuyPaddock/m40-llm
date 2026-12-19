#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?new cohort}
mkdir "$root"
for item in native-1 down-1 head-1 both-1 both-0; do
    arm=${item%-*}
    mode=${item##*-}
    out="$root/$item"
    echo "$(date --iso-8601=ns) $item"
    bash "$here/run-test.sh" "$out" qwen_long_context qwen_dense_request "$arm" "$mode"
    case "$arm" in
        native) tensors=0; bytes=0 ;;
        down) tensors=36; bytes=862322688 ;;
        head) tensors=1; bytes=330612736 ;;
        both) tensors=37; bytes=1192935424 ;;
    esac
    sed -n 's/^[^{]*\({.*}\)$/\1/p' "$out/log" |
        jq -ces --argjson n "$tensors" --argjson bytes "$bytes" '
        def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
        {load:one("admission"),prep:one("preparation").stats,split:one("dispatch").split,
          out:one("outcome"),state:one("state")} |
        select(.prep.resident_bytes==$bytes and .prep.tensors==$n and
          .split==($n*(576+8)) and .load.weights==3279519744 and
          (.out.deadline_exceeded|not) and (.out.ids|length)==512 and
          .state.positions==576 and .state.rows==512 and
          .state.logits=="4d82242de42986771d291b0e7fdb45fd71b7c87e61d93cffeb04535266ec3733" and
          .state.valid_kv=="338bed292de87de4e3f91df4a7b26c6d24be03866f39d3abb63a37216a8822be")
        ' > "$out/record.json"
    jq -c '{ids:.out.ids,text:.out.text,state}' "$out/record.json" > "$out/signature"
    cmp "$root/native-1/signature" "$out/signature"
    jq -c '{prep,split,state}' "$out/record.json"
done
for item in native-0 native-1 both-0 both-1; do
    bash "$here/run-test.sh" "$root/generate-$item" q8_greedy_generation \
        greedy_readback_preserves_prompt_sampling_and_stop "${item%-*}" "${item##*-}"
done
