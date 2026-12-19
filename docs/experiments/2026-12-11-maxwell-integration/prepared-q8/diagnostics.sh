#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?new directory}
mkdir "$root"
for arm in down head; do
    echo "$(date --iso-8601=ns) operator $arm"
    out="$root/operator-$arm"
    bash "$here/run-test.sh" "$out" q8_operators q8_operator_pairs "$arm" 1
    grep '^{"' "$out/log" | jq -cs 'map(select(.op and .trial>=0)) | group_by(.op,.arm) |
        def median: sort | length as $n | (.[($n-1)/2|floor]+.[$n/2|floor])/2; map({op:.[0].op,arm:.[0].arm,count:length,median_event_us:(map(.event_us)|median),
            median_wall_us:(map(.wall_us)|median)})' > "$out/events.json"
    cat "$out/events.json"
done
for arm in native down head both token both-token; do
    echo "$(date --iso-8601=ns) companion $arm"
    out="$root/companion-$arm"
    bash "$here/run-test.sh" "$out" q8_companion q8_raw_companion "$arm" 1
    grep '^{' "$out/log" | jq -es 'map(select(.kind=="companion"))|select(length==1)|.[0]' > "$out/record.json"
    jq .ids "$out/record.json" | cmp - "$RAW/c/qwen-default/ids-1.json"
    jq -c 'del(.ids,.prompt)' "$out/record.json"
done
