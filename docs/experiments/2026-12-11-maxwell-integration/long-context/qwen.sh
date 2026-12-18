#!/usr/bin/env bash
# Each isolated run uses boundary.sh's lock, build record and host timeline.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:?fresh cohort directory}")
case_name=${2:?short, medium or long}
case "$case_name" in short|medium|long) ;; *) exit 2 ;; esac
mkdir "$out"
stats=../research-1121/consolidation/target/release/examples/research_http_pairs
sha256sum "$stats" > "$out/reader.sha256"
export TEST_NAME=qwen_dense_request M40LLM_RESEARCH_CASE="$case_name"

run_arm() {
    local label=$1 arm=$2 run="$out/$1"
    echo "$(date --iso-8601=ns) $case_name $label"
    M40LLM_LONG_CONTEXT_ATTENTION="$arm" bash "$here/boundary.sh" "$run" 1
    sed -n 's/^[^{]*\({.*}\)$/\1/p' "$run/1/log" | jq -cs --arg case "$case_name" --arg policy "$arm" '
        def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
        {admission:one("admission"), out:one("outcome"), state:one("state"),
            transition:(if $case=="long" then one("transition") else null end)} |
        if .out.case==$case and .out.policy==$policy and .state.positions==.out.processed and
          (.out.ids|length)==(.out.arrivals_s|length) and
          (.out.deadline_exceeded or ((.out.ids|length)==.state.rows and .state.rows>0))
        then . else error("request shape") end' > "$run/record.json"
    jq -c '.out | {deadline_exceeded,last_in_time,elapsed_with_drain_s,generated:(.ids|length)}' "$run/record.json"
    jq -cS '.transition' "$run/record.json" > "$run/transition.json"
    jq -cS '{state,ids:.out.ids,text:.out.text}' "$run/record.json" > "$run/signature.json"
    if [[ "$label" != pair-0-0 ]]; then
        cmp "$out/pair-0-0/transition.json" "$run/transition.json"
    fi
    if jq -e .out.deadline_exceeded "$run/record.json" >/dev/null; then
        [[ "$case_name" == long && "$label" == pair-0-* ]]
        echo "$label" >> "$out/censored"
        return
    fi
    if [[ ! -e "$out/censored" ]]; then
        cmp "$out/pair-0-0/signature.json" "$run/signature.json"
    fi
    # The shared reader expects http_seconds. These are instrumented
    # in-process elapsed seconds for the same number of generated tokens.
    jq -c --arg label "$label" --argjson arm "$arm" '
       .out as $r | {label:$label,arm:$arm,http_seconds:$r.elapsed_with_drain_s,
       metrics:{generated_tokens:($r.ids|length),prompt_tokens:($r.processed+1-($r.ids|length)),
       stop_reason:(if ($r.ids[-1]==151643 or $r.ids[-1]==151645) then "stop" else "length" end)}}' \
       "$run/record.json" >> "$out/reader-input.jsonl"
}
series() {
    local prefix=$1 start=$2 end=$3 p a
    for ((p=start; p<end; ++p)); do
        for a in "$((p%2))" "$((1-p%2))"; do
            run_arm "$prefix-$p-$a" "$a"
        done
        if [[ -e "$out/censored" ]]; then
            echo "Censored long request. No paired estimate."
            exit 0
        fi
    done
}
series pair 0 5
"$stats" "$out/reader-input.jsonl" > "$out/screen.json"
summary="$out/screen.json"
if jq -e '.next=="extend"' "$summary" >/dev/null; then
    series pair 5 10
    summary="$out/extended.json"
    "$stats" "$out/reader-input.jsonl" > "$summary"
fi
if jq -e '.next=="confirm"' "$summary" >/dev/null; then
    series confirm 0 20
    "$stats" "$out/reader-input.jsonl" --confirmation > "$out/confirmation.json"
fi
