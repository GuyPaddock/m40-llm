#!/usr/bin/env bash
# Reuse the paired bootstrap with one call per elapsed span. Units are
# calls/s. No model, HTTP transaction or generation occurs in this probe.
set -euo pipefail
root=${1:?root containing the C measurements}
reader=${2:?path to the pinned research_http_pairs}
for mode in 1 0; do
    if [[ $mode == 1 ]]; then base="$root/baseline-01/1"; else base="$root/baseline-02/0"; fi
    for log in "$base/log" "$root/paired-01/$mode/log"; do
        grep -q 'test result: ok. 1 passed' "$log"
        jq -Rcs '
          split("\n") | map(select(startswith("{")) | fromjson | select(.kind=="boundary_trial")) |
          def med: sort | (length/2|floor) as $n |
              if length%2==0 then (.[$n]+.[$n-1])/2 else .[$n] end;
          def stats: med as $m | {median:$m,mad_ratio:(map(. - $m|if . < 0 then -. else . end)|med/$m),min:min,max:max};
          if (length==10 or length==20) and all(.[]; .checked_output_values==2048 and .cuda_event_ms>0)
          then . else error("incomplete or invalid") end |
          group_by(.arm // (.cache_length-8192)) |
          map({length:.[0].cache_length,event_ms:(map(.cuda_event_ms)|stats),
              wall_ms:(map(.host_wall_ms)|stats),enqueue_us:(map(.submit_us)|stats),
              max_error:(map(.max_abs_error)|max)})' "$log"
    done
    grep '^{' "$root/paired-01/$mode/log" | jq -c '
        select(.kind=="boundary_trial") |
        if .cache_length==8193 then
        {label:"pair-\(.pair)-\(.arm)",arm,http_seconds:(.cuda_event_ms/1000),
          metrics:{generated_tokens:1,prompt_tokens:.cache_length,stop_reason:"one call"}}
        else error("unmatched length") end' |
        "$reader" /dev/stdin | jq -ce 'if .next=="complete" then
        {pairs,scalar_calls_per_s:.control_tps.median,extended_calls_per_s:.candidate_tps.median,
         ratio:(1+.gain),ratio_ci:(.bootstrap_gain_ci95|map(1+.)),bootstrap_resamples,bootstrap_seed}
         else error(.next) end'
done
