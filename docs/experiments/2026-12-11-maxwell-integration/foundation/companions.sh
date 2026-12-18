#!/usr/bin/env bash
# Replay companion streams and CLI measurements using the original paired estimator.
set -euo pipefail
stats=$(realpath "${2:?path to research_http_pairs}")
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?completed serving cohort}"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cmp ids-0.json ids-1.json
for id in 0 1; do cmp "ids-$id.json" "cli-ids-$id.json"; done
test -s replay.json
bash "$here/gpu-owners.sh" . > "$scratch/owners.tsv"
while read -r label; do
    cmp cli-0.stdout "cli-$label.stdout"
    jq -ce --arg label "$label" --rawfile ref cli-0.stdout \
       --slurpfile ledger timings.jsonl --rawfile cli "cli-$label.time" '
        .records[0] as $r | $r.arrival_ms as $a |
        ($ledger[] | select(.label==$label)) as $t |
        if .success!=true or .errors!=[] or (.records|length)!=1 or $r.status!=200 or
           $r.output!=$ref or ($a|length)==0 or $a!=($a|sort) or
           $a[0]<$r.submitted_ms or $a[-1]>$r.done_ms or
           (($r.done_ms-$r.submitted_ms-$r.wall_ms)|fabs)>1e-6
        then error("invalid stream "+$label) else . end |
        $t + {cli_s:($cli|split(" ")[0]|split("=")[1]|tonumber),
        stream_s:($r.wall_ms/1000),first_ms:($a[0]-$r.submitted_ms),records:($a|length),
        gaps:[range(1;$a|length) as $i|$a[$i]-$a[$i-1]]}' \
       "stream-$label.json" >> "$scratch/rows"
done < <(jq -r .label timings.jsonl)
for metric in cli_s stream_s; do
    jq -c --arg m "$metric" '.http_seconds=.[$m]' "$scratch/rows" > "$scratch/$metric"
    "$stats" "$scratch/$metric" > "$scratch/$metric.json"
done
jq -s --slurpfile cli "$scratch/cli_s.json" --slurpfile stream "$scratch/stream_s.json" '
    def rank($p): sort | .[(length*$p|ceil)-1];
    def median: sort | (.[length/2|floor]+.[(length-1)/2|floor])/2;
    {cli:$cli[0],stream:$stream[0],samples:(group_by([(.label|split("-")[0]),.arm]) | map({
      phase:(.[0].label|split("-")[0]),arm:.[0].arm,trials:length,
      cli_s:(map(.cli_s)|median),stream_s:(map(.stream_s)|median),
      first_ms:(map(.first_ms)|median),records:(map(.records)|unique),
      gap_ms:([.[].gaps[]]|rank(0.50)),gap_p95_ms:([.[].gaps[]]|rank(0.95))}))}' "$scratch/rows"
