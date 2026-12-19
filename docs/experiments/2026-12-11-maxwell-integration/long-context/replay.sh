#!/usr/bin/env bash
# Offline replay from the cumulative report without touching CUDA.
set -euo pipefail
export TZ=America/New_York LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
foundation="$here/../foundation"
tools=$(realpath "${1:?November consolidation checkout}")
stats="$tools/target/release/examples/research_http_pairs"
serving="$tools/docs/experiments/2026-11-21-serving-baseline"
test "$(git -C "$tools" rev-parse HEAD)" = 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4
test -z "$(git -C "$tools" status --porcelain)"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
(cd "$here" && sha256sum -c evidence.sha256)
tar -xzf "$here/evidence.tar.gz" -C "$scratch"
cd "$scratch"
test "$(cat combined/revision)" = 8cd79fd6b2ca3be308963f97b687e94f2f4541fd
bash "$here/check-matrix.sh" combined
for run in integration-01/{exact,graph}/{1,0} integration-01/long/1; do
    test "$(head -1 "$run/before")" = b71ab2de7ec793354904edda8d6619a79791dbee
    grep -q 'test result: ok. 1 passed' "$run/log"
    bash -O nullglob "$foundation/gpu-owners.sh" "$run" | cmp - "$run/owners.tsv"
done
for mode in 1 0; do
    grep -q 'capacity=8449 comparisons=22 unequal_elements=0 guards_inputs_cleanup=pass' "integration-01/graph/$mode/log"
    grep -q 'capacity=8193 comparisons=30 unequal_elements=0 guards_inputs_cleanup=pass' "integration-01/graph/$mode/log"
    test "$(grep -c '"kind":"reference"' "integration-01/exact/$mode/log")" = 12
    test "$(grep -c 'status=Fail' "retrieval-16/$mode.log")" = 4
    test "$(grep -c 'status=Pass' "retrieval-32/$mode.log")" = 4
done
grep '^{' integration-01/long/1/log | jq -es --slurpfile ref long-01/pair-0-1/record.json '
    map(select(.kind=="outcome"))[0] as $out | $ref[0] as $r |
    $out.ids==$r.out.ids and $out.text==$r.out.text and ($out.ids|length)==128 and
    $out.deadline_exceeded==false and $out.elapsed_with_drain_s<=3600 and
    [.[]|select(.kind=="state")]==[$r.state] and [.[]|select(.kind=="transition")]==[$r.transition]' >/dev/null
cmp long-01/pair-0-1/signature.json oracle-01/signature.json
for format in Q8_0 UD-Q8_K_XL; do
    for arm in base 1 0; do
        prefix="gemma/$format-$arm"
        cmp "$prefix.stdout" <(printf 'Hello! Yes, I am here.')
        grep -q '32767 tokens.*budget (2).*32768-token context limit' "$prefix.limit-err"
        test ! -s "$prefix.limit-out"
    done
done
cmp head64-b.sass head64-c.sass
for cohort in tiny-default tiny-dense tiny-dense-repeat qwen-default qwen-dense; do
    echo "Replaying $cohort"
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
