#!/usr/bin/env bash
# Run from the integration root in a fresh evidence workspace.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base="$RAW/d/cumulative/recheck"
matrix="$base/combined"
revision=18895a778036dd9fca3f45572866da8f9b216c6c
test "$(cat "$matrix/revision")" = "$revision"
test -z "$(git status --porcelain)"
git diff --exit-code "$revision" HEAD -- src cuda tests Cargo.toml Cargo.lock build.rs
case "${1:?long, down, token}" in
    long)
        reference=../maxwell-long-context
        test "$(git -C "$reference" rev-parse HEAD)" = ea2713f3a9f1850a5a5755c9d294707604d937c8
        test -z "$(git -C "$reference" status --porcelain)"
        script="$reference/docs/experiments/2026-12-11-maxwell-integration/long-context/boundary.sh"
        out="$base/long"
        export TEST_NAME=qwen_dense_request M40LLM_RESEARCH_CASE=long M40LLM_LONG_CONTEXT_ATTENTION=1
        bash "$script" "$out" 1
        cp "$RAW/c/oracle-01/signature.json" "$out/oracle.json"
        grep '"kind":"transition"' "$RAW/c/oracle-01/1/log" > "$out/reference-transition.json"
        grep '^{' "$out/1/log" | jq -ces --slurpfile ref "$out/oracle.json" \
            --slurpfile boundary "$out/reference-transition.json" '
            def one($name): map(select(.kind==$name)) | if length==1 then .[0] else error($name) end;
            one("outcome") as $out |
            select(one("dispatch").split==0 and one("preparation").stats.resident_bytes==0 and
               one("admission").capacity==8448 and $out.policy=="1" and $out.case=="long" and
               one("transition")==$boundary[0] and $out.ids==$ref[0].ids[:($out.ids|length)]) |
            if $out.deadline_exceeded then
                {deadline:"FAIL",completed:($out.ids|length),elapsed_s:$out.elapsed_with_drain_s}
            elif $out.elapsed_with_drain_s<=3600 and ($out.ids|length)==128 and
                 $out.text==$ref[0].text and one("state")==$ref[0].state then
                {deadline:"PASS",completed:128,elapsed_s:$out.elapsed_with_drain_s}
            else error("unmatched state or time") end' | tee "$out/result.json"
        ;;
    down|token)
        bash "$here/../native/qwen.sh" "$base/qwen-$1" default "$matrix" "$matrix" native "$1"
        cmp "$base/qwen-default/ids-1.json" "$base/qwen-$1/ids-1.json"
        ;;
    *) exit 2 ;;
esac
